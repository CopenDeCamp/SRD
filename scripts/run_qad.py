#!/usr/bin/env python3
"""Run Phase 1 fixed-code continuous-parameter SRD QAD and re-export ``srd_v1``.

Loads a PTQ ``srd_v1`` checkpoint onto a ``meta``-initialized HuggingFace model
skeleton, optimizes continuous scale parameters (``scales`` / ``band_scales_*``
/ ``dense_scales`` / ``su`` / ``sv``, plus optional norms and ``lm_head``)
against an offline Top-k teacher cache (``axioq_teacher_topk_v1``), rounds and
validates with strict ``sum64`` non-degradation gating, re-exports ``srd_v1``,
and writes ``qad_summary.json``.

Usage::

    python scripts/run_qad.py \\
        --model models/Qwen/Qwen3.8-27B \\
        --srd-dir out/base_srd \\
        --teacher-train stats/teacher/train_top64.pt \\
        --teacher-val stats/teacher/val_exact.pt \\
        --devices 0 --steps 200 --chunk-size 128 --lr 1e-3 \\
        --out-dir out/qad_srd
"""
from __future__ import annotations

import argparse
import dataclasses
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional


def _preparse_devices(argv: List[str]) -> str:
    for index, arg in enumerate(argv):
        if arg == "--devices" and index + 1 < len(argv):
            return argv[index + 1]
        if arg.startswith("--devices="):
            return arg.split("=", 1)[1]
    return os.environ.get("HIP_VISIBLE_DEVICES", "0")


# An inherited ``HIP_VISIBLE_DEVICES`` wins, and ``ROCR_VISIBLE_DEVICES`` is not
# set: setting both narrows the visible list twice and can leave zero devices.
if "HIP_VISIBLE_DEVICES" not in os.environ:
    os.environ["HIP_VISIBLE_DEVICES"] = _preparse_devices(sys.argv[1:])

import numpy as np  # noqa: E402
import torch  # noqa: E402
from safetensors import safe_open  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from srd_quark_plugin.config import SRDConfig  # noqa: E402
from srd_quark_plugin.export import export_srd_safetensors, load_srd_safetensors  # noqa: E402
from srd_quark_plugin.hf_model import resolve_model_class  # noqa: E402
from srd_quark_plugin.qad import QADConfig, run_qad_distillation  # noqa: E402
from srd_quark_plugin.teacher import load_teacher  # noqa: E402


def _parse_dtype(name: str) -> torch.dtype:
    key = str(name).lower()
    if key == "bfloat16":
        return torch.bfloat16
    if key == "float16":
        return torch.float16
    if key == "float32":
        return torch.float32
    raise argparse.ArgumentTypeError(f"Unsupported dtype: {name!r}")


def _read_original_srd_metadata(srd_dir: Path) -> tuple[Dict[str, Any], Optional[SRDConfig], Optional[np.ndarray]]:
    config_path = srd_dir / "srd_config.json"
    weights_path = srd_dir / "srd_model.safetensors"
    orig_cfg_json = json.loads(config_path.read_text(encoding="utf-8"))
    codec_dict = orig_cfg_json.get("codec") or {}

    srd_cfg: Optional[SRDConfig] = None
    if isinstance(codec_dict, dict) and codec_dict:
        valid_fields = {f.name for f in dataclasses.fields(SRDConfig)}
        filtered = {k: v for k, v in codec_dict.items() if k in valid_fields}
        try:
            srd_cfg = SRDConfig(**filtered)
        except Exception:
            srd_cfg = None

    tp_i8: Optional[np.ndarray] = None
    if weights_path.is_file():
        with safe_open(str(weights_path), framework="pt", device="cpu") as f:
            if "srd.tp_i8" in f.keys():
                tp_i8 = f.get_tensor("srd.tp_i8").numpy().copy()

    return orig_cfg_json, srd_cfg, tp_i8


def _build_meta_skeleton(model_path: str | Path, dtype: torch.dtype):
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(str(model_path), trust_remote_code=True)
    model_class, class_name = resolve_model_class(config)
    with torch.device("meta"):
        model = model_class.from_config(config, trust_remote_code=True)
    model = model.to(dtype=dtype)
    model.eval()
    return model, class_name


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="HuggingFace model path (skeleton/config)")
    parser.add_argument("--srd-dir", required=True, help="Input PTQ srd_v1 checkpoint directory")
    parser.add_argument("--teacher-train", required=True, help="Training teacher cache (.pt)")
    parser.add_argument("--out-dir", required=True, help="Output QAD srd_v1 directory")
    parser.add_argument("--teacher-val", default=None, help="Validation teacher cache (.pt, axioq_teacher_v1 recommended)")
    parser.add_argument("--devices", default="0", help="Visible GPU indices (sets HIP_VISIBLE_DEVICES if unset)")
    parser.add_argument("--dtype", default="bfloat16", choices=("bfloat16", "float16", "float32"))

    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--min-lr-ratio", type=float, default=0.1)
    parser.add_argument("--warmup-steps", type=int, default=10)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--grad-accum-steps", type=int, default=4)
    parser.add_argument("--chunk-size", type=int, default=128)
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--seed", type=int, default=2026)

    parser.add_argument("--no-tune-rot-scales", action="store_true", help="Freeze su/sv Hadamard scales")
    parser.add_argument("--tune-norms", action="store_true", help="Also fine-tune RMSNorm/LayerNorm weights")
    parser.add_argument("--tune-lm-head", action="store_true", help="Also fine-tune non-SRD lm_head weights")
    parser.add_argument("--no-tail-kl", action="store_true", help="Disable residual tail bucket KL term")
    parser.add_argument(
        "--allow-degradation",
        action="store_true",
        help="Disable strict_non_degradation rollback guard",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    srd_dir = Path(args.srd_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dtype = _parse_dtype(args.dtype)
    run_device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    t0 = time.time()
    print(f"[run_qad] loading teacher_train from {args.teacher_train}", flush=True)
    teacher_train = load_teacher(args.teacher_train)
    teacher_train_format = teacher_train.get("format")
    teacher_train_hash = teacher_train.get("teacher_hash")
    teacher_val = None
    teacher_val_format = None
    teacher_val_hash = None
    if args.teacher_val:
        print(f"[run_qad] loading teacher_val from {args.teacher_val}", flush=True)
        teacher_val = load_teacher(args.teacher_val)
        teacher_val_format = teacher_val.get("format")
        teacher_val_hash = teacher_val.get("teacher_hash")

    orig_cfg_json, orig_srd_cfg, orig_tp_i8 = _read_original_srd_metadata(srd_dir)

    print(f"[run_qad] building meta skeleton from {args.model} ({args.dtype})", flush=True)
    model, class_name = _build_meta_skeleton(args.model, dtype=dtype)
    print(f"[run_qad] loading SRD checkpoint {srd_dir} onto {run_device} ({class_name}, use_wmma=False)", flush=True)
    load_srd_safetensors(
        srd_dir,
        model,
        device=run_device,
        use_wmma=False,
        load_engram=True,
        engram_device="cpu",
        load_mtp=True,
        load_vision=True,
    )
    load_seconds = time.time() - t0

    qad_cfg = QADConfig(
        steps=int(args.steps),
        lr=float(args.lr),
        min_lr_ratio=float(args.min_lr_ratio),
        warmup_steps=int(args.warmup_steps),
        weight_decay=float(args.weight_decay),
        grad_clip=float(args.grad_clip),
        grad_accum_steps=int(args.grad_accum_steps),
        chunk_size=int(args.chunk_size),
        include_tail_kl=not bool(args.no_tail_kl),
        tune_rot_scales=not bool(args.no_tune_rot_scales),
        tune_norms=bool(args.tune_norms),
        tune_lm_head=bool(args.tune_lm_head),
        eval_every=int(args.eval_every),
        strict_non_degradation=not bool(args.allow_degradation),
        seed=int(args.seed),
    )

    t1 = time.time()
    summary = run_qad_distillation(
        model,
        teacher_train,
        qad_cfg,
        teacher_val=teacher_val,
        device=run_device,
        progress=lambda msg: print(msg, flush=True),
    )
    qad_seconds = time.time() - t1

    # Free teacher caches from host RAM before exporting safetensors.
    del teacher_train, teacher_val
    gc.collect()
    if run_device.type == "cuda":
        torch.cuda.empty_cache()

    t2 = time.time()
    print(f"[run_qad] exporting srd_v1 checkpoint to {out_dir}", flush=True)
    weights_path = export_srd_safetensors(
        model,
        out_dir,
        tp_i8=orig_tp_i8,
        cfg=orig_srd_cfg,
        separate_engram=bool(orig_cfg_json.get("engram_file")),
        separate_mtp=bool(orig_cfg_json.get("mtp_file")),
        separate_vision=bool(orig_cfg_json.get("vision_file")),
    )
    # Preserve original codec metadata verbatim if SRDConfig deserialization was partial or skipped.
    out_cfg_path = out_dir / "srd_config.json"
    if orig_cfg_json.get("codec"):
        out_cfg_json = json.loads(out_cfg_path.read_text(encoding="utf-8"))
        if not out_cfg_json.get("codec"):
            out_cfg_json["codec"] = orig_cfg_json["codec"]
            out_cfg_path.write_text(json.dumps(out_cfg_json, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    export_seconds = time.time() - t2

    summary_payload: Dict[str, Any] = {
        "model": str(Path(args.model).resolve()),
        "srd_dir": str(srd_dir.resolve()),
        "out_dir": str(out_dir.resolve()),
        "weights_path": str(weights_path),
        "teacher_train": str(Path(args.teacher_train).resolve()),
        "teacher_train_format": teacher_train_format,
        "teacher_train_hash": teacher_train_hash,
        "teacher_val": str(Path(args.teacher_val).resolve()) if args.teacher_val else None,
        "teacher_val_format": teacher_val_format,
        "teacher_val_hash": teacher_val_hash,
        "dtype": args.dtype,
        "device": str(run_device),
        "load_seconds": round(load_seconds, 2),
        "qad_seconds": round(qad_seconds, 2),
        "export_seconds": round(export_seconds, 2),
        **summary,
    }
    summary_path = out_dir / "qad_summary.json"
    summary_path.write_text(json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8")

    print(
        json.dumps(
            {
                "out_dir": str(out_dir),
                "summary_path": str(summary_path),
                "accepted": summary["accepted"],
                "rolled_back": summary["rolled_back"],
                "num_wrapped_layers": summary["num_wrapped_layers"],
                "num_trainable_params": summary["num_trainable_params"],
                "best_step": summary["best_step"],
                "baseline_kld": summary["baseline_kld"],
                "qad_kld": summary["qad_kld"],
                "rounded_kld": summary["rounded_kld"],
                "final_kld": summary["final_kld"],
                "qad_seconds": round(qad_seconds, 2),
            },
            indent=2,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
