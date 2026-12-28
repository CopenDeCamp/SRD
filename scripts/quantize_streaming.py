#!/usr/bin/env python3
"""Sequential block-wise streaming SRD quantizer (Dense & MoE, multi-GPU).

Implements full inter-block + intra-block error propagation (Option B) with:
  * On-the-fly per-stage input Hessian H_I (zero multi-100 GiB disk/RAM Hessian cache)
  * Row-sharded multi-GPU parallelism for Dense layers & expert-sharded multi-GPU
    parallelism for 3D MoE expert banks (logically split gate / up / down)
  * Method B block-local Hutchinson backward sensitivity (``--local-sensitivity``)
  * Atomic per-block checkpoints + single-snapshot hidden-state resume
  * Optional ``--lazy-load`` from HF safetensors shards (with CPU-resident Engram/PLE)
  * Separate single-file ``engram.safetensors`` export alongside ``srd_model.safetensors``

Example 1 (Qwen3.8-27B Dense on GPU 2 & 3)::

    python scripts/quantize_streaming.py \\
        --model models/Qwen/Qwen3.8-27B \\
        --corpus datasets/corpus_roles --partition calibration \\
        --max-length 512 --limit 8 --max-calib-tokens 4096 \\
        --devices 2,3 --lazy-load \\
        --math-mode fast_fp32 \\
        --use-hadamard --hadamard 128x16 \\
        --use-ldlq --scale-refit \\
        --use-n-banding --local-sensitivity \\
        --checkpoint-dir work/qwen38_srd \\
        --export-dir out/qwen38_srd

Example 2 (Qwen4-35B-A3B MoE on GPU 2 & 3, 128K calib + Method B + separate Engram)::

    python scripts/quantize_streaming.py \\
        --model models/Qwen/Qwen4-35B-A3B \\
        --corpus datasets/corpus_roles --partition calibration \\
        --max-length 2048 --limit 64 --max-calib-tokens 131072 \\
        --devices 2,3 --lazy-load --moe-defaults \\
        --math-mode fast_fp32 \\
        --use-hadamard --hadamard 128x16 \\
        --use-ldlq --scale-refit \\
        --use-n-banding --local-sensitivity --n-band-group-mult 2 \\
        --n-band-presets balanced fast fast \\
        --n-band-scale-modes per_channel per_channel per_channel \\
        --n-band-dense-top-frac 0.02 \\
        --exclude-mtp --separate-engram \\
        --checkpoint-dir work/qwen4_35b_srd \\
        --export-dir out/qwen4_35b_srd
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import List, Optional, Tuple


def _preparse_devices(argv: List[str]) -> str:
    for idx, arg in enumerate(argv):
        if arg == "--devices" and idx + 1 < len(argv):
            return argv[idx + 1]
        if arg.startswith("--devices="):
            return arg.split("=", 1)[1]
    return os.environ.get("HIP_VISIBLE_DEVICES", "2,3")


if "HIP_VISIBLE_DEVICES" not in os.environ:
    os.environ["HIP_VISIBLE_DEVICES"] = _preparse_devices(sys.argv[1:])

import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from srd_quark_plugin.banding import VALID_SRD_ROW_ORDERS  # noqa: E402
from srd_quark_plugin.config import PRECISION_PRESETS, SRDConfig  # noqa: E402
from srd_quark_plugin.corpus import read_corpus  # noqa: E402
from srd_quark_plugin.hf_model import load_tokenizer_and_processor, resolve_model_class  # noqa: E402
from srd_quark_plugin.numeric import VALID_MATH_MODES, sum64  # noqa: E402
from srd_quark_plugin.sensitivity import VALID_N_BAND_SENSITIVITY_MODES, VALID_OUTLIER_METRICS  # noqa: E402
from srd_quark_plugin.streaming import (  # noqa: E402
    MOE_DEFAULT_EXCLUDE_PATTERNS,
    export_streaming_checkpoints,
    load_lazy_hf_model,
    quantize_model_streaming,
)


def _parse_csv_floats(raw: str) -> Tuple[float, ...]:
    vals = [float(tok.strip()) for tok in raw.split(",") if tok.strip()]
    if not vals:
        raise argparse.ArgumentTypeError(f"Expected comma-separated floats, got {raw!r}")
    return tuple(vals)


def _parse_hadamard_pair(spec: str) -> Tuple[int, int]:
    parts = spec.lower().replace("*", "x").split("x")
    if len(parts) != 2:
        raise argparse.ArgumentTypeError(f"Expected HAD_KxHAD_N (e.g. 128x16), got {spec!r}")
    return int(parts[0]), int(parts[1])


def _parse_bool_str(raw: str) -> bool:
    v = raw.strip().lower()
    if v in ("1", "true", "yes", "on"):
        return True
    if v in ("0", "false", "no", "off"):
        return False
    raise argparse.ArgumentTypeError(f"Expected boolean value, got {raw!r}")


def _parse_layer_override(spec: str) -> dict[str, object]:
    """Parse one ``--layer-override`` spec (JSON object or ``PAT1|PAT2:k1=v1;k2=v2``)."""
    raw = spec.strip()
    if raw.startswith("{"):
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise argparse.ArgumentTypeError(f"Invalid JSON in --layer-override: {exc}") from exc
        if not isinstance(obj, dict):
            raise argparse.ArgumentTypeError(f"--layer-override JSON must be an object, got {type(obj).__name__}")
        return obj

    if ":" not in raw:
        raise argparse.ArgumentTypeError(
            f"Expected 'PATTERN:key=val[;key2=val2]' or JSON object in --layer-override, got {spec!r}"
        )
    pat_part, assign_part = raw.rsplit(":", 1)
    if "=" not in assign_part:
        raise argparse.ArgumentTypeError(
            f"Expected 'key=val' assignments after ':' in --layer-override, got {spec!r}"
        )
    pat_stripped = pat_part.strip()
    if pat_stripped.startswith("re:"):
        pats = (pat_stripped,)
    else:
        pats = tuple(p.strip() for p in pat_part.split("|") if p.strip())
    if not pats:
        raise argparse.ArgumentTypeError(f"Empty pattern in --layer-override: {spec!r}")

    entry: dict[str, object] = {"pattern": pats}
    for tok in assign_part.split(";"):
        tok = tok.strip()
        if not tok:
            continue
        if "=" not in tok:
            raise argparse.ArgumentTypeError(f"Expected 'key=val' in --layer-override, got {tok!r}")
        key, val = tok.split("=", 1)
        key = key.strip()
        val = val.strip()
        if key == "hadamard":
            hk, hn = _parse_hadamard_pair(val)
            entry["hadamard_k"] = hk
            entry["hadamard_n"] = hn
            continue
        if val.lower() in ("none", "null"):
            entry[key] = None
        elif key in ("n_band_presets", "n_band_scale_modes"):
            entry[key] = tuple(x.strip() for x in val.split(",") if x.strip())
        elif key in ("n_band_ratios", "ldlq_scale_grid"):
            entry[key] = tuple(float(x.strip()) for x in val.split(",") if x.strip())
        elif key == "n_band_widths":
            entry[key] = tuple(int(x.strip()) for x in val.split(",") if x.strip())
        elif key in ("hadamard_k", "hadamard_n", "n_band_align", "n_band_group_mult", "ldlq_weighted_refine_m"):
            entry[key] = int(val)
        elif key in ("n_band_dense_top_frac", "n_band_dense_outlier_frac", "ldlq_damp"):
            entry[key] = float(val)
        elif key in ("scale_refit", "ldlq_intra_block_hessian_weight"):
            entry[key] = _parse_bool_str(val)
        else:
            entry[key] = val
    return entry


def _load_layer_overrides_file(path: str | Path) -> List[dict[str, object]]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(payload, dict) and "layer_overrides" in payload:
        payload = payload["layer_overrides"]
    if not isinstance(payload, list):
        raise ValueError(f"{path}: expected JSON list of override dicts or {{'layer_overrides': [...]}}")
    return [dict(item) for item in payload]


def _load_cpu_model(model_path: str | Path, *, dtype: torch.dtype, attn_implementation: str):
    from transformers import AutoConfig

    mdir = Path(model_path)
    config = AutoConfig.from_pretrained(str(mdir), trust_remote_code=True)
    model_class, class_name = resolve_model_class(config)
    print(f"[loader] loading {class_name} onto CPU ({dtype}) with low_cpu_mem_usage=True", flush=True)
    model = model_class.from_pretrained(
        str(mdir),
        trust_remote_code=True,
        dtype=dtype,
        low_cpu_mem_usage=True,
        device_map="cpu",
        attn_implementation=attn_implementation,
    )
    model.eval()
    return model


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="Path to unquantized HuggingFace model directory")
    p.add_argument("--corpus", default=None, help="Corpus directory containing <partition>.jsonl")
    p.add_argument("--partition", default="calibration", help="Corpus split name (default: calibration)")
    p.add_argument("--max-length", type=int, default=512, help="Max tokens per document")
    p.add_argument("--limit", type=int, default=8, help="Max calibration documents (0 = all)")
    p.add_argument("--max-calib-tokens", type=int, default=4096, help="Total calibration token budget")

    p.add_argument("--devices", default="2,3", help="Comma-separated GPU IDs (sets HIP_VISIBLE_DEVICES)")
    p.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16")
    p.add_argument("--attn-implementation", default="sdpa")
    p.add_argument("--lazy-load", action="store_true", help="Stream 1 block at a time from safetensors shards (~5 GiB RAM)")
    p.add_argument("--release-block-weights", action="store_true", help="Release quantized linear/expert weights after each block")
    p.add_argument("--block-list-path", default=None, help="Explicit dotted path to decoder nn.ModuleList")

    p.add_argument("--checkpoint-dir", required=True, help="Directory for atomic per-block checkpoints & resume state")
    p.add_argument("--no-resume", action="store_true", help="Ignore existing checkpoints and start from block 0")
    p.add_argument("--export-dir", default=None, help="Output directory for merged srd_model.safetensors")
    p.add_argument("--export-only", action="store_true", help="Skip quantization and merge existing checkpoints to --export-dir")
    p.add_argument("--max-blocks", type=int, default=None, help="Stop after N blocks (for staged runs)")
    p.add_argument(
        "--separate-engram",
        dest="separate_engram",
        action="store_true",
        default=True,
        help="Export PLE N-gram (Engram) table as a standalone single-file engram.safetensors (default: enabled)",
    )
    p.add_argument(
        "--no-separate-engram",
        dest="separate_engram",
        action="store_false",
        help="Bundle Engram table inside srd_model.safetensors instead of separating it",
    )
    p.add_argument(
        "--separate-mtp",
        dest="separate_mtp",
        action="store_true",
        default=True,
        help="Export unquantized MTP (mtp.*) tensors to standalone mtp.safetensors (default: enabled)",
    )
    p.add_argument(
        "--no-separate-mtp",
        dest="separate_mtp",
        action="store_false",
        help="Bundle MTP tensors inside srd_model.safetensors instead of separating them",
    )
    p.add_argument(
        "--separate-vision",
        dest="separate_vision",
        action="store_true",
        default=True,
        help="Export unquantized VLM vision tensors (model.visual.*) to standalone vision.safetensors (default: enabled)",
    )
    p.add_argument(
        "--no-separate-vision",
        dest="separate_vision",
        action="store_false",
        help="Bundle VLM vision tensors inside srd_model.safetensors instead of separating them",
    )
    p.add_argument(
        "--exclude-mtp",
        action="store_true",
        help="Omit mtp.* tensors completely from export",
    )

    # Quantization config
    p.add_argument("--math-mode", choices=VALID_MATH_MODES, default="exact")
    p.add_argument("--dmode", type=int, choices=(0, 1), default=0)
    p.add_argument("--preset", choices=("quality", "balanced", "fast"), default="balanced")
    p.add_argument("--scale-mode", choices=("per_channel", "per_128", "fixed"), default="per_channel")
    p.add_argument("--scale-dtype", choices=("fp16", "fp32"), default="fp16")
    p.add_argument("--group-size", type=int, default=128)
    p.add_argument("--codebook-path", default=None)

    # Phase 1: Hadamard & s_in
    p.add_argument("--use-hadamard", action="store_true")
    p.add_argument("--hadamard", type=_parse_hadamard_pair, default=(128, 128), help="Allowed pair e.g. 128x16, 64x32")
    p.add_argument("--hadamard-seed", type=int, default=2026)
    p.add_argument("--no-hadamard-rms-scale", action="store_true")
    p.add_argument(
        "--use-act-whitening",
        action="store_true",
        help="Enable §2 W4A8 Mean-sub (mu/mean_bias) + clamped sqrt(sigma) whitening",
    )
    p.add_argument("--act-whitening-clamp-ratio", type=float, default=0.05)
    p.add_argument("--use-s-in", action="store_true")
    p.add_argument("--s-in-auto-alpha", action="store_true")
    p.add_argument("--scale-refit", action="store_true")

    # Phase 2: LDLQ
    p.add_argument("--use-ldlq", dest="use_ldlq", action="store_true", default=True)
    p.add_argument("--no-ldlq", dest="use_ldlq", action="store_false")
    p.add_argument("--ldlq-damp", type=float, default=0.01)
    p.add_argument("--ldlq-block-size", type=int, default=32)
    p.add_argument("--ldlq-gpu-cholesky", action="store_true")
    p.add_argument(
        "--ldlq-scale-grid",
        type=_parse_csv_floats,
        default=None,
        help="Comma-separated pre-scale multipliers for LDLQ (e.g. 0.96,1.00,1.04,1.08)",
    )
    p.add_argument(
        "--precision-preset",
        default="base",
        choices=tuple(PRECISION_PRESETS.keys()),
        help=(
            "Opt-in precision preset: 'base' (default balanced Base) or "
            "'fidelity' (PoC 1+2: LDLQ pre-scale grid + diagonal Hessian weighted encode + block finetune)"
        ),
    )
    p.add_argument("--ldlq-scale-grid-sample-rows", type=int, default=None)
    p.add_argument(
        "--ldlq-intra-block-hessian-weight",
        action="store_true",
        help="Enable diagonal Hessian weighted 32-col refinement inside LDLQ",
    )
    p.add_argument("--ldlq-weighted-refine-m", type=int, default=None)

    # Phase 3: N-direction banding & sensitivity capture
    p.add_argument("--use-n-banding", action="store_true")
    p.add_argument("--sensitivity", default=None, help="Path to pre-captured diag(H_O) sensitivity .pt file")
    p.add_argument(
        "--global-sensitivity",
        dest="global_sensitivity",
        action="store_true",
        default=None,
        help=(
            "Capture exact block-checkpointed streaming Global True-Fisher diag(H_O) across all layers "
            "(default when --use-n-banding is set and neither --sensitivity nor --local-sensitivity is given)"
        ),
    )
    p.add_argument(
        "--no-global-sensitivity",
        dest="global_sensitivity",
        action="store_false",
        help="Disable automatic streaming Global True-Fisher sensitivity capture",
    )
    p.add_argument(
        "--global-sensitivity-tokens",
        type=int,
        default=16384,
        help="Token budget for strided streaming Global True-Fisher sensitivity (0 = all calib tokens, default: 16384)",
    )
    p.add_argument(
        "--global-sensitivity-chunk-batches",
        type=int,
        default=8,
        help="Micro-chunk size (batches) for streaming global sensitivity CPU checkpointing (default: 8)",
    )
    p.add_argument(
        "--global-sensitivity-loss-mode",
        choices=("true_fisher", "ce"),
        default="true_fisher",
        help="Loss estimator for streaming global sensitivity (default: true_fisher)",
    )
    p.add_argument(
        "--local-sensitivity",
        action="store_true",
        help="Legacy Method B block-local Hutchinson backward diag(H_O) per block (prefer default --global-sensitivity)",
    )
    p.add_argument(
        "--local-sensitivity-tokens",
        type=int,
        default=None,
        help="Optional token cap for legacy Method B local sensitivity per block (default: all calib tokens)",
    )
    p.add_argument("--local-sensitivity-probes", type=int, default=1, help="Rademacher probes per batch (default: 1)")
    p.add_argument(
        "--n-band-sensitivity-mode",
        choices=VALID_N_BAND_SENSITIVITY_MODES,
        default="yaqa_loss",
        help="Row ranking score for N-banding: 'yaqa_loss' (default: diag(H_O) * row_out_energy) or 'ho' (pure diag(H_O))",
    )
    p.add_argument(
        "--n-band-srd-row-order",
        choices=VALID_SRD_ROW_ORDERS,
        default="orig",
        help="Ordering of non-Dense SRD rows: 'orig' (default, Design A non-clustered) or 'desc' (legacy descending)",
    )
    p.add_argument("--n-band-group-mult", type=int, default=None, help="Integer multiplier h (band width unit = a * h)")
    p.add_argument("--n-band-align", type=int, default=None)
    p.add_argument("--n-band-ratios", type=float, nargs="+", default=None)
    p.add_argument("--n-band-widths", type=int, nargs="+", default=None)
    p.add_argument("--n-band-presets", nargs="+", default=None)
    p.add_argument("--n-band-scale-modes", nargs="+", default=None)
    p.add_argument("--n-band-dense-top-frac", type=float, default=0.02)
    p.add_argument(
        "--n-band-dense-outlier-frac",
        type=float,
        default=0.0,
        help="Fraction [0, 1] of Dense INT8 row slots reserved for data-independent weight outlier rows (default: 0.0)",
    )
    p.add_argument(
        "--n-band-outlier-metric",
        choices=VALID_OUTLIER_METRICS,
        default="kurtosis_max",
        help="Data-independent per-row weight outlier metric when --n-band-dense-outlier-frac > 0",
    )
    p.add_argument(
        "--layer-override",
        action="append",
        default=None,
        help=(
            "Per-layer override rule (repeatable, applied in order): "
            "'PAT1|PAT2:key1=val1;key2=val2' (glob or re:<regex>) or JSON object. "
            "Example: '*.layers.[0-3].*out_proj|*.layers.[0-3].*o_proj|*.layers.[0-3].*down_proj:n_band_dense_top_frac=0.15'"
        ),
    )
    p.add_argument(
        "--layer-overrides-file",
        default=None,
        help="Path to JSON file containing a list of per-layer override dicts (applied before --layer-override)",
    )

    # PoC 1: Block output MSE continuous-parameter finetuning
    p.add_argument("--use-block-finetune", action="store_true")
    p.add_argument("--block-finetune-steps", type=int, default=None)
    p.add_argument("--block-finetune-lr", type=float, default=None)
    p.add_argument("--no-block-finetune-rot-scales", action="store_true")
    p.add_argument("--block-finetune-weight-decay", type=float, default=0.0)
    p.add_argument("--block-finetune-grad-clip", type=float, default=1.0)
    p.add_argument("--block-finetune-max-batches", type=int, default=None)

    # MoE options & layer filtering
    p.add_argument(
        "--moe-defaults",
        action="store_true",
        help="Apply recommended MoE exclusion patterns (router, hyper_connection, indexer, in_proj_a/b, ple, visual, mtp)",
    )
    p.add_argument(
        "--moe-shrinkage-factor",
        type=float,
        default=0.5,
        help="Shrinkage factor for MoE gate/up H_I toward shared pre-router H_shared (alpha = n_e / (n_e + f * H))",
    )
    p.add_argument(
        "--moe-min-down-tokens",
        type=int,
        default=64,
        help="Minimum routed tokens for MoE down_proj LDLQ (experts below this fall back to RTN)",
    )
    p.add_argument("--include", nargs="+", default=None)
    p.add_argument("--exclude", nargs="+", default=None)
    p.add_argument("--no-block-propagation", action="store_true", help="Disable inter-block error propagation")
    p.add_argument("--no-intra-block-propagation", action="store_true", help="Disable intra-block stage propagation")
    p.add_argument("--verbose", action="store_true")
    return p


def build_config_from_args(
    args: argparse.Namespace,
    *,
    exclude_layers: Optional[List[str]] = None,
) -> SRDConfig:
    """Construct ``SRDConfig`` from parsed CLI args with opt-in ``--precision-preset``."""
    had_k, had_n = args.hadamard
    cfg_kwargs: dict[str, object] = dict(
        dmode=args.dmode,
        preset=args.preset,
        scale_mode=args.scale_mode,
        scale_dtype=args.scale_dtype,
        group_size=args.group_size,
        use_s_in=args.use_s_in,
        s_in_auto_alpha=args.s_in_auto_alpha,
        use_hadamard=args.use_hadamard,
        hadamard_k=had_k,
        hadamard_n=had_n,
        hadamard_seed=args.hadamard_seed,
        hadamard_rms_scale=not args.no_hadamard_rms_scale,
        use_act_whitening=args.use_act_whitening,
        act_whitening_clamp_ratio=args.act_whitening_clamp_ratio,
        scale_refit=args.scale_refit,
        use_ldlq=args.use_ldlq,
        ldlq_damp=args.ldlq_damp,
        ldlq_block_size=args.ldlq_block_size,
        ldlq_gpu_cholesky=args.ldlq_gpu_cholesky,
        block_finetune_tune_rot_scales=not args.no_block_finetune_rot_scales,
        block_finetune_weight_decay=args.block_finetune_weight_decay,
        block_finetune_grad_clip=args.block_finetune_grad_clip,
        math_mode=args.math_mode,
        use_n_banding=args.use_n_banding,
        sensitivity_path=args.sensitivity,
        n_band_group_mult=args.n_band_group_mult,
        n_band_align=args.n_band_align,
        n_band_dense_top_frac=args.n_band_dense_top_frac,
        n_band_dense_outlier_frac=args.n_band_dense_outlier_frac,
        n_band_outlier_metric=args.n_band_outlier_metric,
        n_band_sensitivity_mode=args.n_band_sensitivity_mode,
        n_band_srd_row_order=args.n_band_srd_row_order,
        codebook_path=args.codebook_path,
        include_layers=args.include,
        exclude_layers=exclude_layers,
        calib_batches=args.limit if args.limit > 0 else None,
        max_calib_tokens=args.max_calib_tokens,
        device="cuda:0" if torch.cuda.is_available() else "cpu",
        verbose=args.verbose,
    )
    if args.n_band_ratios is not None:
        cfg_kwargs["n_band_ratios"] = tuple(args.n_band_ratios)
    if args.n_band_widths is not None:
        cfg_kwargs["n_band_widths"] = tuple(args.n_band_widths)
    if args.n_band_presets is not None:
        cfg_kwargs["n_band_presets"] = tuple(args.n_band_presets)
    if args.n_band_scale_modes is not None:
        cfg_kwargs["n_band_scale_modes"] = tuple(args.n_band_scale_modes)

    layer_overrides: List[dict[str, object]] = []
    if getattr(args, "layer_overrides_file", None):
        layer_overrides.extend(_load_layer_overrides_file(args.layer_overrides_file))
    if getattr(args, "layer_override", None):
        for spec in args.layer_override:
            layer_overrides.append(_parse_layer_override(spec))
    if layer_overrides:
        cfg_kwargs["layer_overrides"] = tuple(layer_overrides)

    cfg = SRDConfig(**cfg_kwargs).with_precision_preset(
        args.precision_preset,
        ldlq_scale_grid=args.ldlq_scale_grid,
        ldlq_scale_grid_sample_rows=args.ldlq_scale_grid_sample_rows,
        ldlq_intra_block_hessian_weight=True if args.ldlq_intra_block_hessian_weight else None,
        ldlq_weighted_refine_m=args.ldlq_weighted_refine_m,
        use_block_finetune=True if args.use_block_finetune else None,
        block_finetune_steps=args.block_finetune_steps,
        block_finetune_lr=args.block_finetune_lr,
        block_finetune_max_batches=args.block_finetune_max_batches,
    )
    return cfg


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)

    if args.export_only:
        if not args.export_dir:
            raise ValueError("--export-only requires --export-dir")
        out = export_streaming_checkpoints(
            args.checkpoint_dir,
            args.export_dir,
            source_model_dir=args.model,
            separate_engram=args.separate_engram,
            separate_mtp=args.separate_mtp,
            separate_vision=args.separate_vision,
            exclude_mtp=args.exclude_mtp,
        )
        engram_p = Path(args.export_dir) / "engram.safetensors"
        mtp_p = Path(args.export_dir) / "mtp.safetensors"
        vision_p = Path(args.export_dir) / "vision.safetensors"
        print(
            json.dumps(
                {
                    "exported": str(out),
                    "engram_exported": str(engram_p) if engram_p.is_file() else None,
                    "mtp_exported": str(mtp_p) if mtp_p.is_file() else None,
                    "vision_exported": str(vision_p) if vision_p.is_file() else None,
                },
                indent=2,
            ),
            flush=True,
        )
        return 0

    if not args.corpus:
        raise ValueError("--corpus is required unless --export-only is set")

    exclude_layers: Optional[List[str]] = None
    if args.moe_defaults or args.exclude is not None:
        merged_exc: List[str] = []
        if args.moe_defaults:
            merged_exc.extend(MOE_DEFAULT_EXCLUDE_PATTERNS)
        if args.exclude is not None:
            for pat in args.exclude:
                if pat not in merged_exc:
                    merged_exc.append(pat)
        exclude_layers = merged_exc

    cfg = build_config_from_args(args, exclude_layers=exclude_layers)

    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    worker_devices = [f"cuda:{i}" for i in range(n_gpus)] if n_gpus > 0 else ["cpu"]
    print(
        f"[streaming] visible GPUs: {worker_devices} (HIP_VISIBLE_DEVICES={os.environ.get('HIP_VISIBLE_DEVICES')})",
        flush=True,
    )

    tokenizer = None
    try:
        documents = read_corpus(args.corpus, args.partition, max_length=args.max_length, limit=args.limit)
    except ValueError:
        tokenizer, _ = load_tokenizer_and_processor(args.model)
        documents = read_corpus(
            args.corpus, args.partition, max_length=args.max_length, limit=args.limit, tokenizer=tokenizer
        )
    print(
        f"[streaming] corpus={args.partition}: {len(documents)} docs, {sum(d.tokens for d in documents)} tokens",
        flush=True,
    )

    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    torch_dtype = dtype_map[args.dtype]

    lazy_handle = None
    if args.lazy_load:
        print(f"[loader] lazy meta skeleton from {args.model} ({torch_dtype})", flush=True)
        lazy_handle = load_lazy_hf_model(
            args.model, dtype=torch_dtype, attn_implementation=args.attn_implementation
        )
        model = lazy_handle.model
    else:
        model = _load_cpu_model(
            args.model, dtype=torch_dtype, attn_implementation=args.attn_implementation
        )

    res = quantize_model_streaming(
        model,
        cfg,
        documents,
        devices=worker_devices,
        checkpoint_dir=args.checkpoint_dir,
        resume=not args.no_resume,
        export_dir=args.export_dir,
        global_sensitivity=args.global_sensitivity,
        global_sensitivity_tokens=(
            None if args.global_sensitivity_tokens is not None and args.global_sensitivity_tokens <= 0 else args.global_sensitivity_tokens
        ),
        global_sensitivity_chunk_batches=args.global_sensitivity_chunk_batches,
        global_sensitivity_loss_mode=args.global_sensitivity_loss_mode,
        local_sensitivity=args.local_sensitivity,
        local_sensitivity_tokens=args.local_sensitivity_tokens,
        local_sensitivity_probes=args.local_sensitivity_probes,
        moe_shrinkage_factor=args.moe_shrinkage_factor,
        moe_min_down_tokens=args.moe_min_down_tokens,
        separate_engram=args.separate_engram,
        separate_mtp=args.separate_mtp,
        separate_vision=args.separate_vision,
        exclude_mtp=args.exclude_mtp,
        block_list_path=args.block_list_path,
        block_propagation=not args.no_block_propagation,
        intra_block_propagation=not args.no_intra_block_propagation,
        release_block_weights=args.release_block_weights,
        lazy_handle=lazy_handle,
        max_blocks=args.max_blocks,
        progress=lambda msg: print(msg, flush=True),
    )

    total_params = 0.0
    weighted_bits_terms: List[float] = []
    for s in res.layer_stats.values():
        if "shape" in s and len(s["shape"]) == 2:
            n_p = float(int(s["shape"][0]) * int(s["shape"][1]))
        elif s.get("kind") == "moe_experts_split":
            n_p = float(3 * int(s["num_experts"]) * int(s["hidden_dim"]) * int(s["intermediate_dim"]))
        else:
            n_p = 0.0
        if n_p > 0.0:
            total_params += n_p
            weighted_bits_terms.append(n_p * float(s["effective_bpw"]))
    weighted_mean_bpw = (sum64(weighted_bits_terms) / total_params) if total_params > 0.0 else 0.0

    summary = {
        "block_list_path": res.block_list_path,
        "num_blocks": res.num_blocks,
        "completed_blocks": len(res.completed_blocks),
        "resumed_blocks": len(res.resumed_blocks),
        "quantized_modules": len(res.layer_stats),
        "mean_sqnr_db": (
            sum64([float(s["sqnr_db"]) for s in res.layer_stats.values()]) / max(1, len(res.layer_stats))
            if res.layer_stats
            else 0.0
        ),
        "mean_bpw": (
            sum64([float(s["effective_bpw"]) for s in res.layer_stats.values()]) / max(1, len(res.layer_stats))
            if res.layer_stats
            else 0.0
        ),
        "weighted_mean_bpw": float(weighted_mean_bpw),
        "elapsed_s": round(res.elapsed_s, 2),
        "checkpoint_dir": str(res.checkpoint_dir) if res.checkpoint_dir else None,
        "export_path": str(res.export_path) if res.export_path else None,
        "engram_export_path": str(res.engram_export_path) if res.engram_export_path else None,
        "mtp_export_path": str(res.mtp_export_path) if res.mtp_export_path else None,
        "vision_export_path": str(res.vision_export_path) if res.vision_export_path else None,
    }
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
