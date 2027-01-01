#!/usr/bin/env python3
"""Export a quantized SRD-Trellis v3.1 Muse-Glimmer-1.5-30B checkpoint to shelf-ready ``srdt_v3`` safetensors.

Reads per-layer ``layers/layer_XX.pt`` + optional ``qad_best_params.pt`` (folding QAD ``row_scale_delta``,
``sv_delta``, and ``RMSNorm`` updates at zero inference overhead) + non-quantized weights (embeddings,
lm_head, final norm, vision tower) directly from the base HF safetensors shards on CPU (zero GPU VRAM!).

Also performs an automatic bit-exact CPU decode check on representative layers (including mixed-band
``dense_shards=2`` layers) against ``w_hat_i8`` before declaring success.
"""
from __future__ import annotations

import argparse
import gc
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

ROOT = Path("/home/zen/work/SRD")
sys.path.insert(0, str(ROOT / "src"))

from srdt.codec import CODEBOOK_SIZE, load_or_train_codebook
from srdt.export import (
    SRDT_V3_FORMAT_VERSION,
    VISION_FILENAME,
    compute_srdt_v3_band_perm,
    is_vision_key,
    pack_srdt_v3_payload_bytes,
)
from srdt.numeric import sum64
from srdt.srd3b_i8 import load_or_train_codebook_3b_i8
from srdt.trellis import (
    DEFAULT_CB4_UNIT_PATH,
    build_nested_shared_tp4096,
    decode_srdt_reference_cpu,
)

ALL_MODULES = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.gate_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)

HF_METADATA_FILES = (
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "preprocessor_config.json",
    "chat_template.jinja",
)


def _decode_srdt_v3_band_cpu(
    payload_u8: np.ndarray,
    tp_biased_u32: np.ndarray,
    k: int,
    n_den: int,
    n_mid: int,
    n_base: int,
    base_bits: int,
) -> np.ndarray:
    """Decode unified ``srdt_v3`` Word-Major ``uint8`` payload to ``int8[N, K]`` on CPU."""
    n_words = k // 32
    n_tot = n_den + n_mid + n_base
    out = np.empty((n_tot, k), dtype=np.int8)
    off = 0

    if n_den > 0:
        b_lo = n_words * n_den * 16
        den_lo = np.frombuffer(payload_u8[off : off + b_lo], dtype=np.int8).reshape(n_words, n_den, 16)
        off += b_lo
        den_hi = np.frombuffer(payload_u8[off : off + b_lo], dtype=np.int8).reshape(n_words, n_den, 16)
        off += b_lo
        # [n_words, n_den, 32] -> [n_den, n_words * 32]
        den_full = np.concatenate([den_lo, den_hi], axis=2).transpose(1, 0, 2).reshape(n_den, k)
        out[:n_den] = den_full

    if n_mid > 0:
        if base_bits == 4:
            b_st2 = n_words * n_mid * 8
            b_m0 = n_words * n_mid * 4
            b_m12 = n_words * n_mid * 8
            s5_st2 = np.frombuffer(payload_u8[off : off + b_st2], dtype=np.int32).reshape(n_words, n_mid, 2)
            off += b_st2
            s5_m0 = np.frombuffer(payload_u8[off : off + b_m0], dtype=np.int32).reshape(n_words, n_mid)
            off += b_m0
            s5_m12 = np.frombuffer(payload_u8[off : off + b_m12], dtype=np.int32).reshape(n_words, n_mid, 2)
            off += b_m12
            out[n_den : n_den + n_mid] = decode_srdt_reference_cpu(
                5, {"s5_st2": s5_st2, "s5_m0": s5_m0, "s5_m12": s5_m12}, tp_biased_u32, n_mid, k
            )
        else:
            b_s4 = n_words * n_mid * 16
            s4_u4 = np.frombuffer(payload_u8[off : off + b_s4], dtype=np.int32).reshape(n_words, n_mid, 4)
            off += b_s4
            out[n_den : n_den + n_mid] = decode_srdt_reference_cpu(
                4, {"s4_u4": s4_u4}, tp_biased_u32, n_mid, k
            )

    if n_base > 0:
        if base_bits == 4:
            b_s4 = n_words * n_base * 16
            s4_u4 = np.frombuffer(payload_u8[off : off + b_s4], dtype=np.int32).reshape(n_words, n_base, 4)
            off += b_s4
            out[n_den + n_mid :] = decode_srdt_reference_cpu(
                4, {"s4_u4": s4_u4}, tp_biased_u32, n_base, k
            )
        else:
            b_st = n_words * n_base * 4
            b_pv = n_words * n_base * 8
            s3_st = np.frombuffer(payload_u8[off : off + b_st], dtype=np.int32).reshape(n_words, n_base)
            off += b_st
            s3_pv = np.frombuffer(payload_u8[off : off + b_pv], dtype=np.int32).reshape(n_words, n_base, 2)
            off += b_pv
            out[n_den + n_mid :] = decode_srdt_reference_cpu(
                3, {"s3_st": s3_st, "s3_pv": s3_pv}, tp_biased_u32, n_base, k
            )

    if off != int(payload_u8.size):
        raise ValueError(f"Decoded {off} bytes != payload length {payload_u8.size}")
    return out


def export_srdt_v3_muse(
    run_dir: Path,
    model_dir: Path,
    out_dir: Path,
    *,
    qad_params_path: Optional[Path] = None,
    apply_qad: bool = True,
    verify_layers: Tuple[int, ...] = (0, 4, 30),
    separate_vision: bool = True,
) -> Path:
    t0 = time.perf_counter()
    layers_dir = run_dir / "layers"
    if not layers_dir.is_dir():
        raise FileNotFoundError(f"Missing layers dir: {layers_dir}")
    layer_files = sorted(layers_dir.glob("layer_*.pt"))
    if not layer_files:
        raise FileNotFoundError(f"No layer_*.pt files in {layers_dir}")

    # Load optional QAD deltas (only apply if step > 0 or explicitly requested)
    qad_doc: Optional[Dict[str, Any]] = None
    if apply_qad:
        qp = qad_params_path if qad_params_path is not None else (run_dir / "qad_best_params.pt")
        if qp.is_file():
            doc = torch.load(qp, map_location="cpu", weights_only=False)
            best_step = int(doc.get("step", doc.get("best_step", 0)))
            if best_step > 0 or qad_params_path is not None:
                qad_doc = doc
                ov_kld = doc.get("ood_select", {}).get("overall_4domain", {}).get("kld", doc.get("best_kld"))
                print(
                    f"[export] Folding QAD best params from {qp} (step={best_step}, "
                    f"ood_select_kld={ov_kld})",
                    flush=True,
                )
            else:
                print(f"[export] QAD step=0 ({qp}); exporting pure Step-0 PTQ weights.", flush=True)

    # Build shared single nested 16 KiB Tp[4096] on CPU
    cb4_unit = np.load(DEFAULT_CB4_UNIT_PATH) if DEFAULT_CB4_UNIT_PATH.is_file() else load_or_train_codebook(None, 0.0320, 0.96)[0]
    cb3_unit = load_or_train_codebook_3b_i8("raw0")["cb_unit"]
    tp_nested_i8, tp_biased_u32 = build_nested_shared_tp4096(cb4_unit, cb3_unit)

    out_dir.mkdir(parents=True, exist_ok=True)
    tensors: Dict[str, torch.Tensor] = {}
    tensors["srd.tp_biased"] = torch.from_numpy(np.ascontiguousarray(tp_biased_u32.view(np.int32)).copy())
    tensors["srd.tp_i8"] = torch.from_numpy(np.ascontiguousarray(tp_nested_i8, dtype=np.int8).copy())

    quantized_layers_meta: Dict[str, Dict[str, Any]] = {}
    quantized_prefixes: set[str] = set()
    total_params = 0
    weighted_bits_list: List[float] = []
    verified_count = 0
    qad_mods_applied = 0
    n_2pass_mods = 0
    qad_params_map = qad_doc.get("qad_params", qad_doc.get("modules", {})) if qad_doc is not None else {}

    for l_path in layer_files:
        lrec = torch.load(l_path, map_location="cpu", weights_only=False)
        l_idx = int(lrec["layer"])
        for m_name in ALL_MODULES:
            md = lrec["modules"][m_name]
            codec_ver = str(md.get("codec_version", ""))
            if codec_ver != "srdt_v3.1":
                raise ValueError(f"L{l_idx:02d}.{m_name} has codec_version={codec_ver!r}, expected 'srdt_v3.1'")

            prefix = f"model.language_model.layers.{l_idx}.{m_name}"
            quantized_prefixes.add(prefix)

            N = int(md["N"])
            K = int(md["K"])
            meta = md["meta"]
            family = str(meta["family"])
            n_den, n_mid, n_base = (int(x) for x in meta["band_sizes"])
            base_bits = 3 if family == "3b" else 4
            mid_bits = 4 if base_bits == 3 else 5
            dense_shards = 2 if ("mlp.gate_proj" in m_name or "mlp.up_proj" in m_name) else 1

            # Fold QAD deltas if present
            row_scales_f32 = md["row_scales"].to(torch.float32)
            sv_f32 = md["sv"].to(torch.float32)
            su_f32 = md["su_fp16"].to(torch.float32)
            if qad_params_map:
                qm = qad_params_map.get((l_idx, m_name)) or qad_params_map.get(f"L{l_idx}.{m_name}")
                if qm is not None:
                    qad_mods_applied += 1
                    if "row_scale_delta" in qm:
                        row_scales_f32 = row_scales_f32 * (1.0 + qm["row_scale_delta"].to(torch.float32))
                    if "sv_delta" in qm:
                        sv_f32 = sv_f32 * (1.0 + qm["sv_delta"].to(torch.float32))
                    if "su_delta" in qm and not bool(md.get("no_whitening", True)):
                        su_f32 = su_f32 * (1.0 + qm["su_delta"].to(torch.float32))

            # Align row_scales, sv, inv_perm to contiguous [den | mid | base] H32-block order
            band_perm = compute_srdt_v3_band_perm(N, dense_shards, n_den, n_mid, n_base)
            band_perm_t = torch.from_numpy(band_perm)
            inv_band_perm = np.argsort(band_perm).astype(np.int64)

            scales_fp16 = row_scales_f32.index_select(0, band_perm_t).to(torch.float16).contiguous()
            sv_fp16 = sv_f32.index_select(0, band_perm_t).to(torch.float16).contiguous()
            su_fp16 = su_f32.to(torch.float16).contiguous()

            orig_inv_perm = md["inv_perm"].to(torch.int64).cpu().numpy()
            exp_inv_perm = np.ascontiguousarray(inv_band_perm[orig_inv_perm], dtype=np.int64)
            has_inv_row_perm = not np.array_equal(exp_inv_perm, np.arange(N, dtype=np.int64))

            payload_u8 = pack_srdt_v3_payload_bytes(md["payload_wm"], K, n_den, n_mid, n_base, base_bits)

            # Bit-exact CPU decode check on representative layers (and every multi-band layer in verify_layers)
            if l_idx in verify_layers:
                dec_i8 = _decode_srdt_v3_band_cpu(
                    payload_u8.numpy(), tp_biased_u32, K, n_den, n_mid, n_base, base_bits
                )
                ref_i8 = md["w_hat_i8"].cpu().numpy()[band_perm]
                if not np.array_equal(dec_i8, ref_i8):
                    n_diff = int(np.sum(dec_i8 != ref_i8))
                    raise RuntimeError(
                        f"Bit-exact export verification FAILED on {prefix}: {n_diff}/{dec_i8.size} mismatches!"
                    )
                verified_count += 1

            tensors[f"{prefix}.weight_payload"] = payload_u8
            tensors[f"{prefix}.scales"] = scales_fp16
            tensors[f"{prefix}.su"] = su_fp16
            tensors[f"{prefix}.sv"] = sv_fp16
            if has_inv_row_perm:
                tensors[f"{prefix}.inv_row_perm"] = torch.from_numpy(exp_inv_perm)

            eff_bpw = (8.0 * n_den + float(mid_bits) * n_mid + float(base_bits) * n_base) / float(N)
            total_params += N * K
            weighted_bits_list.append(float(N * K) * eff_bpw)

            two_pass_h128 = bool(md.get("two_pass_h128", False))
            if two_pass_h128:
                n_2pass_mods += 1
            quantized_layers_meta[prefix] = {
                "in_features": K,
                "out_features": N,
                "had_k": 128,
                "had_n": 32,
                "input_transform": "h128_2pass" if two_pass_h128 else "h128",
                "dmode": 0,
                "scale_mode": "per_channel",
                "scale_dtype": "fp16",
                "rot_scale_dtype": "fp16",
                "trellis_version": 3,
                "base_bits": base_bits,
                "mid_bits": mid_bits,
                "dense_rows": n_den,
                "mid_rows": n_mid,
                "base_rows": n_base,
                "has_su": True,
                "has_sv": True,
                "has_inv_row_perm": has_inv_row_perm,
                "has_act_mu": False,
                "has_mean_bias": False,
                "has_s_in": False,
                "has_bias": False,
                "heterogeneous_bands": False,
                "tier": str(meta["tier"]),
                "effective_bpw": round(eff_bpw, 6),
            }
        del lrec
        gc.collect()

    avg_bpw = sum64(torch.tensor(weighted_bits_list, dtype=torch.float64)) / float(total_params)
    print(
        f"[export] Packed {len(quantized_layers_meta)} quantized modules "
        f"(avg_bpw={avg_bpw:.5f}, QAD mods folded={qad_mods_applied}, CPU-verified={verified_count} modules bit-exact!)",
        flush=True,
    )

    # Load all non-quantized weights from base HF model shards (and apply QAD norm updates)
    raw_qad_norms: Dict[str, torch.Tensor] = (
        qad_doc.get("norm_weights", qad_doc.get("norms", {})) if qad_doc is not None else {}
    )
    qad_norms: Dict[str, torch.Tensor] = {}
    for nk, nv in raw_qad_norms.items():
        qad_norms[nk] = nv
        if not nk.endswith(".weight"):
            qad_norms[f"{nk}.weight"] = nv
            qad_norms[f"model.language_model.{nk}.weight"] = nv
            qad_norms[f"model.{nk}.weight"] = nv
    index_path = model_dir / "model.safetensors.index.json"
    if index_path.is_file():
        idx_doc = json.loads(index_path.read_text(encoding="utf-8"))
        shard_files = sorted(set(idx_doc["weight_map"].values()))
    else:
        shard_files = ["model.safetensors"]

    other_keys: List[str] = []
    vision_tensors: Dict[str, torch.Tensor] = {}
    qad_norms_applied = 0

    for sf in shard_files:
        with safe_open(str(model_dir / sf), framework="pt", device="cpu") as f:
            for key in f.keys():
                owner = key.rsplit(".", 1)[0] if "." in key else ""
                if owner in quantized_prefixes:
                    continue
                t_cpu = f.get_tensor(key).contiguous()
                if key in qad_norms:
                    t_cpu = qad_norms[key].to(dtype=t_cpu.dtype).cpu().contiguous()
                    qad_norms_applied += 1
                if separate_vision and is_vision_key(key):
                    vision_tensors[key] = t_cpu
                else:
                    tensors[key] = t_cpu
                    other_keys.append(key)

    print(
        f"[export] Collected {len(other_keys)} non-quantized LM tensors "
        f"(QAD norms applied={qad_norms_applied}) + {len(vision_tensors)} vision tensors",
        flush=True,
    )

    codec_tag = "srdt_v3.2" if n_2pass_mods > 0 else "srdt_v3.1"
    weights_path = out_dir / "srd_model.safetensors"
    save_file(tensors, str(weights_path), metadata={"format": SRDT_V3_FORMAT_VERSION, "codec": codec_tag})
    weights_gb = weights_path.stat().st_size / (1024.0**3)
    tensors.clear()
    gc.collect()

    vision_file: Optional[str] = None
    vision_keys: List[str] = []
    if vision_tensors:
        vision_path = out_dir / VISION_FILENAME
        save_file(vision_tensors, str(vision_path), metadata={"format": SRDT_V3_FORMAT_VERSION, "kind": "vision"})
        vision_file = VISION_FILENAME
        vision_keys = sorted(vision_tensors.keys())
        vision_tensors.clear()
        gc.collect()

    cfg_payload: Dict[str, Any] = {
        "format_version": SRDT_V3_FORMAT_VERSION,
        "codec_version": codec_tag,
        "codebook_size": CODEBOOK_SIZE,
        "average_bpw": round(avg_bpw, 5),
        "quantized_layers": quantized_layers_meta,
        "other_keys": sorted(other_keys),
    }
    if vision_file is not None:
        cfg_payload["vision_file"] = vision_file
        cfg_payload["vision_keys"] = vision_keys

    (out_dir / "srd_config.json").write_text(json.dumps(cfg_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # Copy HF config & tokenizer files so the exported dir is drop-in loadable by shelf
    for fname in HF_METADATA_FILES:
        src = model_dir / fname
        if src.is_file():
            shutil.copy2(src, out_dir / fname)

    print(
        f"[export] Done in {time.perf_counter() - t0:.1f}s -> {out_dir} "
        f"(srd_model.safetensors = {weights_gb:.2f} GiB)",
        flush=True,
    )
    return weights_path


def main() -> None:
    ap = argparse.ArgumentParser(description="Export SRD-Trellis v3.1 Muse-Glimmer checkpoint to shelf srdt_v3 format.")
    ap.add_argument("--run-dir", type=str, required=True, help="Quantization run dir containing layers/layer_XX.pt")
    ap.add_argument("--model-dir", type=str, default="models/meta-models/Muse-Glimmer-1.5-30B")
    ap.add_argument("--out-dir", type=str, required=True, help="Output shelf checkpoint directory")
    ap.add_argument("--qad-params", type=str, default="", help="Optional explicit qad_best_params.pt path")
    ap.add_argument("--no-qad", action="store_true", help="Ignore qad_best_params.pt and export pure PTQ")
    ap.add_argument("--no-separate-vision", action="store_true")
    args = ap.parse_args()

    export_srdt_v3_muse(
        Path(args.run_dir),
        Path(args.model_dir),
        Path(args.out_dir),
        qad_params_path=Path(args.qad_params) if args.qad_params else None,
        apply_qad=not bool(args.no_qad),
        separate_vision=not bool(args.no_separate_vision),
    )


if __name__ == "__main__":
    main()
