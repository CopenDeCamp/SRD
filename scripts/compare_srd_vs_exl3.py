#!/usr/bin/env python3
"""Compare quantization error statistics: SRD vs EXL3-INT8 (mul24).

All floating-point error aggregations strictly use ordered ascending FP64
reductions (``srd_quark_plugin.numeric.sum64`` / ``sum64_rows`` / ``dot64``).

Modes
-----
* ``gaussian``:
    Held-out 2,048-block (65,536-weight) N(0,1) benchmark using the exact
    ``seed=202612045 + 202612046`` protocol.
* ``synthetic-layers``:
    Realistic LLM-style ``[N, K]`` weight matrices (Gaussian, heavy-tailed
    Student-t, row/column outlier heterogeneous, and correlated activation
    Hessian) with full-rank calibration activations and independent held-out
    evaluation activations, comparing SRD (``per_channel``,
    ``per_channel+s_in``, ``per_128``, ``hadamard``, ``hadamard+ldlq``,
    ``nband``) vs EXL3-INT8 (``mul24`` fallback & Hessian ``LDLQ``).
* ``hf-model``:
    Compare on real HuggingFace ``nn.Linear`` weights (directly from
    ``*.safetensors`` shards without loading the full model onto GPU, with
    optional ``--capture`` activation samples from ``capture_activations.py``).

Usage::

    HIP_VISIBLE_DEVICES=2,3 PYTHONPATH=src:research python scripts/compare_srd_vs_exl3.py --mode all
    HIP_VISIBLE_DEVICES=2,3 PYTHONPATH=src:research python scripts/compare_srd_vs_exl3.py \\
        --mode hf-model --model models/Qwen3-8B --max-layers 8 --out results/srd_vs_exl3.json
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "research"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from exl3_int8 import (  # noqa: E402
    load_exl3_int8_lib,
    quantize_linear_exl3_int8,
    quantize_unit_blocks_exl3_int8,
)
from srd_quark_plugin import (  # noqa: E402
    FAST_ENCODER_PRESETS,
    PRESETS,
    SRDConfig,
    build_srd_grid_lut,
    decode_srd_numpy,
    effective_bits,
    encode_srd_fast,
    load_capture,
    load_or_train_codebook,
    load_srd_lib,
    pack_biased_tp_u32,
    paired_difference,
    quantize_linear_weight,
)
from srd_quark_plugin.numeric import dot64, mm64, sum64, sum64_rows  # noqa: E402

EVAL_SEEDS = (202612045, 202612046)
BLOCKS_PER_SEED = 1024

LayerSpec = Union[
    Tuple[str, torch.Tensor, Optional[torch.Tensor]],
    Tuple[str, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]],
]


def compute_error_stats(
    w_ref: torch.Tensor | np.ndarray,
    w_hat: torch.Tensor | np.ndarray,
    x_act: Optional[torch.Tensor | np.ndarray] = None,
) -> Dict[str, Any]:
    """Compute ordered FP64 weight-space & optional output-space error statistics."""
    w = torch.as_tensor(w_ref, dtype=torch.float64).cpu().contiguous()
    wh = torch.as_tensor(w_hat, dtype=torch.float64).cpu().contiguous()
    if tuple(w.shape) != tuple(wh.shape):
        raise ValueError(f"Shape mismatch: {tuple(w.shape)} vs {tuple(wh.shape)}")

    diff = w - wh
    abs_diff = diff.abs()
    sq_err = diff * diff
    sq_ref = w * w

    numel = int(w.numel())
    err_sum = sum64(sq_err)
    ref_sum = sum64(sq_ref)
    hat_sum = sum64(wh * wh)
    cross_sum = dot64(w, wh)

    mse = err_sum / float(numel)
    rmse = math.sqrt(mse)
    nmse = err_sum / ref_sum if ref_sum > 0.0 else float("inf")
    sqnr = (-10.0 * math.log10(nmse)) if nmse > 0.0 else float("inf")
    mae = sum64(abs_diff) / float(numel)
    max_abs = float(abs_diff.max().item())
    p99_abs = float(np.quantile(abs_diff.numpy().reshape(-1), 0.99))
    cos = cross_sum / math.sqrt(ref_sum * hat_sum) if (ref_sum > 0.0 and hat_sum > 0.0) else 0.0

    # Per-row MSE (for paired statistical testing across output channels / blocks)
    w_2d = w.reshape(-1, int(w.shape[-1]))
    sq_err_2d = sq_err.reshape(-1, int(w.shape[-1]))
    row_mse = (sum64_rows(sq_err_2d) / float(w_2d.shape[1])).numpy()

    out: Dict[str, Any] = {
        "mse": float(mse),
        "rmse": float(rmse),
        "nmse": float(nmse),
        "sqnr_db": float(sqnr),
        "effective_bits": float(effective_bits(nmse)) if nmse > 0.0 else float("inf"),
        "mae": float(mae),
        "p99_abs_err": float(p99_abs),
        "max_abs_err": float(max_abs),
        "cosine_sim": float(cos),
        "_row_mse": row_mse,
    }

    if x_act is not None:
        # Output-space error on held-out activations:
        # Y = X @ W^T, Y_hat = X @ W_hat^T -> E_out = X @ (W - W_hat)^T
        # Computed strictly with ordered FP64 mm64.
        x64 = torch.as_tensor(x_act, dtype=torch.float64).cpu().reshape(-1, int(w_2d.shape[1])).contiguous()
        y_ref = mm64(x64, w_2d.T.contiguous())
        y_err = mm64(x64, diff.reshape(w_2d.shape).T.contiguous())
        out_err_sum = sum64(y_err * y_err)
        out_ref_sum = sum64(y_ref * y_ref)
        out_nmse = out_err_sum / out_ref_sum if out_ref_sum > 0.0 else float("inf")
        out["out_nmse"] = float(out_nmse)
        out["out_sqnr_db"] = float(-10.0 * math.log10(out_nmse)) if out_nmse > 0.0 else float("inf")

    return out


def _ci95_from_vec(vals: np.ndarray) -> Dict[str, float]:
    v = np.asarray(vals, dtype=np.float64).reshape(-1)
    n = int(v.size)
    mean = sum64(v) / float(n)
    var = sum64((v - mean) ** 2) / float(n - 1) if n > 1 else 0.0
    se = math.sqrt(var / float(n))
    return {
        "mean": float(mean),
        "se": float(se),
        "ci95_low": float(mean - 1.96 * se),
        "ci95_high": float(mean + 1.96 * se),
        "n": n,
    }


def paired_summary(a_rows: np.ndarray, b_rows: np.ndarray) -> Dict[str, Any]:
    """Paired statistical comparison ``a - b`` (negative means ``a`` has lower error than ``b``)."""
    pd = paired_difference(a_rows, b_rows)
    a = np.asarray(a_rows, dtype=np.float64).reshape(-1)
    b = np.asarray(b_rows, dtype=np.float64).reshape(-1)
    win_a = int(np.sum(a < b))
    tie = int(np.sum(a == b))
    b_sum = sum64(b)
    rel_pct = 100.0 * pd["mean"] / (b_sum / float(b.size)) if b_sum > 0 else 0.0
    return {
        **pd,
        "rel_diff_pct": float(rel_pct),
        "a_win_rate": float(win_a / float(a.size)),
        "tie_rate": float(tie / float(a.size)),
    }


def _strip_private(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _strip_private(v) for k, v in obj.items() if not k.startswith("_")}
    if isinstance(obj, list):
        return [_strip_private(v) for v in obj]
    return obj


def run_gaussian_benchmark(
    *,
    codebook_path: Optional[str],
    srd_presets: Sequence[str] = ("balanced", "quality"),
    dmode: int = 0,
    blocks_per_seed: int = BLOCKS_PER_SEED,
    device: str = "cuda:0",
) -> Dict[str, Any]:
    """Held-out N(0,1) 4.000 bpw comparison on exact identical blocks."""
    preset_info = PRESETS["raw0" if dmode == 0 else "raw2"]
    scale = float(preset_info["scale_fp16"])
    sp = float(preset_info["sp"])

    _, tp_i8 = load_or_train_codebook(codebook_path, scale, sp, device=device)
    tp_biased_u32 = pack_biased_tp_u32(tp_i8)
    rd_lib = load_srd_lib()
    exl_lib = load_exl3_int8_lib()

    xs = [
        np.random.default_rng(seed).standard_normal((blocks_per_seed, 32)).astype(np.float32)
        for seed in EVAL_SEEDS
    ]
    x_all = np.concatenate(xs, axis=0)  # [B, 32]
    B = int(x_all.shape[0])

    methods: Dict[str, Dict[str, Any]] = {}
    lut_cache_by_k: Dict[int, Any] = {}

    for preset in srd_presets:
        k_grid = int(FAST_ENCODER_PRESETS[preset]["k_grid"])
        if k_grid not in lut_cache_by_k:
            lut_cache_by_k[k_grid] = build_srd_grid_lut(tp_i8, k_grid=k_grid, device=device)
        t0 = time.perf_counter()
        payloads, _ = encode_srd_fast(
            x_all, tp_i8, scale, dmode=dmode, preset=preset,
            lut_cache=lut_cache_by_k[k_grid], lib=rd_lib,
        )
        elapsed = time.perf_counter() - t0
        w_hat = decode_srd_numpy(payloads, tp_biased_u32, dmode=dmode).astype(np.float32) * scale
        st = compute_error_stats(x_all, w_hat)
        ci = _ci95_from_vec(st["_row_mse"])
        methods[f"srd_{preset}_raw{dmode}"] = {
            **st,
            "block_mse_ci95": ci,
            "bpw": 4.0,
            "elapsed_s": float(elapsed),
            "throughput_wps": float(x_all.size / max(elapsed, 1e-9)),
        }

    # EXL3-INT8 (verbatim shelf Viterbi & exact-int8-scored Viterbi)
    for label, exact_i8 in (
        ("exl3_int8_mul24_shelf", False),
        ("exl3_int8_mul24_exact_i8", True),
    ):
        res = quantize_unit_blocks_exl3_int8(
            x_all, K_bits=4, half_bit=False, opt_scale=True,
            exact_int8_score=exact_i8, device=device, lib=exl_lib,
        )
        st = compute_error_stats(x_all, res["w_hat_int8"])
        ci = _ci95_from_vec(st["_row_mse"])
        methods[label] = {
            **st,
            "block_mse_ci95": ci,
            "fp16_codebook_mse": float(res["mse_fp16"]),
            "opt_scale": float(res["scale"]),
            "bpw": 4.0,
            "elapsed_s": float(res["elapsed_s"]),
            "throughput_wps": float(x_all.size / max(res["elapsed_s"], 1e-9)),
        }

    ref_key = "exl3_int8_mul24_shelf"
    paired: Dict[str, Any] = {}
    for k, m in methods.items():
        if k == ref_key:
            continue
        paired[f"{k}_vs_{ref_key}"] = paired_summary(m["_row_mse"], methods[ref_key]["_row_mse"])

    return {
        "benchmark": "gaussian_unit_4bpw",
        "seeds": list(EVAL_SEEDS),
        "num_blocks": B,
        "num_weights": int(x_all.size),
        "methods": methods,
        "paired_vs_exl3_shelf": paired,
    }


def _make_synthetic_layers(
    n: int = 512,
    k: int = 512,
    n_calib: int = 1024,
    n_eval: int = 512,
) -> List[Tuple[str, torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Generate 4 LLM-like weight distributions with separate calib & held-out eval activations."""
    layers: List[Tuple[str, torch.Tensor, torch.Tensor, torch.Tensor]] = []

    # 1. Pure i.i.d. Gaussian weights + Gaussian activations
    g1 = torch.Generator().manual_seed(101)
    w1 = torch.randn((n, k), generator=g1, dtype=torch.float32) * (1.0 / math.sqrt(k))
    x1_cal = torch.randn((n_calib, k), generator=g1, dtype=torch.float32)
    x1_ev = torch.randn((n_eval, k), generator=g1, dtype=torch.float32)
    layers.append(("gaussian_iid", w1, x1_cal, x1_ev))

    # 2. Heavy-tailed Student-t (df=4) weights + Gaussian activations
    g2 = torch.Generator().manual_seed(102)
    z2 = torch.randn((n, k), generator=g2, dtype=torch.float32)
    chi2 = sum64_rows(torch.randn((n, k, 4), generator=g2, dtype=torch.float32).square()).to(torch.float32)
    w2 = (z2 / torch.sqrt(chi2 / 4.0).clamp_min(1e-4)) * (1.0 / math.sqrt(k))
    x2_cal = torch.randn((n_calib, k), generator=g2, dtype=torch.float32)
    x2_ev = torch.randn((n_eval, k), generator=g2, dtype=torch.float32)
    layers.append(("student_t_df4", w2, x2_cal, x2_ev))

    # 3. Channel-outlier heterogeneous (SmoothQuant / LLM-like row & column spread + outlier activations)
    g3 = torch.Generator().manual_seed(103)
    w3 = torch.randn((n, k), generator=g3, dtype=torch.float32) * (1.0 / math.sqrt(k))
    row_s = torch.exp(torch.linspace(-1.2, 1.2, n))
    col_s = torch.ones((k,), dtype=torch.float32)
    col_s[: k // 16] = 5.0
    col_s[k // 16 : k // 8] = 0.25
    w3 = w3 * row_s[:, None] * col_s[None, :]
    act_s = torch.ones((k,), dtype=torch.float32)
    act_s[k // 8 : k // 4] = 8.0   # massive activation outlier channels
    act_s[: k // 16] = 0.4
    x3_cal = torch.randn((n_calib, k), generator=g3, dtype=torch.float32) * act_s[None, :]
    x3_ev = torch.randn((n_eval, k), generator=g3, dtype=torch.float32) * act_s[None, :]
    layers.append(("channel_outliers", w3, x3_cal, x3_ev))

    # 4. Low-rank correlated activations (realistic transformer hidden state covariance)
    g4 = torch.Generator().manual_seed(104)
    w4 = torch.randn((n, k), generator=g4, dtype=torch.float32) * (1.0 / math.sqrt(k))
    v = torch.randn((32, k), generator=g4, dtype=torch.float32) * (1.0 / math.sqrt(32))
    u_cal = torch.randn((n_calib, 32), generator=g4, dtype=torch.float32)
    u_ev = torch.randn((n_eval, 32), generator=g4, dtype=torch.float32)
    x4_cal = mm64(u_cal, v).to(torch.float32) + 0.25 * torch.randn((n_calib, k), generator=g4, dtype=torch.float32)
    x4_ev = mm64(u_ev, v).to(torch.float32) + 0.25 * torch.randn((n_eval, k), generator=g4, dtype=torch.float32)
    layers.append(("correlated_acts", w4, x4_cal, x4_ev))

    return layers


def _split_calib_eval(
    x_calib: Optional[torch.Tensor],
    x_eval: Optional[torch.Tensor],
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Ensure held-out evaluation activations whenever enough samples exist."""
    if x_calib is None:
        return None, x_eval
    if x_eval is not None:
        return x_calib, x_eval
    x2d = x_calib.reshape(-1, int(x_calib.shape[-1]))
    if int(x2d.shape[0]) >= 16:
        split = max(1, (int(x2d.shape[0]) * 3) // 4)
        return x2d[:split], x2d[split:]
    return x2d, x2d


def compare_layers(
    layers: Sequence[LayerSpec],
    *,
    codebook_path: Optional[str],
    srd_preset: str = "balanced",
    dmode: int = 0,
    device: str = "cuda:0",
    allow_small_hadamard: bool = True,
    include_precision_modes: bool = False,
) -> Dict[str, Any]:
    """Run SRD variants and EXL3-INT8 variants on identical ``(name, W, X_calib[, X_eval])`` layers."""
    preset_info = PRESETS["raw0" if dmode == 0 else "raw2"]
    scale = float(preset_info["scale_fp16"])
    sp = float(preset_info["sp"])

    _, tp_i8 = load_or_train_codebook(codebook_path, scale, sp, device=device)
    tp_biased_u32 = pack_biased_tp_u32(tp_i8)
    dev = torch.device(device)
    tp_biased_d = torch.from_numpy(tp_biased_u32.view(np.int32).copy()).to(dev).contiguous()
    k_grid = int(FAST_ENCODER_PRESETS[srd_preset]["k_grid"])
    lut_cache = build_srd_grid_lut(tp_i8, k_grid=k_grid, device=dev)
    rd_lib = load_srd_lib()
    exl_lib = load_exl3_int8_lib()

    rd_cfgs: Dict[str, SRDConfig] = {
        "srd_per_channel": SRDConfig(
            dmode=dmode, preset=srd_preset, scale_mode="per_channel", use_s_in=False, device=device
        ),
        "srd_per_channel_sin": SRDConfig(
            dmode=dmode, preset=srd_preset, scale_mode="per_channel", use_s_in=True, device=device
        ),
        "srd_per_128": SRDConfig(
            dmode=dmode, preset=srd_preset, scale_mode="per_128", group_size=128, use_s_in=False, device=device
        ),
    }
    if include_precision_modes:
        rd_cfgs["srd_hadamard"] = SRDConfig(
            dmode=dmode,
            preset=srd_preset,
            scale_mode="per_channel",
            use_hadamard=True,
            hadamard_rms_scale=True,
            scale_refit=True,
            device=device,
        )
        rd_cfgs["srd_hadamard_ldlq"] = SRDConfig(
            dmode=dmode,
            preset=srd_preset,
            scale_mode="per_channel",
            use_hadamard=True,
            hadamard_rms_scale=True,
            use_ldlq=True,
            scale_refit=True,
            device=device,
        )
        rd_cfgs["srd_nband"] = SRDConfig(
            dmode=dmode,
            preset=srd_preset,
            scale_mode="per_channel",
            use_hadamard=True,
            hadamard_k=128,
            hadamard_n=16,
            hadamard_rms_scale=True,
            use_n_banding=True,
            scale_refit=True,
            device=device,
        )
        rd_cfgs["srd_nband_ldlq"] = SRDConfig(
            dmode=dmode,
            preset=srd_preset,
            scale_mode="per_channel",
            use_hadamard=True,
            hadamard_k=128,
            hadamard_n=16,
            hadamard_rms_scale=True,
            use_ldlq=True,
            use_n_banding=True,
            scale_refit=True,
            device=device,
        )
        rd_cfgs["srd_nband_ldlq_v2"] = SRDConfig(
            dmode=dmode,
            preset=srd_preset,
            scale_mode="per_channel",
            use_hadamard=True,
            hadamard_k=128,
            hadamard_n=16,
            hadamard_rms_scale=True,
            use_ldlq=True,
            ldlq_scale_grid=(0.94, 0.98, 1.00, 1.04, 1.08, 1.12),
            ldlq_scale_grid_sample_rows=64,
            ldlq_intra_block_hessian_weight=True,
            ldlq_weighted_refine_m=8,
            use_n_banding=True,
            scale_refit=True,
            device=device,
        )

    per_layer: List[Dict[str, Any]] = []
    agg_rows: Dict[str, List[np.ndarray]] = {}
    agg_stats: Dict[str, Dict[str, List[float]]] = {}

    for spec in layers:
        if len(spec) == 4:
            name, w_nk, x_cal_in, x_ev_in = spec
        else:
            name, w_nk, x_cal_in = spec
            x_ev_in = None
        x_cal, x_ev = _split_calib_eval(x_cal_in, x_ev_in)

        N, K = int(w_nk.shape[0]), int(w_nk.shape[1])
        act_rms: Optional[torch.Tensor] = None
        H_mat: Optional[torch.Tensor] = None
        if x_cal is not None:
            x64 = x_cal.detach().to(device="cpu", dtype=torch.float64).reshape(-1, K)
            # Ordered per-channel RMS via sum64_rows
            sq = sum64_rows((x64 * x64).transpose(0, 1).contiguous())
            act_rms = torch.sqrt((sq / float(x64.shape[0])).clamp_min(1e-16)).to(torch.float32)
            # Hessian H = (X_calib^T X_calib) / count for LDLQ
            H_mat = (mm64(x64.T.contiguous(), x64) / float(x64.shape[0])).to(torch.float32)

        layer_entry: Dict[str, Any] = {
            "name": name,
            "shape": [N, K],
            "has_activations": x_cal is not None,
            "n_calib": int(x_cal.shape[0]) if x_cal is not None else 0,
            "n_eval": int(x_ev.shape[0]) if x_ev is not None else 0,
            "methods": {},
            "paired": {},
        }

        # SRD variants
        for mname, cfg in rd_cfgs.items():
            if cfg.use_ldlq and H_mat is None:
                continue
            t0 = time.perf_counter()
            q = quantize_linear_weight(
                w_nk, tp_i8, cfg,
                act_rms=act_rms if (cfg.use_s_in or cfg.use_n_banding) else None,
                act_sample=x_cal if cfg.s_in_auto_alpha else None,
                hessian=H_mat if cfg.use_ldlq else None,
                layer_name=name,
                lut_cache=lut_cache, tp_biased_d=tp_biased_d, lib=rd_lib,
            )
            dt = time.perf_counter() - t0
            st = compute_error_stats(w_nk, q.w_hat, x_act=x_ev)
            eff_bpw = q.effective_bpw()
            layer_entry["methods"][mname] = {
                **st,
                "effective_bpw": float(eff_bpw),
                "elapsed_s": float(dt),
            }

        # EXL3-INT8 uncalibrated (H=None)
        res_u = quantize_linear_exl3_int8(
            w_nk, K_bits=4, half_bit=False, H=None, apply_out_scales=True,
            seed=0, exact_int8_score=False, allow_small_hadamard=allow_small_hadamard,
            device=device, lib=exl_lib,
        )
        st_u = compute_error_stats(w_nk, res_u.w_hat_int8, x_act=x_ev)
        layer_entry["methods"]["exl3_int8_uncal"] = {
            **st_u,
            "fp16_codebook_nmse": float(res_u.nmse_fp16),
            "effective_bpw": float(res_u.effective_bpw),
            "elapsed_s": float(res_u.elapsed_s),
        }

        # EXL3-INT8 Hessian-calibrated LDLQ (when activations exist)
        if H_mat is not None:
            res_h = quantize_linear_exl3_int8(
                w_nk, K_bits=4, half_bit=False, H=H_mat, apply_out_scales=True,
                seed=0, exact_int8_score=False, allow_small_hadamard=allow_small_hadamard,
                device=device, lib=exl_lib,
            )
            st_h = compute_error_stats(w_nk, res_h.w_hat_int8, x_act=x_ev)
            layer_entry["methods"]["exl3_int8_ldlq"] = {
                **st_h,
                "fp16_codebook_nmse": float(res_h.nmse_fp16),
                "effective_bpw": float(res_h.effective_bpw),
                "elapsed_s": float(res_h.elapsed_s),
            }

        # Paired row-wise comparisons against EXL3-INT8
        for ref_key in ("exl3_int8_uncal", "exl3_int8_ldlq"):
            if ref_key not in layer_entry["methods"]:
                continue
            ref_rows = layer_entry["methods"][ref_key]["_row_mse"]
            for mname in rd_cfgs:
                if mname in layer_entry["methods"]:
                    layer_entry["paired"][f"{mname}_vs_{ref_key}"] = paired_summary(
                        layer_entry["methods"][mname]["_row_mse"], ref_rows
                    )

        for mname, mdata in layer_entry["methods"].items():
            agg_rows.setdefault(mname, []).append(mdata["_row_mse"])
            d = agg_stats.setdefault(mname, {"nmse": [], "sqnr_db": [], "out_nmse": [], "out_sqnr_db": [], "bpw": [], "elapsed_s": []})
            d["nmse"].append(mdata["nmse"])
            d["sqnr_db"].append(mdata["sqnr_db"])
            d["bpw"].append(mdata["effective_bpw"])
            d["elapsed_s"].append(mdata["elapsed_s"])
            if "out_nmse" in mdata:
                d["out_nmse"].append(mdata["out_nmse"])
                d["out_sqnr_db"].append(mdata["out_sqnr_db"])

        per_layer.append(layer_entry)

    summary: Dict[str, Any] = {}
    for mname, d in agg_stats.items():
        n_l = len(d["nmse"])
        cell: Dict[str, Any] = {
            "layers": n_l,
            "mean_nmse": float(sum64(d["nmse"]) / n_l),
            "mean_sqnr_db": float(sum64(d["sqnr_db"]) / n_l),
            "mean_bpw": float(sum64(d["bpw"]) / n_l),
            "total_elapsed_s": float(sum64(d["elapsed_s"])),
        }
        if d["out_nmse"]:
            cell["mean_out_nmse"] = float(sum64(d["out_nmse"]) / len(d["out_nmse"]))
            cell["mean_out_sqnr_db"] = float(sum64(d["out_sqnr_db"]) / len(d["out_sqnr_db"]))
        summary[mname] = cell

    overall_paired: Dict[str, Any] = {}
    for ref_key in ("exl3_int8_uncal", "exl3_int8_ldlq"):
        if ref_key not in agg_rows:
            continue
        ref_cat = np.concatenate(agg_rows[ref_key], axis=0)
        for mname in rd_cfgs:
            if mname in agg_rows and len(agg_rows[mname]) == len(agg_rows[ref_key]):
                overall_paired[f"{mname}_vs_{ref_key}"] = paired_summary(
                    np.concatenate(agg_rows[mname], axis=0), ref_cat
                )

    return {
        "benchmark": "linear_layers",
        "srd_preset": srd_preset,
        "srd_dmode": dmode,
        "summary": summary,
        "overall_paired": overall_paired,
        "per_layer": per_layer,
    }


def _load_hf_layers(
    model_dir: Path,
    *,
    capture_path: Optional[Path],
    include: Optional[Sequence[str]],
    exclude: Optional[Sequence[str]],
    max_layers: int,
) -> List[Tuple[str, torch.Tensor, Optional[torch.Tensor]]]:
    """Load 2D linear weights directly from ``*.safetensors`` without full GPU residency."""
    from safetensors import safe_open

    cap_samples: Dict[str, torch.Tensor] = {}
    if capture_path is not None:
        cap = load_capture(capture_path)
        for name, entry in cap.get("tensors", {}).items():
            if isinstance(entry, dict) and "sample" in entry and entry["sample"] is not None:
                cap_samples[str(name)] = torch.as_tensor(entry["sample"], dtype=torch.float32)

    shards = sorted(model_dir.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"No *.safetensors files found in {model_dir}")

    selected: List[Tuple[str, torch.Tensor, Optional[torch.Tensor]]] = []
    for shard in shards:
        with safe_open(str(shard), framework="pt", device="cpu") as f:
            for key in f.keys():
                if not key.endswith(".weight"):
                    continue
                layer_name = key[:-7]
                if include and not any(fnmatch.fnmatch(layer_name, pat) for pat in include):
                    continue
                if exclude and any(fnmatch.fnmatch(layer_name, pat) for pat in exclude):
                    continue
                sl = f.get_slice(key)
                shape = sl.get_shape()
                if len(shape) != 2:
                    continue
                N, K = int(shape[0]), int(shape[1])
                if K % 128 != 0 or N % 128 != 0:
                    continue
                w = f.get_tensor(key).to(torch.float32)
                x = cap_samples.get(layer_name)
                selected.append((layer_name, w, x))
                if max_layers > 0 and len(selected) >= max_layers:
                    return selected
    return selected


def _print_gaussian_table(res: Dict[str, Any]) -> None:
    print(f"\n=== Unit-Gaussian 4.000 bpw Benchmark ({res['num_blocks']} blocks = {res['num_weights']} weights) ===")
    print(f"{'Method':<28} {'MSE':>10} {'±95%CI':>9} {'SQNR(dB)':>9} {'MAE':>9} {'P99Abs':>9} {'MaxAbs':>9} {'w/s':>11}")
    print("-" * 102)
    for name, m in res["methods"].items():
        ci_half = 1.96 * m["block_mse_ci95"]["se"]
        print(
            f"{name:<28} {m['mse']:>10.6f} {ci_half:>9.6f} {m['sqnr_db']:>9.2f} "
            f"{m['mae']:>9.5f} {m['p99_abs_err']:>9.4f} {m['max_abs_err']:>9.4f} {m['throughput_wps']:>11,.0f}"
        )
    print("\nPaired block-MSE diff vs exl3_int8_mul24_shelf (negative = lower MSE than EXL3-INT8):")
    for k, pd in res["paired_vs_exl3_shelf"].items():
        print(
            f"  {k:<46}: diff={pd['mean']:+.6f} ({pd['rel_diff_pct']:+.2f}%), "
            f"95%CI=[{pd['ci95_low']:+.6f}, {pd['ci95_high']:+.6f}], "
            f"win={100.0 * pd['a_win_rate']:.1f}%, sig={pd['significant']}"
        )


def _print_layer_table(res: Dict[str, Any]) -> None:
    print(f"\n=== Linear Layer Comparison (SRD preset={res['srd_preset']}, dmode={res['srd_dmode']}) ===")
    for layer in res["per_layer"]:
        print(
            f"\n-- Layer: {layer['name']}  shape={layer['shape']}  "
            f"calib={layer['n_calib']}  eval={layer['n_eval']} --"
        )
        print(f"{'Method':<24} {'BPW':>6} {'NMSE':>10} {'SQNR':>8} {'OutNMSE':>10} {'OutSQNR':>8} {'MAE':>9} {'MaxAbs':>9} {'Time(s)':>8}")
        print("-" * 100)
        for mname, m in layer["methods"].items():
            onmse = f"{m['out_nmse']:.6f}" if "out_nmse" in m else "-"
            osqnr = f"{m['out_sqnr_db']:.2f}" if "out_sqnr_db" in m else "-"
            print(
                f"{mname:<24} {m['effective_bpw']:>6.3f} {m['nmse']:>10.6f} {m['sqnr_db']:>8.2f} "
                f"{onmse:>10} {osqnr:>8} {m['mae']:>9.5f} {m['max_abs_err']:>9.4f} {m['elapsed_s']:>8.3f}"
            )
    print("\n-- Overall Summary (Mean across layers) --")
    print(f"{'Method':<24} {'BPW':>6} {'MeanNMSE':>10} {'MeanSQNR':>9} {'MeanOutNMSE':>12} {'MeanOutSQNR':>12} {'Total(s)':>9}")
    print("-" * 90)
    for mname, s in res["summary"].items():
        onmse = f"{s['mean_out_nmse']:.6f}" if "mean_out_nmse" in s else "-"
        osqnr = f"{s['mean_out_sqnr_db']:.2f}" if "mean_out_sqnr_db" in s else "-"
        print(
            f"{mname:<24} {s['mean_bpw']:>6.3f} {s['mean_nmse']:>10.6f} {s['mean_sqnr_db']:>9.2f} "
            f"{onmse:>12} {osqnr:>12} {s['total_elapsed_s']:>9.3f}"
        )
    if res["overall_paired"]:
        print("\nOverall paired row-MSE diff (negative = lower MSE than EXL3-INT8):")
        for k, pd in res["overall_paired"].items():
            print(
                f"  {k:<46}: diff={pd['mean']:+.3e} ({pd['rel_diff_pct']:+.2f}%), "
                f"win={100.0 * pd['a_win_rate']:.1f}%, sig={pd['significant']}"
            )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("gaussian", "synthetic-layers", "hf-model", "all"), default="all")
    parser.add_argument("--preset", default="balanced", choices=tuple(FAST_ENCODER_PRESETS.keys()))
    parser.add_argument("--dmode", type=int, default=0, choices=(0, 1))
    parser.add_argument("--codebook", default=None, help="Path to cached 4D unit codebook .npy")
    parser.add_argument("--blocks-per-seed", type=int, default=BLOCKS_PER_SEED)
    parser.add_argument("--layer-size", type=int, default=512, help="N=K size for synthetic-layers mode")
    parser.add_argument("--model", type=Path, default=None, help="HF model directory for hf-model mode")
    parser.add_argument("--capture", type=Path, default=None, help="Optional capture .pt from capture_activations.py")
    parser.add_argument("--include", nargs="*", default=None)
    parser.add_argument("--exclude", nargs="*", default=["*embed*", "*lm_head*", "*norm*"])
    parser.add_argument("--max-layers", type=int, default=8)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--no-precision-modes", action="store_true", help="Run only baseline SRD modes")
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON report path")
    args = parser.parse_args(argv)

    report: Dict[str, Any] = {}
    inc_prec = not args.no_precision_modes

    if args.mode in ("gaussian", "all"):
        g_res = run_gaussian_benchmark(
            codebook_path=args.codebook,
            srd_presets=(args.preset,),
            dmode=args.dmode,
            blocks_per_seed=args.blocks_per_seed,
            device=args.device,
        )
        _print_gaussian_table(g_res)
        report["gaussian"] = g_res

    if args.mode in ("synthetic-layers", "all"):
        layers = _make_synthetic_layers(n=args.layer_size, k=args.layer_size)
        l_res = compare_layers(
            layers,
            codebook_path=args.codebook,
            srd_preset=args.preset,
            dmode=args.dmode,
            device=args.device,
            include_precision_modes=inc_prec,
        )
        _print_layer_table(l_res)
        report["synthetic_layers"] = l_res

    if args.mode == "hf-model":
        if args.model is None:
            parser.error("--model is required for --mode hf-model")
        layers = _load_hf_layers(
            args.model,
            capture_path=args.capture,
            include=args.include,
            exclude=args.exclude,
            max_layers=args.max_layers,
        )
        if not layers:
            raise SystemExit("No matching 2D Linear layers (with N, K % 128 == 0) found.")
        l_res = compare_layers(
            layers,
            codebook_path=args.codebook,
            srd_preset=args.preset,
            dmode=args.dmode,
            device=args.device,
            allow_small_hadamard=False,
            include_precision_modes=inc_prec,
        )
        _print_layer_table(l_res)
        report["hf_model"] = l_res

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(_strip_private(report), indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved JSON report -> {args.out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
