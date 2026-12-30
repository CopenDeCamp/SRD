"""Per-channel (s_out / s_in), per-128, fixed, Hadamard, LDLQ, and N-band solvers.

All floating-point RMS, scale-refit, and error reductions strictly use
repository-ordered ``sum64`` / ``sum64_rows`` / ``dot64`` / ``mm64``
(ascending FP64 order) so scales and diagnostics are bit-reproducible across
CPU/GPU layouts.
"""
from __future__ import annotations

import ctypes
import hashlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

from . import ordered_gemm_hip, ordered_sum_hip
from .banding import (
    BandSpec,
    NBandPlan,
    build_n_bands,
    compute_dense_int8_scales,
    quantize_dense_int8_rows,
    resolve_n_band_align,
)
from .codec import (
    BLOCK_WEIGHTS,
    FAST_ENCODER_PRESETS,
    build_srd_grid_lut,
    decode_srd_gpu,
    encode_srd_fast,
    load_srd_lib,
    pack_biased_tp_u32,
)
from .config import SRDConfig
from .ldlq import (
    block_ldl,
    build_input_hessian,
    hessian_weighted_error,
    quantize_blocks_ldlq,
    refit_scales_hessian,
)
from .metrics import layer_mse, layer_nmse, sqnr_db, sum64, sum64_rows
from .numeric import dot64, fast_dot, fast_mm, fast_sum, fast_sum_rows, is_fast_math, math_dtype, mm64, mv64
from .rotation import (
    compute_rotation_scales,
    make_sign_vector,
    resolve_hadamard_pair,
    rotate_hessian,
    rotate_weight,
    unrotate_weight,
)
from .sensitivity import (
    compute_proxy_row_sensitivity,
    compute_row_outlier_score,
    compute_yaqa_row_score,
    is_degenerate_sensitivity,
)
from .worker import warmup_gpu_blas

__all__ = [
    "DeviceQuantContext",
    "QuantizedSRDWeight",
    "build_device_quant_contexts",
    "compute_s_in",
    "compute_scales",
    "dequantize_scaled_codes",
    "expand_scales_to_blocks",
    "quantize_linear_weight",
    "refit_scales",
]


@dataclass
class DeviceQuantContext:
    """Pre-allocated per-GPU codec resources for zero-lock multi-GPU row sharding."""

    device: torch.device
    tp_biased_d: torch.Tensor
    lut_by_k: Dict[int, Dict[str, Any]]
    lib: Optional[ctypes.CDLL]


def build_device_quant_contexts(
    tp_i8: np.ndarray,
    cfg: SRDConfig,
    devices: Sequence[str | torch.device],
    *,
    lib: Optional[ctypes.CDLL] = None,
) -> Dict[torch.device, DeviceQuantContext]:
    """Pre-build ``tp_biased`` and ``32^4`` LUTs on every worker GPU on the main thread.

    Pre-building avoids lazy LUT allocation races inside worker threads and warms
    up HIP ordered kernels when ``cfg.math_mode == "exact"``.
    """
    resolved_lib = lib if lib is not None else load_srd_lib()
    tp_biased_u32 = pack_biased_tp_u32(tp_i8)
    tp_biased_cpu = torch.from_numpy(tp_biased_u32.view(np.int32).copy())

    presets = set(cfg.all_referenced_presets())
    needed_k_grids = sorted({int(FAST_ENCODER_PRESETS[p]["k_grid"]) for p in presets})

    contexts: Dict[torch.device, DeviceQuantContext] = {}
    resolved_devs = [torch.device(raw_dev) for raw_dev in devices]
    # Pre-initialize rocBLAS/hipBLASLt handles on the main thread before multi-GPU workers start.
    warmup_gpu_blas(resolved_devs)
    for dev in resolved_devs:
        if dev in contexts:
            continue
        if dev.type == "cuda":
            if not is_fast_math(cfg.math_mode):
                ordered_gemm_hip.is_available(dev)
                ordered_sum_hip.is_available(dev)
            with torch.cuda.device(dev):
                tp_d = tp_biased_cpu.to(dev).contiguous()
                lut_by_k = {
                    kg: build_srd_grid_lut(tp_i8, k_grid=kg, device=dev) for kg in needed_k_grids
                }
        else:
            tp_d = tp_biased_cpu.to(dev).contiguous()
            lut_by_k = {}
        contexts[dev] = DeviceQuantContext(
            device=dev,
            tp_biased_d=tp_d,
            lut_by_k=lut_by_k,
            lib=resolved_lib,
        )
    return contexts


def _band_row_cost(band: BandSpec) -> float:
    """Approximate per-row encoding work for balanced multi-GPU row partitioning."""
    if band.is_dense_int8:
        return 0.02
    spec = FAST_ENCODER_PRESETS.get(band.preset)
    if spec is None:
        return 1.0
    # Encode cost scales closely with candidate pool G_lim and refine passes.
    return max(0.1, (float(spec["G_lim"]) / 64.0) * (1.0 + 0.15 * float(spec["refine_M"])))


def _split_rows_by_cost(bands: Sequence[BandSpec], N: int, num_shards: int) -> List[Tuple[int, int]]:
    """Partition ``[0, N)`` into ``<= num_shards`` contiguous ranges of equal encoding work."""
    if num_shards <= 1 or N < max(128, num_shards * 32):
        return [(0, N)]

    row_costs = np.zeros(N, dtype=np.float64)
    for b in bands:
        if b.num_rows > 0:
            row_costs[b.start : b.end] = _band_row_cost(b)
    cum = np.cumsum(row_costs)
    total = float(cum[-1]) if N > 0 else 0.0
    if total <= 0.0:
        edges = np.linspace(0, N, num_shards + 1, dtype=np.int64)
        return [(int(edges[i]), int(edges[i + 1])) for i in range(num_shards) if edges[i] < edges[i + 1]]

    ranges: List[Tuple[int, int]] = []
    start = 0
    for s in range(num_shards - 1):
        target = total * float(s + 1) / float(num_shards)
        split = int(np.searchsorted(cum, target, side="left"))
        # Guarantee strictly non-empty prefix and suffix.
        split = max(start + 1, min(split, N - (num_shards - 1 - s)))
        ranges.append((start, split))
        start = split
    if start < N:
        ranges.append((start, N))
    return ranges


def _slice_bands_for_range(
    bands: Sequence[BandSpec],
    band_block_scales: Sequence[Optional[torch.Tensor]],
    dense_scales: Optional[torch.Tensor],
    r0: int,
    r1: int,
) -> Tuple[List[BandSpec], List[Optional[torch.Tensor]], Optional[torch.Tensor]]:
    """Clip and shift ``bands`` and their scale slices to the local range ``[0, r1 - r0)``."""
    sub_bands: List[BandSpec] = []
    sub_block_scales: List[Optional[torch.Tensor]] = []
    sub_dense_parts: List[torch.Tensor] = []

    for b, bs_t in zip(bands, band_block_scales):
        lo = max(b.start, r0)
        hi = min(b.end, r1)
        if lo >= hi:
            continue
        sub_bands.append(
            BandSpec(
                start=lo - r0,
                end=hi - r0,
                preset=b.preset,
                scale_mode=b.scale_mode,
                is_dense_int8=b.is_dense_int8,
            )
        )
        if b.is_dense_int8:
            sub_block_scales.append(None)
            if dense_scales is not None:
                sub_dense_parts.append(dense_scales[lo:hi].contiguous())
        else:
            assert bs_t is not None
            sub_block_scales.append(bs_t[lo - b.start : hi - b.start].contiguous())

    sub_dense = torch.cat(sub_dense_parts, dim=0).contiguous() if sub_dense_parts else None
    return sub_bands, sub_block_scales, sub_dense


@dataclass
class QuantizedSRDWeight:
    """Result of quantizing a single ``[N, K]`` weight matrix with SRD."""

    payloads: np.ndarray            # [N_srd, K//32, 4] uint32 (4.000 payload bpw)
    scales: np.ndarray              # [N_srd] (per_channel), [N_srd, K//G] (per_128), or [1] (fixed)
    s_in: Optional[np.ndarray]      # [K] float32 if use_s_in else None
    scale_mode: str                 # "per_channel" | "per_128" | "fixed"
    group_size: int
    dmode: int
    w_hat: Optional[torch.Tensor]   # [N, K] float32 dequantized weight (None after drop_w_hat())
    mse: float
    nmse: float
    sqnr_db: float
    # Phase 1: optional Hadamard + RMS rotation metadata
    su: Optional[np.ndarray] = None  # [K] float16 (or float32)
    sv: Optional[np.ndarray] = None  # [N] float16 (or float32)
    had_k: int = 1
    had_n: int = 1
    # Phase 3: optional N-direction banding + Dense INT8 top rows metadata
    row_perm: Optional[np.ndarray] = None      # [N] int64 (None when rows are in original order)
    inv_row_perm: Optional[np.ndarray] = None  # [N] int64
    dense_q_i8: Optional[np.ndarray] = None    # [N_dense, K] int8
    dense_scales: Optional[np.ndarray] = None  # [N_dense] fp16 or fp32
    band_meta: Optional[List[Dict[str, Any]]] = None
    band_scales: Optional[List[np.ndarray]] = None
    band_align: Optional[int] = None
    # §2 W4A8 activation preprocessing: Mean-sub (mu / mean_bias) + sqrt(sigma) whitening
    act_mu: Optional[np.ndarray] = None        # [K] float32 channel mean
    mean_bias: Optional[np.ndarray] = None     # [N] float32 = (W @ mu) added after sv & inv_row_perm
    out_features: int = 0
    in_features: int = 0

    def __post_init__(self) -> None:
        if self.w_hat is not None:
            if self.out_features <= 0:
                self.out_features = int(self.w_hat.shape[0])
            if self.in_features <= 0:
                self.in_features = int(self.w_hat.shape[1])
        elif self.out_features <= 0 or self.in_features <= 0:
            n_srd, k32 = int(self.payloads.shape[0]), int(self.payloads.shape[1])
            n_dense = int(self.dense_q_i8.shape[0]) if self.dense_q_i8 is not None else 0
            if self.out_features <= 0:
                self.out_features = n_srd + n_dense
            if self.in_features <= 0:
                self.in_features = (
                    int(self.dense_q_i8.shape[1]) if (n_srd == 0 and self.dense_q_i8 is not None) else k32 * BLOCK_WEIGHTS
                )

    def drop_w_hat(self) -> "QuantizedSRDWeight":
        """Release the FP32 ``w_hat`` matrix to avoid retaining 4 B/param across layers."""
        if self.w_hat is not None:
            self.out_features = int(self.w_hat.shape[0])
            self.in_features = int(self.w_hat.shape[1])
            self.w_hat = None
        return self

    def effective_bpw(self) -> float:
        """Exact bits per weight including SRD/Dense payloads and all metadata."""
        N = int(self.w_hat.shape[0]) if self.w_hat is not None else int(self.out_features)
        K = int(self.w_hat.shape[1]) if self.w_hat is not None else int(self.in_features)
        total_weights = float(N * K)
        n_dense = int(self.dense_q_i8.shape[0]) if self.dense_q_i8 is not None else 0
        n_srd = N - n_dense
        payload_bits = 4.0 * float(n_srd * K) + 8.0 * float(n_dense * K)

        if self.band_scales is not None:
            scale_bits = sum(int(np.asarray(bs).size * np.asarray(bs).itemsize * 8) for bs in self.band_scales)
        else:
            s_arr = np.asarray(self.scales)
            scale_bits = int(s_arr.size * s_arr.itemsize * 8)

        if self.dense_scales is not None:
            ds_arr = np.asarray(self.dense_scales)
            scale_bits += int(ds_arr.size * ds_arr.itemsize * 8)

        extra_bits = 0
        for vec in (self.s_in, self.su, self.sv, self.act_mu, self.mean_bias):
            if vec is not None:
                arr = np.asarray(vec)
                extra_bits += int(arr.size * arr.itemsize * 8)
        return (payload_bits + float(scale_bits + extra_bits)) / total_weights


def compute_s_in(
    W: torch.Tensor,
    act_rms: Optional[torch.Tensor] = None,
    *,
    alpha: float = 0.5,
    clip_min: float = 0.25,
    clip_max: float = 4.0,
    eps: float = 1e-8,
    math_mode: str = "exact",
) -> torch.Tensor:
    """Compute per-input-channel balancing scale ``s_in[K]`` (float32).

    Balances weight columns against activation RMS (SmoothQuant / AWQ style):
      ``W_bal = W * s_in[None, :]``, ``x_bal = x / s_in[None, :]``
    so ``x @ W^T == x_bal @ W_bal^T``.

    When ``act_rms`` is ``None`` (weight-only), balances column RMS toward the
    geometric mean using ``w_col_rms^(-alpha)`` so outlier columns are damped
    before 4D VQ encoding. All reductions use ordered ``sum64_rows`` / ``sum64``.
    """
    fast = is_fast_math(math_mode)
    if fast:
        dt = math_dtype(math_mode)
        W_t = W.detach().to(dtype=dt)
        N, K = int(W_t.shape[0]), int(W_t.shape[1])
        col_energy = fast_sum_rows((W_t * W_t).transpose(0, 1), dtype=torch.float64).cpu()
    else:
        W_f64 = W.detach().to(device="cpu", dtype=torch.float64)
        N, K = int(W_f64.shape[0]), int(W_f64.shape[1])
        # Column RMS via ordered sum over output axis (transpose so sum64_rows sums over N).
        col_energy = sum64_rows((W_f64 * W_f64).transpose(0, 1).contiguous())  # [K]
    w_col_rms = torch.sqrt((col_energy / float(N)).clamp_min(eps * eps))

    if act_rms is not None:
        a = act_rms.detach().to(device="cpu", dtype=torch.float64).reshape(K).clamp_min(eps)
        raw = torch.pow(a, alpha) / torch.pow(w_col_rms, 1.0 - alpha)
    else:
        raw = torch.pow(w_col_rms, -alpha)

    # Normalize to geometric mean 1.0 via sum(log(raw)) / K.
    log_raw = torch.log(raw.clamp_min(eps))
    mean_log = (fast_sum(log_raw, dtype=torch.float64) if fast else sum64(log_raw)) / float(K)
    s_in = torch.exp(log_raw - mean_log).clamp(min=clip_min, max=clip_max)
    return s_in.to(dtype=torch.float32)


def _cast_scale_dtype(scales: torch.Tensor, scale_dtype: str, eps: float = 1e-7) -> torch.Tensor:
    if scale_dtype == "fp16":
        # Ensure non-zero positive finite FP16 representation (min normal ~6.1e-5, min subnormal ~6e-8).
        return scales.clamp_min(eps).to(dtype=torch.float16)
    return scales.clamp_min(eps).to(dtype=torch.float32)


def _compute_scales_for_mode(
    W_bal: torch.Tensor,
    scale_mode: str,
    group_size: int,
    base_scale: float,
    scale_dtype: str,
    eps: float = 1e-8,
    math_mode: str = "exact",
) -> torch.Tensor:
    N, K = int(W_bal.shape[0]), int(W_bal.shape[1])

    if scale_mode == "fixed":
        t = torch.tensor([base_scale], dtype=torch.float32)
        return _cast_scale_dtype(t, scale_dtype)

    fast = is_fast_math(math_mode)
    W_t = W_bal.detach().to(dtype=math_dtype(math_mode)) if fast else W_bal.detach().to(device="cpu", dtype=torch.float64)
    if scale_mode == "per_channel":
        row_energy = fast_sum_rows(W_t * W_t, dtype=torch.float64).cpu() if fast else sum64_rows(W_t * W_t)  # [N]
        row_rms = torch.sqrt((row_energy / float(K)).clamp_min(eps * eps))
        s_out = (row_rms * base_scale).to(dtype=torch.float32)
        return _cast_scale_dtype(s_out, scale_dtype)

    if scale_mode == "per_128":
        G = int(group_size)
        if K % G != 0:
            raise ValueError(f"in_features={K} must be divisible by group_size={G}")
        W_grp = W_t.reshape(N, K // G, G)
        grp_energy = (
            fast_sum_rows(W_grp * W_grp, dtype=torch.float64).cpu() if fast else sum64_rows(W_grp * W_grp)
        )  # [N, K//G]
        grp_rms = torch.sqrt((grp_energy / float(G)).clamp_min(eps * eps))
        s_grp = (grp_rms * base_scale).to(dtype=torch.float32)
        return _cast_scale_dtype(s_grp, scale_dtype)

    raise ValueError(f"Unknown scale_mode={scale_mode!r}")


def compute_scales(
    W_bal: torch.Tensor,
    cfg: SRDConfig,
    *,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Compute SRD quantization scales for balanced weights ``W_bal[N, K]``.

    Returns:
        * ``scale_mode == "per_channel"``: ``[N]`` (fp16 or fp32) where
          ``s_out[n] = rms(W_bal[n]) * base_scale``.
        * ``scale_mode == "per_128"``: ``[N, K // group_size]`` (fp16 or fp32) where
          ``s[n, g] = rms(W_bal[n, g*G:(g+1)*G]) * base_scale``.
        * ``scale_mode == "fixed"``: ``[1]`` scalar ``base_scale``.

    All RMS reductions use ordered ``sum64_rows``.
    """
    return _compute_scales_for_mode(
        W_bal,
        cfg.scale_mode,
        cfg.group_size,
        cfg.resolved_base_scale(),
        cfg.scale_dtype,
        eps=eps,
        math_mode=cfg.math_mode,
    )


def refit_scales(
    W_target: torch.Tensor,
    q_i8: torch.Tensor,
    scale_mode: str,
    group_size: int,
    scale_dtype: str,
    *,
    scales_init: Optional[torch.Tensor] = None,
    eps: float = 1e-30,
    math_mode: str = "exact",
) -> torch.Tensor:
    """Closed-form least-squares scale refit ``s* = (W . Q) / (Q . Q)``."""
    N, K = int(W_target.shape[0]), int(W_target.shape[1])
    fast = is_fast_math(math_mode)
    if fast:
        dt = math_dtype(math_mode)
        W64 = W_target.detach().to(dtype=dt)
        Q64 = q_i8.detach().to(device=W64.device, dtype=dt)
    else:
        W64 = W_target.detach().to(device="cpu", dtype=torch.float64).contiguous()
        Q64 = q_i8.detach().to(device="cpu", dtype=torch.float64).contiguous()

    if scale_mode == "fixed":
        num = fast_dot(W64, Q64, dtype=torch.float64) if fast else dot64(W64, Q64)
        den = fast_dot(Q64, Q64, dtype=torch.float64) if fast else dot64(Q64, Q64)
        if num > 0.0 and den > eps:
            return _cast_scale_dtype(torch.tensor([num / den], dtype=torch.float32), scale_dtype)
        if scales_init is not None:
            return scales_init.detach().to(device="cpu").reshape(1).clone()
        return _cast_scale_dtype(torch.tensor([1e-7], dtype=torch.float32), scale_dtype)

    if scale_mode == "per_channel":
        num = fast_sum_rows(W64 * Q64, dtype=torch.float64).cpu() if fast else sum64_rows(W64 * Q64)  # [N]
        den = fast_sum_rows(Q64 * Q64, dtype=torch.float64).cpu() if fast else sum64_rows(Q64 * Q64)  # [N]
        valid = (num > 0.0) & (den > eps)
        fallback = (
            scales_init.detach().to(device="cpu", dtype=torch.float64).reshape(N)
            if scales_init is not None
            else torch.full((N,), 1e-7, dtype=torch.float64)
        )
        raw = torch.where(valid, num / den.clamp_min(eps), fallback)
        return _cast_scale_dtype(raw.to(dtype=torch.float32), scale_dtype)

    if scale_mode == "per_128":
        G = int(group_size)
        n_g = K // G
        W_g = W64.reshape(N, n_g, G)
        Q_g = Q64.reshape(N, n_g, G)
        num = fast_sum_rows(W_g * Q_g, dtype=torch.float64).cpu() if fast else sum64_rows(W_g * Q_g)  # [N, n_g]
        den = fast_sum_rows(Q_g * Q_g, dtype=torch.float64).cpu() if fast else sum64_rows(Q_g * Q_g)  # [N, n_g]
        valid = (num > 0.0) & (den > eps)
        fallback = (
            scales_init.detach().to(device="cpu", dtype=torch.float64).reshape(N, n_g)
            if scales_init is not None
            else torch.full((N, n_g), 1e-7, dtype=torch.float64)
        )
        raw = torch.where(valid, num / den.clamp_min(eps), fallback)
        return _cast_scale_dtype(raw.to(dtype=torch.float32), scale_dtype)

    raise ValueError(f"Unknown scale_mode={scale_mode!r}")


def expand_scales_to_blocks(scales: torch.Tensor, N: int, K: int, scale_mode: str, group_size: int) -> torch.Tensor:
    """Expand ``scales`` to per-32-weight-block ``[N * (K // 32), 1]`` float32 for ``encode_srd_fast``."""
    K32 = K // BLOCK_WEIGHTS
    s_f32 = scales.to(dtype=torch.float32)
    if scale_mode == "fixed":
        return s_f32.reshape(1, 1).expand(N * K32, 1).contiguous()
    if scale_mode == "per_channel":
        return s_f32.reshape(N, 1, 1).expand(N, K32, 1).reshape(N * K32, 1).contiguous()
    if scale_mode == "per_128":
        blocks_per_group = group_size // BLOCK_WEIGHTS
        return (
            s_f32.reshape(N, K // group_size, 1)
            .expand(N, K // group_size, blocks_per_group)
            .reshape(N * K32, 1)
            .contiguous()
        )
    raise ValueError(f"Unknown scale_mode={scale_mode!r}")


def dequantize_scaled_codes(
    q_i8: torch.Tensor,
    scales: torch.Tensor,
    scale_mode: str,
    group_size: int,
    *,
    s_in: Optional[torch.Tensor] = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Reconstruct ``W_hat[N, K]`` from decoded INT8 codes ``q_i8[N, K]`` and scales.

    If ``s_in`` is provided, divides by ``s_in[None, :]`` to map back into the
    unbalanced original weight domain (used for ``offline`` mode & MSE diagnostics).
    """
    if q_i8.ndim != 2:
        raise ValueError(f"Expected 2D decoded codes [N, K], got shape {tuple(q_i8.shape)}")
    N, K = int(q_i8.shape[0]), int(q_i8.shape[1])
    q_f = q_i8.to(dtype=torch.float32)
    s_f = scales.to(device=q_f.device, dtype=torch.float32)
    if scale_mode == "fixed":
        w_bal = q_f * s_f.reshape(1, 1)
    elif scale_mode == "per_channel":
        w_bal = q_f * s_f.reshape(N, 1)
    elif scale_mode == "per_128":
        w_bal = (q_f.reshape(N, K // group_size, group_size) * s_f.reshape(N, K // group_size, 1)).reshape(N, K)
    else:
        raise ValueError(f"Unknown scale_mode={scale_mode!r}")

    if s_in is not None:
        w_bal = w_bal / s_in.to(device=q_f.device, dtype=torch.float32).reshape(1, K)
    return w_bal.to(dtype=dtype)


def _get_lut_for_preset(
    preset: str,
    tp_i8: np.ndarray,
    device: torch.device,
    lut_by_k: Dict[int, Dict[str, Any]],
) -> Dict[str, Any]:
    k_grid = int(FAST_ENCODER_PRESETS[preset]["k_grid"])
    if k_grid not in lut_by_k:
        lut_by_k[k_grid] = build_srd_grid_lut(tp_i8, k_grid=k_grid, device=device)
    return lut_by_k[k_grid]


def _vec_digest(t: Optional[torch.Tensor]) -> Optional[str]:
    if t is None:
        return None
    arr = t.detach().to(device="cpu").contiguous().numpy()
    h = hashlib.sha256()
    h.update(str(arr.dtype).encode("ascii"))
    h.update(arr.tobytes())
    return h.hexdigest()


def _ldl_cache_key(
    hessian: torch.Tensor,
    s_in_t: Optional[torch.Tensor],
    su_t: Optional[torch.Tensor],
    had_k: int,
    block_size: int,
    damp: float,
    gpu_cholesky: bool,
    math_mode: str = "exact",
) -> Tuple[Any, ...]:
    return (
        id(hessian),
        int(hessian.data_ptr()),
        tuple(int(d) for d in hessian.shape),
        _vec_digest(s_in_t),
        _vec_digest(su_t),
        int(had_k),
        int(block_size),
        float(damp),
        bool(gpu_cholesky),
        str(math_mode),
    )


def _encode_rtn_slice(
    W_slice: torch.Tensor,
    tp_i8: np.ndarray,
    cfg: SRDConfig,
    *,
    preset: str,
    scale_mode: str,
    lut_by_k: Dict[int, Dict[str, Any]],
    tp_biased_d: torch.Tensor,
    lib: Optional[ctypes.CDLL],
    device: torch.device,
) -> Tuple[np.ndarray, torch.Tensor, torch.Tensor, torch.Tensor]:
    """RTN encode one contiguous ``[M, K]`` slice with optional ``scale_grid`` & ``scale_refit``."""
    M, K = int(W_slice.shape[0]), int(W_slice.shape[1])
    K32 = K // BLOCK_WEIGHTS
    W_f32 = W_slice.detach().to(device="cpu", dtype=torch.float32).contiguous()
    W_f64 = W_f32.to(dtype=torch.float64)
    fast = is_fast_math(cfg.math_mode)
    scales_base = _compute_scales_for_mode(
        W_f32, scale_mode, cfg.group_size, cfg.resolved_base_scale(), cfg.scale_dtype, math_mode=cfg.math_mode
    )
    lut = _get_lut_for_preset(preset, tp_i8, device, lut_by_k)

    def _run_once(scales_cand: torch.Tensor, w_in: torch.Tensor) -> Tuple[np.ndarray, torch.Tensor, torch.Tensor]:
        m_cur = int(w_in.shape[0])
        blk_s = expand_scales_to_blocks(scales_cand, m_cur, K, scale_mode, cfg.group_size)
        pay_d, _ = encode_srd_fast(
            w_in,
            tp_i8,
            blk_s,
            dmode=cfg.dmode,
            preset=preset,
            lut_cache=lut,
            lib=lib,
            device=device,
            batch_blocks=cfg.batch_blocks,
            return_device=True,
        )
        pay_nk_d = pay_d.reshape(m_cur, K32, 4)
        q_i8_d = decode_srd_gpu(pay_nk_d, tp_biased_d, cfg.dmode, lib=lib).reshape(m_cur, K)
        w_hat_d = dequantize_scaled_codes(
            q_i8_d, scales_cand, scale_mode, cfg.group_size, s_in=None, dtype=torch.float32
        )
        pay_np = pay_nk_d.cpu().numpy().view(np.uint32).reshape(m_cur, K32, 4).copy()
        return pay_np, q_i8_d.cpu(), w_hat_d.cpu()

    if cfg.scale_grid is None:
        pay_np, q_cpu, w_hat_cpu = _run_once(scales_base, W_f32)
        scales_best = scales_base
    elif cfg.scale_grid_sample_rows is not None and M > int(cfg.scale_grid_sample_rows):
        # Lightweight deterministic strided-row global multiplier selection.
        sample_n = int(cfg.scale_grid_sample_rows)
        row_idx = np.linspace(0, M - 1, sample_n, dtype=np.int64)
        idx_t = torch.from_numpy(row_idx)
        w_sub = W_f32.index_select(0, idx_t).contiguous()
        w_sub64 = w_sub.to(dtype=torch.float64)
        s_sub_base = scales_base if scale_mode == "fixed" else scales_base.index_select(0, idx_t).contiguous()

        best_mult = float(cfg.scale_grid[0])
        best_err = float("inf")
        for mult in cfg.scale_grid:
            s_cand = _cast_scale_dtype(s_sub_base.to(dtype=torch.float32) * float(mult), cfg.scale_dtype)
            _, _, wh_sub = _run_once(s_cand, w_sub)
            diff = w_sub64 - wh_sub.to(dtype=torch.float64)
            err = fast_sum(diff * diff, dtype=torch.float64) if fast else sum64(diff * diff)
            if err < best_err:
                best_err = err
                best_mult = float(mult)
        scales_best = _cast_scale_dtype(scales_base.to(dtype=torch.float32) * best_mult, cfg.scale_dtype)
        pay_np, q_cpu, w_hat_cpu = _run_once(scales_best, W_f32)
    else:
        # Per-unit (row / group / global) exact grid search via ordered sum64_rows / sum64.
        best_pay: Optional[np.ndarray] = None
        best_q: Optional[torch.Tensor] = None
        best_scales: Optional[torch.Tensor] = None
        best_err_t: Optional[torch.Tensor] = None
        best_err_scalar = float("inf")

        for mult in cfg.scale_grid:
            s_cand = _cast_scale_dtype(scales_base.to(dtype=torch.float32) * float(mult), cfg.scale_dtype)
            p_cand, q_cand, wh_cand = _run_once(s_cand, W_f32)
            diff = W_f64 - wh_cand.to(dtype=torch.float64)
            sq = diff * diff

            if scale_mode == "fixed":
                err_val = fast_sum(sq, dtype=torch.float64) if fast else sum64(sq)
                if err_val < best_err_scalar:
                    best_err_scalar = err_val
                    best_pay = p_cand
                    best_q = q_cand
                    best_scales = s_cand
            elif scale_mode == "per_channel":
                row_err = fast_sum_rows(sq, dtype=torch.float64) if fast else sum64_rows(sq)  # [M]
                if best_err_t is None:
                    best_err_t = row_err.clone()
                    best_pay = p_cand.copy()
                    best_q = q_cand.clone()
                    best_scales = s_cand.clone()
                else:
                    better = row_err < best_err_t
                    if bool(better.any()):
                        b_np = better.numpy()
                        best_err_t = torch.where(better, row_err, best_err_t)
                        best_scales = torch.where(better, s_cand, best_scales)
                        best_q[better] = q_cand[better]
                        best_pay[b_np] = p_cand[b_np]
            elif scale_mode == "per_128":
                G = int(cfg.group_size)
                n_g = K // G
                b_per_g = G // BLOCK_WEIGHTS
                grp_err = fast_sum_rows(sq.reshape(M, n_g, G), dtype=torch.float64) if fast else sum64_rows(sq.reshape(M, n_g, G))  # [M, n_g]
                if best_err_t is None:
                    best_err_t = grp_err.clone()
                    best_pay = p_cand.copy()
                    best_q = q_cand.clone()
                    best_scales = s_cand.clone()
                else:
                    better = grp_err < best_err_t  # [M, n_g]
                    if bool(better.any()):
                        best_err_t = torch.where(better, grp_err, best_err_t)
                        best_scales = torch.where(better, s_cand, best_scales)
                        better_q = better.unsqueeze(-1).expand(M, n_g, G).reshape(M, K)
                        best_q = torch.where(better_q, q_cand, best_q)
                        better_p = better.unsqueeze(-1).expand(M, n_g, b_per_g).reshape(M, K32).numpy()
                        best_pay[better_p] = p_cand[better_p]
            else:
                raise ValueError(f"Unknown scale_mode={scale_mode!r}")

        assert best_pay is not None and best_q is not None and best_scales is not None
        pay_np = best_pay
        q_cpu = best_q
        scales_best = best_scales
        w_hat_cpu = dequantize_scaled_codes(
            q_cpu, scales_best, scale_mode, cfg.group_size, s_in=None, dtype=torch.float32
        )

    if cfg.scale_refit:
        scales_best = refit_scales(
            W_f32, q_cpu, scale_mode, cfg.group_size, cfg.scale_dtype, scales_init=scales_best, math_mode=cfg.math_mode
        )
        w_hat_cpu = dequantize_scaled_codes(
            q_cpu, scales_best, scale_mode, cfg.group_size, s_in=None, dtype=torch.float32
        )

    return pay_np, scales_best, q_cpu, w_hat_cpu


def _quantize_blocks_ldlq_multi_gpu(
    W_work: torch.Tensor,
    L_factor: torch.Tensor,
    tp_i8: np.ndarray,
    cfg: SRDConfig,
    *,
    bands: Sequence[BandSpec],
    band_block_scales: Sequence[Optional[torch.Tensor]],
    dense_scales: Optional[torch.Tensor],
    H_diag: Optional[torch.Tensor] = None,
    active_devices: Sequence[torch.device],
    contexts: Mapping[torch.device, DeviceQuantContext],
) -> Tuple[np.ndarray, torch.Tensor, Optional[np.ndarray], torch.Tensor]:
    """Row-sharded multi-GPU execution of :func:`quantize_blocks_ldlq` (0-ULP bit-exact in exact mode)."""
    N, K = int(W_work.shape[0]), int(W_work.shape[1])
    K32 = K // BLOCK_WEIGHTS
    ranges = _split_rows_by_cost(bands, N, len(active_devices))
    if len(ranges) <= 1:
        ctx0 = contexts[active_devices[0]]
        return quantize_blocks_ldlq(
            W_work,
            L_factor,
            tp_i8,
            cfg,
            bands=bands,
            band_block_scales=band_block_scales,
            dense_scales=dense_scales,
            H_diag=H_diag,
            lut_cache=ctx0.lut_by_k.get(int(FAST_ENCODER_PRESETS[cfg.preset]["k_grid"])),
            lut_by_k=ctx0.lut_by_k,
            tp_biased_d=ctx0.tp_biased_d,
            lib=ctx0.lib,
            device=ctx0.device,
        )

    sweep_dt = math_dtype(cfg.math_mode)
    L_by_dev: Dict[torch.device, torch.Tensor] = {}
    for dev in active_devices[: len(ranges)]:
        if dev not in L_by_dev:
            if L_factor.device == dev and L_factor.dtype == sweep_dt and L_factor.is_contiguous():
                L_by_dev[dev] = L_factor
            else:
                L_by_dev[dev] = L_factor.detach().to(device=dev, dtype=sweep_dt).contiguous()
    # Ensure cross-device copies of L_factor complete before worker threads launch on target GPUs.
    if L_factor.device.type == "cuda":
        torch.cuda.synchronize(L_factor.device)
    for dev in L_by_dev:
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)

    def _run_shard(shard_idx: int) -> Tuple[np.ndarray, torch.Tensor, Optional[np.ndarray], torch.Tensor]:
        r0, r1 = ranges[shard_idx]
        dev = active_devices[shard_idx]
        ctx = contexts[dev]
        sub_bands, sub_scales, sub_dense = _slice_bands_for_range(
            bands, band_block_scales, dense_scales, r0, r1
        )
        with torch.cuda.device(dev):
            return quantize_blocks_ldlq(
                W_work[r0:r1].contiguous(),
                L_by_dev[dev],
                tp_i8,
                cfg,
                bands=sub_bands,
                band_block_scales=sub_scales,
                dense_scales=sub_dense,
                H_diag=H_diag,
                lut_cache=ctx.lut_by_k.get(int(FAST_ENCODER_PRESETS[cfg.preset]["k_grid"])),
                lut_by_k=ctx.lut_by_k,
                tp_biased_d=ctx.tp_biased_d,
                lib=ctx.lib,
                device=dev,
            )

    with ThreadPoolExecutor(max_workers=len(ranges)) as pool:
        results = list(pool.map(_run_shard, range(len(ranges))))

    pay_parts = [r[0] for r in results if r[0].shape[0] > 0]
    q_parts = [r[1] for r in results if r[1].shape[0] > 0]
    dense_parts = [r[2] for r in results if r[2] is not None and r[2].shape[0] > 0]
    wh_parts = [r[3] for r in results]

    srd_pay = np.concatenate(pay_parts, axis=0) if pay_parts else np.zeros((0, K32, 4), dtype=np.uint32)
    srd_q = torch.cat(q_parts, dim=0).contiguous() if q_parts else torch.zeros((0, K), dtype=torch.int8)
    dense_q = np.concatenate(dense_parts, axis=0) if dense_parts else None
    w_hat = torch.cat(wh_parts, dim=0).contiguous()
    return srd_pay, srd_q, dense_q, w_hat


def _refit_per_channel_hessian_multi_gpu(
    W_band: torch.Tensor,
    q_band: torch.Tensor,
    s_init: torch.Tensor,
    H_work: torch.Tensor,
    *,
    group_size: int,
    scale_dtype: str,
    math_mode: str,
    active_devices: Sequence[torch.device],
    H_by_dev: Dict[torch.device, torch.Tensor],
) -> torch.Tensor:
    """Row-sharded multi-GPU ``refit_scales_hessian`` for independent ``per_channel`` rows."""
    M = int(W_band.shape[0])
    num_shards = len(active_devices)
    if num_shards <= 1 or M < max(128, num_shards * 32):
        dev0 = active_devices[0]
        return refit_scales_hessian(
            W_band,
            q_band,
            s_init,
            H_by_dev.get(dev0, H_work),
            scale_mode="per_channel",
            group_size=group_size,
            scale_dtype=scale_dtype,
            device=dev0,
            math_mode=math_mode,
        )

    h_dt = math_dtype(math_mode)
    synced_new_h = False
    for dev in active_devices:
        if dev not in H_by_dev:
            if H_work.device == dev and H_work.dtype == h_dt and H_work.is_contiguous():
                H_by_dev[dev] = H_work
            else:
                H_by_dev[dev] = H_work.detach().to(device=dev, dtype=h_dt).contiguous()
                synced_new_h = True
    if synced_new_h:
        if H_work.device.type == "cuda":
            torch.cuda.synchronize(H_work.device)
        for dev in active_devices:
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)

    edges = np.linspace(0, M, num_shards + 1, dtype=np.int64)
    ranges = [(int(edges[i]), int(edges[i + 1])) for i in range(num_shards) if edges[i] < edges[i + 1]]

    def _run_shard(idx: int) -> torch.Tensor:
        r0, r1 = ranges[idx]
        dev = active_devices[idx]
        with torch.cuda.device(dev):
            return refit_scales_hessian(
                W_band[r0:r1].contiguous(),
                q_band[r0:r1].contiguous(),
                s_init[r0:r1].contiguous(),
                H_by_dev[dev],
                scale_mode="per_channel",
                group_size=group_size,
                scale_dtype=scale_dtype,
                device=dev,
                math_mode=math_mode,
            )

    with ThreadPoolExecutor(max_workers=len(ranges)) as pool:
        parts = list(pool.map(_run_shard, range(len(ranges))))
    return torch.cat(parts, dim=0).contiguous()


def _encode_rtn_slice_multi_gpu(
    W_slice: torch.Tensor,
    tp_i8: np.ndarray,
    cfg: SRDConfig,
    *,
    preset: str,
    scale_mode: str,
    active_devices: Sequence[torch.device],
    contexts: Mapping[torch.device, DeviceQuantContext],
) -> Tuple[np.ndarray, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Row-sharded multi-GPU RTN encode for row-independent modes (0-ULP bit-exact)."""
    M = int(W_slice.shape[0])
    can_split = (
        len(active_devices) > 1
        and M >= max(128, len(active_devices) * 32)
        and scale_mode != "fixed"
        and cfg.scale_grid_sample_rows is None
    )
    if not can_split:
        ctx0 = contexts[active_devices[0]]
        return _encode_rtn_slice(
            W_slice,
            tp_i8,
            cfg,
            preset=preset,
            scale_mode=scale_mode,
            lut_by_k=ctx0.lut_by_k,
            tp_biased_d=ctx0.tp_biased_d,
            lib=ctx0.lib,
            device=ctx0.device,
        )

    num_shards = len(active_devices)
    edges = np.linspace(0, M, num_shards + 1, dtype=np.int64)
    ranges = [(int(edges[i]), int(edges[i + 1])) for i in range(num_shards) if edges[i] < edges[i + 1]]

    def _run_shard(idx: int) -> Tuple[np.ndarray, torch.Tensor, torch.Tensor, torch.Tensor]:
        r0, r1 = ranges[idx]
        dev = active_devices[idx]
        ctx = contexts[dev]
        with torch.cuda.device(dev):
            return _encode_rtn_slice(
                W_slice[r0:r1].contiguous(),
                tp_i8,
                cfg,
                preset=preset,
                scale_mode=scale_mode,
                lut_by_k=ctx.lut_by_k,
                tp_biased_d=ctx.tp_biased_d,
                lib=ctx.lib,
                device=dev,
            )

    with ThreadPoolExecutor(max_workers=len(ranges)) as pool:
        parts = list(pool.map(_run_shard, range(len(ranges))))

    pay = np.concatenate([p[0] for p in parts], axis=0)
    scales = torch.cat([p[1] for p in parts], dim=0).contiguous()
    q_cpu = torch.cat([p[2] for p in parts], dim=0).contiguous()
    wh_cpu = torch.cat([p[3] for p in parts], dim=0).contiguous()
    return pay, scales, q_cpu, wh_cpu


def _eval_output_error(
    W_orig_f64: torch.Tensor,
    w_hat: torch.Tensor,
    *,
    act_sample: Optional[torch.Tensor] = None,
    hessian: Optional[torch.Tensor] = None,
    device: Optional[torch.device] = None,
    math_mode: str = "exact",
) -> float:
    if hessian is not None:
        return hessian_weighted_error(W_orig_f64, w_hat, hessian, device=device, math_mode=math_mode)
    assert act_sample is not None
    fast = is_fast_math(math_mode)
    use_gpu = device is not None and device.type == "cuda" and (fast or ordered_gemm_hip.is_available(device))
    dev = device if use_gpu else torch.device("cpu")
    if fast:
        dt = math_dtype(math_mode)
        x_t = act_sample.detach().to(device=dev, dtype=dt).reshape(-1, int(W_orig_f64.shape[1]))
        diff = W_orig_f64.to(device=dev, dtype=dt) - w_hat.detach().to(device=dev, dtype=dt)
        y_err = fast_mm(x_t, diff.transpose(0, 1))
        return float(fast_sum(y_err * y_err, dtype=torch.float64))
    x64 = act_sample.detach().to(device=dev, dtype=torch.float64).reshape(-1, int(W_orig_f64.shape[1])).contiguous()
    diff = (
        W_orig_f64.to(device=dev, dtype=torch.float64) - w_hat.detach().to(device=dev, dtype=torch.float64)
    ).contiguous()
    y_err = mm64(x64, diff.transpose(0, 1).contiguous())
    return float(sum64(y_err * y_err))


def _compute_srd4b_whitening(
    W_cpu_f32: torch.Tensor,
    cfg: SRDConfig,
    *,
    act_sample: Optional[torch.Tensor],
    act_mean: Optional[torch.Tensor],
    act_std: Optional[torch.Tensor],
    layer_name: str,
    had_k: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Compute §2 Mean-sub + clamped ``sqrt(sigma)`` whitening for SRD-4b (W4A8).

    Returns ``(act_mu_f32, sigma_f32, d64, mean_bias_f32, su_whitened_t)`` where
    ``su_whitened_t`` is fused ``sign_u / d`` in ``cfg.scale_dtype`` when ``had_k > 1``
    (else ``None``). All reductions strictly use ordered FP64 ``sum64_rows`` / ``mv64``.
    """
    N, K = int(W_cpu_f32.shape[0]), int(W_cpu_f32.shape[1])
    if act_mean is not None and act_std is not None:
        mu64 = act_mean.detach().to(device="cpu", dtype=torch.float64).reshape(K)
        sigma64 = act_std.detach().to(device="cpu", dtype=torch.float64).reshape(K).clamp_min(0.0)
    elif act_sample is not None:
        x64 = act_sample.detach().to(device="cpu", dtype=torch.float64).reshape(-1, K)
        m_rows = int(x64.shape[0])
        if m_rows <= 0:
            raise ValueError("act_sample must contain at least 1 row for use_act_whitening")
        xt = x64.transpose(0, 1).contiguous()
        mu64 = sum64_rows(xt) / float(m_rows)
        xc_t = (xt - mu64[:, None]).contiguous()
        var64 = (sum64_rows(xc_t * xc_t) / float(m_rows)).clamp_min(0.0)
        sigma64 = torch.sqrt(var64)
    else:
        raise ValueError(
            "use_act_whitening=True requires either act_sample or both (act_mean, act_std)"
        )

    min_floor = float(cfg.act_whitening_min_sigma_floor)
    clamp_ratio = float(cfg.act_whitening_clamp_ratio)
    sigma_med = max(float(torch.median(sigma64).item()), min_floor)
    sigma_floor = max(clamp_ratio * sigma_med, min_floor)
    d64 = torch.sqrt(sigma64.clamp_min(sigma_floor) / sigma_med)

    act_mu_f32 = mu64.to(dtype=torch.float32)
    sigma_f32 = sigma64.to(dtype=torch.float32)
    W64 = W_cpu_f32.to(dtype=torch.float64)
    mean_bias_f32 = mv64(W64, act_mu_f32.to(dtype=torch.float64)).to(dtype=torch.float32)

    su_whitened_t: Optional[torch.Tensor] = None
    if had_k > 1:
        sign_u = make_sign_vector(K, cfg.hadamard_seed, f"{layer_name}:su").to(dtype=torch.float64)
        su_raw = sign_u / d64
        if cfg.scale_dtype == "fp16":
            su_whitened_t = su_raw.clamp(-65504.0, 65504.0).to(dtype=torch.float16)
        else:
            su_whitened_t = su_raw.to(dtype=torch.float32)

    return act_mu_f32, sigma_f32, d64, mean_bias_f32, su_whitened_t


def _quantize_core(
    W_cpu_f32: torch.Tensor,
    tp_i8: np.ndarray,
    cfg: SRDConfig,
    *,
    s_in_t: Optional[torch.Tensor],
    act_rms: Optional[torch.Tensor],
    hessian: Optional[torch.Tensor],
    row_sensitivity: Optional[torch.Tensor],
    layer_name: str,
    lut_by_k: Dict[int, Dict[str, Any]],
    tp_biased_d: torch.Tensor,
    lib: Optional[ctypes.CDLL],
    device: torch.device,
    precomputed_ldl: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ldl_cache: Optional[Dict[Any, Tuple[torch.Tensor, torch.Tensor]]] = None,
    worker_devices: Optional[Sequence[torch.device]] = None,
    device_contexts: Optional[Mapping[torch.device, DeviceQuantContext]] = None,
    act_mu_t: Optional[torch.Tensor] = None,
    mean_bias_t: Optional[torch.Tensor] = None,
    su_override_t: Optional[torch.Tensor] = None,
) -> QuantizedSRDWeight:
    N, K = int(W_cpu_f32.shape[0]), int(W_cpu_f32.shape[1])
    K32 = K // BLOCK_WEIGHTS
    fast_math = is_fast_math(cfg.math_mode)
    use_gpu_math = device.type == "cuda" and (fast_math or ordered_gemm_hip.is_available(device))

    active_workers: List[torch.device] = []
    if worker_devices is not None and len(worker_devices) > 1 and all(d.type == "cuda" for d in worker_devices):
        active_workers = list(worker_devices)
    use_multi_gpu = len(active_workers) > 1 and device_contexts is not None and all(
        d in device_contexts for d in active_workers
    )

    if s_in_t is not None:
        W_bal = W_cpu_f32 * s_in_t.reshape(1, K)
    else:
        W_bal = W_cpu_f32

    # Resolve Hadamard sizes from the 7 allowed active pairs:
    # (128,128), (128,64), (128,32), (128,16), (64,64), (64,32), (64,16).
    if cfg.use_hadamard:
        had_k, had_n = resolve_hadamard_pair(K, N, cfg.hadamard_k, cfg.hadamard_n)
    else:
        had_k, had_n = 1, 1

    # Phase 3: optional N-direction banding plan (built BEFORE Hadamard so H_{had_n}
    # acts inside sensitivity-sorted had_n-row groups aligned to band boundaries).
    # Grouping unit is a * h (integer h >= 1) with lower bound a = had_n (or 16 if unrotated).
    plan: Optional[NBandPlan] = None
    if cfg.use_n_banding:
        band_align = resolve_n_band_align(had_n, cfg.n_band_align, group_mult=cfg.n_band_group_mult)
        if row_sensitivity is not None and not is_degenerate_sensitivity(row_sensitivity):
            if str(cfg.n_band_sensitivity_mode) == "yaqa_loss":
                sens = compute_yaqa_row_score(
                    row_sensitivity,
                    W_cpu_f32,
                    hessian=hessian,
                    act_rms=act_rms,
                    device=device if use_gpu_math else None,
                    math_mode=cfg.math_mode,
                )
            else:
                sens = row_sensitivity
        else:
            sens = compute_proxy_row_sensitivity(W_cpu_f32, act_rms=act_rms, math_mode=cfg.math_mode)
        outlier_score = (
            compute_row_outlier_score(W_bal, metric=cfg.n_band_outlier_metric, math_mode=cfg.math_mode)
            if (cfg.n_band_dense_outlier_frac > 0.0 and cfg.n_band_dense_top_frac > 0.0)
            else None
        )
        plan = build_n_bands(
            sens,
            cfg.n_band_ratios,
            align=band_align,
            presets=cfg.n_band_presets,
            scale_modes=cfg.n_band_scale_modes,
            dense_top_frac=cfg.n_band_dense_top_frac,
            band_widths=cfg.n_band_widths,
            outlier_score=outlier_score,
            dense_outlier_frac=cfg.n_band_dense_outlier_frac,
            srd_row_order=cfg.n_band_srd_row_order,
        )
        W_perm = W_bal if plan.is_identity_perm else W_bal[plan.row_perm].contiguous()
        bands: Sequence[BandSpec] = plan.bands
    else:
        W_perm = W_bal
        bands = (BandSpec(0, N, preset=cfg.preset, scale_mode=cfg.scale_mode, is_dense_int8=False),)

    # Phase 1: Hadamard + optional RMS-folded su/sv rotation in (possibly permuted) row order.
    su_t: Optional[torch.Tensor] = None
    sv_t: Optional[torch.Tensor] = None
    W_work = W_perm
    if cfg.use_hadamard:
        sign_u = make_sign_vector(K, cfg.hadamard_seed, f"{layer_name}:su") if had_k > 1 else None
        sign_v = make_sign_vector(N, cfg.hadamard_seed, f"{layer_name}:sv") if had_n > 1 else None
        if su_override_t is not None and had_k > 1:
            su_t = su_override_t
            if had_n > 1 and sign_v is not None:
                # Compute sv against post-whitening weight magnitude (W_perm / |su_t| == W_perm * d_eff).
                w_for_sv = W_perm / su_t.detach().to(dtype=torch.float32).abs().clamp_min(1e-12).reshape(1, K)
                _, sv_t = compute_rotation_scales(
                    w_for_sv,
                    None,
                    sign_v,
                    1,
                    had_n,
                    use_rms_scale=cfg.hadamard_rms_scale,
                    scale_dtype=cfg.scale_dtype,
                    device=device if use_gpu_math else None,
                    math_mode=cfg.math_mode,
                )
        else:
            su_t, sv_t = compute_rotation_scales(
                W_perm,
                sign_u,
                sign_v,
                had_k,
                had_n,
                use_rms_scale=cfg.hadamard_rms_scale,
                scale_dtype=cfg.scale_dtype,
                device=device if use_gpu_math else None,
                math_mode=cfg.math_mode,
            )
        W_work = rotate_weight(
            W_perm, su_t, sv_t, had_k, had_n, device=device if use_gpu_math else None, math_mode=cfg.math_mode
        )

    dense_rows = sum(b.num_rows for b in bands if b.is_dense_int8)
    srd_bands = [b for b in bands if not b.is_dense_int8]
    het_scale_modes = len({b.scale_mode for b in srd_bands}) > 1

    dense_q_np: Optional[np.ndarray] = None
    dense_scales_np: Optional[np.ndarray] = None
    srd_pay_np: np.ndarray
    srd_scales_list: List[torch.Tensor] = []
    w_hat_work = torch.zeros((N, K), dtype=torch.float32)

    if cfg.use_ldlq and (hessian is not None or precomputed_ldl is not None):
        # Phase 2: 32-column block LDLQ (supports both unbanded & N-banded + Dense INT8).
        L_factor: torch.Tensor
        H_work: torch.Tensor
        d_diag: Optional[torch.Tensor] = None
        owns_ldl = False

        if precomputed_ldl is not None:
            if len(precomputed_ldl) >= 3:
                L_factor, H_work, d_diag = precomputed_ldl[0], precomputed_ldl[1], precomputed_ldl[2]
            else:
                L_factor, H_work = precomputed_ldl[0], precomputed_ldl[1]
        else:
            assert hessian is not None
            cache_key = (
                _ldl_cache_key(
                    hessian,
                    s_in_t,
                    su_t,
                    had_k,
                    cfg.ldlq_block_size,
                    cfg.ldlq_damp,
                    cfg.ldlq_gpu_cholesky,
                    cfg.math_mode,
                )
                if ldl_cache is not None
                else None
            )
            if ldl_cache is not None and cache_key in ldl_cache:
                cached_ldl = ldl_cache[cache_key]
                if len(cached_ldl) >= 3:
                    L_factor, H_work, d_diag = cached_ldl[0], cached_ldl[1], cached_ldl[2]
                else:
                    L_factor, H_work = cached_ldl[0], cached_ldl[1]
            else:
                h_dev = device if use_gpu_math else torch.device("cpu")
                h_dt = math_dtype(cfg.math_mode)
                H_bal = hessian.detach().to(device=h_dev, dtype=h_dt).contiguous()
                if s_in_t is not None:
                    inv_sin = (1.0 / s_in_t.detach().to(device=h_dev, dtype=h_dt)).reshape(K)
                    H_bal = (H_bal * inv_sin.reshape(K, 1)) * inv_sin.reshape(1, K)
                H_rot = rotate_hessian(
                    H_bal, su_t, had_k, device=h_dev, return_device=use_gpu_math, math_mode=cfg.math_mode
                )
                del H_bal
                L_factor, H_work, d_diag = block_ldl(
                    H_rot,
                    block_size=cfg.ldlq_block_size,
                    damp=cfg.ldlq_damp,
                    device=h_dev,
                    gpu_cholesky=cfg.ldlq_gpu_cholesky,
                    return_device=use_gpu_math,
                    math_mode=cfg.math_mode,
                    return_d_diag=True,
                )
                del H_rot
                if ldl_cache is not None and cache_key is not None:
                    # Keep cache bounded to avoid holding multiple large [K, K] factor pairs.
                    while len(ldl_cache) >= 2:
                        ldl_cache.pop(next(iter(ldl_cache)))
                    if K <= 8192:
                        ldl_cache[cache_key] = (L_factor, H_work, d_diag)
                    else:
                        # Avoid pinning >3.3 GB per entry in RAM/VRAM for huge K (e.g. 17408..20480).
                        owns_ldl = True
                else:
                    owns_ldl = True

        h_diag_for_ldlq: Optional[torch.Tensor] = None
        if cfg.ldlq_intra_block_hessian_weight:
            h_diag_for_ldlq = d_diag if d_diag is not None else torch.diag(H_work)
        need_h_work_later = bool(cfg.scale_refit or cfg.ldlq_scale_grid is not None)
        if owns_ldl and not need_h_work_later:
            del H_work
            H_work = None  # type: ignore[assignment]

        dense_scales_t: Optional[torch.Tensor] = None
        if dense_rows > 0:
            dense_scales_t = compute_dense_int8_scales(W_work[:dense_rows], scale_dtype=cfg.scale_dtype)
            dense_scales_np = dense_scales_t.numpy().copy()

        band_scales_init: List[Optional[torch.Tensor]] = []
        band_block_scales: List[Optional[torch.Tensor]] = []
        for b in bands:
            if b.is_dense_int8:
                band_scales_init.append(None)
                band_block_scales.append(None)
            else:
                s_b = _compute_scales_for_mode(
                    W_work[b.start : b.end],
                    b.scale_mode,
                    cfg.group_size,
                    cfg.resolved_base_scale(),
                    cfg.scale_dtype,
                    math_mode=cfg.math_mode,
                )
                blk_s = expand_scales_to_blocks(
                    s_b, b.num_rows, K, b.scale_mode, cfg.group_size
                ).reshape(b.num_rows, K32)
                band_scales_init.append(s_b)
                band_block_scales.append(blk_s)

        # PoC 2A: Optional strided-row pre-scale grid search for LDLQ.
        total_srd_rows = N - dense_rows
        if cfg.ldlq_scale_grid is not None and total_srd_rows > 0:
            n_sample = min(total_srd_rows, int(cfg.ldlq_scale_grid_sample_rows))
            sample_rel = np.unique(np.linspace(0, total_srd_rows - 1, n_sample, dtype=np.int64))
            sample_global = sample_rel + dense_rows

            sub_w_parts: List[torch.Tensor] = []
            sub_bands: List[BandSpec] = []
            sub_scales_base: List[torch.Tensor] = []
            cur_row = 0
            for b, s_b in zip(bands, band_scales_init):
                if b.is_dense_int8 or b.num_rows <= 0:
                    continue
                assert s_b is not None
                mask = (sample_global >= b.start) & (sample_global < b.end)
                if not bool(mask.any()):
                    continue
                loc = torch.from_numpy(sample_global[mask] - b.start).to(dtype=torch.long)
                sub_w_parts.append(W_work[b.start : b.end].index_select(0, loc))
                sub_scales_base.append(s_b if b.scale_mode == "fixed" else s_b.index_select(0, loc))
                m_sub = int(loc.numel())
                sub_bands.append(
                    BandSpec(
                        start=cur_row,
                        end=cur_row + m_sub,
                        preset=b.preset,
                        scale_mode=b.scale_mode,
                        is_dense_int8=False,
                    )
                )
                cur_row += m_sub

            if sub_w_parts:
                W_sub = torch.cat(sub_w_parts, dim=0).contiguous()
                best_mult = float(cfg.ldlq_scale_grid[0])
                best_err = float("inf")
                for mult in cfg.ldlq_scale_grid:
                    m_val = float(mult)
                    cand_blk_scales: List[Optional[torch.Tensor]] = []
                    for sb, s_base in zip(sub_bands, sub_scales_base):
                        s_cand = (
                            s_base
                            if m_val == 1.0
                            else _cast_scale_dtype(s_base.to(dtype=torch.float32) * m_val, cfg.scale_dtype)
                        )
                        cand_blk_scales.append(
                            expand_scales_to_blocks(
                                s_cand, sb.num_rows, K, sb.scale_mode, cfg.group_size
                            ).reshape(sb.num_rows, K32)
                        )
                    _, _, _, wh_sub = quantize_blocks_ldlq(
                        W_sub,
                        L_factor,
                        tp_i8,
                        cfg,
                        bands=sub_bands,
                        band_block_scales=cand_blk_scales,
                        dense_scales=None,
                        H_diag=h_diag_for_ldlq,
                        lut_cache=lut_by_k.get(int(FAST_ENCODER_PRESETS[cfg.preset]["k_grid"])),
                        lut_by_k=lut_by_k,
                        tp_biased_d=tp_biased_d,
                        lib=lib,
                        device=device,
                    )
                    err = hessian_weighted_error(
                        W_sub,
                        wh_sub,
                        H_work,
                        device=device if use_gpu_math else None,
                        math_mode=cfg.math_mode,
                    )
                    if err < best_err:
                        best_err = err
                        best_mult = m_val

                if best_mult != 1.0:
                    for idx_b, (b, s_b) in enumerate(zip(bands, band_scales_init)):
                        if b.is_dense_int8 or s_b is None:
                            continue
                        s_scaled = _cast_scale_dtype(
                            s_b.to(dtype=torch.float32) * best_mult, cfg.scale_dtype
                        )
                        band_scales_init[idx_b] = s_scaled
                        band_block_scales[idx_b] = expand_scales_to_blocks(
                            s_scaled, b.num_rows, K, b.scale_mode, cfg.group_size
                        ).reshape(b.num_rows, K32)

        if use_multi_gpu:
            assert device_contexts is not None
            srd_pay_np, srd_q_i8, dense_q_np, w_hat_work = _quantize_blocks_ldlq_multi_gpu(
                W_work,
                L_factor,
                tp_i8,
                cfg,
                bands=bands,
                band_block_scales=band_block_scales,
                dense_scales=dense_scales_t,
                H_diag=h_diag_for_ldlq,
                active_devices=active_workers,
                contexts=device_contexts,
            )
        else:
            srd_pay_np, srd_q_i8, dense_q_np, w_hat_work = quantize_blocks_ldlq(
                W_work,
                L_factor,
                tp_i8,
                cfg,
                bands=bands,
                band_block_scales=band_block_scales,
                dense_scales=dense_scales_t,
                H_diag=h_diag_for_ldlq,
                lut_cache=lut_by_k.get(int(FAST_ENCODER_PRESETS[cfg.preset]["k_grid"])),
                lut_by_k=lut_by_k,
                tp_biased_d=tp_biased_d,
                lib=lib,
                device=device,
            )
        if owns_ldl:
            del L_factor

        # Optional post-LDLQ Hessian-weighted scale_refit (with strict non-degradation guard).
        H_by_dev: Dict[torch.device, torch.Tensor] = {}
        for b, s_init in zip(bands, band_scales_init):
            if b.is_dense_int8:
                continue
            assert s_init is not None
            rd_s = b.start - dense_rows
            rd_e = b.end - dense_rows
            if cfg.scale_refit:
                if use_multi_gpu and use_gpu_math and b.scale_mode == "per_channel":
                    s_refit = _refit_per_channel_hessian_multi_gpu(
                        W_work[b.start : b.end],
                        srd_q_i8[rd_s:rd_e],
                        s_init,
                        H_work,
                        group_size=cfg.group_size,
                        scale_dtype=cfg.scale_dtype,
                        math_mode=cfg.math_mode,
                        active_devices=active_workers,
                        H_by_dev=H_by_dev,
                    )
                else:
                    s_refit = refit_scales_hessian(
                        W_work[b.start : b.end],
                        srd_q_i8[rd_s:rd_e],
                        s_init,
                        H_work,
                        scale_mode=b.scale_mode,
                        group_size=cfg.group_size,
                        scale_dtype=cfg.scale_dtype,
                        device=device if use_gpu_math else None,
                        math_mode=cfg.math_mode,
                    )
                srd_scales_list.append(s_refit)
                w_hat_work[b.start : b.end] = dequantize_scaled_codes(
                    srd_q_i8[rd_s:rd_e], s_refit, b.scale_mode, cfg.group_size, s_in=None, dtype=torch.float32
                )
            else:
                srd_scales_list.append(s_init)
        H_by_dev.clear()
        if owns_ldl and H_work is not None:
            del H_work
    else:
        # RTN path (single slice or per-band slices).
        srd_pay_parts: List[np.ndarray] = []
        for b in bands:
            if b.num_rows <= 0:
                continue
            if b.is_dense_int8:
                dq, ds, dwh = quantize_dense_int8_rows(W_work[b.start : b.end], scale_dtype=cfg.scale_dtype)
                dense_q_np = dq
                dense_scales_np = ds
                w_hat_work[b.start : b.end] = dwh
            else:
                if use_multi_gpu:
                    assert device_contexts is not None
                    p_b, s_b, _q_b, wh_b = _encode_rtn_slice_multi_gpu(
                        W_work[b.start : b.end],
                        tp_i8,
                        cfg,
                        preset=b.preset,
                        scale_mode=b.scale_mode,
                        active_devices=active_workers,
                        contexts=device_contexts,
                    )
                else:
                    p_b, s_b, _q_b, wh_b = _encode_rtn_slice(
                        W_work[b.start : b.end],
                        tp_i8,
                        cfg,
                        preset=b.preset,
                        scale_mode=b.scale_mode,
                        lut_by_k=lut_by_k,
                        tp_biased_d=tp_biased_d,
                        lib=lib,
                        device=device,
                    )
                srd_pay_parts.append(p_b)
                srd_scales_list.append(s_b)
                w_hat_work[b.start : b.end] = wh_b
        srd_pay_np = (
            np.concatenate(srd_pay_parts, axis=0)
            if srd_pay_parts
            else np.zeros((0, K32, 4), dtype=np.uint32)
        )

    # Assemble packed scales & optional band metadata.
    out_row_perm: Optional[np.ndarray] = None
    out_inv_row_perm: Optional[np.ndarray] = None
    out_band_meta: Optional[List[Dict[str, Any]]] = None
    out_band_scales: Optional[List[np.ndarray]] = None

    if not het_scale_modes and len(srd_scales_list) > 0:
        primary_scale_mode = srd_bands[0].scale_mode
        if primary_scale_mode == "fixed":
            unified_scales_t = srd_scales_list[0].reshape(1)
        else:
            unified_scales_t = torch.cat(srd_scales_list, dim=0)
    elif len(srd_scales_list) == 0:
        primary_scale_mode = cfg.scale_mode
        unified_scales_t = torch.zeros((0,), dtype=torch.float16 if cfg.scale_dtype == "fp16" else torch.float32)
    else:
        primary_scale_mode = srd_bands[0].scale_mode
        unified_scales_t = srd_scales_list[0]

    # Runtime row permutation is required whenever a non-identity permutation couples rows
    # through dense rows, heterogeneous scales, or N-side group Hadamard (had_n > 1).
    needs_runtime_perm = (
        plan is not None and (not plan.is_identity_perm) and (plan.needs_runtime_perm or had_n > 1)
    )
    if plan is not None:
        out_band_meta = [
            {
                "start": int(b.start),
                "end": int(b.end),
                "preset": str(b.preset),
                "scale_mode": str(b.scale_mode),
                "is_dense_int8": bool(b.is_dense_int8),
            }
            for b in bands
        ]
        if het_scale_modes:
            out_band_scales = [s.cpu().numpy().copy() for s in srd_scales_list]

    if plan is not None and not needs_runtime_perm and primary_scale_mode != "fixed":
        if not plan.is_identity_perm:
            # Zero-permutation packed storage: unpermute payloads and scales back to original row order!
            pay_orig = np.empty_like(srd_pay_np)
            pay_orig[plan.row_perm] = srd_pay_np
            srd_pay_np = pay_orig
            scales_orig = torch.empty_like(unified_scales_t)
            scales_orig[plan.row_perm] = unified_scales_t
            unified_scales_t = scales_orig
    elif plan is not None and needs_runtime_perm:
        out_row_perm = plan.row_perm.copy()
        out_inv_row_perm = plan.inv_row_perm.copy()

    # Unrotate FIRST (in permuted order), THEN unpermute rows back to original weight domain.
    if cfg.use_hadamard and (had_k > 1 or had_n > 1):
        w_hat_perm = unrotate_weight(
            w_hat_work, su_t, sv_t, had_k, had_n, device=device if use_gpu_math else None, math_mode=cfg.math_mode
        )
    else:
        w_hat_perm = w_hat_work

    if plan is not None and not plan.is_identity_perm:
        w_hat_bal = torch.empty_like(w_hat_perm)
        w_hat_bal[plan.row_perm] = w_hat_perm
    else:
        w_hat_bal = w_hat_perm

    if s_in_t is not None:
        w_hat_cpu = (w_hat_bal / s_in_t.reshape(1, K)).contiguous()
    else:
        w_hat_cpu = w_hat_bal.contiguous()

    mse_val = layer_mse(W_cpu_f32, w_hat_cpu)
    nmse_val = layer_nmse(W_cpu_f32, w_hat_cpu)
    sqnr_val = sqnr_db(W_cpu_f32, w_hat_cpu)

    return QuantizedSRDWeight(
        payloads=srd_pay_np.copy(),
        scales=unified_scales_t.cpu().numpy().copy(),
        s_in=s_in_t.cpu().numpy().copy() if s_in_t is not None else None,
        scale_mode=primary_scale_mode,
        group_size=cfg.group_size,
        dmode=cfg.dmode,
        w_hat=w_hat_cpu,
        mse=mse_val,
        nmse=nmse_val,
        sqnr_db=sqnr_val,
        su=su_t.cpu().numpy().copy() if su_t is not None else None,
        sv=sv_t.cpu().numpy().copy() if sv_t is not None else None,
        had_k=had_k,
        had_n=had_n,
        row_perm=out_row_perm,
        inv_row_perm=out_inv_row_perm,
        dense_q_i8=dense_q_np,
        dense_scales=dense_scales_np,
        band_meta=out_band_meta,
        band_scales=out_band_scales,
        band_align=int(plan.align) if plan is not None else None,
        act_mu=act_mu_t.cpu().numpy().copy() if act_mu_t is not None else None,
        mean_bias=mean_bias_t.cpu().numpy().copy() if mean_bias_t is not None else None,
    )


def quantize_linear_weight(
    W: torch.Tensor,
    tp_i8: np.ndarray,
    cfg: SRDConfig,
    *,
    act_rms: Optional[torch.Tensor] = None,
    act_sample: Optional[torch.Tensor] = None,
    act_mean: Optional[torch.Tensor] = None,
    act_std: Optional[torch.Tensor] = None,
    hessian: Optional[torch.Tensor] = None,
    hessian_is_centered: bool = False,
    row_sensitivity: Optional[torch.Tensor] = None,
    layer_name: str = "",
    lut_cache: Optional[Dict[str, Any]] = None,
    tp_biased_d: Optional[torch.Tensor] = None,
    lib: Optional[ctypes.CDLL] = None,
    precomputed_ldl: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ldl_cache: Optional[Dict[Any, Tuple[torch.Tensor, torch.Tensor]]] = None,
    worker_devices: Optional[Sequence[str | torch.device]] = None,
    device_contexts: Optional[Mapping[torch.device, DeviceQuantContext]] = None,
) -> QuantizedSRDWeight:
    """Quantize a ``[N, K]`` linear weight matrix with SRD.

    When ``worker_devices`` contains multiple CUDA/HIP devices (e.g.
    ``["cuda:0", "cuda:1"]``), output rows ``[0, N)`` are partitioned by
    estimated encoding work across GPUs and executed concurrently. In default
    ``math_mode="exact"``, row-sharded multi-GPU output is 0-ULP bit-identical
    to single-GPU execution.
    """
    if W.ndim != 2:
        raise ValueError(f"Expected 2D weight matrix, got shape {tuple(W.shape)}")
    N, K = int(W.shape[0]), int(W.shape[1])
    if K % BLOCK_WEIGHTS != 0:
        raise ValueError(f"in_features={K} must be divisible by {BLOCK_WEIGHTS}")

    cfg = cfg.resolve_for_layer(layer_name) if layer_name else cfg
    W_cpu_f32 = W.detach().to(device="cpu", dtype=torch.float32).contiguous()

    resolved_workers: Optional[List[torch.device]] = None
    resolved_contexts: Optional[Mapping[torch.device, DeviceQuantContext]] = device_contexts
    if worker_devices is not None and len(worker_devices) > 0:
        resolved_workers = [torch.device(d) for d in worker_devices]
        dev = resolved_workers[0]
        if len(resolved_workers) > 1 and (
            resolved_contexts is None or not all(d in resolved_contexts for d in resolved_workers)
        ):
            resolved_contexts = build_device_quant_contexts(tp_i8, cfg, resolved_workers, lib=lib)
    else:
        dev = torch.device(lut_cache["device"] if lut_cache is not None else cfg.device)

    if resolved_contexts is not None and dev in resolved_contexts:
        ctx0 = resolved_contexts[dev]
        tp_biased_d = ctx0.tp_biased_d
        lut_by_k: Dict[int, Dict[str, Any]] = ctx0.lut_by_k
        if lib is None:
            lib = ctx0.lib
    else:
        if tp_biased_d is None:
            tp_biased_u32 = pack_biased_tp_u32(tp_i8)
            tp_biased_d = torch.from_numpy(tp_biased_u32.view(np.int32)).to(dev).contiguous()

        lut_by_k = {}
        if lut_cache is not None and "k_grid" in lut_cache:
            lut_by_k[int(lut_cache["k_grid"])] = lut_cache

    # Optional §2 activation preprocessing: Mean-sub (mu / mean_bias) + clamped sqrt(sigma) whitening.
    act_mu_t: Optional[torch.Tensor] = None
    mean_bias_t: Optional[torch.Tensor] = None
    su_override_t: Optional[torch.Tensor] = None
    whitening_d_f32: Optional[torch.Tensor] = None
    eff_act_rms = act_rms
    eff_hessian = hessian

    if cfg.use_act_whitening and (act_sample is not None or (act_mean is not None and act_std is not None)):
        had_k_eff = resolve_hadamard_pair(K, N, cfg.hadamard_k, cfg.hadamard_n)[0] if cfg.use_hadamard else 1
        act_mu_t, sigma_f32, d64, mean_bias_t, su_override_t = _compute_srd4b_whitening(
            W_cpu_f32,
            cfg,
            act_sample=act_sample,
            act_mean=act_mean,
            act_std=act_std,
            layer_name=layer_name,
            had_k=had_k_eff,
        )
        if had_k_eff <= 1:
            whitening_d_f32 = d64.to(dtype=torch.float32)
        if eff_act_rms is None:
            eff_act_rms = sigma_f32
        if cfg.use_ldlq and precomputed_ldl is None:
            if eff_hessian is None and act_sample is not None:
                x_centered = (
                    act_sample.detach().to(dtype=torch.float32).reshape(-1, K)
                    - act_mu_t.to(device=act_sample.device, dtype=torch.float32).reshape(1, K)
                )
                eff_hessian = build_input_hessian(x_centered, damp=0.0, device=dev, math_mode=cfg.math_mode)
            elif eff_hessian is not None and not hessian_is_centered:
                h_c = eff_hessian.detach().to(device="cpu", dtype=torch.float64).clone()
                m64 = act_mu_t.to(dtype=torch.float64)
                h_c.addr_(m64, m64, alpha=-1.0)
                eff_hessian = (0.5 * (h_c + h_c.transpose(0, 1))).contiguous()
                del h_c, m64

    # Derive act_rms from act_sample or hessian if not explicitly passed.
    if eff_act_rms is None and act_sample is not None:
        if is_fast_math(cfg.math_mode):
            x_t = act_sample.detach().to(dtype=math_dtype(cfg.math_mode)).reshape(-1, K)
            sq = fast_sum_rows((x_t * x_t).transpose(0, 1), dtype=torch.float64).cpu()
            n_tok = max(1, int(x_t.shape[0]))
        else:
            x64 = act_sample.detach().to(device="cpu", dtype=torch.float64).reshape(-1, K)
            sq = sum64_rows((x64 * x64).transpose(0, 1).contiguous())
            n_tok = max(1, int(x64.shape[0]))
        eff_act_rms = torch.sqrt((sq / float(n_tok)).clamp_min(1e-16)).to(dtype=torch.float32)
    elif eff_act_rms is None and eff_hessian is not None:
        h_diag = torch.diag(eff_hessian.detach().to(device="cpu", dtype=torch.float64)).clamp_min(1e-16)
        eff_act_rms = torch.sqrt(h_diag).to(dtype=torch.float32)

    # Derive input Hessian from act_sample when LDLQ is requested without precomputed Hessian.
    if cfg.use_ldlq and eff_hessian is None and precomputed_ldl is None and act_sample is not None:
        eff_hessian = build_input_hessian(act_sample, damp=0.0, device=dev, math_mode=cfg.math_mode)

    # Phase 1: s_in output-error-based auto-alpha selection (always includes alpha=0.0).
    if cfg.use_s_in and cfg.s_in_auto_alpha and (act_sample is not None or eff_hessian is not None):
        W_f64 = W_cpu_f32.to(dtype=torch.float64)
        # Ensure 0.0 is always evaluated first so ties prefer no-op s_in.
        candidates = tuple(dict.fromkeys((0.0, *cfg.s_in_alpha_candidates)))
        eval_H = eff_hessian
        eval_X = act_sample if eval_H is None else None
        if eval_X is not None and int(eval_X.reshape(-1, K).shape[0]) > 512:
            # Deterministic strided token subsample for fast auto-alpha evaluation.
            x_flat = eval_X.reshape(-1, K)
            t_idx = torch.from_numpy(np.linspace(0, int(x_flat.shape[0]) - 1, 512, dtype=np.int64))
            eval_X = x_flat.index_select(0, t_idx).contiguous()
        if eval_X is not None and act_mu_t is not None:
            eval_X = eval_X.to(dtype=torch.float32) - act_mu_t.to(device=eval_X.device, dtype=torch.float32).reshape(1, K)

        best_q: Optional[QuantizedSRDWeight] = None
        best_err = float("inf")
        for alpha in candidates:
            s_in_cand = (
                None
                if alpha == 0.0
                else compute_s_in(
                    W_cpu_f32,
                    act_rms=eff_act_rms,
                    alpha=float(alpha),
                    clip_min=cfg.s_in_clip_min,
                    clip_max=cfg.s_in_clip_max,
                    math_mode=cfg.math_mode,
                )
            )
            if whitening_d_f32 is not None:
                s_in_cand = whitening_d_f32 if s_in_cand is None else (s_in_cand * whitening_d_f32)
            q_cand = _quantize_core(
                W_cpu_f32,
                tp_i8,
                cfg,
                s_in_t=s_in_cand,
                act_rms=eff_act_rms,
                hessian=eff_hessian,
                row_sensitivity=row_sensitivity,
                layer_name=layer_name,
                lut_by_k=lut_by_k,
                tp_biased_d=tp_biased_d,
                lib=lib,
                device=dev,
                precomputed_ldl=precomputed_ldl if (alpha == 0.0 and whitening_d_f32 is None) else None,
                ldl_cache=ldl_cache,
                worker_devices=resolved_workers,
                device_contexts=resolved_contexts,
                act_mu_t=act_mu_t,
                mean_bias_t=mean_bias_t,
                su_override_t=su_override_t,
            )
            err = _eval_output_error(
                W_f64, q_cand.w_hat, act_sample=eval_X, hessian=eval_H, device=dev, math_mode=cfg.math_mode
            )
            if err < best_err:
                best_err = err
                best_q = q_cand
        assert best_q is not None
        return best_q

    s_in_t: Optional[torch.Tensor] = None
    if cfg.use_s_in:
        s_in_t = compute_s_in(
            W_cpu_f32,
            act_rms=eff_act_rms,
            alpha=cfg.act_scale_alpha,
            clip_min=cfg.s_in_clip_min,
            clip_max=cfg.s_in_clip_max,
            math_mode=cfg.math_mode,
        )
    if whitening_d_f32 is not None:
        s_in_t = whitening_d_f32 if s_in_t is None else (s_in_t * whitening_d_f32)

    return _quantize_core(
        W_cpu_f32,
        tp_i8,
        cfg,
        s_in_t=s_in_t,
        act_rms=eff_act_rms,
        hessian=eff_hessian,
        row_sensitivity=row_sensitivity,
        layer_name=layer_name,
        lut_by_k=lut_by_k,
        tp_biased_d=tp_biased_d,
        lib=lib,
        device=dev,
        precomputed_ldl=precomputed_ldl,
        ldl_cache=ldl_cache,
        worker_devices=resolved_workers,
        device_contexts=resolved_contexts,
        act_mu_t=act_mu_t,
        mean_bias_t=mean_bias_t,
        su_override_t=su_override_t,
    )
