"""Deterministic blockwise signed + RMS-scaled Sylvester Hadamard rotation for SRD.

By default (``math_mode="exact"``), all weight/Hessian rotations and RMS
reductions strictly use repository-ordered FP64 primitives (``sum64``,
``sum64_rows``, ``mm64``) applied blockwise (``O(N * K * had)`` rather than
dense ``O(N * K^2)``) for 100% bit-exact reproducibility across runs and
devices (CPU ``ordered_gemm_cpu`` and bit-identical ROCm/HIP ``ordered_gemm_hip``).

When ``math_mode in ("fast_fp64", "fast_fp32")`` (opt-in), uses order-relaxed
native batched BLAS/rocBLAS contractions and reductions (mathematical
equivalence with empirical parity only; not bit-exact).
"""
from __future__ import annotations

import hashlib
import math
from functools import lru_cache
from typing import Optional, Tuple

import torch
import torch.nn.functional as F

from . import ordered_gemm_hip
from .numeric import (
    fast_mm,
    fast_sum,
    fast_sum_rows,
    finite,
    is_fast_math,
    math_dtype,
    mm64,
    require,
    sum64,
    sum64_rows,
)

ALLOWED_HADAMARD_PAIRS: Tuple[Tuple[int, int], ...] = (
    (128, 128),
    (128, 64),
    (128, 32),
    (128, 16),
    (64, 64),
    (64, 32),
    (64, 16),
)

__all__ = [
    "ALLOWED_HADAMARD_PAIRS",
    "apply_hadamard_2pass_right_f64",
    "apply_hadamard_left_f64",
    "apply_hadamard_right_f64",
    "apply_input_rotation",
    "apply_output_unrotation",
    "compute_rotation_scales",
    "make_sign_vector",
    "resolve_hadamard_pair",
    "resolve_hadamard_size",
    "rotate_hessian",
    "rotate_hessian_2pass",
    "rotate_weight",
    "sylvester_hadamard",
    "unrotate_weight",
    "validate_hadamard_pair",
]


def _resolve_gemm_device(
    tensor: torch.Tensor,
    device: Optional[torch.device | str] = None,
    *,
    math_mode: str = "exact",
) -> torch.device:
    """Resolve compute device: use CUDA/HIP GPU when requested (or already on CUDA) and available."""
    cand = torch.device(device) if device is not None else tensor.device
    if cand.type == "cuda":
        if is_fast_math(math_mode) or ordered_gemm_hip.is_available(cand):
            return cand
    return torch.device("cpu")


@lru_cache(maxsize=16)
def sylvester_hadamard(n: int) -> torch.Tensor:
    """Return normalized Sylvester Hadamard matrix ``H_n`` (FP64, CPU, ``H^T H = I``)."""
    n = int(n)
    if n <= 0 or (n & (n - 1)) != 0:
        raise ValueError(f"Sylvester Hadamard requires a positive power of two, got {n}")
    h = torch.ones((1, 1), dtype=torch.float64)
    while int(h.shape[0]) < n:
        top = torch.cat((h, h), dim=1)
        bot = torch.cat((h, -h), dim=1)
        h = torch.cat((top, bot), dim=0)
    return (h / math.sqrt(float(n))).contiguous()


@lru_cache(maxsize=32)
def _sylvester_hadamard_device(n: int, device_str: str, dtype: torch.dtype) -> torch.Tensor:
    return sylvester_hadamard(n).to(device=torch.device(device_str), dtype=dtype).contiguous()


def resolve_hadamard_size(dim: int, max_size: int) -> int:
    """Return the largest power of two ``<= max_size`` that divides ``dim`` (or ``1``)."""
    dim = int(dim)
    max_size = int(max_size)
    if dim <= 0 or max_size <= 1:
        return 1
    size = 1
    while size * 2 <= max_size:
        size *= 2
    while size > 1 and (dim % size != 0):
        size //= 2
    return size


def validate_hadamard_pair(had_k: int, had_n: int) -> Tuple[int, int]:
    """Validate that ``(had_k, had_n)`` is one of the 7 allowed active rotation pairs."""
    pair = (int(had_k), int(had_n))
    if pair not in ALLOWED_HADAMARD_PAIRS:
        allowed_str = ", ".join(f"{hk}x{hn}" for hk, hn in ALLOWED_HADAMARD_PAIRS)
        raise ValueError(
            f"(hadamard_k, hadamard_n)={pair} is not allowed; choose from: {allowed_str}"
        )
    return pair


def resolve_hadamard_pair(dim_k: int, dim_n: int, max_k: int, max_n: int) -> Tuple[int, int]:
    """Pick the largest allowed ``(had_k, had_n) <= (max_k, max_n)`` dividing ``(dim_k, dim_n)``."""
    dim_k = int(dim_k)
    dim_n = int(dim_n)
    max_k, max_n = validate_hadamard_pair(max_k, max_n)
    for hk, hn in ALLOWED_HADAMARD_PAIRS:
        if hk <= max_k and hn <= max_n and (dim_k % hk == 0) and (dim_n % hn == 0):
            return (hk, hn)
    allowed_str = ", ".join(f"{hk}x{hn}" for hk, hn in ALLOWED_HADAMARD_PAIRS)
    raise ValueError(
        f"Matrix shape (N={dim_n}, K={dim_k}) is not divisible by any allowed Hadamard pair "
        f"<= ({max_k}, {max_n}) from [{allowed_str}]"
    )


def make_sign_vector(length: int, seed: int, tag: str) -> torch.Tensor:
    """Generate a deterministic ``{-1.0, +1.0}`` FP32 vector via SHA-256 counter PRNG."""
    length = int(length)
    if length <= 0:
        raise ValueError(f"length must be positive, got {length}")
    n_bytes = (length + 7) // 8
    buf = bytearray()
    counter = 0
    prefix = f"srd_hadamard_v1:{int(seed)}:{tag}:".encode("utf-8")
    while len(buf) < n_bytes:
        digest = hashlib.sha256(prefix + str(counter).encode("ascii")).digest()
        buf.extend(digest)
        counter += 1
    signs = torch.empty((length,), dtype=torch.float32)
    for i in range(length):
        bit = (buf[i >> 3] >> (i & 7)) & 1
        signs[i] = 1.0 if bit else -1.0
    return signs


def apply_hadamard_right_f64(
    mat: torch.Tensor,
    had: int,
    *,
    device: Optional[torch.device | str] = None,
    math_mode: str = "exact",
) -> torch.Tensor:
    """Apply blockwise right Hadamard ``mat @ diag(H_had, ...)``.

    Uses ordered FP64 ``mm64`` when ``math_mode="exact"`` (default), or native
    order-relaxed ``fast_mm`` in ``math_dtype(math_mode)`` when opt-in fast mode
    is selected.
    """
    had = int(had)
    fast = is_fast_math(math_mode)
    dt = math_dtype(math_mode)
    dev = _resolve_gemm_device(mat, device, math_mode=math_mode)
    x = mat.detach().to(device=dev, dtype=dt).contiguous()
    if had <= 1:
        return x
    if x.ndim != 2:
        raise ValueError(f"Expected 2D matrix, got shape {tuple(x.shape)}")
    m, k = int(x.shape[0]), int(x.shape[1])
    if k % had != 0:
        raise ValueError(f"Width {k} is not divisible by had={had}")
    h = (
        _sylvester_hadamard_device(had, str(dev), dt)
        if (dev.type == "cuda" or dt != torch.float64)
        else sylvester_hadamard(had)
    )
    blocks = x.reshape(m * (k // had), had).contiguous()
    out = fast_mm(blocks, h) if fast else mm64(blocks, h)
    return out.reshape(m, k).contiguous()


def apply_hadamard_2pass_right_f64(
    mat: torch.Tensor,
    had: int = 128,
    *,
    device: Optional[torch.device | str] = None,
    math_mode: str = "exact",
) -> torch.Tensor:
    """Apply 2-pass orthogonal right Hadamard ``T(X) = H_had(transpose_{B,had}(H_had(X)))``.

    Pass 1 mixes within each ``had``-wide block; the block transpose ``(B, had) -> (had, B)``
    flattens element ``(b, j)`` to ``j * B + b`` (strict orthogonal permutation); Pass 2 mixes
    across blocks with a second ``H_had``. Applying ``T`` identically to rows of ``W`` and ``X``
    preserves exact inner products ``<T(w), T(x)> = <w, x>`` with zero weight distortion.
    """
    had = int(had)
    y1 = apply_hadamard_right_f64(mat, had, device=device, math_mode=math_mode)
    if had <= 1:
        return y1
    m, k = int(y1.shape[0]), int(y1.shape[1])
    b = k // had
    y_t = y1.reshape(m, b, had).transpose(1, 2).contiguous().reshape(m, k)
    dev_out = y1.device
    del y1
    return apply_hadamard_right_f64(y_t, had, device=dev_out, math_mode=math_mode)


def apply_hadamard_left_f64(
    mat: torch.Tensor,
    had: int,
    *,
    device: Optional[torch.device | str] = None,
    math_mode: str = "exact",
) -> torch.Tensor:
    """Apply blockwise left Hadamard ``diag(H_had, ...) @ mat``.

    Uses ordered FP64 ``mm64`` when ``math_mode="exact"`` (default), or a single
    batched order-relaxed ``fast_mm`` in ``math_dtype(math_mode)`` when opt-in
    fast mode is selected.
    """
    had = int(had)
    fast = is_fast_math(math_mode)
    dt = math_dtype(math_mode)
    dev = _resolve_gemm_device(mat, device, math_mode=math_mode)
    x = mat.detach().to(device=dev, dtype=dt).contiguous()
    if had <= 1:
        return x
    if x.ndim != 2:
        raise ValueError(f"Expected 2D matrix, got shape {tuple(x.shape)}")
    n, k = int(x.shape[0]), int(x.shape[1])
    if n % had != 0:
        raise ValueError(f"Height {n} is not divisible by had={had}")
    if fast:
        h = _sylvester_hadamard_device(had, str(dev), dt)
        out = fast_mm(h, x.reshape(n // had, had, k)).reshape(n, k).contiguous()
        return out
    if dev.type == "cuda":
        h = _sylvester_hadamard_device(had, str(dev), torch.float64)
        out = torch.empty((n, k), dtype=torch.float64, device=dev)
        for start in range(0, n, had):
            end = start + had
            ordered_gemm_hip.mm64_ordered(h, x[start:end], out=out[start:end], device=dev)
        require(finite(out), "nonfinite apply_hadamard_left_f64 result")
        return out
    h = sylvester_hadamard(had)
    out = torch.empty((n, k), dtype=torch.float64)
    for start in range(0, n, had):
        end = start + had
        out[start:end] = mm64(h, x[start:end].contiguous())
    return out


def _cast_rot_scale(t: torch.Tensor, scale_dtype: str) -> torch.Tensor:
    if scale_dtype == "fp16":
        return t.clamp(-65504.0, 65504.0).to(dtype=torch.float16)
    return t.to(dtype=torch.float32)


def compute_rotation_scales(
    W: torch.Tensor,
    sign_u: Optional[torch.Tensor],
    sign_v: Optional[torch.Tensor],
    had_k: int,
    had_n: int,
    *,
    use_rms_scale: bool = True,
    scale_dtype: str = "fp16",
    eps: float = 1e-12,
    device: Optional[torch.device | str] = None,
    math_mode: str = "exact",
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Compute signed (+ optional channel-RMS-folded) ``(su, sv)`` vectors.

    When ``use_rms_scale=True``:
      * If ``had_n > 1``: ``sv[n] = sign_v[n] * (row_rms[n] / mean(row_rms))``
        with exact zero rows mapped to ``0.0``.
      * If ``had_k > 1``: after normalizing output rows by ``sv`` and applying
        ``H_N``, ``su[k] = sign_u[k] * (col_rms[k] / mean(col_rms))`` clamped
        away from zero so ``D_u`` is always invertible.

    Values are rounded and stored in ``scale_dtype`` (default ``"fp16"``,
    clamped to ``[1e-4, 65504]``; or ``"fp32"``) up front so quantization and
    packed runtime use bit-identical ``su`` / ``sv`` scales.
    """
    if W.ndim != 2:
        raise ValueError(f"Expected 2D weight [N, K], got shape {tuple(W.shape)}")
    N, K = int(W.shape[0]), int(W.shape[1])
    had_k = int(had_k)
    had_n = int(had_n)
    fast = is_fast_math(math_mode)

    min_pos = 1e-4 if scale_dtype == "fp16" else 1e-6
    max_pos = 65504.0 if scale_dtype == "fp16" else 1e30

    if fast:
        dt = math_dtype(math_mode)
        dev = _resolve_gemm_device(W, device, math_mode=math_mode)
        w_dev = W.detach().to(device=dev, dtype=dt).contiguous()
        sv_out: Optional[torch.Tensor] = None
        w_mid = w_dev

        if had_n > 1:
            if sign_v is None:
                raise ValueError("sign_v is required when had_n > 1")
            sv_sign = sign_v.detach().to(device="cpu", dtype=torch.float64).reshape(N)
            if use_rms_scale:
                row_energy = fast_sum_rows(w_dev * w_dev, dtype=torch.float64).cpu()  # [N]
                row_rms = torch.sqrt((row_energy / float(K)).clamp_min(0.0))
                mean_rms = fast_sum(row_rms, dtype=torch.float64) / float(N)
                if mean_rms > eps:
                    r_v = row_rms / mean_rms
                else:
                    r_v = torch.ones((N,), dtype=torch.float64)
                zero_rows = r_v < eps
                r_v_safe = r_v.clamp(min=min_pos, max=max_pos)
                sv_raw = sv_sign * r_v_safe
                sv_cast = _cast_rot_scale(sv_raw, scale_dtype)
                if bool(zero_rows.any()):
                    sv_cast = sv_cast.clone()
                    sv_cast[zero_rows] = 0.0
                sv_out = sv_cast.contiguous()

                sv_div = sv_out.to(dtype=torch.float64)
                if bool(zero_rows.any()):
                    sv_div = sv_div.clone()
                    sv_div[zero_rows] = sv_sign[zero_rows] * 0.1
                w_mid = w_dev / sv_div.to(device=dev, dtype=dt).reshape(N, 1)
                if bool(zero_rows.any()):
                    w_mid[zero_rows.to(device=dev)] = 0.0
            else:
                sv_out = _cast_rot_scale(sv_sign, scale_dtype).contiguous()
                w_mid = w_dev / sv_out.to(device=dev, dtype=dt).reshape(N, 1)
            del w_dev

            w_mid = apply_hadamard_left_f64(w_mid, had_n, device=dev, math_mode=math_mode)

        su_out: Optional[torch.Tensor] = None
        if had_k > 1:
            if sign_u is None:
                raise ValueError("sign_u is required when had_k > 1")
            su_sign = sign_u.detach().to(device="cpu", dtype=torch.float64).reshape(K)
            if use_rms_scale:
                w_mid_sq_t = (w_mid * w_mid).transpose(0, 1)
                del w_mid
                col_energy = fast_sum_rows(w_mid_sq_t, dtype=torch.float64).cpu()  # [K]
                del w_mid_sq_t
                col_rms = torch.sqrt((col_energy / float(N)).clamp_min(0.0))
                mean_col = fast_sum(col_rms, dtype=torch.float64) / float(K)
                if mean_col > eps:
                    r_u = col_rms / mean_col
                else:
                    r_u = torch.ones((K,), dtype=torch.float64)
                r_u_safe = r_u.clamp(min=min_pos, max=max_pos)
                su_raw = su_sign * r_u_safe
                su_out = _cast_rot_scale(su_raw, scale_dtype).contiguous()
            else:
                su_out = _cast_rot_scale(su_sign, scale_dtype).contiguous()

        return su_out, sv_out

    w_f64 = W.detach().to(device="cpu", dtype=torch.float64).contiguous()

    sv_out = None
    w_mid = w_f64

    if had_n > 1:
        if sign_v is None:
            raise ValueError("sign_v is required when had_n > 1")
        sv_sign = sign_v.detach().to(device="cpu", dtype=torch.float64).reshape(N)
        if use_rms_scale:
            row_energy = sum64_rows(w_f64 * w_f64)  # [N]
            row_rms = torch.sqrt((row_energy / float(K)).clamp_min(0.0))
            mean_rms = sum64(row_rms) / float(N)
            if mean_rms > eps:
                r_v = row_rms / mean_rms
            else:
                r_v = torch.ones((N,), dtype=torch.float64)
            zero_rows = r_v < eps
            r_v_safe = r_v.clamp(min=min_pos, max=max_pos)
            sv_raw = sv_sign * r_v_safe
            sv_cast = _cast_rot_scale(sv_raw, scale_dtype)
            if bool(zero_rows.any()):
                sv_cast = sv_cast.clone()
                sv_cast[zero_rows] = 0.0
            sv_out = sv_cast.contiguous()

            sv_div = sv_out.to(dtype=torch.float64)
            if bool(zero_rows.any()):
                sv_div = sv_div.clone()
                sv_div[zero_rows] = sv_sign[zero_rows] * 0.1
            w_mid = w_f64 / sv_div.reshape(N, 1)
            if bool(zero_rows.any()):
                w_mid[zero_rows] = 0.0
        else:
            sv_out = _cast_rot_scale(sv_sign, scale_dtype).contiguous()
            w_mid = w_f64 / sv_out.to(dtype=torch.float64).reshape(N, 1)
        del w_f64

        w_mid = apply_hadamard_left_f64(w_mid, had_n, device=device)

    su_out = None
    if had_k > 1:
        if sign_u is None:
            raise ValueError("sign_u is required when had_k > 1")
        su_sign = sign_u.detach().to(device="cpu", dtype=torch.float64).reshape(K)
        if use_rms_scale:
            w_mid_sq_t = (w_mid * w_mid).transpose(0, 1).contiguous()
            del w_mid
            col_energy = sum64_rows(w_mid_sq_t).cpu()  # [K]
            del w_mid_sq_t
            col_rms = torch.sqrt((col_energy / float(N)).clamp_min(0.0))
            mean_col = sum64(col_rms) / float(K)
            if mean_col > eps:
                r_u = col_rms / mean_col
            else:
                r_u = torch.ones((K,), dtype=torch.float64)
            r_u_safe = r_u.clamp(min=min_pos, max=max_pos)
            su_raw = su_sign * r_u_safe
            su_out = _cast_rot_scale(su_raw, scale_dtype).contiguous()
        else:
            su_out = _cast_rot_scale(su_sign, scale_dtype).contiguous()

    return su_out, sv_out


def rotate_weight(
    W: torch.Tensor,
    su: Optional[torch.Tensor],
    sv: Optional[torch.Tensor],
    had_k: int,
    had_n: int,
    *,
    device: Optional[torch.device | str] = None,
    math_mode: str = "exact",
) -> torch.Tensor:
    """Compute rotated weight ``W' = H_N (D_v^{-1} W D_u^{-1}) H_K^T`` (FP32, CPU).

    Supports one-sided K-only rotation when ``sv is None`` or ``had_n <= 1``.
    """
    if W.ndim != 2:
        raise ValueError(f"Expected 2D weight [N, K], got shape {tuple(W.shape)}")
    N, K = int(W.shape[0]), int(W.shape[1])
    had_k = int(had_k)
    had_n = int(had_n)
    dt = math_dtype(math_mode)
    dev = _resolve_gemm_device(W, device, math_mode=math_mode)
    x = W.detach().to(device=dev, dtype=dt).contiguous()

    if sv is not None and had_n > 1:
        sv_t = sv.detach().to(device=dev, dtype=dt).reshape(N)
        zero_rows = sv_t.abs() < 1e-30
        if bool(zero_rows.any()):
            sv_safe = sv_t.clone()
            sv_safe[zero_rows] = 1.0
            x = x / sv_safe.reshape(N, 1)
            x[zero_rows] = 0.0
        else:
            x = x / sv_t.reshape(N, 1)
        x = apply_hadamard_left_f64(x, had_n, device=dev, math_mode=math_mode)

    if su is not None and had_k > 1:
        su_t = su.detach().to(device=dev, dtype=dt).reshape(K)
        if bool((su_t.abs() < 1e-30).any()):
            raise ValueError("su contains zero entry; input rotation scale must be non-zero")
        if sv is not None and had_n > 1:
            x.div_(su_t.reshape(1, K))
        else:
            x = x / su_t.reshape(1, K)
        x = apply_hadamard_right_f64(x, had_k, device=dev, math_mode=math_mode)

    return x.to(device="cpu", dtype=torch.float32).contiguous()


def unrotate_weight(
    W_rot: torch.Tensor,
    su: Optional[torch.Tensor],
    sv: Optional[torch.Tensor],
    had_k: int,
    had_n: int,
    *,
    device: Optional[torch.device | str] = None,
    math_mode: str = "exact",
) -> torch.Tensor:
    """Compute unrotated weight ``W_hat = D_v (H_N^T W_rot H_K) D_u`` (FP32, CPU)."""
    if W_rot.ndim != 2:
        raise ValueError(f"Expected 2D weight [N, K], got shape {tuple(W_rot.shape)}")
    N, K = int(W_rot.shape[0]), int(W_rot.shape[1])
    had_k = int(had_k)
    had_n = int(had_n)
    dt = math_dtype(math_mode)
    dev = _resolve_gemm_device(W_rot, device, math_mode=math_mode)
    x = W_rot.detach().to(device=dev, dtype=dt).contiguous()

    if su is not None and had_k > 1:
        su_t = su.detach().to(device=dev, dtype=dt).reshape(K)
        x = apply_hadamard_right_f64(x, had_k, device=dev, math_mode=math_mode)
        x.mul_(su_t.reshape(1, K))

    if sv is not None and had_n > 1:
        sv_t = sv.detach().to(device=dev, dtype=dt).reshape(N)
        x = apply_hadamard_left_f64(x, had_n, device=dev, math_mode=math_mode)
        x.mul_(sv_t.reshape(N, 1))

    return x.to(device="cpu", dtype=torch.float32).contiguous()


def rotate_hessian(
    H: torch.Tensor,
    su: Optional[torch.Tensor],
    had_k: int,
    *,
    device: Optional[torch.device | str] = None,
    return_device: bool = False,
    math_mode: str = "exact",
) -> torch.Tensor:
    """Transform input Hessian ``H' = H_K D_u H D_u H_K^T`` blockwise.

    When ``math_mode="exact"`` (default), runs ordered FP64 on GPU or CPU with
    0-ULP bit-exactness. When ``math_mode in ("fast_fp64", "fast_fp32")``, runs
    order-relaxed batched BLAS/rocBLAS contractions in ``math_dtype(math_mode)``
    (returns ``math_dtype`` on device if ``return_device=True``, else CPU FP64).
    """
    if H.ndim != 2 or int(H.shape[0]) != int(H.shape[1]):
        raise ValueError(f"Expected square 2D Hessian [K, K], got shape {tuple(H.shape)}")
    K = int(H.shape[0])
    had_k = int(had_k)
    dt = math_dtype(math_mode)
    dev = _resolve_gemm_device(H, device, math_mode=math_mode)
    h_t = H.detach().to(device=dev, dtype=dt).contiguous()
    if su is None or had_k <= 1:
        return h_t if return_device else h_t.to(device="cpu", dtype=torch.float64).contiguous()
    su_t = su.detach().to(device=dev, dtype=dt).reshape(K)
    h_t = h_t * su_t.reshape(K, 1)
    h_t.mul_(su_t.reshape(1, K))
    h_t = apply_hadamard_right_f64(h_t, had_k, device=dev, math_mode=math_mode)
    h_t = apply_hadamard_left_f64(h_t, had_k, device=dev, math_mode=math_mode)
    # Enforce exact symmetry against rounding asymmetry before Cholesky.
    out = (0.5 * (h_t + h_t.transpose(0, 1))).contiguous()
    del h_t
    return out if return_device else out.to(device="cpu", dtype=torch.float64).contiguous()


def rotate_hessian_2pass(
    H: torch.Tensor,
    su: Optional[torch.Tensor],
    had_k: int = 128,
    *,
    device: Optional[torch.device | str] = None,
    return_device: bool = False,
    math_mode: str = "exact",
) -> torch.Tensor:
    """Transform input Hessian ``H' = Q_2pass^T (D_u H D_u) Q_2pass`` for 2-pass Hadamard.

    Since ``T(Z) = Z Q_2pass`` acts on rows, applying ``T`` to rows of symmetric ``H_z``,
    transposing, and applying ``T`` to rows again yields ``Q_2pass^T H_z Q_2pass`` exactly.
    """
    if H.ndim != 2 or int(H.shape[0]) != int(H.shape[1]):
        raise ValueError(f"Expected square 2D Hessian [K, K], got shape {tuple(H.shape)}")
    K = int(H.shape[0])
    had_k = int(had_k)
    dt = math_dtype(math_mode)
    dev = _resolve_gemm_device(H, device, math_mode=math_mode)
    h_t = H.detach().to(device=dev, dtype=dt).contiguous()
    if su is None or had_k <= 1:
        return h_t if return_device else h_t.to(device="cpu", dtype=torch.float64).contiguous()
    su_t = su.detach().to(device=dev, dtype=dt).reshape(K)
    h_t = h_t * su_t.reshape(K, 1)
    h_t.mul_(su_t.reshape(1, K))
    h_t = apply_hadamard_2pass_right_f64(h_t, had_k, device=dev, math_mode=math_mode)
    h_t2 = h_t.transpose(0, 1).contiguous()
    del h_t
    h_t2 = apply_hadamard_2pass_right_f64(h_t2, had_k, device=dev, math_mode=math_mode)
    out = (0.5 * (h_t2 + h_t2.transpose(0, 1))).contiguous()
    del h_t2
    return out if return_device else out.to(device="cpu", dtype=torch.float64).contiguous()


def apply_input_rotation(
    x: torch.Tensor,
    su: Optional[torch.Tensor],
    had_k: int,
    *,
    use_fast_gpu: bool = False,
) -> torch.Tensor:
    """Online input transform ``x' = (x * su) H_K^T`` for ``SRDLinear.forward``."""
    had_k = int(had_k)
    if su is None or had_k <= 1:
        return x
    orig_shape = x.shape
    orig_dtype = x.dtype
    orig_device = x.device
    K = int(orig_shape[-1])
    if K % had_k != 0:
        raise ValueError(f"Input last dim {K} is not divisible by had_k={had_k}")

    if use_fast_gpu and x.is_cuda:
        xf = x.reshape(-1, K).to(dtype=torch.float32)
        su_d = su.to(device=orig_device, dtype=torch.float32).reshape(1, K)
        xf = (xf * su_d).reshape(-1, K // had_k, had_k)
        h_d = _sylvester_hadamard_device(had_k, str(orig_device), torch.float32)
        out = F.linear(xf, h_d).reshape(*orig_shape)
        return out.to(dtype=orig_dtype)

    x64 = x.detach().to(device="cpu", dtype=torch.float64).reshape(-1, K)
    su64 = su.detach().to(device="cpu", dtype=torch.float64).reshape(1, K)
    out64 = apply_hadamard_right_f64(x64 * su64, had_k)
    return out64.reshape(*orig_shape).to(device=orig_device, dtype=orig_dtype)


def apply_output_unrotation(
    y: torch.Tensor,
    sv: Optional[torch.Tensor],
    had_n: int,
    *,
    use_fast_gpu: bool = False,
) -> torch.Tensor:
    """Online output transform ``y_out = (y H_N) * sv`` for ``SRDLinear.forward``."""
    had_n = int(had_n)
    if sv is None or had_n <= 1:
        return y
    orig_shape = y.shape
    orig_dtype = y.dtype
    orig_device = y.device
    N = int(orig_shape[-1])
    if N % had_n != 0:
        raise ValueError(f"Output last dim {N} is not divisible by had_n={had_n}")

    if use_fast_gpu and y.is_cuda:
        yf = y.reshape(-1, N // had_n, had_n).to(dtype=torch.float32)
        h_d = _sylvester_hadamard_device(had_n, str(orig_device), torch.float32)
        out = F.linear(yf, h_d).reshape(-1, N)
        sv_d = sv.to(device=orig_device, dtype=torch.float32).reshape(1, N)
        out = (out * sv_d).reshape(*orig_shape)
        return out.to(dtype=orig_dtype)

    y64 = y.detach().to(device="cpu", dtype=torch.float64).reshape(-1, N)
    sv64 = sv.detach().to(device="cpu", dtype=torch.float64).reshape(1, N)
    out64 = apply_hadamard_right_f64(y64, had_n) * sv64
    return out64.reshape(*orig_shape).to(device=orig_device, dtype=orig_dtype)
