"""32-column block LDLQ (input Hessian H_I error propagation) for SRD.

Given input Hessian ``H_I = (1 / T) X^T X`` (transformed to ``H_I' = H_K D_u H_I D_u H_K^T``
when Phase 1 Hadamard + RMS rotation is active), computes a block LDL
factorization ``H_I' = L D L^T`` (block size 32, lower-triangular ``L`` with
``L_{b,b} = I_{32}``) and sweeps blocks ``b = B - 1, ..., 0`` in reverse order:

    W_b^{adj} = W_b + sum_{j = b + 1}^{B - 1} (W_j - W_hat_j) L_{j, b}

All N output rows of each 32-column block are encoded in parallel on GPU via a
single ``encode_srd_fast`` call per band.

Math-mode policy:
* **Default (``math_mode="exact"``)**: every floating-point contraction and
  reduction strictly uses ordered FP64 ``mm64`` / ``dot64`` / ``sum64`` /
  ``sum64_rows`` (CPU ``ordered_gemm_cpu`` / ``ordered_sum_cpu`` or bit-identical
  ROCm/HIP ``ordered_gemm_hip`` / ``ordered_sum_hip`` when running on GPU).
* **Opt-in (``math_mode="fast_fp64"`` / ``"fast_fp32"``)**: drops ascending-order
  and non-FMA constraints to use native BLAS/rocBLAS FMA/Split-K GEMMs, batched
  ``bmm``, native ``sum``, and GPU rocSOLVER Cholesky. Preserves mathematical
  equivalence only (empirical parity; not bit-exact to CPU reference).
"""
from __future__ import annotations

import ctypes
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from . import ordered_gemm_hip, ordered_sum_hip
from .banding import BandSpec, quantize_dense_int8_block
from .codec import (
    BLOCK_WEIGHTS,
    FAST_ENCODER_PRESETS,
    build_srd_grid_lut,
    decode_srd_gpu,
    encode_srd_fast,
)
from .config import SRDConfig
from .numeric import (
    dot64,
    fast_dot,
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

__all__ = [
    "block_ldl",
    "build_input_hessian",
    "hessian_weighted_error",
    "quantize_blocks_ldlq",
    "refit_scales_hessian",
]


def _cast_scale_dtype(scales: torch.Tensor, scale_dtype: str, eps: float = 1e-7) -> torch.Tensor:
    if scale_dtype == "fp16":
        return scales.clamp_min(eps).to(dtype=torch.float16)
    return scales.clamp_min(eps).to(dtype=torch.float32)


def _resolve_gpu_device(
    tensor: torch.Tensor,
    device: Optional[torch.device | str] = None,
    *,
    need_sum_hip: bool = False,
    math_mode: str = "exact",
) -> Optional[torch.device]:
    cand = torch.device(device) if device is not None else tensor.device
    if cand.type != "cuda":
        return None
    if is_fast_math(math_mode):
        return cand
    if not ordered_gemm_hip.is_available(cand):
        return None
    if need_sum_hip and not ordered_sum_hip.is_available(cand):
        return None
    return cand


def build_input_hessian(
    X: torch.Tensor,
    *,
    chunk_size: int = 1024,
    damp: float = 0.0,
    device: Optional[torch.device | str] = None,
    return_device: bool = False,
    math_mode: str = "exact",
) -> torch.Tensor:
    """Build ``H_I = (1 / T) X^T X`` via chunked GEMM.

    * ``math_mode="exact"`` (default): ordered FP64 ``mm64`` on GPU or CPU
      (0-ULP bit-identical). Returns CPU FP64 unless ``return_device=True``.
    * ``math_mode in ("fast_fp64", "fast_fp32")`` (opt-in, empirical parity):
      native BLAS/rocBLAS ``fast_mm`` in ``math_dtype(math_mode)``. Returns
      ``math_dtype`` on device when ``return_device=True``, else CPU FP64.

    If ``damp > 0``, applies relative diagonal damping ``H_I += damp * mean(diag(H_I)) * I``.
    """
    if X.ndim < 2:
        raise ValueError(f"Expected activations [..., K] with ndim >= 2, got shape {tuple(X.shape)}")
    K = int(X.shape[-1])
    x_view = X.detach().reshape(-1, K)
    T = int(x_view.shape[0])
    if T <= 0:
        raise ValueError("Cannot build Hessian from empty activation tensor")

    cs = max(1, int(chunk_size))
    fast = is_fast_math(math_mode)
    gpu_dev = _resolve_gpu_device(X, device, math_mode=math_mode)

    if fast:
        dev = gpu_dev if gpu_dev is not None else torch.device("cpu")
        dt = math_dtype(math_mode)
        H = torch.zeros((K, K), dtype=dt, device=dev)
        for start in range(0, T, cs):
            chunk = x_view[start : start + cs].to(device=dev, dtype=dt)
            H = H + fast_mm(chunk.transpose(0, 1), chunk)
        H = H / float(T)
        H = 0.5 * (H + H.transpose(0, 1))
        if damp > 0.0:
            d_mean = fast_sum(torch.diag(H), dtype=torch.float64) / float(K)
            if math.isfinite(d_mean) and d_mean > 0.0:
                H = H.clone()
                H.diagonal().add_(float(damp) * d_mean)
        if return_device:
            return H.contiguous()
        return H.to(device="cpu", dtype=torch.float64).contiguous()

    if gpu_dev is not None:
        H = torch.zeros((K, K), dtype=torch.float64, device=gpu_dev)
        for start in range(0, T, cs):
            chunk = x_view[start : start + cs].to(device=gpu_dev, dtype=torch.float64).contiguous()
            H = H + ordered_gemm_hip.mm64_ordered(chunk.transpose(0, 1).contiguous(), chunk, device=gpu_dev)
        require(finite(H), "nonfinite build_input_hessian result")
        # Use tensor divisor (not Python float) so ROCm performs IEEE-754 FP64 division
        # rather than reciprocal-multiply, preserving 0-ULP bit-exactness with CPU.
        H = H / torch.tensor(float(T), dtype=torch.float64, device=gpu_dev)
        H = 0.5 * (H + H.transpose(0, 1))
        if damp > 0.0:
            d_mean = sum64(torch.diag(H)) / float(K)
            if math.isfinite(d_mean) and d_mean > 0.0:
                H = H.clone()
                H.diagonal().add_(float(damp) * d_mean)
        return H.contiguous() if return_device else H.cpu().contiguous()

    x2d = x_view.to(device="cpu", dtype=torch.float64).contiguous()
    H = torch.zeros((K, K), dtype=torch.float64)
    for start in range(0, T, cs):
        chunk = x2d[start : start + cs].contiguous()
        H = H + mm64(chunk.transpose(0, 1).contiguous(), chunk)
    H = H / float(T)
    H = 0.5 * (H + H.transpose(0, 1))

    if damp > 0.0:
        d_mean = sum64(torch.diag(H)) / float(K)
        if math.isfinite(d_mean) and d_mean > 0.0:
            H = H.clone()
            H.diagonal().add_(float(damp) * d_mean)
    return H.contiguous()


def _fast_cholesky_to_block_ldl(
    H_in: torch.Tensor,
    bs: int,
    *,
    damp: float,
    max_retries: int,
    dev: torch.device,
    dt: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Order-relaxed batched Cholesky + single-``bmm`` block LDL in ``dt`` on ``dev``."""
    K = int(H_in.shape[0])
    m = K // bs

    def _run_in_dtype(
        work_dt: torch.dtype,
    ) -> Tuple[Optional[torch.Tensor], torch.Tensor, Optional[torch.Tensor]]:
        H_work = H_in.detach().to(device=dev, dtype=work_dt).contiguous()
        H_work = (0.5 * (H_work + H_work.transpose(0, 1))).contiguous()
        diag_mean = fast_sum(torch.diag(H_work), dtype=torch.float64) / float(K)
        if not math.isfinite(diag_mean) or diag_mean <= 0.0:
            eye = torch.eye(K, dtype=work_dt, device=dev)
            ones = torch.ones((K,), dtype=work_dt, device=dev)
            return eye, eye, ones

        base_damp = float(damp)
        if base_damp > 0.0:
            H_work.diagonal().add_(base_damp * diag_mean)

        chol: Optional[torch.Tensor] = None
        step_damp = max(base_damp, 1e-4)
        for _ in range(int(max_retries) + 1):
            try:
                chol = torch.linalg.cholesky(H_work)
                break
            except RuntimeError:
                step_damp *= 2.0
                H_work.diagonal().add_(step_damp * diag_mean)
        if chol is None:
            return None, H_work, None

        # Single batched bmm: [m, K, bs] @ [m, bs, bs] -> [K, K], zero upper blocks, diag = I_bs.
        idx = torch.arange(m, device=dev)
        c_diags = chol.view(m, bs, m, bs)[idx, :, idx, :]
        # Diagonal of Schur-complement block D_b = C_{b,b} C_{b,b}^T is the row squared norm of C_{b,b}.
        d_diag = fast_sum_rows(c_diags * c_diags, dtype=work_dt).reshape(K).contiguous()
        c_invs = torch.linalg.inv(c_diags)
        L_out = (
            torch.bmm(chol.view(K, m, bs).transpose(0, 1).contiguous(), c_invs)
            .transpose(0, 1)
            .reshape(K, K)
            .contiguous()
        )
        del chol, c_diags, c_invs
        L_blk = L_out.view(m, bs, m, bs)
        mask_upper = torch.triu(torch.ones((m, m), dtype=torch.bool, device=dev), diagonal=0)
        L_blk.masked_fill_(mask_upper[:, None, :, None], 0.0)
        L_blk[idx, :, idx, :] = torch.eye(bs, dtype=work_dt, device=dev)
        require(finite(L_out), "nonfinite fast block_ldl result")
        return L_out, H_work, d_diag

    L_out, H_work, d_diag = _run_in_dtype(dt)
    if L_out is None and dt == torch.float32:
        # Automatic FP64 safety fallback when an ill-conditioned Hessian fails FP32 Cholesky.
        L_out64, H_work64, d_diag64 = _run_in_dtype(torch.float64)
        if L_out64 is None or d_diag64 is None:
            raise RuntimeError(
                f"block_ldl fast Cholesky failed in both FP32 and FP64 after {max_retries} damping retries"
            )
        return (
            L_out64.to(dtype=dt).contiguous(),
            H_work64.to(dtype=dt).contiguous(),
            d_diag64.to(dtype=dt).contiguous(),
        )
    if L_out is None or d_diag is None:
        raise RuntimeError(f"block_ldl fast Cholesky failed after {max_retries} damping retries")
    return L_out, H_work, d_diag


def block_ldl(
    H: torch.Tensor,
    block_size: int = 32,
    *,
    damp: float = 0.01,
    max_retries: int = 8,
    device: Optional[torch.device | str] = None,
    gpu_cholesky: bool = False,
    return_device: bool = False,
    math_mode: str = "exact",
    return_d_diag: bool = False,
) -> Tuple[torch.Tensor, ...]:
    """Compute block LDL factor ``L`` (``H_work = L D L^T``).

    Returns ``(L, H_work)`` where ``L`` is block lower-triangular with
    ``L_{b,b} = I_{block_size}`` and ``H_work`` is the damped SPD Hessian used
    for the Cholesky factorization.

    Device & determinism policy:
    * **Default (``math_mode="exact"``, ``gpu_cholesky=False``)**: runs
      ``torch.linalg.cholesky`` and ``bs x bs`` diagonal block inversions on CPU
      (bit-identical to the pure-CPU reference), and accelerates the
      ``L_{e:K, s:e} = mm64(C_{e:K, s:e}, C_{s:e, s:e}^{-1})`` conversion on GPU
      via bit-exact :mod:`ordered_gemm_hip` when ``device`` is CUDA/HIP. Result
      is **0-ULP bit-identical** to pure-CPU ``block_ldl``.
    * **Opt-in (``math_mode="exact"``, ``gpu_cholesky=True``)**: runs FP64
      rocSOLVER Cholesky and batched ``bs x bs`` inversion on GPU (~1e-16 / 1 ULP
      empirical parity vs CPU LAPACK).
    * **Opt-in (``math_mode="fast_fp64"`` / ``"fast_fp32"``)**: runs order-relaxed
      native BLAS/rocSOLVER Cholesky + single batched ``torch.bmm`` conversion in
      ``math_dtype(math_mode)`` (with automatic FP64 fallback if FP32 Cholesky
      fails). Parity with CPU reference is **empirical** (not bit-exact).
    """
    if H.ndim != 2 or int(H.shape[0]) != int(H.shape[1]):
        raise ValueError(f"Expected square Hessian [K, K], got shape {tuple(H.shape)}")
    K = int(H.shape[0])
    bs = int(block_size)
    if bs <= 0 or K % bs != 0:
        raise ValueError(f"Hessian width K={K} must be a positive multiple of block_size={bs}")

    m = K // bs
    fast = is_fast_math(math_mode)
    gpu_dev = _resolve_gpu_device(H, device, math_mode=math_mode)

    if fast:
        dev = gpu_dev if gpu_dev is not None else torch.device("cpu")
        dt = math_dtype(math_mode)
        L_out, H_work, d_diag = _fast_cholesky_to_block_ldl(
            H, bs, damp=damp, max_retries=max_retries, dev=dev, dt=dt
        )
        if return_device:
            if return_d_diag:
                return L_out.contiguous(), H_work.contiguous(), d_diag.contiguous()
            return L_out.contiguous(), H_work.contiguous()
        if return_d_diag:
            return (
                L_out.to(device="cpu", dtype=torch.float64).contiguous(),
                H_work.to(device="cpu", dtype=torch.float64).contiguous(),
                d_diag.to(device="cpu", dtype=torch.float64).contiguous(),
            )
        return (
            L_out.to(device="cpu", dtype=torch.float64).contiguous(),
            H_work.to(device="cpu", dtype=torch.float64).contiguous(),
        )

    if gpu_cholesky and gpu_dev is not None:
        H_work = H.detach().to(device=gpu_dev, dtype=torch.float64).contiguous()
        H_work = (0.5 * (H_work + H_work.transpose(0, 1))).contiguous()

        diag_mean = sum64(torch.diag(H_work)) / float(K)
        if not math.isfinite(diag_mean) or diag_mean <= 0.0:
            out_dev = gpu_dev if return_device else torch.device("cpu")
            eye = torch.eye(K, dtype=torch.float64, device=out_dev)
            if return_d_diag:
                return eye, eye, torch.ones((K,), dtype=torch.float64, device=out_dev)
            return eye, eye

        base_damp = float(damp)
        if base_damp > 0.0:
            H_work.diagonal().add_(base_damp * diag_mean)

        chol: Optional[torch.Tensor] = None
        step_damp = max(base_damp, 1e-4)
        for _ in range(int(max_retries) + 1):
            try:
                chol = torch.linalg.cholesky(H_work)
                break
            except RuntimeError:
                step_damp *= 2.0
                H_work.diagonal().add_(step_damp * diag_mean)
        if chol is None:
            raise RuntimeError(f"block_ldl GPU Cholesky failed after {max_retries} damping retries")

        # Single vectorized block-sparsity check (avoids per-block GPU->CPU sync).
        block_nz = (chol.reshape(m, bs, m, bs) != 0.0).any(dim=(1, 3)).cpu()
        active = [i for i in range(m - 1) if bool(block_nz[i + 1 :, i].any())]

        L_out = torch.zeros((K, K), dtype=torch.float64, device=gpu_dev)
        idx_b = torch.arange(m, device=gpu_dev)
        L_out.view(m, bs, m, bs)[idx_b, :, idx_b, :] = torch.eye(bs, dtype=torch.float64, device=gpu_dev)

        if active:
            act_t = torch.tensor(active, dtype=torch.long, device=gpu_dev)
            c_diags = chol.view(m, bs, m, bs)[act_t, :, act_t, :].contiguous()
            c_diag_invs = torch.linalg.inv(c_diags).contiguous()
            del c_diags
            for pos, i in enumerate(active):
                s = i * bs
                e = s + bs
                ordered_gemm_hip.mm64_ordered(
                    chol[e:K, s:e], c_diag_invs[pos], out=L_out[e:K, s:e], device=gpu_dev
                )
            del c_diag_invs, act_t
            require(finite(L_out), "nonfinite block_ldl result")

        if return_d_diag:
            c_all_diags = chol.view(m, bs, m, bs)[idx_b, :, idx_b, :].contiguous()
            del chol
            d_diag_d = sum64_rows((c_all_diags * c_all_diags).contiguous()).reshape(K).contiguous()
            del c_all_diags
            if return_device:
                return L_out.contiguous(), H_work.contiguous(), d_diag_d
            return L_out.cpu().contiguous(), H_work.cpu().contiguous(), d_diag_d.cpu().contiguous()
        del chol
        if return_device:
            return L_out.contiguous(), H_work.contiguous()
        return L_out.cpu().contiguous(), H_work.cpu().contiguous()

    # Default bit-exact path: CPU LAPACK Cholesky + CPU bs x bs inv + GPU/CPU ordered mm64 L_conv.
    H_work = H.detach().to(device="cpu", dtype=torch.float64).contiguous()
    H_work = (0.5 * (H_work + H_work.transpose(0, 1))).contiguous()

    diag_mean = sum64(torch.diag(H_work)) / float(K)
    if not math.isfinite(diag_mean) or diag_mean <= 0.0:
        # Degenerate zero Hessian -> identity factor (matches RTN bit-for-bit).
        out_dev = gpu_dev if (gpu_dev is not None and return_device) else torch.device("cpu")
        eye = torch.eye(K, dtype=torch.float64, device=out_dev)
        if return_d_diag:
            return eye, eye, torch.ones((K,), dtype=torch.float64, device=out_dev)
        return eye, eye

    base_damp = float(damp)
    if base_damp > 0.0:
        H_work.diagonal().add_(base_damp * diag_mean)

    chol_cpu: Optional[torch.Tensor] = None
    step_damp = max(base_damp, 1e-4)
    for _ in range(int(max_retries) + 1):
        try:
            chol_cpu = torch.linalg.cholesky(H_work)
            break
        except RuntimeError:
            step_damp *= 2.0
            H_work.diagonal().add_(step_damp * diag_mean)
    if chol_cpu is None:
        raise RuntimeError(f"block_ldl Cholesky failed after {max_retries} damping retries")

    block_nz = (chol_cpu.reshape(m, bs, m, bs) != 0.0).any(dim=(1, 3))
    active = [i for i in range(m - 1) if bool(block_nz[i + 1 :, i].any())]

    d_diag_cpu: Optional[torch.Tensor] = None
    if return_d_diag:
        idx_cpu = torch.arange(m)
        c_all_diags_cpu = chol_cpu.view(m, bs, m, bs)[idx_cpu, :, idx_cpu, :].contiguous()
        d_diag_cpu = sum64_rows((c_all_diags_cpu * c_all_diags_cpu).contiguous()).reshape(K).contiguous()

    if gpu_dev is not None:
        if not active:
            del chol_cpu
            eye = torch.eye(K, dtype=torch.float64, device=gpu_dev if return_device else torch.device("cpu"))
            h_ret = H_work.to(gpu_dev).contiguous() if return_device else H_work.contiguous()
            if return_d_diag:
                assert d_diag_cpu is not None
                d_ret = d_diag_cpu.to(gpu_dev).contiguous() if return_device else d_diag_cpu
                return eye, h_ret, d_ret
            return eye, h_ret

        # Compute exact CPU bs x bs inverses (identical to pure-CPU reference, <2ms total)
        # and run the heavy L_out[e:K, s:e] = mm64(c_sub, c_diag_inv) on GPU (0-ULP identical).
        c_diag_inv_list = [
            torch.linalg.inv(chol_cpu[i * bs : (i + 1) * bs, i * bs : (i + 1) * bs].contiguous()).contiguous()
            for i in active
        ]
        c_diag_invs_d = torch.stack(c_diag_inv_list, dim=0).to(gpu_dev).contiguous()
        del c_diag_inv_list
        chol_d = chol_cpu.to(gpu_dev).contiguous()
        del chol_cpu

        L_out_d = torch.zeros((K, K), dtype=torch.float64, device=gpu_dev)
        idx_b = torch.arange(m, device=gpu_dev)
        L_out_d.view(m, bs, m, bs)[idx_b, :, idx_b, :] = torch.eye(bs, dtype=torch.float64, device=gpu_dev)
        for pos, i in enumerate(active):
            s = i * bs
            e = s + bs
            ordered_gemm_hip.mm64_ordered(
                chol_d[e:K, s:e], c_diag_invs_d[pos], out=L_out_d[e:K, s:e], device=gpu_dev
            )
        del chol_d, c_diag_invs_d
        require(finite(L_out_d), "nonfinite block_ldl result")
        if return_d_diag:
            assert d_diag_cpu is not None
            if return_device:
                return L_out_d.contiguous(), H_work.to(gpu_dev).contiguous(), d_diag_cpu.to(gpu_dev).contiguous()
            return L_out_d.cpu().contiguous(), H_work.contiguous(), d_diag_cpu
        if return_device:
            return L_out_d.contiguous(), H_work.to(gpu_dev).contiguous()
        return L_out_d.cpu().contiguous(), H_work.contiguous()

    # Pure CPU fallback when no HIP device is requested/available.
    L_out = torch.zeros((K, K), dtype=torch.float64)
    eye_b = torch.eye(bs, dtype=torch.float64)
    for i in range(m):
        s = i * bs
        e = s + bs
        L_out[s:e, s:e] = eye_b
    for i in active:
        s = i * bs
        e = s + bs
        c_sub = chol_cpu[e:K, s:e].contiguous()
        c_diag = chol_cpu[s:e, s:e].contiguous()
        c_diag_inv = torch.linalg.inv(c_diag).contiguous()
        L_out[e:K, s:e] = mm64(c_sub, c_diag_inv)

    if return_d_diag:
        assert d_diag_cpu is not None
        return L_out.contiguous(), H_work.contiguous(), d_diag_cpu
    return L_out.contiguous(), H_work.contiguous()


def hessian_weighted_error(
    W: torch.Tensor,
    W_hat: torch.Tensor,
    H: torch.Tensor,
    *,
    device: Optional[torch.device | str] = None,
    math_mode: str = "exact",
) -> float:
    """Compute quadratic output objective ``tr((W - W_hat) H (W - W_hat)^T)``."""
    fast = is_fast_math(math_mode)
    gpu_dev = _resolve_gpu_device(H, device, math_mode=math_mode)
    if fast:
        dev = gpu_dev if gpu_dev is not None else torch.device("cpu")
        dt = math_dtype(math_mode)
        E = W.detach().to(device=dev, dtype=dt) - W_hat.detach().to(device=dev, dtype=dt)
        H_t = H.detach().to(device=dev, dtype=dt)
        EH = fast_mm(E, H_t)
        return float(fast_dot(E, EH, dtype=torch.float64))

    if gpu_dev is not None:
        E = W.detach().to(device=gpu_dev, dtype=torch.float64) - W_hat.detach().to(device=gpu_dev, dtype=torch.float64)
        H64 = H.detach().to(device=gpu_dev, dtype=torch.float64).contiguous()
        EH = mm64(E.contiguous(), H64)
        return float(dot64(E, EH))
    E = W.detach().to(device="cpu", dtype=torch.float64) - W_hat.detach().to(device="cpu", dtype=torch.float64)
    H64 = H.detach().to(device="cpu", dtype=torch.float64).contiguous()
    EH = mm64(E.contiguous(), H64)
    return float(dot64(E, EH))


def refit_scales_hessian(
    W_target: torch.Tensor,
    q_i8: torch.Tensor,
    scales_init: torch.Tensor,
    H: torch.Tensor,
    *,
    scale_mode: str,
    group_size: int,
    scale_dtype: str,
    eps: float = 1e-30,
    device: Optional[torch.device | str] = None,
    math_mode: str = "exact",
) -> torch.Tensor:
    """Hessian-weighted least-squares scale refit with strict non-degradation guard.

    For ``per_channel``, solves ``s_r* = (W_r H . q_r) / (q_r H . q_r)`` per row
    and accepts ``s_r*`` (after casting to ``scale_dtype``) only when it strictly
    reduces that row's Hessian-weighted error ``(W_r - s q_r) H (W_r - s q_r)^T``.
    """
    N, K = int(W_target.shape[0]), int(W_target.shape[1])
    fast = is_fast_math(math_mode)
    gpu_dev = _resolve_gpu_device(H, device, need_sum_hip=not fast, math_mode=math_mode)

    if fast:
        dev = gpu_dev if gpu_dev is not None else torch.device("cpu")
        dt = math_dtype(math_mode)
        W_t = W_target.detach().to(device=dev, dtype=dt).contiguous()
        Q_t = q_i8.detach().to(device=dev, dtype=dt).contiguous()
        H_t = H.detach().to(device=dev, dtype=dt).contiguous()

        if scale_mode == "per_channel":
            s_init = scales_init.detach().to(device="cpu").reshape(N).clone()
            s_old_f64_cpu = s_init.to(dtype=torch.float64)
            WH = fast_mm(W_t, H_t)
            QH = fast_mm(Q_t, H_t)
            # Final 1D reductions in FP64 avoid FP32 cancellation at negligible (<1 ms) cost.
            num_cpu = fast_sum_rows(WH * Q_t, dtype=torch.float64).cpu()  # [N]
            den_cpu = fast_sum_rows(QH * Q_t, dtype=torch.float64).cpu()  # [N]
            valid = (num_cpu > 0.0) & (den_cpu > eps)
            raw = torch.where(valid, num_cpu / den_cpu.clamp_min(eps), s_old_f64_cpu)
            s_cand = _cast_scale_dtype(raw.to(dtype=torch.float32), scale_dtype)
            s_old_d = s_old_f64_cpu.to(device=dev, dtype=dt)
            s_cand_d = s_cand.to(device=dev, dtype=dt)
            del H_t

            dw = W_t - s_old_d[:, None] * Q_t
            dh = WH - s_old_d[:, None] * QH
            prod = dw * dh
            del dw, dh
            e_old = fast_sum_rows(prod, dtype=torch.float64).cpu()
            del prod

            dw = W_t - s_cand_d[:, None] * Q_t
            dh = WH - s_cand_d[:, None] * QH
            prod = dw * dh
            del dw, dh, W_t, Q_t, WH, QH
            e_new = fast_sum_rows(prod, dtype=torch.float64).cpu()
            del prod
            accept = valid & (e_new < e_old)
            return torch.where(accept, s_cand, s_init).contiguous()

        if scale_mode == "fixed":
            s_init = scales_init.detach().to(device="cpu").reshape(1).clone()
            s_old = float(s_init.to(dtype=torch.float64).item())
            WH = fast_mm(W_t, H_t)
            QH = fast_mm(Q_t, H_t)
            num = fast_dot(WH, Q_t, dtype=torch.float64)
            den = fast_dot(QH, Q_t, dtype=torch.float64)
            if num <= 0.0 or den <= eps:
                return s_init
            s_cand = _cast_scale_dtype(torch.tensor([num / den], dtype=torch.float32), scale_dtype)
            s_new = float(s_cand.to(dtype=torch.float64).item())
            e_old = fast_dot(W_t - s_old * Q_t, WH - s_old * QH, dtype=torch.float64)
            e_new = fast_dot(W_t - s_new * Q_t, WH - s_new * QH, dtype=torch.float64)
            return s_cand if e_new < e_old else s_init

        if scale_mode == "per_128":
            G = int(group_size)
            n_g = K // G
            s_init = scales_init.detach().to(device="cpu").reshape(N, n_g).clone()
            W_g = W_t.reshape(N, n_g, G)
            Q_g = Q_t.reshape(N, n_g, G)
            num_cpu = fast_sum_rows(W_g * Q_g, dtype=torch.float64).cpu()
            den_cpu = fast_sum_rows(Q_g * Q_g, dtype=torch.float64).cpu()
            valid = (num_cpu > 0.0) & (den_cpu > eps)
            s_old_f64_cpu = s_init.to(dtype=torch.float64)
            raw = torch.where(valid, num_cpu / den_cpu.clamp_min(eps), s_old_f64_cpu)
            s_cand = _cast_scale_dtype(raw.to(dtype=torch.float32), scale_dtype)
            w_old = (Q_g * s_old_f64_cpu.to(device=dev, dtype=dt).unsqueeze(-1)).reshape(N, K)
            w_new = (Q_g * s_cand.to(device=dev, dtype=dt).unsqueeze(-1)).reshape(N, K)
            e_old = hessian_weighted_error(W_t, w_old, H_t, device=dev, math_mode=math_mode)
            e_new = hessian_weighted_error(W_t, w_new, H_t, device=dev, math_mode=math_mode)
            return s_cand if e_new < e_old else s_init

        raise ValueError(f"Unknown scale_mode={scale_mode!r}")

    if gpu_dev is not None:
        W64 = W_target.detach().to(device=gpu_dev, dtype=torch.float64).contiguous()
        Q64 = q_i8.detach().to(device=gpu_dev, dtype=torch.float64).contiguous()
        H64 = H.detach().to(device=gpu_dev, dtype=torch.float64).contiguous()

        if scale_mode == "per_channel":
            s_init = scales_init.detach().to(device="cpu").reshape(N).clone()
            s_old_f64_cpu = s_init.to(dtype=torch.float64)
            WH = mm64(W64, H64)
            QH = mm64(Q64, H64)
            num_cpu = sum64_rows(WH * Q64).cpu()  # [N]
            den_cpu = sum64_rows(QH * Q64).cpu()  # [N]
            valid = (num_cpu > 0.0) & (den_cpu > eps)
            raw = torch.where(valid, num_cpu / den_cpu.clamp_min(eps), s_old_f64_cpu)
            s_cand = _cast_scale_dtype(raw.to(dtype=torch.float32), scale_dtype)
            s_old_d = s_old_f64_cpu.to(device=gpu_dev)
            s_cand_d = s_cand.to(device=gpu_dev, dtype=torch.float64)
            del H64

            dw = W64 - s_old_d[:, None] * Q64
            dh = WH - s_old_d[:, None] * QH
            prod = dw * dh
            del dw, dh
            e_old = sum64_rows(prod).cpu()
            del prod

            dw = W64 - s_cand_d[:, None] * Q64
            dh = WH - s_cand_d[:, None] * QH
            prod = dw * dh
            del dw, dh, W64, Q64, WH, QH
            e_new = sum64_rows(prod).cpu()
            del prod
            accept = valid & (e_new < e_old)
            out = torch.where(accept, s_cand, s_init)
            return out.contiguous()

        if scale_mode == "fixed":
            s_init = scales_init.detach().to(device="cpu").reshape(1).clone()
            s_old = float(s_init.to(dtype=torch.float64).item())
            WH = mm64(W64, H64)
            QH = mm64(Q64, H64)
            num = dot64(WH, Q64)
            den = dot64(QH, Q64)
            if num <= 0.0 or den <= eps:
                return s_init
            s_cand = _cast_scale_dtype(torch.tensor([num / den], dtype=torch.float32), scale_dtype)
            s_new = float(s_cand.to(dtype=torch.float64).item())
            e_old = hessian_weighted_error(W64, s_old * Q64, H64, device=gpu_dev)
            e_new = hessian_weighted_error(W64, s_new * Q64, H64, device=gpu_dev)
            return s_cand if e_new < e_old else s_init

        if scale_mode == "per_128":
            G = int(group_size)
            n_g = K // G
            s_init = scales_init.detach().to(device="cpu").reshape(N, n_g).clone()
            W_g = W64.reshape(N, n_g, G)
            Q_g = Q64.reshape(N, n_g, G)
            num_cpu = sum64_rows(W_g * Q_g).cpu()
            den_cpu = sum64_rows(Q_g * Q_g).cpu()
            valid = (num_cpu > 0.0) & (den_cpu > eps)
            s_old_f64_cpu = s_init.to(dtype=torch.float64)
            raw = torch.where(valid, num_cpu / den_cpu.clamp_min(eps), s_old_f64_cpu)
            s_cand = _cast_scale_dtype(raw.to(dtype=torch.float32), scale_dtype)
            w_old = (Q_g * s_old_f64_cpu.to(device=gpu_dev).unsqueeze(-1)).reshape(N, K)
            w_new = (Q_g * s_cand.to(device=gpu_dev, dtype=torch.float64).unsqueeze(-1)).reshape(N, K)
            e_old = hessian_weighted_error(W64, w_old, H64, device=gpu_dev)
            e_new = hessian_weighted_error(W64, w_new, H64, device=gpu_dev)
            return s_cand if e_new < e_old else s_init

        raise ValueError(f"Unknown scale_mode={scale_mode!r}")

    W64 = W_target.detach().to(device="cpu", dtype=torch.float64).contiguous()
    Q64 = q_i8.detach().to(device="cpu", dtype=torch.float64).contiguous()
    H64 = H.detach().to(device="cpu", dtype=torch.float64).contiguous()

    if scale_mode == "per_channel":
        s_init = scales_init.detach().to(device="cpu").reshape(N).clone()
        s_old_f64 = s_init.to(dtype=torch.float64)
        WH = mm64(W64, H64)
        QH = mm64(Q64, H64)
        num = sum64_rows(WH * Q64)  # [N]
        den = sum64_rows(QH * Q64)  # [N]
        valid = (num > 0.0) & (den > eps)
        raw = torch.where(valid, num / den.clamp_min(eps), s_old_f64)
        s_cand = _cast_scale_dtype(raw.to(dtype=torch.float32), scale_dtype)
        s_cand_f64 = s_cand.to(dtype=torch.float64)
        del H64

        dw = W64 - s_old_f64[:, None] * Q64
        dh = WH - s_old_f64[:, None] * QH
        prod = dw * dh
        del dw, dh
        e_old = sum64_rows(prod)
        del prod

        dw = W64 - s_cand_f64[:, None] * Q64
        dh = WH - s_cand_f64[:, None] * QH
        prod = dw * dh
        del dw, dh, W64, Q64, WH, QH
        e_new = sum64_rows(prod)
        del prod
        accept = valid & (e_new < e_old)
        out = torch.where(accept, s_cand, s_init)
        return out.contiguous()

    if scale_mode == "fixed":
        s_init = scales_init.detach().to(device="cpu").reshape(1).clone()
        s_old = float(s_init.to(dtype=torch.float64).item())
        WH = mm64(W64, H64)
        QH = mm64(Q64, H64)
        num = dot64(WH, Q64)
        den = dot64(QH, Q64)
        if num <= 0.0 or den <= eps:
            return s_init
        s_cand = _cast_scale_dtype(torch.tensor([num / den], dtype=torch.float32), scale_dtype)
        s_new = float(s_cand.to(dtype=torch.float64).item())
        e_old = hessian_weighted_error(W64, s_old * Q64, H64)
        e_new = hessian_weighted_error(W64, s_new * Q64, H64)
        return s_cand if e_new < e_old else s_init

    if scale_mode == "per_128":
        G = int(group_size)
        n_g = K // G
        s_init = scales_init.detach().to(device="cpu").reshape(N, n_g).clone()
        W_g = W64.reshape(N, n_g, G)
        Q_g = Q64.reshape(N, n_g, G)
        num = sum64_rows(W_g * Q_g)
        den = sum64_rows(Q_g * Q_g)
        valid = (num > 0.0) & (den > eps)
        s_old_f64 = s_init.to(dtype=torch.float64)
        raw = torch.where(valid, num / den.clamp_min(eps), s_old_f64)
        s_cand = _cast_scale_dtype(raw.to(dtype=torch.float32), scale_dtype)
        w_old = (Q_g * s_old_f64.unsqueeze(-1)).reshape(N, K)
        w_new = (Q_g * s_cand.to(dtype=torch.float64).unsqueeze(-1)).reshape(N, K)
        e_old = hessian_weighted_error(W64, w_old, H64)
        e_new = hessian_weighted_error(W64, w_new, H64)
        return s_cand if e_new < e_old else s_init

    raise ValueError(f"Unknown scale_mode={scale_mode!r}")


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


def _prepare_block_col_weights(
    H_diag: torch.Tensor,
    K: int,
    *,
    device: torch.device,
    math_mode: str,
) -> torch.Tensor:
    """Normalize length-K diagonal Hessian vector into ``[K // 32, 32]`` FP32 block weights.

    Each 32-column block is scaled to unit mean and clamped to ``[0.05, 20.0]``.
    """
    w_all = H_diag.detach().to(device="cpu", dtype=torch.float64).reshape(K).clamp_min(0.0)
    k32 = K // BLOCK_WEIGHTS
    w_blocks = w_all.reshape(k32, BLOCK_WEIGHTS).contiguous()
    if is_fast_math(math_mode):
        means = fast_sum_rows(w_blocks, dtype=torch.float64) / float(BLOCK_WEIGHTS)
    else:
        means = sum64_rows(w_blocks) / float(BLOCK_WEIGHTS)
    valid = torch.isfinite(means) & (means > 0.0)
    safe_means = torch.where(valid, means, torch.ones_like(means))
    normed = (w_blocks / safe_means.unsqueeze(-1)).clamp(0.05, 20.0)
    normed = torch.where(valid.unsqueeze(-1), normed, torch.ones_like(normed))
    return normed.to(device=device, dtype=torch.float32).contiguous()


def quantize_blocks_ldlq(
    W_work: torch.Tensor,
    L_factor: torch.Tensor,
    tp_i8: np.ndarray,
    cfg: SRDConfig,
    *,
    bands: Sequence[BandSpec],
    band_block_scales: Sequence[Optional[torch.Tensor]],
    dense_scales: Optional[torch.Tensor] = None,
    H_diag: Optional[torch.Tensor] = None,
    lut_cache: Optional[Dict[str, Any]] = None,
    lut_by_k: Optional[Dict[int, Dict[str, Any]]] = None,
    tp_biased_d: torch.Tensor,
    lib: Optional[ctypes.CDLL],
    device: torch.device,
) -> Tuple[np.ndarray, torch.Tensor, Optional[np.ndarray], torch.Tensor]:
    """Run reverse-order 32-column block LDLQ across ``bands`` on ``W_work[N, K]``.

    Parameters
    ----------
    W_work:
        Weight matrix ``[N, K]`` (already balanced, rotated, and row-permuted if
        N-banding is active).
    L_factor:
        Block-unit lower-triangular LDL factor ``[K, K]`` (CPU or GPU)
        from :func:`block_ldl`.
    bands:
        Contiguous row slices covering ``[0, N)``. Any Dense INT8 band must come
        first (rows ``[0, dense_rows)``).
    band_block_scales:
        For each SRD band ``b``, ``[b.num_rows, K // 32]`` FP32 block scales;
        ``None`` for Dense INT8 bands.
    dense_scales:
        Per-row INT8 scales ``[dense_rows]`` if a Dense INT8 band is present.

    Returns
    -------
    ``(srd_payloads_u32, srd_q_i8_cpu, dense_q_i8_or_None, w_hat_work_f32_cpu)``
    """
    N, K = int(W_work.shape[0]), int(W_work.shape[1])
    bs = int(cfg.ldlq_block_size)
    if K % bs != 0 or bs % BLOCK_WEIGHTS != 0:
        raise ValueError(f"K={K} must be divisible by ldlq_block_size={bs} (multiple of {BLOCK_WEIGHTS})")
    K32 = K // BLOCK_WEIGHTS
    k32_per_bs = bs // BLOCK_WEIGHTS
    n_blocks = K // bs

    dense_rows = sum(b.num_rows for b in bands if b.is_dense_int8)
    srd_rows = N - dense_rows

    local_lut_by_k: Dict[int, Dict[str, Any]] = dict(lut_by_k) if lut_by_k is not None else {}
    if lut_cache is not None and "k_grid" in lut_cache:
        local_lut_by_k[int(lut_cache["k_grid"])] = lut_cache

    fast = is_fast_math(cfg.math_mode)
    use_gpu_sweep = device.type == "cuda" and (fast or ordered_gemm_hip.is_available(device))
    col_w_blocks: Optional[torch.Tensor] = None
    weighted_refine_m: Optional[int] = None
    if cfg.ldlq_intra_block_hessian_weight and H_diag is not None:
        col_w_blocks = _prepare_block_col_weights(H_diag, K, device=device, math_mode=cfg.math_mode)
        weighted_refine_m = int(cfg.ldlq_weighted_refine_m)

    if use_gpu_sweep:
        # GPU-resident LDLQ sweep:
        # - exact:     FP64 W_d, L_d, E_raw_d with bit-exact zero-copy strided ordered_gemm_hip
        # - fast_fp64: FP64 W_d, L_d, E_raw_d with native rocBLAS fast_mm (FMA / Split-K)
        # - fast_fp32: FP32 W_d, L_d, E_raw_d with native rocBLAS fast_mm (50% VRAM, ~20x faster)
        sweep_dt = math_dtype(cfg.math_mode)
        W_f32_tmp = W_work.detach().to(device=device, dtype=torch.float32).contiguous()
        if sweep_dt == torch.float32:
            W_acc_d = W_f32_tmp
        else:
            W_acc_d = W_f32_tmp.to(dtype=torch.float64).contiguous()
            del W_f32_tmp
        L_d = L_factor.detach().to(device=device, dtype=sweep_dt).contiguous()

        E_raw_d = torch.zeros((N, K), dtype=sweep_dt, device=device)
        w_hat_work_d = torch.zeros((N, K), dtype=torch.float32, device=device)
        srd_payloads_d = torch.zeros((srd_rows, K32, 4), dtype=torch.int32, device=device)
        srd_q_i8_d = torch.zeros((srd_rows, K), dtype=torch.int8, device=device)
        dense_q_i8: Optional[np.ndarray] = (
            np.zeros((dense_rows, K), dtype=np.int8) if dense_rows > 0 else None
        )
        band_block_scales_d: List[Optional[torch.Tensor]] = [
            None if s is None else s.detach().to(device=device, dtype=torch.float32).contiguous()
            for s in band_block_scales
        ]

        # Precompute block-column non-zero mask once to avoid per-step GPU->CPU syncs.
        l_block_nz = (L_d.reshape(n_blocks, bs, n_blocks, bs) != 0.0).any(dim=(1, 3)).cpu()

        for b in range(n_blocks - 1, -1, -1):
            c0 = b * bs
            c1 = c0 + bs
            k32_0 = b * k32_per_bs
            k32_1 = k32_0 + k32_per_bs

            if b < n_blocks - 1 and bool(l_block_nz[b + 1 :, b].any()):
                if fast:
                    delta_d = fast_mm(E_raw_d[:, c1:K], L_d[c1:K, c0:c1])
                else:
                    # Zero-copy strided views: E_raw_d[:, c1:K] and L_d[c1:K, c0:c1] have stride(1) == 1.
                    delta_d = ordered_gemm_hip.mm64_ordered(
                        E_raw_d[:, c1:K], L_d[c1:K, c0:c1], device=device
                    )
                W_b_adj_d = (W_acc_d[:, c0:c1] + delta_d).to(dtype=torch.float32).contiguous()
                del delta_d
            else:
                W_b_adj_d = W_acc_d[:, c0:c1].to(dtype=torch.float32).contiguous()

            for band, b_scales_d in zip(bands, band_block_scales_d):
                s, e = band.start, band.end
                m_rows = band.num_rows
                if m_rows <= 0:
                    continue
                if band.is_dense_int8:
                    assert dense_scales is not None and dense_q_i8 is not None
                    q_blk, wh_blk = quantize_dense_int8_block(W_b_adj_d[s:e].cpu(), dense_scales[s:e])
                    dense_q_i8[s:e, c0:c1] = q_blk.numpy()
                    w_hat_work_d[s:e, c0:c1] = wh_blk.to(device=device)
                else:
                    assert b_scales_d is not None
                    blk_s_d = b_scales_d[:, k32_0:k32_1].contiguous()
                    blk_s_flat_d = blk_s_d.reshape(m_rows * k32_per_bs, 1)
                    band_lut = _get_lut_for_preset(band.preset, tp_i8, device, local_lut_by_k)

                    band_refine_m = (
                        min(weighted_refine_m, int(FAST_ENCODER_PRESETS[band.preset]["refine_M"]))
                        if (weighted_refine_m is not None and band.preset == "fast" and len(bands) > 1)
                        else weighted_refine_m
                    )
                    if col_w_blocks is not None and k32_per_bs == 1:
                        pay_d, _ = encode_srd_fast(
                            W_b_adj_d[s:e].contiguous(),
                            tp_i8,
                            blk_s_flat_d,
                            dmode=cfg.dmode,
                            preset=band.preset,
                            lut_cache=band_lut,
                            lib=lib,
                            device=device,
                            batch_blocks=cfg.batch_blocks,
                            return_device=True,
                            refine_M=band_refine_m,
                            col_weights_32=col_w_blocks[k32_0],
                        )
                        pay_blk_d = pay_d.reshape(m_rows, 1, 4)
                    elif col_w_blocks is not None:
                        sub_pays = []
                        for sub in range(k32_per_bs):
                            p_sub, _ = encode_srd_fast(
                                W_b_adj_d[s:e, sub * BLOCK_WEIGHTS : (sub + 1) * BLOCK_WEIGHTS].contiguous(),
                                tp_i8,
                                blk_s_d[:, sub : sub + 1].contiguous(),
                                dmode=cfg.dmode,
                                preset=band.preset,
                                lut_cache=band_lut,
                                lib=lib,
                                device=device,
                                batch_blocks=cfg.batch_blocks,
                                return_device=True,
                                refine_M=band_refine_m,
                                col_weights_32=col_w_blocks[k32_0 + sub],
                            )
                            sub_pays.append(p_sub.reshape(m_rows, 1, 4))
                        pay_blk_d = torch.cat(sub_pays, dim=1).contiguous()
                    else:
                        pay_d, _ = encode_srd_fast(
                            W_b_adj_d[s:e].contiguous(),
                            tp_i8,
                            blk_s_flat_d,
                            dmode=cfg.dmode,
                            preset=band.preset,
                            lut_cache=band_lut,
                            lib=lib,
                            device=device,
                            batch_blocks=cfg.batch_blocks,
                            return_device=True,
                        )
                        pay_blk_d = pay_d.reshape(m_rows, k32_per_bs, 4)
                    q_blk_d = decode_srd_gpu(pay_blk_d, tp_biased_d, cfg.dmode, lib=lib).reshape(
                        m_rows, k32_per_bs, BLOCK_WEIGHTS
                    )
                    wh_blk_d = (q_blk_d.to(dtype=torch.float32) * blk_s_d.unsqueeze(-1)).reshape(m_rows, bs)

                    rd_s = s - dense_rows
                    rd_e = e - dense_rows
                    srd_payloads_d[rd_s:rd_e, k32_0:k32_1, :] = pay_blk_d
                    srd_q_i8_d[rd_s:rd_e, c0:c1] = q_blk_d.reshape(m_rows, bs)
                    w_hat_work_d[s:e, c0:c1] = wh_blk_d

            # Record RAW residual E_b = W_b - W_hat_b on GPU for subsequent blocks j < b.
            if sweep_dt == torch.float32:
                E_raw_d[:, c0:c1] = W_acc_d[:, c0:c1] - w_hat_work_d[:, c0:c1]
            else:
                E_raw_d[:, c0:c1] = W_acc_d[:, c0:c1] - w_hat_work_d[:, c0:c1].to(dtype=torch.float64)

        require(finite(E_raw_d), "nonfinite LDLQ residual")
        del W_acc_d, L_d, E_raw_d, band_block_scales_d
        srd_payloads = (
            srd_payloads_d.cpu().numpy().view(np.uint32).reshape(srd_rows, K32, 4).copy()
        )
        del srd_payloads_d
        srd_q_i8 = srd_q_i8_d.cpu().contiguous()
        del srd_q_i8_d
        w_hat_work = w_hat_work_d.cpu().contiguous()
        del w_hat_work_d
        return srd_payloads, srd_q_i8, dense_q_i8, w_hat_work

    # Pure-CPU fallback path (when device is CPU or ordered_gemm_hip is unavailable in exact mode).
    sweep_dt = math_dtype(cfg.math_mode)
    W_f32 = W_work.detach().to(device="cpu", dtype=torch.float32).contiguous()
    W_acc = W_f32 if sweep_dt == torch.float32 else W_f32.to(dtype=torch.float64).contiguous()
    L_cpu = L_factor.detach().to(device="cpu", dtype=sweep_dt).contiguous()

    # Raw residual buffer E_j = W_j - W_hat_j (NOT W_adj - W_hat).
    E_raw = torch.zeros((N, K), dtype=sweep_dt)
    w_hat_work = torch.zeros((N, K), dtype=torch.float32)

    srd_payloads = np.zeros((srd_rows, K32, 4), dtype=np.uint32)
    srd_q_i8 = torch.zeros((srd_rows, K), dtype=torch.int8)
    dense_q_i8 = np.zeros((dense_rows, K), dtype=np.int8) if dense_rows > 0 else None

    for b in range(n_blocks - 1, -1, -1):
        c0 = b * bs
        c1 = c0 + bs
        k32_0 = b * k32_per_bs
        k32_1 = k32_0 + k32_per_bs

        if b < n_blocks - 1:
            # L_slice = L[c1:K, c0:c1] (NO transpose for [N, K] weights!)
            L_slice = L_cpu[c1:K, c0:c1].contiguous()
            if bool((L_slice != 0.0).any()):
                E_tail = E_raw[:, c1:K].contiguous()
                delta = fast_mm(E_tail, L_slice) if fast else mm64(E_tail, L_slice)
                W_b_adj = (W_acc[:, c0:c1] + delta).to(dtype=torch.float32).contiguous()
            else:
                W_b_adj = W_f32[:, c0:c1].contiguous()
        else:
            W_b_adj = W_f32[:, c0:c1].contiguous()

        for band, b_scales in zip(bands, band_block_scales):
            s, e = band.start, band.end
            m_rows = band.num_rows
            if m_rows <= 0:
                continue
            if band.is_dense_int8:
                assert dense_scales is not None and dense_q_i8 is not None
                q_blk, wh_blk = quantize_dense_int8_block(W_b_adj[s:e], dense_scales[s:e])
                dense_q_i8[s:e, c0:c1] = q_blk.numpy()
                w_hat_work[s:e, c0:c1] = wh_blk
            else:
                assert b_scales is not None
                blk_s = b_scales[:, k32_0:k32_1].contiguous()
                blk_s_flat = blk_s.reshape(m_rows * k32_per_bs, 1)
                band_lut = _get_lut_for_preset(band.preset, tp_i8, device, local_lut_by_k)

                band_refine_m = (
                    min(weighted_refine_m, int(FAST_ENCODER_PRESETS[band.preset]["refine_M"]))
                    if (weighted_refine_m is not None and band.preset == "fast" and len(bands) > 1)
                    else weighted_refine_m
                )
                if col_w_blocks is not None and k32_per_bs == 1:
                    pay_d, _ = encode_srd_fast(
                        W_b_adj[s:e].contiguous(),
                        tp_i8,
                        blk_s_flat,
                        dmode=cfg.dmode,
                        preset=band.preset,
                        lut_cache=band_lut,
                        lib=lib,
                        device=device,
                        batch_blocks=cfg.batch_blocks,
                        return_device=True,
                        refine_M=band_refine_m,
                        col_weights_32=col_w_blocks[k32_0],
                    )
                    pay_blk_d = pay_d.reshape(m_rows, 1, 4)
                elif col_w_blocks is not None:
                    sub_pays = []
                    for sub in range(k32_per_bs):
                        p_sub, _ = encode_srd_fast(
                            W_b_adj[s:e, sub * BLOCK_WEIGHTS : (sub + 1) * BLOCK_WEIGHTS].contiguous(),
                            tp_i8,
                            blk_s[:, sub : sub + 1].contiguous(),
                            dmode=cfg.dmode,
                            preset=band.preset,
                            lut_cache=band_lut,
                            lib=lib,
                            device=device,
                            batch_blocks=cfg.batch_blocks,
                            return_device=True,
                            refine_M=band_refine_m,
                            col_weights_32=col_w_blocks[k32_0 + sub],
                        )
                        sub_pays.append(p_sub.reshape(m_rows, 1, 4))
                    pay_blk_d = torch.cat(sub_pays, dim=1).contiguous()
                else:
                    pay_d, _ = encode_srd_fast(
                        W_b_adj[s:e].contiguous(),
                        tp_i8,
                        blk_s_flat,
                        dmode=cfg.dmode,
                        preset=band.preset,
                        lut_cache=band_lut,
                        lib=lib,
                        device=device,
                        batch_blocks=cfg.batch_blocks,
                        return_device=True,
                    )
                    pay_blk_d = pay_d.reshape(m_rows, k32_per_bs, 4)
                q_blk_d = decode_srd_gpu(pay_blk_d, tp_biased_d, cfg.dmode, lib=lib).reshape(
                    m_rows, k32_per_bs, BLOCK_WEIGHTS
                )
                wh_blk_d = (q_blk_d.to(dtype=torch.float32) * blk_s.to(device=device).unsqueeze(-1)).reshape(
                    m_rows, bs
                )

                rd_s = s - dense_rows
                rd_e = e - dense_rows
                srd_payloads[rd_s:rd_e, k32_0:k32_1, :] = (
                    pay_blk_d.cpu().numpy().view(np.uint32).reshape(m_rows, k32_per_bs, 4)
                )
                srd_q_i8[rd_s:rd_e, c0:c1] = q_blk_d.reshape(m_rows, bs).cpu()
                w_hat_work[s:e, c0:c1] = wh_blk_d.cpu()

        # Record RAW residual E_b = W_b - W_hat_b for subsequent blocks j < b.
        E_raw[:, c0:c1] = W_acc[:, c0:c1] - w_hat_work[:, c0:c1].to(dtype=sweep_dt)

    return srd_payloads, srd_q_i8, dense_q_i8, w_hat_work
