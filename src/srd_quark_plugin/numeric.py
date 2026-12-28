"""Ordered FP32/FP64 arithmetic for SRD (zero external plugin deps).

Self-contained migration of the repository's deterministic numeric contract:

* FP32 helpers round once per operation, non-fused;
* FP64 reductions (``sum64``, ``sum64_rows``, ``dot64``, ``mm64``, ``mv64``)
  accumulate strictly in **ascending C order** via the bundled compiled
  kernels (:mod:`ordered_sum_cpu` / :mod:`ordered_gemm_cpu` on CPU and
  bit-identical :mod:`ordered_sum_hip` / :mod:`ordered_gemm_hip` on ROCm/HIP),
  never via implementation-dependent ``Tensor.sum()`` / ``@`` / batched
  ``cumsum``;
* Opt-in order-relaxed helpers (``fast_sum``, ``fast_sum_rows``, ``fast_dot``,
  ``fast_mm``) are strictly gated behind ``math_mode in ("fast_fp64", "fast_fp32")``
  to trade bit-exactness for native BLAS/rocBLAS throughput (FMA / Split-K /
  parallel tree reduction) while preserving mathematical equivalence (empirical
  parity only; never used on the default ``math_mode="exact"`` path);
* Non-finite values and contract violations fail closed via :class:`Blocked`.
"""
from __future__ import annotations

import math
import threading
from typing import Optional, Tuple

import torch

_FAST_MM_LOCK = threading.Lock()

from . import ordered_gemm_cpu, ordered_gemm_hip, ordered_sum_cpu, ordered_sum_hip

VALID_MATH_MODES: Tuple[str, ...] = ("exact", "fast_fp64", "fast_fp32")

__all__ = [
    "Blocked",
    "I32MAX",
    "I32MIN",
    "VALID_MATH_MODES",
    "add32",
    "div32",
    "dot64",
    "f32",
    "f32_then_f64",
    "f64",
    "fast_dot",
    "fast_mm",
    "fast_sum",
    "fast_sum_rows",
    "finite",
    "is_fast_math",
    "math_dtype",
    "mm32",
    "mm64",
    "mul32",
    "mv64",
    "positive32",
    "require",
    "sub32",
    "sum64",
    "sum64_rows",
    "to_cpu",
    "to_device",
    "validate_math_mode",
]

I32MAX = (1 << 31) - 1
I32MIN = -(1 << 31)


class Blocked(RuntimeError):
    """The numeric contract is violated; fail closed."""


def validate_math_mode(math_mode: str) -> str:
    """Validate ``math_mode`` is one of ``('exact', 'fast_fp64', 'fast_fp32')``."""
    mode = str(math_mode)
    if mode not in VALID_MATH_MODES:
        raise ValueError(
            f"Unknown math_mode={math_mode!r}; expected one of {VALID_MATH_MODES}"
        )
    return mode


def is_fast_math(math_mode: str) -> bool:
    """Return ``True`` when ``math_mode`` opts into order-relaxed native BLAS math."""
    return validate_math_mode(math_mode) != "exact"


def math_dtype(math_mode: str) -> torch.dtype:
    """Return primary compute dtype for ``math_mode`` (FP32 for ``fast_fp32``, else FP64)."""
    mode = validate_math_mode(math_mode)
    return torch.float32 if mode == "fast_fp32" else torch.float64


def require(ok: bool, message: str) -> None:
    if not ok:
        raise Blocked(message)


def finite(x) -> bool:
    return bool(torch.isfinite(torch.as_tensor(x)).all())


def positive32(x) -> float:
    """Return ``x`` as a positive finite FP32 value (as a Python float)."""
    v = float(torch.tensor(float(x), dtype=torch.float32))
    require(math.isfinite(v) and v > 0.0, "positive finite FP32 required")
    return v


def f32(x) -> torch.Tensor:
    a = torch.as_tensor(x, dtype=torch.float32)
    require(finite(a), "nonfinite FP32 input/result")
    return a


def f64(x) -> torch.Tensor:
    a = torch.as_tensor(x, dtype=torch.float64)
    require(finite(a), "nonfinite FP64 input/result")
    return a


def to_cpu(t: torch.Tensor) -> torch.Tensor:
    """Copy a GPU tensor to CPU through a fresh pinned buffer for DMA throughput."""
    if t.device.type != "cuda":
        return t
    src = t if t.is_contiguous() else t.contiguous()
    out = torch.empty(src.shape, dtype=src.dtype, pin_memory=True)
    out.copy_(src, non_blocking=True)
    torch.cuda.current_stream(t.device).synchronize()
    return out


def to_device(t: torch.Tensor, device) -> torch.Tensor:
    """Copy a CPU tensor to GPU through pinned memory when pageable."""
    if t.device.type == "cuda":
        return t.to(device) if t.device != device else t
    if not t.is_pinned():
        t = t.pin_memory()
    return t.to(device, non_blocking=True)


def f32_then_f64(x) -> torch.Tensor:
    """Round to FP32, widen to FP64, and sweep for non-finite once."""
    a = torch.as_tensor(x, dtype=torch.float32)
    require(finite(a), "nonfinite FP32 input")
    return torch.as_tensor(a, dtype=torch.float64)


def mul32(a, b) -> torch.Tensor:
    return torch.mul(torch.as_tensor(a, dtype=torch.float32), torch.as_tensor(b, dtype=torch.float32))


def add32(a, b) -> torch.Tensor:
    return torch.add(torch.as_tensor(a, dtype=torch.float32), torch.as_tensor(b, dtype=torch.float32))


def sub32(a, b) -> torch.Tensor:
    return torch.sub(torch.as_tensor(a, dtype=torch.float32), torch.as_tensor(b, dtype=torch.float32))


def div32(a, b) -> torch.Tensor:
    return torch.div(torch.as_tensor(a, dtype=torch.float32), torch.as_tensor(b, dtype=torch.float32))


def sum64(a) -> float:
    """Ascending FP64 reduction in C order using the compiled CPU kernel."""
    flat = torch.as_tensor(a, dtype=torch.float64).reshape(-1)
    if flat.numel() == 0:
        return 0.0
    if ordered_sum_cpu.is_available():
        return ordered_sum_cpu.ordered_sum(flat)
    flat_cpu = flat.detach().cpu()
    require(finite(flat_cpu), "nonfinite FP64 input")
    s = float(flat_cpu.cumsum(0)[-1])
    require(math.isfinite(s), "nonfinite ordered reduction")
    return s


def sum64_rows(a) -> torch.Tensor:
    """Ascending FP64 sum over the last axis ``[..., K] -> [...]`` (CPU or GPU)."""
    x = torch.as_tensor(a, dtype=torch.float64)
    require(x.ndim >= 1, "sum64_rows needs at least one axis")
    if int(x.shape[-1]) == 0:
        return torch.zeros(x.shape[:-1], dtype=torch.float64, device=x.device)
    if x.device.type == "cuda" and ordered_sum_hip.is_available(x.device):
        out = ordered_sum_hip.ordered_sum_rows64(x, device=x.device)
        require(finite(out), "nonfinite ordered reduction")
        return out
    if ordered_sum_cpu.is_available():
        return ordered_sum_cpu.ordered_sum_rows(x)
    flat = x.detach().cpu().reshape(-1, int(x.shape[-1]))
    out = torch.tensor(
        [sum64(flat[i]) for i in range(int(flat.shape[0]))], dtype=torch.float64
    )
    return out.reshape(x.shape[:-1])


def dot64(a, b) -> float:
    """``sum64(a * b)``: ordered ascending FP64 inner product."""
    a = torch.as_tensor(a, dtype=torch.float64)
    b = torch.as_tensor(b, dtype=torch.float64)
    require(a.shape == b.shape, "dot shape")
    return sum64((a * b).reshape(-1))


def mm64(a, b) -> torch.Tensor:
    """``a @ b`` with ascending FP64 contraction over ``k`` (no FMA, CPU or GPU)."""
    a = torch.as_tensor(a, dtype=torch.float64)
    b = torch.as_tensor(b, dtype=torch.float64)
    require(a.ndim == 2 and b.ndim == 2 and a.shape[1] == b.shape[0], "mm64 shape")
    if a.device.type == "cuda" and b.device.type == "cuda" and a.device == b.device:
        if ordered_gemm_hip.is_available(a.device):
            c = ordered_gemm_hip.mm64_ordered(a, b, device=a.device)
            require(finite(c), "nonfinite mm64 result")
            return c
    if a.device.type == "cpu" and b.device.type == "cpu" and ordered_gemm_cpu.is_available():
        c = ordered_gemm_cpu.mm64_ordered(a, b)
        require(finite(c), "nonfinite mm64 result")
        return c
    c = torch.zeros((a.shape[0], b.shape[1]), dtype=torch.float64, device=a.device)
    for k in range(a.shape[1]):
        c = c + a[:, k, None] * b[None, k, :]
    require(finite(c), "nonfinite mm64 result")
    return c


def mv64(a, x) -> torch.Tensor:
    return mm64(a, torch.as_tensor(x, dtype=torch.float64)[:, None])[:, 0]


def mm32(a, b) -> torch.Tensor:
    a, b = f32(a), f32(b)
    require(a.ndim == 2 and b.ndim == 2 and a.shape[1] == b.shape[0], "mm32 shape")
    c = torch.zeros((a.shape[0], b.shape[1]), dtype=torch.float32, device=a.device)
    for k in range(a.shape[1]):
        c = add32(c, mul32(a[:, k, None], b[None, k, :]))
    require(finite(c), "nonfinite mm32 result")
    return c


# ---------------------------------------------------------------------------
# Opt-in order-relaxed math primitives (empirical parity only; NOT bit-exact)
# ---------------------------------------------------------------------------


def fast_sum(a, *, dtype: Optional[torch.dtype] = torch.float64) -> float:
    """Order-relaxed scalar sum (opt-in ``math_mode != 'exact'``; empirical parity only)."""
    t = torch.as_tensor(a)
    if t.numel() == 0:
        return 0.0
    s = float(torch.sum(t, dtype=dtype).item())
    require(math.isfinite(s), "nonfinite fast_sum result")
    return s


def fast_sum_rows(a, *, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
    """Order-relaxed last-axis sum ``[..., K] -> [...]`` (opt-in; empirical parity only)."""
    t = torch.as_tensor(a)
    require(t.ndim >= 1, "fast_sum_rows needs at least one axis")
    out_dt = dtype if dtype is not None else t.dtype
    if int(t.shape[-1]) == 0:
        return torch.zeros(t.shape[:-1], dtype=out_dt, device=t.device)
    out = torch.sum(t, dim=-1, dtype=dtype)
    require(finite(out), "nonfinite fast_sum_rows result")
    return out


def fast_dot(a, b, *, dtype: Optional[torch.dtype] = torch.float64) -> float:
    """Order-relaxed inner product (opt-in ``math_mode != 'exact'``; empirical parity only)."""
    ta = torch.as_tensor(a)
    tb = torch.as_tensor(b)
    require(ta.shape == tb.shape, "fast_dot shape")
    return fast_sum(ta * tb, dtype=dtype)


def fast_mm(a, b, *, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
    """Order-relaxed native BLAS/rocBLAS GEMM ``matmul(a, b)`` (FMA / Split-K allowed).

    Only for opt-in ``math_mode in ('fast_fp64', 'fast_fp32')``. Parity with
    :func:`mm64` is empirical (allows rounding / contraction-order differences).
    Serialized across worker threads on CUDA/HIP to avoid ROCm hipBLASLt
    multi-thread / multi-GPU workspace races.
    """
    ta = torch.as_tensor(a, dtype=dtype) if dtype is not None else torch.as_tensor(a)
    tb = torch.as_tensor(b, dtype=dtype) if dtype is not None else torch.as_tensor(b)
    require(ta.ndim >= 2 and tb.ndim >= 2 and ta.shape[-1] == tb.shape[-2], "fast_mm shape")
    if ta.is_cuda:
        with _FAST_MM_LOCK:
            with torch.cuda.device(ta.device):
                out = torch.matmul(ta, tb)
                torch.cuda.synchronize(ta.device)
    else:
        out = torch.matmul(ta, tb)
    require(finite(out), "nonfinite fast_mm result")
    return out
