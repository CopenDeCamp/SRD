"""Deterministic ascending FP64 matrix multiply (``mm64_ordered``) on CPU.

Compiles ``kernels/ordered_gemm_kernel_cpu.cpp`` with ``-ffp-contract=off`` and
``-fno-fast-math`` so every output element computes:

    acc = 0.0
    for k in range(K):
        acc = acc + A[i, k] * B[k, j]

with separate multiply and add rounding (no FMA, no partial-sum reassociation).
Vectorizes strictly across independent output columns (AVX-512 when host CPU
supports it) and parallelizes across rows with OpenMP.
"""
from __future__ import annotations

import ctypes
import hashlib
import os
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import torch

__all__ = [
    "BUILD_FLAGS",
    "OrderedGemmCpuStatus",
    "OrderedGemmCpuUnavailable",
    "build",
    "has_avx512",
    "is_available",
    "mm64_ordered",
    "status",
]

_HERE = Path(__file__).resolve().parent
_SOURCE = _HERE / "kernels" / "ordered_gemm_kernel_cpu.cpp"
_FORMAT = "srd_ordered_gemm_cpu_v1"

BUILD_FLAGS: Tuple[str, ...] = (
    "-O3",
    "-ffp-contract=off",
    "-fno-fast-math",
    "-fPIC",
    "-shared",
    "-std=c++17",
    "-fopenmp",
)


def _host_has_avx512() -> bool:
    try:
        text = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore")
        return "avx512f" in text and "avx512dq" in text
    except Exception:
        return False


def _resolve_cxx() -> str:
    env_cc = os.environ.get("SRD_CXX") or os.environ.get("CB10_CXX") or os.environ.get("CXX")
    if env_cc:
        return env_cc
    which_cc = shutil.which("g++")
    if which_cc:
        return which_cc
    return "/usr/bin/g++"


_CC = _resolve_cxx()
_SIMD_FLAGS: Tuple[str, ...] = ("-mavx512f", "-mavx512dq") if _host_has_avx512() else ()


class OrderedGemmCpuUnavailable(RuntimeError):
    """Raised when the ordered CPU GEMM kernel cannot be built, loaded, or used."""


@dataclass
class OrderedGemmCpuStatus:
    available: bool
    reason: str
    library: Optional[str] = None
    build_command: Optional[str] = None
    build_seconds: float = 0.0
    from_cache: bool = False
    avx512: bool = False

    def to_dict(self) -> dict:
        return {
            "format": _FORMAT,
            "available": self.available,
            "reason": self.reason,
            "library": self.library,
            "build_command": self.build_command,
            "build_seconds": round(self.build_seconds, 3),
            "from_cache": self.from_cache,
            "avx512": self.avx512,
        }


_STATUS: Optional[OrderedGemmCpuStatus] = None
_LIB: Optional[ctypes.CDLL] = None


def _cache_root() -> Path:
    configured = os.environ.get("SRD_CACHE_DIR") or os.environ.get("AXIOQ_KERNEL_CACHE")
    return Path(configured) if configured else Path("/tmp/opencode/srd-hip")


def _source_hash() -> str:
    digest = hashlib.sha256()
    digest.update(_SOURCE.read_bytes())
    digest.update("\n".join(BUILD_FLAGS).encode("utf-8"))
    digest.update("\n".join(_SIMD_FLAGS).encode("utf-8"))
    digest.update(_CC.encode("utf-8"))
    return digest.hexdigest()[:16]


def _bind(lib: ctypes.CDLL) -> None:
    lib.axioq_gemm_cpu_has_avx512.restype = ctypes.c_int
    lib.axioq_gemm_cpu_has_avx512.argtypes = []
    lib.axioq_gemm_cpu_lanes.restype = ctypes.c_long
    lib.axioq_gemm_cpu_lanes.argtypes = []
    lib.axioq_gemm_ordered.restype = ctypes.c_int
    lib.axioq_gemm_ordered.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_long,
        ctypes.c_long,
        ctypes.c_long,
        ctypes.c_int,
    ]


def build(*, rebuild: bool = False) -> OrderedGemmCpuStatus:
    global _STATUS, _LIB
    if _STATUS is not None and _LIB is not None and not rebuild:
        return _STATUS
    if not Path(_CC).is_file():
        _STATUS = OrderedGemmCpuStatus(available=False, reason=f"compiler not found at {_CC}")
        return _STATUS

    root = _cache_root()
    root.mkdir(parents=True, exist_ok=True)
    tag = _source_hash()
    library = root / f"libsrd_ordered_gemm_cpu_{tag}.so"
    log = library.with_suffix(".build.log")
    command = [_CC, *BUILD_FLAGS, *_SIMD_FLAGS, "-o", str(library), str(_SOURCE)]
    command_text = " ".join(command)

    started = time.perf_counter()
    from_cache = True
    if rebuild or not library.is_file():
        from_cache = False
        result = subprocess.run(command, capture_output=True, text=True, timeout=900)
        log.write_text(
            f"# {_FORMAT}\n$ {command_text}\n\nexit={result.returncode}\n"
            f"--- stdout ---\n{result.stdout}\n--- stderr ---\n{result.stderr}\n",
            encoding="utf-8",
        )
        if result.returncode != 0 or not library.is_file():
            _STATUS = OrderedGemmCpuStatus(
                available=False,
                reason=f"build failed (exit {result.returncode}); see {log}",
                build_command=command_text,
            )
            return _STATUS
    elapsed = time.perf_counter() - started

    try:
        lib = ctypes.CDLL(str(library))
        _bind(lib)
    except Exception as exc:  # pragma: no cover
        _STATUS = OrderedGemmCpuStatus(
            available=False,
            reason=f"load failed: {type(exc).__name__}: {exc}",
            library=str(library),
            build_command=command_text,
        )
        return _STATUS

    _LIB = lib
    _STATUS = OrderedGemmCpuStatus(
        available=True,
        reason="ok",
        library=str(library),
        build_command=command_text,
        build_seconds=elapsed,
        from_cache=from_cache,
        avx512=bool(lib.axioq_gemm_cpu_has_avx512()),
    )
    return _STATUS


def is_available() -> bool:
    return build().available


def has_avx512() -> bool:
    state = build()
    return bool(state.available and state.avx512)


def status() -> Optional[dict]:
    return None if _STATUS is None else _STATUS.to_dict()


def mm64_ordered(a: torch.Tensor, b: torch.Tensor, *, threads: int = 0) -> torch.Tensor:
    """Ascending FP64 ``a @ b`` on CPU without FMA or k-reassociation."""
    state = build()
    if not state.available or _LIB is None:
        raise OrderedGemmCpuUnavailable(state.reason)
    a_c = torch.as_tensor(a, dtype=torch.float64).detach().cpu().contiguous()
    b_c = torch.as_tensor(b, dtype=torch.float64).detach().cpu().contiguous()
    if a_c.ndim != 2 or b_c.ndim != 2 or a_c.shape[1] != b_c.shape[0]:
        raise ValueError(f"Incompatible shapes for mm64_ordered: {tuple(a_c.shape)} @ {tuple(b_c.shape)}")
    M, K = int(a_c.shape[0]), int(a_c.shape[1])
    N = int(b_c.shape[1])
    out = torch.empty((M, N), dtype=torch.float64)
    if M == 0 or N == 0:
        return out
    if K == 0:
        out.zero_()
        return out
    ok = _LIB.axioq_gemm_ordered(
        ctypes.c_void_p(a_c.data_ptr()),
        ctypes.c_void_p(b_c.data_ptr()),
        ctypes.c_void_p(out.data_ptr()),
        M, K, N, int(threads),
    )
    if ok != 1:
        raise OrderedGemmCpuUnavailable("axioq_gemm_ordered returned failure")
    return out
