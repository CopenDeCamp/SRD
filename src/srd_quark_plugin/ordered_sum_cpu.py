"""Deterministic ascending FP64 reductions on CPU (one accumulator per row, no FMA).

Compiled from ``kernels/ordered_sum_kernel_cpu.cpp`` with strict FP flags
(``-ffp-contract=off``, ``-fno-fast-math``, ``-fno-tree-vectorize``,
``-fno-unroll-loops``) so every row reduction is bit-identical to:

    acc = 0.0
    for v in row:
        acc = acc + float(v)

Rows are independent and parallelized via OpenMP above the row threshold.
"""
from __future__ import annotations

import ctypes
import hashlib
import math
import os
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import torch

__all__ = [
    "BUILD_FLAGS",
    "OrderedSumUnavailable",
    "OrderedSumStatus",
    "build",
    "is_available",
    "ordered_sum",
    "ordered_sum_rows",
    "require",
    "status",
]

_HERE = Path(__file__).resolve().parent
_SOURCE = _HERE / "kernels" / "ordered_sum_kernel_cpu.cpp"
_FORMAT = "srd_ordered_sum_cpu_v1"

BUILD_FLAGS: Tuple[str, ...] = (
    "-O3",
    "-ffp-contract=off",
    "-fno-fast-math",
    "-fno-tree-vectorize",
    "-fno-unroll-loops",
    "-fPIC",
    "-shared",
    "-std=c++17",
    "-fopenmp",
)


def _resolve_cxx() -> str:
    env_cc = os.environ.get("SRD_CXX") or os.environ.get("CB10_CXX") or os.environ.get("CXX")
    if env_cc:
        return env_cc
    which_cc = shutil.which("g++")
    if which_cc:
        return which_cc
    return "/usr/bin/g++"


_CC = _resolve_cxx()


class OrderedSumUnavailable(RuntimeError):
    """Raised when the ordered-sum CPU kernel cannot be built, loaded, or used."""


@dataclass
class OrderedSumStatus:
    available: bool
    reason: str
    library: str = ""
    build_command: str = ""
    build_seconds: float = 0.0
    from_cache: bool = False
    threads: int = 1
    omp_rows: int = 0
    fallbacks: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "format": _FORMAT,
            "available": self.available,
            "reason": self.reason,
            "library": self.library,
            "build_command": self.build_command,
            "build_seconds": round(self.build_seconds, 2),
            "from_cache": self.from_cache,
            "threads": self.threads,
            "omp_rows": self.omp_rows,
            "fallbacks": list(self.fallbacks),
        }


_STATUS: Optional[OrderedSumStatus] = None
_LIB: Optional[ctypes.CDLL] = None


def _cache_root() -> Path:
    configured = (
        os.environ.get("SRD_CACHE_DIR")
        or os.environ.get("AXIOQ_HIP_CACHE")
        or os.environ.get("CB10_HIP_CACHE")
    )
    return Path(configured) if configured else Path("/tmp/opencode/srd-hip")


def _source_hash() -> str:
    digest = hashlib.sha256()
    digest.update(_SOURCE.read_bytes())
    for flag in BUILD_FLAGS:
        digest.update(flag.encode())
    digest.update(_CC.encode())
    return digest.hexdigest()[:16]


def build(*, rebuild: bool = False) -> OrderedSumStatus:
    global _STATUS, _LIB
    if _STATUS is not None and _LIB is not None and not rebuild:
        return _STATUS
    if not Path(_CC).is_file():
        _STATUS = OrderedSumStatus(available=False, reason=f"compiler not found at {_CC}")
        return _STATUS

    root = _cache_root()
    root.mkdir(parents=True, exist_ok=True)
    tag = _source_hash()
    library = root / f"libsrd_ordered_sum_cpu_{tag}.so"
    log = library.with_suffix(".build.log")
    command = [_CC, *BUILD_FLAGS, "-o", str(library), str(_SOURCE)]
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
            _STATUS = OrderedSumStatus(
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
        _STATUS = OrderedSumStatus(
            available=False,
            reason=f"load failed: {type(exc).__name__}: {exc}",
            library=str(library),
            build_command=command_text,
        )
        return _STATUS

    _LIB = lib
    _STATUS = OrderedSumStatus(
        available=True,
        reason="ok",
        library=str(library),
        build_command=command_text,
        build_seconds=elapsed,
        from_cache=from_cache,
        threads=int(lib.axioq_ordered_openmp_threads()),
        omp_rows=int(lib.axioq_ordered_omp_rows()),
    )
    return _STATUS


def _bind(lib: ctypes.CDLL) -> None:
    lib.axioq_ordered_sum_f64.restype = None
    lib.axioq_ordered_sum_f64.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
    ]
    lib.axioq_ordered_sum_total_f64.restype = ctypes.c_double
    lib.axioq_ordered_sum_total_f64.argtypes = [ctypes.c_void_p, ctypes.c_long]
    lib.axioq_ordered_openmp_threads.restype = ctypes.c_int
    lib.axioq_ordered_openmp_threads.argtypes = []
    lib.axioq_ordered_omp_rows.restype = ctypes.c_int
    lib.axioq_ordered_omp_rows.argtypes = []
    lib.axioq_ordered_is_finite.restype = ctypes.c_int
    lib.axioq_ordered_is_finite.argtypes = [ctypes.c_int, ctypes.c_void_p]


def require() -> ctypes.CDLL:
    state = build()
    if not state.available or _LIB is None:
        raise OrderedSumUnavailable(state.reason)
    return _LIB


def is_available() -> bool:
    return build().available


def status() -> Optional[dict]:
    return None if _STATUS is None else _STATUS.to_dict()


def _ptr(t: torch.Tensor) -> ctypes.c_void_p:
    return ctypes.c_void_p(t.data_ptr())


def _strict_sum(values) -> float:
    """Explicit ascending FP64 loop (never Python 3.12's Neumaier ``sum()``)."""
    acc = 0.0
    for v in values:
        acc = acc + float(v)
    return acc


def ordered_sum_rows(x: torch.Tensor) -> torch.Tensor:
    """Ascending FP64 sum over the last axis ``[..., W] -> [...]``."""
    x = torch.as_tensor(x, dtype=torch.float64)
    if x.device.type != "cpu":
        x = x.detach().cpu()
    if x.ndim < 1:
        raise ValueError("ordered_sum_rows needs at least one axis")
    width = int(x.shape[-1])
    if width == 0:
        return torch.zeros(x.shape[:-1], dtype=torch.float64)
    flat = x.reshape(-1, width).contiguous()
    rows = int(flat.shape[0])

    if is_available():
        out = torch.empty(rows, dtype=torch.float64)
        lib = require()
        lib.axioq_ordered_sum_f64(_ptr(flat), _ptr(out), rows, width)
        if not bool(torch.isfinite(out[0])):
            raise OrderedSumUnavailable("nonfinite ordered reduction")
        return out.reshape(x.shape[:-1])

    result = torch.tensor(
        [_strict_sum(flat[r]) for r in range(rows)],
        dtype=torch.float64,
    ).reshape(x.shape[:-1])
    if not bool(torch.isfinite(result).all()):
        raise OrderedSumUnavailable("nonfinite ordered reduction")
    return result


def ordered_sum(x: torch.Tensor) -> float:
    """Ascending FP64 sum of every element in C order, as a Python float."""
    flat = torch.as_tensor(x, dtype=torch.float64)
    if flat.device.type != "cpu":
        flat = flat.detach().cpu()
    flat = flat.reshape(-1).contiguous()
    if int(flat.numel()) == 0:
        return 0.0
    if is_available():
        lib = require()
        value = float(lib.axioq_ordered_sum_total_f64(_ptr(flat), int(flat.numel())))
    else:
        value = _strict_sum(flat)
    if not math.isfinite(value):
        raise OrderedSumUnavailable("nonfinite ordered reduction")
    return value
