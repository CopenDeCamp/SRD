"""Deterministic ascending FP64 reductions on ROCm/HIP GPUs.

Bit-identical to :mod:`srd_quark_plugin.ordered_sum_cpu` and to a scalar
ascending FP64 loop: one thread owns one row, accumulates in a register with
``__dadd_rn``, and performs no cross-lane or tree reduction.
"""
from __future__ import annotations

import ctypes
import hashlib
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import torch

__all__ = [
    "BUILD_FLAGS",
    "OrderedSumHipStatus",
    "OrderedSumHipUnavailable",
    "build",
    "is_available",
    "ordered_sum64",
    "ordered_sum_rows64",
    "require",
    "status",
]

_HERE = Path(__file__).resolve().parent
_SOURCE = _HERE / "kernels" / "ordered_sum_kernel.hip"
_FORMAT = "srd_ordered_sum_hip_v1"

BUILD_FLAGS: Tuple[str, ...] = (
    "-ffp-contract=off",
    "-fno-fast-math",
    "-fPIC",
    "-shared",
    "-O3",
)


def _resolve_hipcc() -> str:
    env_cc = os.environ.get("SRD_HIPCC") or os.environ.get("CB10_HIPCC") or os.environ.get("SPCQ_HIPCC")
    if env_cc:
        return env_cc
    which_cc = shutil.which("hipcc")
    if which_cc:
        return which_cc
    venv_cc = Path(sys.executable).resolve().parent / "hipcc"
    if venv_cc.is_file():
        return str(venv_cc)
    return "/opt/zen/.venv/bin/hipcc"


_CC = _resolve_hipcc()


class OrderedSumHipUnavailable(RuntimeError):
    """Raised when the GPU ordered-sum kernel cannot be built, loaded, or used."""


@dataclass
class OrderedSumHipStatus:
    available: bool
    reason: str
    arch: str = ""
    library: str = ""
    build_command: str = ""
    build_seconds: float = 0.0
    from_cache: bool = False
    fallbacks: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "format": _FORMAT,
            "available": self.available,
            "reason": self.reason,
            "arch": self.arch,
            "library": self.library,
            "build_command": self.build_command,
            "build_seconds": round(self.build_seconds, 2),
            "from_cache": self.from_cache,
            "fallbacks": list(self.fallbacks),
        }


_STATUS: Optional[OrderedSumHipStatus] = None
_LIB: Optional[ctypes.CDLL] = None


def _cache_root() -> Path:
    configured = (
        os.environ.get("SRD_CACHE_DIR")
        or os.environ.get("AXIOQ_HIP_CACHE")
        or os.environ.get("CB10_HIP_CACHE")
    )
    return Path(configured) if configured else Path("/tmp/opencode/srd-hip")


def _device_arch(device: torch.device) -> str:
    if device.type != "cuda" or not torch.cuda.is_available():
        raise OrderedSumHipUnavailable(f"the HIP path needs an available GPU, got {device}")
    index = device.index if device.index is not None else torch.cuda.current_device()
    name = torch.cuda.get_device_properties(index).gcnArchName
    arch = str(name).split(":")[0].strip()
    if not arch.startswith("gfx"):
        raise OrderedSumHipUnavailable(f"unexpected arch name {name!r}")
    return arch


def _source_hash(arch: str) -> str:
    digest = hashlib.sha256()
    digest.update(_SOURCE.read_bytes())
    digest.update(arch.encode())
    for flag in BUILD_FLAGS:
        digest.update(flag.encode())
    return digest.hexdigest()[:16]


def build(*, device: Optional[torch.device] = None, rebuild: bool = False) -> OrderedSumHipStatus:
    global _STATUS, _LIB
    if _STATUS is not None and _LIB is not None and not rebuild:
        return _STATUS
    device = device or torch.device("cuda:0")
    try:
        arch = _device_arch(device)
    except OrderedSumHipUnavailable as exc:
        _STATUS = OrderedSumHipStatus(available=False, reason=str(exc))
        return _STATUS
    if not Path(_CC).is_file():
        _STATUS = OrderedSumHipStatus(available=False, reason=f"hipcc not found at {_CC}", arch=arch)
        return _STATUS

    root = _cache_root()
    root.mkdir(parents=True, exist_ok=True)
    tag = _source_hash(arch)
    library = root / f"libsrd_ordered_sum_hip_{arch}_{tag}.so"
    log = library.with_suffix(".build.log")
    command = [_CC, f"--offload-arch={arch}", *BUILD_FLAGS, "-o", str(library), str(_SOURCE)]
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
            _STATUS = OrderedSumHipStatus(
                available=False,
                reason=f"hipcc build failed (exit {result.returncode}); see {log}",
                arch=arch,
                build_command=command_text,
            )
            return _STATUS
    elapsed = time.perf_counter() - started

    try:
        lib = ctypes.CDLL(str(library))
        _bind(lib)
    except Exception as exc:  # pragma: no cover
        _STATUS = OrderedSumHipStatus(
            available=False,
            reason=f"load failed: {type(exc).__name__}: {exc}",
            arch=arch,
            library=str(library),
            build_command=command_text,
        )
        return _STATUS

    _LIB = lib
    _STATUS = OrderedSumHipStatus(
        available=True,
        reason="ok",
        arch=arch,
        library=str(library),
        build_command=command_text,
        build_seconds=elapsed,
        from_cache=from_cache,
    )
    return _STATUS


def _bind(lib: ctypes.CDLL) -> None:
    INT = ctypes.c_int
    PTR = ctypes.c_void_p
    lib.iems_ordered_sum_rows64_launch.restype = INT
    lib.iems_ordered_sum_rows64_launch.argtypes = [INT, PTR, PTR, INT, INT, INT, PTR]
    lib.iems_ordered_sum_total64_launch.restype = INT
    lib.iems_ordered_sum_total64_launch.argtypes = [INT, PTR, PTR, ctypes.c_long, PTR]


def _check(rc: int, what: str) -> None:
    if rc != 0:
        raise OrderedSumHipUnavailable(f"{what} failed with HIP error {rc}")


def require(device: torch.device) -> ctypes.CDLL:
    state = build(device=device)
    if not state.available or _LIB is None:
        raise OrderedSumHipUnavailable(state.reason)
    return _LIB


def is_available(device: Optional[torch.device] = None) -> bool:
    return build(device=device).available


def status() -> Optional[dict]:
    return None if _STATUS is None else _STATUS.to_dict()


def _ptr(t: torch.Tensor) -> ctypes.c_void_p:
    return ctypes.c_void_p(t.data_ptr())


def _device_index(device: torch.device) -> int:
    return device.index if device.index is not None else torch.cuda.current_device()


def ordered_sum_rows64(
    x: torch.Tensor, *, device: Optional[torch.device] = None, sync: bool = False
) -> torch.Tensor:
    """Ascending FP64 sum over the last axis ``[..., W] -> [...]`` on GPU.

    Launches on PyTorch's current HIP stream for ``device`` so calls inside
    non-default streams (e.g. 1F1B pipeline workers) are race-free.
    """
    device = device or (x.device if x.device.type == "cuda" else torch.device("cuda:0"))
    lib = require(device)
    if not isinstance(x, torch.Tensor) or x.dtype != torch.float64:
        raise TypeError("ordered_sum_rows64 needs a float64 tensor")
    width = int(x.shape[-1])
    if width <= 0:
        raise ValueError("ordered_sum_rows64 needs a non-empty last axis")
    flat = x.reshape(-1, width).contiguous().to(device)
    rows = int(flat.shape[0])
    out = torch.empty(rows, dtype=torch.float64, device=device)
    stream_ptr = ctypes.c_void_p(torch.cuda.current_stream(device).cuda_stream)
    _check(
        lib.iems_ordered_sum_rows64_launch(
            _device_index(device), _ptr(flat), _ptr(out), rows, width, 0, stream_ptr
        ),
        "iems_ordered_sum_rows64",
    )
    if sync:
        torch.cuda.current_stream(device).synchronize()
    return out.reshape(x.shape[:-1])


def ordered_sum64(
    x: torch.Tensor, *, device: Optional[torch.device] = None, sync: bool = False
) -> torch.Tensor:
    """Ascending FP64 sum of every element in C order on GPU (returns 0-D tensor).

    Launches on PyTorch's current HIP stream for ``device``.
    """
    device = device or (x.device if x.device.type == "cuda" else torch.device("cuda:0"))
    lib = require(device)
    if not isinstance(x, torch.Tensor) or x.dtype != torch.float64:
        raise TypeError("ordered_sum64 needs a float64 tensor")
    flat = x.reshape(-1).contiguous().to(device)
    if int(flat.numel()) == 0:
        return torch.zeros((), dtype=torch.float64, device=device)
    out = torch.empty(1, dtype=torch.float64, device=device)
    stream_ptr = ctypes.c_void_p(torch.cuda.current_stream(device).cuda_stream)
    _check(
        lib.iems_ordered_sum_total64_launch(
            _device_index(device), _ptr(flat), _ptr(out), int(flat.numel()), stream_ptr
        ),
        "iems_ordered_sum_total64",
    )
    if sync:
        torch.cuda.current_stream(device).synchronize()
    return out.reshape(())
