"""Deterministic ascending FP64 matrix multiply (``mm64_ordered``) on ROCm/HIP GPUs.

Bit-identical (0 ULP) to :mod:`srd_quark_plugin.ordered_gemm_cpu` and to a
scalar ascending FP64 loop: each output ``(i, j)`` is accumulated by one thread
walking ``k = 0 .. K - 1`` in strictly ascending order with separate IEEE-754
round-to-nearest-even multiply (``__dmul_rn``) and add (``__dadd_rn``), compiled
with ``-ffp-contract=off -fno-fast-math``.

Supports row-major strided 2D views (``stride(1) == 1`` and ``stride(0) >= cols``)
for zero-copy column slices in LDLQ and block-LDL conversion.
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
    "OrderedGemmHipStatus",
    "OrderedGemmHipUnavailable",
    "build",
    "is_available",
    "mm64_ordered",
    "require",
    "status",
]

_HERE = Path(__file__).resolve().parent
_SOURCE = _HERE / "kernels" / "ordered_gemm_kernel.hip"
_FORMAT = "srd_ordered_gemm_hip_v1"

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


class OrderedGemmHipUnavailable(RuntimeError):
    """Raised when the GPU ordered-GEMM kernel cannot be built, loaded, or used."""


@dataclass
class OrderedGemmHipStatus:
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


_STATUS_BY_ARCH: dict[str, OrderedGemmHipStatus] = {}
_LIB_BY_ARCH: dict[str, ctypes.CDLL] = {}
_LAST_STATUS: Optional[OrderedGemmHipStatus] = None


def _cache_root() -> Path:
    configured = (
        os.environ.get("SRD_CACHE_DIR")
        or os.environ.get("AXIOQ_HIP_CACHE")
        or os.environ.get("CB10_HIP_CACHE")
    )
    return Path(configured) if configured else Path("/tmp/opencode/srd-hip")


def _device_arch(device: torch.device) -> str:
    if device.type != "cuda" or not torch.cuda.is_available():
        raise OrderedGemmHipUnavailable(f"the HIP path needs an available GPU, got {device}")
    index = device.index if device.index is not None else torch.cuda.current_device()
    name = torch.cuda.get_device_properties(index).gcnArchName
    arch = str(name).split(":")[0].strip()
    if not arch.startswith("gfx"):
        raise OrderedGemmHipUnavailable(f"unexpected arch name {name!r}")
    return arch


def _source_hash(arch: str) -> str:
    digest = hashlib.sha256()
    digest.update(_SOURCE.read_bytes())
    digest.update(arch.encode())
    for flag in BUILD_FLAGS:
        digest.update(flag.encode())
    return digest.hexdigest()[:16]


def _bind(lib: ctypes.CDLL) -> None:
    INT = ctypes.c_int
    LONG = ctypes.c_long
    PTR = ctypes.c_void_p
    lib.srd_ordered_gemm64_launch.restype = INT
    lib.srd_ordered_gemm64_launch.argtypes = [
        INT,
        PTR,
        PTR,
        PTR,
        LONG,
        LONG,
        LONG,
        LONG,
        LONG,
        LONG,
        PTR,
    ]


def build(*, device: Optional[torch.device] = None, rebuild: bool = False) -> OrderedGemmHipStatus:
    global _LAST_STATUS
    device = device or torch.device("cuda:0")
    try:
        arch = _device_arch(device)
    except OrderedGemmHipUnavailable as exc:
        st = OrderedGemmHipStatus(available=False, reason=str(exc))
        _LAST_STATUS = st
        return st

    if not rebuild and arch in _STATUS_BY_ARCH and arch in _LIB_BY_ARCH:
        _LAST_STATUS = _STATUS_BY_ARCH[arch]
        return _LAST_STATUS

    if not Path(_CC).is_file():
        st = OrderedGemmHipStatus(available=False, reason=f"hipcc not found at {_CC}", arch=arch)
        _STATUS_BY_ARCH[arch] = st
        _LAST_STATUS = st
        return st

    root = _cache_root()
    root.mkdir(parents=True, exist_ok=True)
    tag = _source_hash(arch)
    library = root / f"libsrd_ordered_gemm_hip_{arch}_{tag}.so"
    log = library.with_suffix(".build.log")
    command = [_CC, f"--offload-arch={arch}", *BUILD_FLAGS, "-o", str(library), str(_SOURCE)]
    command_text = " ".join(command)

    started = time.perf_counter()
    from_cache = True
    if rebuild or not library.is_file():
        from_cache = False
        tmp_lib = library.with_suffix(f".tmp.{os.getpid()}.so")
        tmp_cmd = [_CC, f"--offload-arch={arch}", *BUILD_FLAGS, "-o", str(tmp_lib), str(_SOURCE)]
        result = subprocess.run(tmp_cmd, capture_output=True, text=True, timeout=900)
        log.write_text(
            f"# {_FORMAT}\n$ {command_text}\n\nexit={result.returncode}\n"
            f"--- stdout ---\n{result.stdout}\n--- stderr ---\n{result.stderr}\n",
            encoding="utf-8",
        )
        if result.returncode != 0 or not tmp_lib.is_file():
            try:
                tmp_lib.unlink(missing_ok=True)
            except OSError:
                pass
            st = OrderedGemmHipStatus(
                available=False,
                reason=f"hipcc build failed (exit {result.returncode}); see {log}",
                arch=arch,
                build_command=command_text,
            )
            _STATUS_BY_ARCH[arch] = st
            _LAST_STATUS = st
            return st
        os.replace(tmp_lib, library)
    elapsed = time.perf_counter() - started

    try:
        lib = ctypes.CDLL(str(library))
        _bind(lib)
    except Exception as exc:  # pragma: no cover
        st = OrderedGemmHipStatus(
            available=False,
            reason=f"load failed: {type(exc).__name__}: {exc}",
            arch=arch,
            library=str(library),
            build_command=command_text,
        )
        _STATUS_BY_ARCH[arch] = st
        _LAST_STATUS = st
        return st

    _LIB_BY_ARCH[arch] = lib
    st = OrderedGemmHipStatus(
        available=True,
        reason="ok",
        arch=arch,
        library=str(library),
        build_command=command_text,
        build_seconds=elapsed,
        from_cache=from_cache,
    )
    _STATUS_BY_ARCH[arch] = st
    _LAST_STATUS = st
    return st


def _check(rc: int, what: str) -> None:
    if rc != 0:
        raise OrderedGemmHipUnavailable(f"{what} failed with HIP error {rc}")


def require(device: torch.device) -> ctypes.CDLL:
    state = build(device=device)
    if not state.available or state.arch not in _LIB_BY_ARCH:
        raise OrderedGemmHipUnavailable(state.reason)
    return _LIB_BY_ARCH[state.arch]


def is_available(device: Optional[torch.device] = None) -> bool:
    return build(device=device).available


def status() -> Optional[dict]:
    return None if _LAST_STATUS is None else _LAST_STATUS.to_dict()


def _device_index(device: torch.device) -> int:
    return device.index if device.index is not None else torch.cuda.current_device()


def _as_row_major_2d(t: torch.Tensor, device: torch.device) -> Tuple[torch.Tensor, int]:
    """Ensure 2D float64 tensor on ``device`` with unit column stride (zero-copy when possible)."""
    if t.device != device or t.dtype != torch.float64:
        t = t.to(device=device, dtype=torch.float64)
    rows, cols = int(t.shape[0]), int(t.shape[1])
    if cols <= 1 and t.is_contiguous():
        return t, max(cols, 1)
    s0, s1 = int(t.stride(0)), int(t.stride(1))
    if s1 == 1 and s0 >= cols:
        return t, s0
    tc = t.contiguous()
    return tc, cols


def mm64_ordered(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    out: Optional[torch.Tensor] = None,
    device: Optional[torch.device] = None,
    sync: bool = False,
) -> torch.Tensor:
    """Ascending FP64 ``a @ b`` on ROCm/HIP GPU without FMA or k-reassociation.

    Accepts row-major strided views (``stride(1) == 1``) without copying, and
    optionally writes directly into a row-major strided ``out`` slice.
    Runs asynchronously on PyTorch's current HIP stream unless ``sync=True``.
    """
    if device is None:
        if isinstance(a, torch.Tensor) and a.device.type == "cuda":
            device = a.device
        elif isinstance(b, torch.Tensor) and b.device.type == "cuda":
            device = b.device
        else:
            device = torch.device("cuda:0")

    lib = require(device)
    a_t = torch.as_tensor(a, dtype=torch.float64)
    b_t = torch.as_tensor(b, dtype=torch.float64)
    if a_t.ndim != 2 or b_t.ndim != 2 or int(a_t.shape[1]) != int(b_t.shape[0]):
        raise ValueError(f"Incompatible shapes for mm64_ordered: {tuple(a_t.shape)} @ {tuple(b_t.shape)}")

    M, K = int(a_t.shape[0]), int(a_t.shape[1])
    N = int(b_t.shape[1])

    if out is not None:
        if out.device != device or out.dtype != torch.float64 or tuple(out.shape) != (M, N):
            raise ValueError(
                f"out tensor must have shape {(M, N)}, dtype float64, device {device}; "
                f"got {tuple(out.shape)}, {out.dtype}, {out.device}"
            )
        if int(out.stride(1)) != 1 or int(out.stride(0)) < N:
            raise ValueError(f"out tensor must be row-major with stride(1)==1, got stride {out.stride()}")
        c_t = out
        ldc = int(out.stride(0))
    else:
        c_t = torch.empty((M, N), dtype=torch.float64, device=device)
        ldc = N

    if M == 0 or N == 0:
        return c_t
    if K == 0:
        c_t.zero_()
        return c_t

    a_rm, lda = _as_row_major_2d(a_t, device)
    b_rm, ldb = _as_row_major_2d(b_t, device)

    stream_ptr = ctypes.c_void_p(torch.cuda.current_stream(device).cuda_stream)
    _check(
        lib.srd_ordered_gemm64_launch(
            _device_index(device),
            ctypes.c_void_p(a_rm.data_ptr()),
            ctypes.c_void_p(b_rm.data_ptr()),
            ctypes.c_void_p(c_t.data_ptr()),
            M,
            K,
            N,
            lda,
            ldb,
            ldc,
            stream_ptr,
        ),
        "srd_ordered_gemm64",
    )
    if sync:
        torch.cuda.synchronize(device)
    return c_t
