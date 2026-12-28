"""SRD core codec, codebook utilities, and HIP kernel bridge.

Migrated into ``srd_quark_plugin`` as a self-contained production module
(no runtime dependency on ``research/``).

Format summary
--------------
* Block size: ``N = 32`` weights (8 groups of 4 weights)
* Payload: ``16`` bytes (``4 x uint32`` little-endian) = strictly ``4.000`` payload bpw
* Stateless parallel decode: zero sequential state; each 4-weight DWORD decodes
  directly into packed ``uint8x4`` (or signed ``int8x4`` via ``^ 0x80808080``).
"""
from __future__ import annotations

import ctypes
import hashlib
import math
import os
import re
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

from .metrics import sum64

PKG_ROOT = Path(__file__).resolve().parent
KERNEL_PATH = PKG_ROOT / "kernels" / "srd.hip"
CACHE_DIR = Path(os.environ.get("SRD_CACHE_DIR", "/tmp/opencode/srd-hip"))


def _resolve_hipcc() -> str:
    env_cc = os.environ.get("SRD_HIPCC") or os.environ.get("SPCQ_HIPCC")
    if env_cc:
        return env_cc
    which_cc = shutil.which("hipcc")
    if which_cc:
        return which_cc
    venv_cc = Path(sys.executable).resolve().parent / "hipcc"
    if venv_cc.is_file():
        return str(venv_cc)
    return "/opt/zen/.venv/bin/hipcc"


HIPCC = _resolve_hipcc()
ARCH = os.environ.get("SRD_GPU_ARCH", "gfx1201")

BLOCK_WEIGHTS = 32
GROUPS_PER_BLOCK = 8
PAYLOAD_BYTES = 16
CODEBOOK_SIZE = 4096
DITHER_BIAS = 31
DITHER_MAX = 63
TP_MIN = -95
TP_MAX = 95
PACK_BIAS = 128 - DITHER_BIAS  # 97 -> Tp + 97 in [2, 192], + [0, 63] in [2, 255]

# Frozen 24-bit odd multipliers (must match kernels/srd.hip).
M0 = (0x9E3779, 0x85EBCD, 0xC2B2AF, 0x6B43A9)

# Frozen global FP16 scales & centroid scales chosen strictly on validation seed 2207.
G12_SCALE_FP16 = float(np.float16(0.031707763671875))
PRESETS: Dict[str, Dict[str, float | int]] = {
    "raw0": {
        "dmode": 0,
        "scale_fp16": float(np.float16(0.030)),  # 0.029998779296875
        "sp": 0.90,
    },
    "raw2": {
        "dmode": 1,
        "scale_fp16": G12_SCALE_FP16,            # 0.031707763671875
        "sp": 0.89,
    },
}

# Frozen non-uniform 32-bin edges per axis for the 32^4 fast-encoder LUT (tuned on seed 2207).
SRD_NU32_EDGES = np.concatenate([
    [-128, -96, -72, -56, -48],
    np.arange(-44, 48, 4),
    [48, 56, 72, 96, 128],
]).astype(np.float32)

# Fast deterministic GPU encoder presets (chosen strictly on validation seed 2207).
FAST_ENCODER_PRESETS: Dict[str, Dict[str, int]] = {
    "quality": {
        "k_grid": 2, "G_lim": 4096, "A_lim": 1024, "B_lim": 1024,
        "S_init": 128, "K_g_target": 768, "refine_M": 4,
    },
    "balanced": {
        "k_grid": 2, "G_lim": 4096, "A_lim": 1024, "B_lim": 1024,
        "S_init": 128, "K_g_target": 512, "refine_M": 4,
    },
    "fast": {
        "k_grid": 1, "G_lim": 4096, "A_lim": 1024, "B_lim": 1024,
        "S_init": 64, "K_g_target": 256, "refine_M": 4,
    },
}

_LIB_CACHE: Dict[str, ctypes.CDLL] = {}
_HIP_LAUNCH_LOCK = threading.Lock()

__all__ = [
    "KERNEL_PATH", "ARCH",
    "BLOCK_WEIGHTS", "GROUPS_PER_BLOCK", "PAYLOAD_BYTES", "CODEBOOK_SIZE",
    "DITHER_BIAS", "DITHER_MAX", "PACK_BIAS", "TP_MIN", "TP_MAX", "M0",
    "G12_SCALE_FP16", "PRESETS", "SRD_NU32_EDGES", "FAST_ENCODER_PRESETS",
    "payload_bytes", "pack_srd_block", "unpack_srd_block",
    "pack_biased_tp_u32", "swar_dither_u32", "swar_dither_bytes",
    "decode_srd_reference", "decode_srd_numpy", "decode_srd_gpu",
    "encode_priv_exact_cpu", "train_4d_unit_codebook", "quantize_codebook",
    "load_or_train_codebook", "build_srd_kernel", "load_srd_lib",
    "build_srd_grid_lut", "encode_srd_fast",
    "pack_wmma_tiles", "wmma_gemm_srd", "count_srd_isa",
]


def payload_bytes(n_weights: int = BLOCK_WEIGHTS) -> int:
    if n_weights % BLOCK_WEIGHTS != 0:
        raise ValueError(f"n_weights must be a multiple of {BLOCK_WEIGHTS}")
    return (n_weights // BLOCK_WEIGHTS) * PAYLOAD_BYTES


def pack_srd_block(seed_u32: int, priv8: np.ndarray) -> np.ndarray:
    """Pack (U: uint32, priv[8]: 12-bit ints) into symmetric 4 x uint32 (16 B)."""
    u = int(seed_u32) & 0xFFFFFFFF
    p = [int(v) for v in priv8]
    if len(p) != 8:
        raise ValueError("priv8 must have length 8")
    for idx, v in enumerate(p):
        if not (0 <= v < CODEBOOK_SIZE):
            raise ValueError(f"priv[{idx}]={v} out of range [0, {CODEBOOK_SIZE})")
    w0 = u
    w1 = p[0] | (p[1] << 12) | ((p[4] & 0xFF) << 24)
    w2 = ((p[4] >> 8) & 0xF) | (p[5] << 4) | (((p[6] >> 8) & 0xF) << 16) | (p[7] << 20)
    w3 = p[2] | (p[3] << 12) | ((p[6] & 0xFF) << 24)
    return np.array([w0, w1, w2, w3], dtype=np.uint32)


def unpack_srd_block(words: np.ndarray) -> Tuple[int, np.ndarray]:
    """Unpack symmetric 4 x uint32 (16 B) payload into (U, priv[8])."""
    w = np.asarray(words, dtype=np.uint32).reshape(4)
    w0, w1, w2, w3 = int(w[0]), int(w[1]), int(w[2]), int(w[3])
    p = np.array([
        w1 & 0xFFF,
        (w1 >> 12) & 0xFFF,
        w3 & 0xFFF,
        (w3 >> 12) & 0xFFF,
        ((w1 >> 24) | ((w2 & 0xF) << 8)) & 0xFFF,
        (w2 >> 4) & 0xFFF,
        ((w3 >> 24) | (((w2 >> 16) & 0xF) << 8)) & 0xFFF,
        (w2 >> 20) & 0xFFF,
    ], dtype=np.uint16)
    return w0, p


def pack_biased_tp_u32(tp_i8: np.ndarray) -> np.ndarray:
    """Pack signed INT8 codebook [4096, 4] in [-95, +95] into biased uint32[4096]."""
    tp = np.asarray(tp_i8, dtype=np.int8)
    if tp.shape != (CODEBOOK_SIZE, 4):
        raise ValueError(f"Expected shape ({CODEBOOK_SIZE}, 4), got {tp.shape}")
    if int(tp.min()) < TP_MIN or int(tp.max()) > TP_MAX:
        raise ValueError(
            f"Tp entries [{int(tp.min())}, {int(tp.max())}] exceed safe no-carry "
            f"bounds [{TP_MIN}, {TP_MAX}]"
        )
    biased = (tp.astype(np.int32) + PACK_BIAS).astype(np.uint8)
    return np.ascontiguousarray(biased).view(np.uint32).reshape(CODEBOOK_SIZE).copy()


def swar_dither_u32(s_half: int, q: int, dmode: int) -> int:
    """Compute the 4-byte unsigned SWAR dither word (each byte in [0, 63])."""
    prod = ((int(s_half) & 0xFFFFFF) * M0[q]) & 0xFFFFFFFF
    if dmode == 0:
        return prod & 0x3F3F3F3F
    if dmode == 1:
        return (prod >> 2) & 0x3F3F3F3F
    raise ValueError(f"Unknown dmode={dmode}; expected 0 (raw0) or 1 (raw2)")


def swar_dither_bytes(s_half: int, q: int, dmode: int) -> np.ndarray:
    """Return signed 4-element dither vector in [-31, +32] as int32."""
    d = swar_dither_u32(s_half, q, dmode)
    return np.array([
        ((d >> 0) & 0xFF) - DITHER_BIAS,
        ((d >> 8) & 0xFF) - DITHER_BIAS,
        ((d >> 16) & 0xFF) - DITHER_BIAS,
        ((d >> 24) & 0xFF) - DITHER_BIAS,
    ], dtype=np.int32)


def decode_srd_reference(
    payloads: np.ndarray,
    tp_biased_u32: np.ndarray,
    dmode: int,
) -> np.ndarray:
    """Independent bit-exact Python reference decoder matching kernels/srd.hip."""
    arr = np.asarray(payloads)
    if arr.dtype == np.uint8:
        arr = np.ascontiguousarray(arr).view(np.uint32).reshape(-1, 4)
    elif arr.dtype == np.int32:
        arr = np.ascontiguousarray(arr).view(np.uint32).reshape(-1, 4)
    else:
        arr = np.asarray(arr, dtype=np.uint32).reshape(-1, 4)
    B = arr.shape[0]
    tp = np.asarray(tp_biased_u32).view(np.uint32).reshape(CODEBOOK_SIZE)
    out = np.empty((B, BLOCK_WEIGHTS), dtype=np.int8)
    for b in range(B):
        u, priv = unpack_srd_block(arr[b])
        sa = u & 0x3FFFFF
        sb = u >> 10
        for g in range(GROUPS_PER_BLOCK):
            s = sa if g < 4 else sb
            d = swar_dither_u32(s, g & 3, dmode)
            vp = int(tp[int(priv[g])])
            q4 = ((vp + d) & 0xFFFFFFFF) ^ 0x80808080
            for j in range(4):
                byte_val = (q4 >> (8 * j)) & 0xFF
                out[b, 4 * g + j] = np.int8(byte_val - 256 if byte_val >= 128 else byte_val)
    return out


def decode_srd_numpy(
    payloads: np.ndarray,
    tp_biased_u32: np.ndarray,
    dmode: int,
) -> np.ndarray:
    """Fast vectorized NumPy decoder (bit-identical to decode_srd_reference)."""
    arr = np.asarray(payloads)
    if arr.dtype == np.uint8:
        arr = np.ascontiguousarray(arr).view(np.uint32).reshape(-1, 4)
    elif arr.dtype == np.int32:
        arr = np.ascontiguousarray(arr).view(np.uint32).reshape(-1, 4)
    else:
        arr = np.asarray(arr, dtype=np.uint32).reshape(-1, 4)
    B = arr.shape[0]
    if B == 0:
        return np.empty((0, BLOCK_WEIGHTS), dtype=np.int8)
    tp = np.asarray(tp_biased_u32).view(np.uint32).reshape(CODEBOOK_SIZE)

    w0, w1, w2, w3 = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]
    p = np.stack([
        w1 & 0xFFF,
        (w1 >> 12) & 0xFFF,
        w3 & 0xFFF,
        (w3 >> 12) & 0xFFF,
        ((w1 >> 24) | ((w2 & 0xF) << 8)) & 0xFFF,
        (w2 >> 4) & 0xFFF,
        ((w3 >> 24) | (((w2 >> 16) & 0xF) << 8)) & 0xFFF,
        (w2 >> 20) & 0xFFF,
    ], axis=1)

    sa = (w0 & 0x3FFFFF).astype(np.uint64)
    sb = (w0 >> 10).astype(np.uint64)
    s_all = np.stack([sa, sa, sa, sa, sb, sb, sb, sb], axis=1)
    m_all = np.array([M0[0], M0[1], M0[2], M0[3], M0[0], M0[1], M0[2], M0[3]], dtype=np.uint64)

    prod = ((s_all * m_all[None, :]) & 0xFFFFFFFF).astype(np.uint32)
    if dmode == 0:
        d = prod & np.uint32(0x3F3F3F3F)
    elif dmode == 1:
        d = (prod >> np.uint32(2)) & np.uint32(0x3F3F3F3F)
    else:
        raise ValueError(f"Unknown dmode={dmode}")

    vp = tp[p]
    q4 = (vp + d) ^ np.uint32(0x80808080)
    return np.ascontiguousarray(q4).view(np.int8).reshape(B, BLOCK_WEIGHTS).copy()


def decode_srd_gpu(
    payloads_d: Any,
    tp_biased_d: Any,
    dmode: int,
    *,
    lib: Optional[ctypes.CDLL] = None,
) -> Any:
    """Decode ``(..., 4)`` int32 GPU payloads directly into ``(..., 32)`` int8 on GPU."""
    import torch

    if dmode not in (0, 1):
        raise ValueError(f"Unknown dmode={dmode}")
    if lib is None:
        lib = load_srd_lib()
    orig_shape = tuple(payloads_d.shape[:-1])
    pay = payloads_d.reshape(-1, 4).contiguous()
    nb = int(pay.shape[0])
    dev = pay.device
    if nb == 0:
        return torch.empty((*orig_shape, BLOCK_WEIGHTS), dtype=torch.int8, device=dev)
    tp_d = tp_biased_d.to(device=dev, dtype=torch.int32).contiguous()
    out_u32 = torch.empty((nb, 8), dtype=torch.int32, device=dev)
    with torch.cuda.device(dev):
        torch.cuda.synchronize(dev)
        with _HIP_LAUNCH_LOCK:
            with torch.cuda.device(dev):
                rc = lib.srd_decode_launch(int(dmode), pay.data_ptr(), tp_d.data_ptr(), out_u32.data_ptr(), nb, 256)
        if rc != 0:
            raise RuntimeError(f"srd_decode_launch failed with HIP error {rc}")
        torch.cuda.synchronize(dev)
    return out_u32.view(torch.int8).reshape(*orig_shape, BLOCK_WEIGHTS)


def encode_priv_exact_cpu(
    x_blocks: np.ndarray,
    best_u: np.ndarray,
    tp_i8: np.ndarray,
    scale: float,
    dmode: int,
) -> np.ndarray:
    """Given best_U[B], find exact FP64 argmin priv[B, 8] and pack 16 B payloads."""
    x = np.asarray(x_blocks, dtype=np.float64).reshape(-1, GROUPS_PER_BLOCK, 4)
    B = x.shape[0]
    tp = np.asarray(tp_i8, dtype=np.float64)
    tp_norm2 = np.array([sum64(row * row) for row in tp], dtype=np.float64)
    u_arr = np.asarray(best_u, dtype=np.uint32).reshape(B)
    payloads = np.empty((B, 4), dtype=np.uint32)
    for b in range(B):
        u = int(u_arr[b])
        sa = u & 0x3FFFFF
        sb = u >> 10
        priv = np.empty(8, dtype=np.uint16)
        for g in range(GROUPS_PER_BLOCK):
            s = sa if g < 4 else sb
            d = swar_dither_bytes(s, g & 3, dmode).astype(np.float64)
            y = x[b, g] / scale - d
            # Exact FP64 ascending distance evaluation
            dot = tp[:, 0] * y[0] + tp[:, 1] * y[1] + tp[:, 2] * y[2] + tp[:, 3] * y[3]
            e = tp_norm2 - 2.0 * dot
            priv[g] = int(np.argmin(e))
        payloads[b] = pack_srd_block(u, priv)
    return payloads


def train_4d_unit_codebook(
    n_samples: int = 4_000_000,
    iters: int = 60,
    seed: int = 1103,
    device: str = "cuda:0",
) -> np.ndarray:
    """Train deterministic unit-RMS 4096-point 4D Gaussian codebook on training seed."""
    import torch

    dev = torch.device(device)
    rng = np.random.default_rng(seed)
    x_np = rng.standard_normal((n_samples, 4)).astype(np.float32)
    x_f64 = x_np.astype(np.float64)
    x4 = torch.from_numpy(x_np).to(dev)
    idx = rng.choice(n_samples, size=CODEBOOK_SIZE, replace=False)
    C = x4[torch.from_numpy(idx).to(dev)].clone()
    for _ in range(iters):
        c2 = (C * C).sum(dim=1)
        asgns = []
        for s0 in range(0, n_samples, 65536):
            xb = x4[s0:s0 + 65536]
            asgns.append((c2[None, :] - 2.0 * (xb @ C.T)).argmin(dim=1))
        a_np = torch.cat(asgns, dim=0).cpu().numpy()
        cnts = np.bincount(a_np, minlength=CODEBOOK_SIZE)
        nz = cnts > 0
        C_np = C.cpu().numpy().astype(np.float64)
        for d in range(4):
            sums = np.bincount(a_np, weights=x_f64[:, d], minlength=CODEBOOK_SIZE)
            C_np[nz, d] = sums[nz] / cnts[nz]
        C = torch.from_numpy(C_np.astype(np.float32)).to(dev)
    tp_unit = C.cpu().numpy().astype(np.float64)
    rms = math.sqrt(sum64(tp_unit * tp_unit) / float(tp_unit.size))
    tp_unit /= rms
    return tp_unit


def quantize_codebook(tp_unit: np.ndarray, scale: float, sp: float) -> np.ndarray:
    """Quantize unit-RMS 4D codebook to safe signed INT8 in [-95, +95]."""
    return np.clip(np.rint((tp_unit * sp) / scale), TP_MIN, TP_MAX).astype(np.int8)


def load_or_train_codebook(
    codebook_path: Optional[str | Path],
    base_scale: float,
    sp: float,
    *,
    seed: int = 1103,
    n_samples: int = 4_000_000,
    iters: int = 60,
    device: str = "cuda:0",
) -> Tuple[np.ndarray, np.ndarray]:
    """Load cached unit codebook (``.npy``) or train deterministically; return ``(tp_unit, tp_i8)``.

    If ``codebook_path`` points to an existing ``(4096, 4)`` ``int8`` file, it is used directly as
    ``tp_i8`` (with ``tp_unit = tp_i8 * base_scale / sp``). If it points to a non-existent path,
    trains ``tp_unit`` and saves it there for subsequent runs.
    """
    path = Path(codebook_path) if codebook_path is not None else None
    if path is not None and path.is_file():
        arr = np.load(path)
        if arr.shape != (CODEBOOK_SIZE, 4):
            raise ValueError(f"Codebook at {path} has shape {arr.shape}, expected ({CODEBOOK_SIZE}, 4)")
        if arr.dtype == np.int8:
            tp_i8 = arr.copy()
            tp_unit = tp_i8.astype(np.float64) * (base_scale / sp)
            return tp_unit, tp_i8
        tp_unit = arr.astype(np.float64)
        return tp_unit, quantize_codebook(tp_unit, base_scale, sp)

    tp_unit = train_4d_unit_codebook(n_samples=n_samples, iters=iters, seed=seed, device=device)
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, tp_unit)
    return tp_unit, quantize_codebook(tp_unit, base_scale, sp)


def _src_hash() -> str:
    h = hashlib.sha256(KERNEL_PATH.read_bytes())
    h.update(ARCH.encode())
    return h.hexdigest()[:16]


def build_srd_kernel(rebuild: bool = False) -> Dict[str, Any]:
    """Compile kernels/srd.hip for ARCH (default gfx1201) and return shared library path."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    lib_path = CACHE_DIR / f"libsrd_{ARCH}_{_src_hash()}.so"
    if rebuild or not lib_path.is_file():
        if not Path(HIPCC).is_file():
            return {"available": False, "reason": f"hipcc not found at {HIPCC}"}
        cmd = [
            HIPCC, f"--offload-arch={ARCH}", "-O3", "-shared", "-fPIC",
            str(KERNEL_PATH), "-o", str(lib_path),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
        if proc.returncode != 0 or not lib_path.is_file():
            return {"available": False, "reason": proc.stderr[-2000:]}
    return {"available": True, "library": str(lib_path)}


def load_srd_lib(rebuild: bool = False) -> ctypes.CDLL:
    st = build_srd_kernel(rebuild=rebuild)
    if not st["available"]:
        raise RuntimeError(st.get("reason", "failed to build srd.hip"))
    key = st["library"]
    if not rebuild and key in _LIB_CACHE:
        return _LIB_CACHE[key]
    lib = ctypes.CDLL(key)
    P, I = ctypes.c_void_p, ctypes.c_int
    lib.srd_decode_launch.restype = I
    lib.srd_decode_launch.argtypes = [I, P, P, P, I, I]
    lib.srd_encode_launch.restype = I
    lib.srd_encode_launch.argtypes = [I, P, P, P, I, P, P]
    lib.srd_encode_fast_launch.restype = I
    lib.srd_encode_fast_launch.argtypes = [
        I, I, P, P, P, P, I, I, I, I, I, I, I, P, P,
    ]
    lib.srd_encode_fast_weighted_launch.restype = I
    lib.srd_encode_fast_weighted_launch.argtypes = [
        I, I, P, P, P, P, P, I, I, I, I, I, I, I, P, P,
    ]
    lib.g12_encode_launch.restype = I
    lib.g12_encode_launch.argtypes = [P, I, P, P]
    lib.srd_proxy_launch.restype = I
    lib.srd_proxy_launch.argtypes = [I, P, P, P, P, I, I]
    lib.srd_wmma_launch.restype = I
    lib.srd_wmma_launch.argtypes = [I, I, P, P, P, P, P, I, I, I]
    _LIB_CACHE[key] = lib
    return lib


def build_srd_grid_lut(
    tp_i8: np.ndarray,
    k_grid: int = 2,
    device: str | Any = "cuda:0",
) -> Dict[str, Any]:
    """Build the 32^4 non-uniform 4D LUT and auxiliary device buffers for fast encoding."""
    import torch

    if k_grid not in (1, 2):
        raise ValueError(f"k_grid must be 1 or 2, got {k_grid}")
    tp = np.asarray(tp_i8, dtype=np.int8)
    if tp.shape != (CODEBOOK_SIZE, 4):
        raise ValueError(f"Expected tp_i8 shape ({CODEBOOK_SIZE}, 4), got {tp.shape}")
    if int(tp.min()) < TP_MIN or int(tp.max()) > TP_MAX:
        raise ValueError(
            f"Tp entries [{int(tp.min())}, {int(tp.max())}] exceed safe bounds [{TP_MIN}, {TP_MAX}]"
        )

    dev = torch.device(device)
    tp_i8x4_u32 = np.ascontiguousarray(tp).view(np.uint32).reshape(CODEBOOK_SIZE).copy()
    tp_i8x4_d = torch.from_numpy(tp_i8x4_u32.view(np.int32)).to(dev).contiguous()
    tp_f = torch.from_numpy(tp.astype(np.float32)).to(dev)
    tp_n2 = (tp_f * tp_f).sum(dim=1).contiguous()

    edges = SRD_NU32_EDGES
    n_bins = len(edges) - 1  # 32
    axis_np = np.clip(
        np.searchsorted(edges[1:], np.arange(-128, 128, dtype=np.float32), side="right"),
        0,
        n_bins - 1,
    ).astype(np.uint8)
    centers = 0.5 * (edges[:-1] + edges[1:])
    c1 = torch.tensor(centers, dtype=torch.float32, device=dev)
    pts = torch.cartesian_prod(c1, c1, c1, c1)
    n_cells = pts.shape[0]
    grid_lut = torch.empty((n_cells, k_grid), dtype=torch.int32, device=dev)
    for s0 in range(0, n_cells, 32768):
        gb = pts[s0:s0 + 32768]
        d2 = tp_n2[None, :] - 2.0 * (gb @ tp_f.T)
        if k_grid == 1:
            idx = d2.argmin(dim=1)
            grid_lut[s0:s0 + 32768, 0] = tp_i8x4_d[idx]
        else:
            idx = d2.topk(k_grid, dim=1, largest=False, sorted=True).indices
            grid_lut[s0:s0 + 32768] = tp_i8x4_d[idx]
    axis_lut = torch.from_numpy(axis_np).to(dev).contiguous()
    torch.cuda.synchronize(dev)
    return {
        "k_grid": k_grid,
        "device": dev,
        "grid_lut": grid_lut.contiguous(),
        "axis_lut": axis_lut,
        "tp_i8x4": tp_i8x4_d,
    }


def encode_srd_fast(
    x: np.ndarray | Any,
    tp_i8: np.ndarray,
    scale: float | np.ndarray | Any,
    dmode: int = 0,
    preset: str = "balanced",
    *,
    lut_cache: Optional[Dict[str, Any]] = None,
    lib: Optional[ctypes.CDLL] = None,
    device: str | Any = "cuda:0",
    batch_blocks: int = 65536,
    return_device: bool = False,
    k_grid: Optional[int] = None,
    G_lim: Optional[int] = None,
    A_lim: Optional[int] = None,
    B_lim: Optional[int] = None,
    S_init: Optional[int] = None,
    K_g_target: Optional[int] = None,
    refine_M: Optional[int] = None,
    col_weights_32: Optional[Any] = None,
) -> Tuple[Any, Any]:
    """Fast deterministic GPU encoder for SRD (1,460x-1,990x vs exact)."""
    import torch

    if dmode not in (0, 1):
        raise ValueError(f"Unknown dmode={dmode}; expected 0 (raw0) or 1 (raw2)")
    if preset not in FAST_ENCODER_PRESETS:
        raise ValueError(f"Unknown preset={preset!r}; choose from {list(FAST_ENCODER_PRESETS)}")

    cfg = dict(FAST_ENCODER_PRESETS[preset])
    if k_grid is not None:
        cfg["k_grid"] = int(k_grid)
    if G_lim is not None:
        cfg["G_lim"] = int(G_lim)
    if A_lim is not None:
        cfg["A_lim"] = int(A_lim)
    if B_lim is not None:
        cfg["B_lim"] = int(B_lim)
    if S_init is not None:
        cfg["S_init"] = int(S_init)
    if K_g_target is not None:
        cfg["K_g_target"] = int(K_g_target)
    if refine_M is not None:
        cfg["refine_M"] = int(refine_M)

    if cfg["k_grid"] not in (1, 2):
        raise ValueError(f"k_grid must be 1 or 2, got {cfg['k_grid']}")
    if not (1 <= cfg["G_lim"] <= 4096):
        raise ValueError(f"G_lim must be in [1, 4096], got {cfg['G_lim']}")
    if not (1 <= cfg["A_lim"] <= 1024) or not (1 <= cfg["B_lim"] <= 1024):
        raise ValueError(f"A_lim/B_lim must be in [1, 1024], got ({cfg['A_lim']}, {cfg['B_lim']})")
    if not (1 <= cfg["refine_M"] <= 8):
        raise ValueError(f"refine_M must be in [1, 8], got {cfg['refine_M']}")
    if batch_blocks < 1:
        raise ValueError(f"batch_blocks must be >= 1, got {batch_blocks}")

    dev = torch.device(lut_cache["device"] if lut_cache is not None else device)
    if lut_cache is None or lut_cache.get("k_grid") != cfg["k_grid"]:
        lut_cache = build_srd_grid_lut(tp_i8, k_grid=cfg["k_grid"], device=dev)
    if lib is None:
        lib = load_srd_lib()

    if isinstance(x, torch.Tensor):
        x_t = x.detach()
        if x_t.numel() % BLOCK_WEIGHTS != 0:
            raise ValueError(f"x.numel()={x_t.numel()} must be a multiple of {BLOCK_WEIGHTS}")
        x_2d = x_t.reshape(-1, BLOCK_WEIGHTS)
    else:
        x_np = np.asarray(x, dtype=np.float32)
        if x_np.size % BLOCK_WEIGHTS != 0:
            raise ValueError(f"x.size={x_np.size} must be a multiple of {BLOCK_WEIGHTS}")
        x_2d = torch.from_numpy(np.ascontiguousarray(x_np.reshape(-1, BLOCK_WEIGHTS)))

    B = int(x_2d.shape[0])
    if B == 0:
        if return_device:
            return (
                torch.empty((0, 4), dtype=torch.int32, device=dev),
                torch.empty((0,), dtype=torch.float32, device=dev),
            )
        return np.empty((0, 4), dtype=np.uint32), np.empty((0,), dtype=np.float32)

    scale_scalar: Optional[float] = None
    scale_vec: Optional[torch.Tensor] = None
    if isinstance(scale, (int, float, np.floating, np.integer)):
        scale_scalar = float(scale)
        if not (scale_scalar > 0.0 and math.isfinite(scale_scalar)):
            raise ValueError(f"scale must be positive finite, got {scale_scalar}")
    else:
        s_t = scale.detach() if isinstance(scale, torch.Tensor) else torch.from_numpy(np.asarray(scale))
        s_t = s_t.to(dtype=torch.float32)
        if s_t.numel() == 1:
            scale_scalar = float(s_t.item())
            if not (scale_scalar > 0.0 and math.isfinite(scale_scalar)):
                raise ValueError(f"scale must be positive finite, got {scale_scalar}")
        else:
            if s_t.numel() == B:
                scale_vec = s_t.reshape(B, 1)
            elif s_t.ndim == 2 and s_t.shape[1] == 1 and B % s_t.shape[0] == 0:
                scale_vec = s_t.repeat_interleave(B // s_t.shape[0], dim=0)
            else:
                raise ValueError(f"scale shape {tuple(s_t.shape)} cannot broadcast to ({B}, 1)")
            if not bool(torch.all((scale_vec > 0.0) & torch.isfinite(scale_vec))):
                raise ValueError("All entries of scale must be positive and finite")

    col_w_d: Optional[torch.Tensor] = None
    if col_weights_32 is not None:
        w_t = (
            col_weights_32.detach()
            if isinstance(col_weights_32, torch.Tensor)
            else torch.from_numpy(np.asarray(col_weights_32))
        )
        w_t = w_t.reshape(-1).to(dtype=torch.float32)
        if int(w_t.numel()) != BLOCK_WEIGHTS:
            raise ValueError(
                f"col_weights_32 must have {BLOCK_WEIGHTS} elements, got shape {tuple(w_t.shape)}"
            )
        if not bool(torch.all((w_t > 0.0) & torch.isfinite(w_t))):
            raise ValueError("All entries of col_weights_32 must be positive and finite")
        col_w_d = w_t.to(device=dev, dtype=torch.float32, non_blocking=False).contiguous()

    out_pay_d = torch.empty((B, 4), dtype=torch.int32, device=dev)
    out_err_d = torch.empty((B,), dtype=torch.float32, device=dev)
    grid_ptr = lut_cache["grid_lut"].data_ptr()
    axis_ptr = lut_cache["axis_lut"].data_ptr()
    tp_ptr = lut_cache["tp_i8x4"].data_ptr()
    col_w_ptr = col_w_d.data_ptr() if col_w_d is not None else 0

    with torch.cuda.device(dev):
        for b0 in range(0, B, batch_blocks):
            b1 = min(b0 + batch_blocks, B)
            nb = b1 - b0
            xb = x_2d[b0:b1].to(device=dev, dtype=torch.float32, non_blocking=False)
            if scale_scalar is not None:
                xb = (xb / scale_scalar).contiguous()
            else:
                sb = scale_vec[b0:b1].to(device=dev, dtype=torch.float32, non_blocking=False)
                xb = (xb / sb).contiguous()
            torch.cuda.synchronize(dev)
            if col_w_d is not None:
                with _HIP_LAUNCH_LOCK:
                    with torch.cuda.device(dev):
                        rc = lib.srd_encode_fast_weighted_launch(
                            int(dmode),
                            int(cfg["k_grid"]),
                            xb.data_ptr(),
                            grid_ptr,
                            axis_ptr,
                            tp_ptr,
                            col_w_ptr,
                            int(nb),
                            int(cfg["G_lim"]),
                            int(cfg["A_lim"]),
                            int(cfg["B_lim"]),
                            int(cfg["S_init"]),
                            int(cfg["K_g_target"]),
                            int(cfg["refine_M"]),
                            out_pay_d[b0:b1].data_ptr(),
                            out_err_d[b0:b1].data_ptr(),
                        )
                if rc != 0:
                    raise RuntimeError(f"srd_encode_fast_weighted_launch failed with HIP error {rc}")
            else:
                with _HIP_LAUNCH_LOCK:
                    with torch.cuda.device(dev):
                        rc = lib.srd_encode_fast_launch(
                            int(dmode),
                            int(cfg["k_grid"]),
                            xb.data_ptr(),
                            grid_ptr,
                            axis_ptr,
                            tp_ptr,
                            int(nb),
                            int(cfg["G_lim"]),
                            int(cfg["A_lim"]),
                            int(cfg["B_lim"]),
                            int(cfg["S_init"]),
                            int(cfg["K_g_target"]),
                            int(cfg["refine_M"]),
                            out_pay_d[b0:b1].data_ptr(),
                            out_err_d[b0:b1].data_ptr(),
                        )
                if rc != 0:
                    raise RuntimeError(f"srd_encode_fast_launch failed with HIP error {rc}")
        torch.cuda.synchronize(dev)

    if return_device:
        return out_pay_d, out_err_d
    pay_np = out_pay_d.cpu().numpy().view(np.uint32).reshape(B, 4).copy()
    err_np = out_err_d.cpu().numpy().reshape(B).copy()
    return pay_np, err_np


def pack_wmma_tiles(payload_nk: Any) -> Any:
    """Repack row-major ``[N, K//32, 4]`` payloads into WMMA tile layout ``[N//16, K//32, 16, 4]``."""
    import torch

    if isinstance(payload_nk, torch.Tensor):
        N, K32, C = payload_nk.shape
        if N % 16 != 0 or C != 4:
            raise ValueError(f"Expected [N, K//32, 4] with N%16==0, got {tuple(payload_nk.shape)}")
        return payload_nk.reshape(N // 16, 16, K32, 4).permute(0, 2, 1, 3).contiguous()
    arr = np.asarray(payload_nk)
    N, K32, C = arr.shape
    if N % 16 != 0 or C != 4:
        raise ValueError(f"Expected [N, K//32, 4] with N%16==0, got {arr.shape}")
    return np.ascontiguousarray(arr.reshape(N // 16, 16, K32, 4).transpose(0, 2, 1, 3))


def wmma_gemm_srd(
    A_i8: Any,
    W_tiles: Any,
    tp_biased_d: Any,
    dmode: int,
    *,
    unsigned_b: bool = True,
    lib: Optional[ctypes.CDLL] = None,
) -> Any:
    """Execute fused ``gfx1201`` WMMA GEMM: ``C[M, N] = A_i8[M, K] @ B_deq[N, K]^T`` (INT32)."""
    import torch

    if A_i8.dtype != torch.int8 or A_i8.ndim != 2:
        raise ValueError(f"A_i8 must be 2D int8 tensor, got {A_i8.dtype} {tuple(A_i8.shape)}")
    M, K = int(A_i8.shape[0]), int(A_i8.shape[1])
    N16, K32, T16, C4 = (int(v) for v in W_tiles.shape)
    N = N16 * 16
    if T16 != 16 or C4 != 4 or K32 * 32 != K:
        raise ValueError(f"Incompatible W_tiles {tuple(W_tiles.shape)} for A_i8 ({M}, {K})")
    if M % 16 != 0 or N % 16 != 0 or K % 32 != 0:
        raise ValueError(f"WMMA requires M%16==0, N%16==0, K%32==0; got ({M}, {N}, {K})")

    mt = 4 if (M % 64 == 0) else (2 if (M % 32 == 0) else 1)
    mode = int(dmode) if unsigned_b else (2 + int(dmode))
    dev = A_i8.device
    A_c = A_i8.contiguous()
    W_c = W_tiles.to(device=dev, dtype=torch.int32).contiguous()
    tp_c = tp_biased_d.to(device=dev, dtype=torch.int32).contiguous()
    # Exact integer row sum (order-independent for int32; keep explicit int32 dtype!).
    row_sum_A = A_c.to(torch.int32).sum(dim=1, dtype=torch.int32).contiguous()
    C_out = torch.empty((M, N), dtype=torch.int32, device=dev)
    if lib is None:
        lib = load_srd_lib()
    with torch.cuda.device(dev):
        rc = lib.srd_wmma_launch(
            mode, mt, A_c.data_ptr(), W_c.data_ptr(), tp_c.data_ptr(),
            row_sum_A.data_ptr(), C_out.data_ptr(), M, N, K,
        )
        if rc != 0:
            raise RuntimeError(f"srd_wmma_launch failed with HIP error {rc}")
        torch.cuda.synchronize(dev)
    return C_out


def count_srd_isa() -> Dict[str, Dict[str, float]]:
    """Compile kernels/srd.hip to assembly and count decode-only inner-loop ISA."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    asm_path = CACHE_DIR / f"srd_{ARCH}_{_src_hash()}.s"
    if not asm_path.is_file():
        subprocess.run(
            [HIPCC, f"--offload-arch={ARCH}", "-O3", "--cuda-device-only", "-S",
             str(KERNEL_PATH), "-o", str(asm_path)],
            check=True, capture_output=True, text=True, timeout=900,
        )
    asm = asm_path.read_text()
    labels = [
        (0, "srd_raw0_u8"),
        (1, "srd_raw2_u8"),
        (2, "srd_raw0_i8"),
        (3, "srd_raw2_i8"),
        (4, "g12_lds_i8"),
        (5, "exl3_u8_opt"),
        (6, "exl3_i8_opt"),
    ]
    out: Dict[str, Dict[str, float]] = {}
    for mode, name in labels:
        tag = f"_Z9proxy_optILi{mode}EEv"
        idx = asm.find(tag)
        if idx < 0:
            continue
        end = asm.find(".Lfunc_end", idx)
        chunk = asm[idx:end]
        hdrs = list(re.finditer(r"^\.(LBB\d+_\d+):[^\n]*Inner Loop Header", chunk, re.M))
        if not hdrs:
            continue
        hdr_id = hdrs[-1].group(1)[1:]
        in_loop = False
        valu = ds = mem = dot = 0
        for line in chunk.splitlines():
            s = line.strip()
            if s.startswith(".LBB") or s.startswith("; %bb."):
                in_loop = (
                    f".L{hdr_id}:" in s
                    or f"Header={hdr_id} " in s
                    or s.endswith(f"Header={hdr_id}")
                )
                continue
            if not in_loop or not s or s.startswith(".") or s.startswith(";"):
                continue
            op = s.split()[0]
            if op.startswith(("s_wait", "s_nop", "s_delay")):
                continue
            if "v_dot4_i32_i8" in op:
                dot += 1
            elif op.startswith("v_"):
                valu += 2 if op.startswith("v_dual_") else 1
            elif op.startswith("ds_"):
                ds += 1
            elif op.startswith(("global_", "flat_", "buffer_")):
                mem += 1
        nw = dot * 4
        unroll = max(1, dot // 4)
        dec_valu = valu - 4 * unroll
        out[name] = {
            "weights_per_loop": int(nw),
            "unroll": int(unroll),
            "decode_valu": int(dec_valu),
            "decode_ds": int(ds),
            "decode_mem": int(mem),
            "valu_per_weight": dec_valu / nw,
            "ds_per_weight": ds / nw,
            "mem_per_weight": mem / nw,
            "inst_per_weight": (dec_valu + ds + mem) / nw,
        }
    return out
