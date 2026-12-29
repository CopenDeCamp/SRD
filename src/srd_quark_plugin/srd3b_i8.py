"""SRD-3b -> signed INT8 (W3A8 / iu8 WMMA) codec & 1-layer 3-band unified module.

Implements the Priority-1 Decode-optimized W3A8 / W4A8 unified architecture:
  * SRD-3b -> i8: strictly 3.000 payload bpw (12 B / 32 weights = 3 x uint32),
    256-entry 4D codebook ``Tp_3b[256]`` (1 KiB LDS), 6-bit SWAR dither
    ``(Tp_3b[p] + d) ^ 0x80808080u`` -> signed INT8 [-126, +127], 192 B SoA
    GPU tiles (100% coalesced Wave32 ``2 x load_b32``, zero lane shuffles).
  * 1-Layer 3-Band Unified ``iu8`` WMMA GEMM (single kernel launch, wave-level
    heavy-first dispatch, zero K-loop branches):
      Band 0: Dense INT8   [0 .. N_dense)              (8.000 bpw, top 1-2%)
      Band 1: SRD-4b -> i8 [N_dense .. N_dense + N_4b) (4.000 bpw, next 10-15%)
      Band 2: SRD-3b -> i8 [N_dense + N_4b .. N)       (3.000 bpw, bulk 84-88%)
"""
from __future__ import annotations

import ctypes
import hashlib
import math
import re
import subprocess
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .banding import compute_dense_int8_scales, quantize_dense_int8_block, resolve_n_band_align
from .codec import (
    ARCH,
    BLOCK_WEIGHTS,
    CACHE_DIR,
    CODEBOOK_SIZE as SRD4B_CODEBOOK_SIZE,
    DITHER_BIAS,
    DITHER_MAX,
    FAST_ENCODER_PRESETS,
    GROUPS_PER_BLOCK,
    HIPCC,
    M0,
    PACK_BIAS,
    SRD_NU32_EDGES,
    TP_MAX,
    TP_MIN,
    decode_srd_numpy,
    pack_biased_tp_u32 as pack_biased_tp_4b_u32,
    pack_wmma_tiles as pack_srd4b_wmma_tiles,
    swar_dither_bytes,
    swar_dither_u32,
)
from .numeric import mm64, sum64, sum64_rows
from .rotation import apply_input_rotation, apply_output_unrotation, unrotate_weight

PKG_ROOT = Path(__file__).resolve().parent
KERNEL3B_I8_PATH = PKG_ROOT / "kernels" / "srd3b_i8.hip"

SRD3BI8_BLOCK_WEIGHTS = 32
SRD3BI8_GROUPS_PER_BLOCK = 8
SRD3BI8_PAYLOAD_WORDS = 3
SRD3BI8_PAYLOAD_BYTES = 12
SRD3BI8_CODEBOOK_SIZE = 256
SRD3BI8_TP_MIN = TP_MIN         # -95
SRD3BI8_TP_MAX = TP_MAX         # +95
SRD3BI8_DITHER_BIAS = DITHER_BIAS  # 31
SRD3BI8_PACK_BIAS = PACK_BIAS      # 97 -> Tp + 97 in [2, 192], + [0, 63] in [2, 255]

# Optimal N(0,1) presets determined by CPU simulation (raw0: 17.15-17.24 dB @ 2^22 split-seed).
SRD3BI8_PRESETS: Dict[str, Dict[str, float | int]] = {
    "raw0": {
        "dmode": 0,
        "scale_fp16": float(np.float16(0.035)),
        "sp": 0.85,
    },
    "raw2": {
        "dmode": 1,
        "scale_fp16": float(np.float16(0.036)),
        "sp": 0.84,
    },
}

SRD3BI8_ENCODER_PRESETS: Dict[str, Dict[str, int]] = {
    "quality": dict(FAST_ENCODER_PRESETS["quality"]),
    "balanced": dict(FAST_ENCODER_PRESETS["balanced"]),
}

_LIB3BI8_CACHE: Dict[str, ctypes.CDLL] = {}
_HIP3BI8_LOCK = threading.Lock()

__all__ = [
    "KERNEL3B_I8_PATH",
    "SRD3BI8_BLOCK_WEIGHTS",
    "SRD3BI8_GROUPS_PER_BLOCK",
    "SRD3BI8_PAYLOAD_WORDS",
    "SRD3BI8_PAYLOAD_BYTES",
    "SRD3BI8_CODEBOOK_SIZE",
    "SRD3BI8_TP_MIN",
    "SRD3BI8_TP_MAX",
    "SRD3BI8_DITHER_BIAS",
    "SRD3BI8_PACK_BIAS",
    "SRD3BI8_PRESETS",
    "SRD3BI8_ENCODER_PRESETS",
    "ThreeBandPlan",
    "ThreeBandSRDLinear",
    "build_srd3b_i8_kernel",
    "load_srd3b_i8_lib",
    "inspect_srd3b_i8_kernel_stats",
    "train_4d_unit_codebook_256",
    "quantize_codebook_3b_i8",
    "pack_biased_tp_3b_u32",
    "load_or_train_codebook_3b_i8",
    "pack_srd3b_i8_block",
    "unpack_srd3b_i8_block",
    "decode_srd3b_i8_reference",
    "decode_srd3b_i8_numpy",
    "decode_srd3b_i8_gpu",
    "pack_srd3b_i8_soa_tiles",
    "pack_dense_i8_wmma_tiles",
    "build_srd3b_i8_grid_lut",
    "encode_srd3b_i8_exact_cpu",
    "encode_srd3b_i8_fast",
    "wmma_gemm_srd3b_i8",
    "wmma_gemm_3band_iu8",
    "build_three_band_plan",
]


def _src3bi8_hash() -> str:
    return hashlib.sha256(KERNEL3B_I8_PATH.read_bytes()).hexdigest()[:12]


# =============================================================================
# 1. HIP Kernel Build, Load & Assembly Inspection
# =============================================================================
def build_srd3b_i8_kernel(rebuild: bool = False) -> Dict[str, Any]:
    """Compile ``kernels/srd3b_i8.hip`` for ``ARCH`` (default ``gfx1201``)."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    lib_path = CACHE_DIR / f"libsrd3b_i8_{ARCH}_{_src3bi8_hash()}.so"
    if rebuild or not lib_path.is_file():
        cmd = [
            HIPCC, f"--offload-arch={ARCH}", "-O3", "-fPIC", "-shared",
            str(KERNEL3B_I8_PATH), "-o", str(lib_path),
        ]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
        if r.returncode != 0:
            raise RuntimeError(f"hipcc failed compiling srd3b_i8.hip:\n{r.stderr}\n{r.stdout}")
    return {"available": True, "library": str(lib_path), "arch": ARCH}


def load_srd3b_i8_lib(rebuild: bool = False) -> ctypes.CDLL:
    st = build_srd3b_i8_kernel(rebuild=rebuild)
    key = st["library"]
    if not rebuild and key in _LIB3BI8_CACHE:
        return _LIB3BI8_CACHE[key]
    lib = ctypes.CDLL(key)
    P, I = ctypes.c_void_p, ctypes.c_int
    lib.srd3b_i8_decode_launch.restype = I
    lib.srd3b_i8_decode_launch.argtypes = [I, P, P, P, I, I]
    lib.srd3b_i8_encode_fast_launch.restype = I
    lib.srd3b_i8_encode_fast_launch.argtypes = [I, I, P, P, P, P, P, I, I, I, I, I, I, I, P, P]
    lib.srd3b_i8_wmma_launch.restype = I
    lib.srd3b_i8_wmma_launch.argtypes = [I, I, P, P, P, P, I, I, I]
    lib.srd_3band_iu8_wmma_launch.restype = I
    lib.srd_3band_iu8_wmma_launch.argtypes = [I, I, P, P, P, P, P, P, P, I, I, I, I, I]
    _LIB3BI8_CACHE[key] = lib
    return lib


def inspect_srd3b_i8_kernel_stats(rebuild: bool = False) -> Dict[str, Dict[str, int]]:
    """Compile ``srd3b_i8.hip`` to device assembly (CPU-only) and extract VGPR/SGPR/LDS/scratch."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    asm_path = CACHE_DIR / f"srd3b_i8_{ARCH}_{_src3bi8_hash()}.s"
    if rebuild or not asm_path.is_file():
        r = subprocess.run(
            [HIPCC, f"--offload-arch={ARCH}", "-O3", "--cuda-device-only", "-S",
             str(KERNEL3B_I8_PATH), "-o", str(asm_path)],
            capture_output=True, text=True, timeout=900,
        )
        if r.returncode != 0:
            raise RuntimeError(f"hipcc -S failed for srd3b_i8.hip:\n{r.stderr}\n{r.stdout}")
    asm = asm_path.read_text()
    stats: Dict[str, Dict[str, int]] = {}
    cur_name: Optional[str] = None
    for line in asm.splitlines():
        m = re.match(r"^\s*\.amdhsa_kernel\s+(\S+)", line)
        if m:
            cur_name = m.group(1)
            stats[cur_name] = {"vgpr": 0, "sgpr": 0, "lds": 0, "scratch": 0}
            continue
        if cur_name is None:
            continue
        if ".end_amdhsa_kernel" in line:
            cur_name = None
            continue
        for key, pat in (
            ("vgpr", r"\.amdhsa_next_free_vgpr\s+(\d+)"),
            ("sgpr", r"\.amdhsa_next_free_sgpr\s+(\d+)"),
            ("lds", r"\.amdhsa_group_segment_fixed_size\s+(\d+)"),
            ("scratch", r"\.amdhsa_private_segment_fixed_size\s+(\d+)"),
        ):
            mm = re.search(pat, line)
            if mm:
                stats[cur_name][key] = int(mm.group(1))
    return stats


# =============================================================================
# 2. Deterministic 256-Entry 4D Codebook & Zero-Carry Packing (1 KiB LDS)
# =============================================================================
def train_4d_unit_codebook_256(
    n_samples: int = 200_000,
    iters: int = 40,
    seed: int = 1103,
) -> np.ndarray:
    """Train deterministic 256-entry 4D N(0, I_4) codebook using ordered FP64 updates."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n_samples, 4)).astype(np.float64)
    C = X[:SRD3BI8_CODEBOOK_SIZE].copy()
    batch = 20_000
    for _ in range(iters):
        c_norm = sum64_rows(torch.from_numpy(C * C)).numpy()
        idx = np.empty((n_samples,), dtype=np.int32)
        for i in range(0, n_samples, batch):
            xb = X[i : i + batch]
            dots = mm64(torch.from_numpy(xb), torch.from_numpy(C.T)).numpy()
            idx[i : i + batch] = np.argmin(c_norm[None, :] - 2.0 * dots, axis=1)
        counts = np.bincount(idx, minlength=SRD3BI8_CODEBOOK_SIZE)
        for k in range(SRD3BI8_CODEBOOK_SIZE):
            cnt = int(counts[k])
            if cnt > 0:
                sel = torch.from_numpy(X[idx == k])  # [cnt, 4]
                for dim in range(4):
                    C[k, dim] = sum64(sel[:, dim]) / float(cnt)
    return C.astype(np.float32)


def quantize_codebook_3b_i8(
    cb_unit: np.ndarray,
    scale: float,
    sp: float,
) -> np.ndarray:
    """Scale and round unit 4D codebook ``[256, 4]`` into signed INT8 safe range ``[-95, +95]``."""
    arr = np.asarray(cb_unit, dtype=np.float64)
    if arr.shape != (SRD3BI8_CODEBOOK_SIZE, 4):
        raise ValueError(f"Expected ({SRD3BI8_CODEBOOK_SIZE}, 4), got {arr.shape}")
    q = np.rint(arr * float(sp) / float(scale)).clip(SRD3BI8_TP_MIN, SRD3BI8_TP_MAX).astype(np.int8)
    return np.ascontiguousarray(q)


def pack_biased_tp_3b_u32(tp_i8: np.ndarray) -> np.ndarray:
    """Pack signed INT8 codebook ``[256, 4]`` in ``[-95, +95]`` into biased ``uint32[256]`` (1 KiB)."""
    tp = np.asarray(tp_i8, dtype=np.int8)
    if tp.shape != (SRD3BI8_CODEBOOK_SIZE, 4):
        raise ValueError(f"Expected ({SRD3BI8_CODEBOOK_SIZE}, 4), got {tp.shape}")
    if int(tp.min()) < SRD3BI8_TP_MIN or int(tp.max()) > SRD3BI8_TP_MAX:
        raise ValueError(
            f"Tp entries [{int(tp.min())}, {int(tp.max())}] exceed safe no-carry "
            f"bounds [{SRD3BI8_TP_MIN}, {SRD3BI8_TP_MAX}]"
        )
    biased = (tp.astype(np.int32) + SRD3BI8_PACK_BIAS).astype(np.uint8)
    return np.ascontiguousarray(biased).view(np.uint32).reshape(SRD3BI8_CODEBOOK_SIZE).copy()


def load_or_train_codebook_3b_i8(
    preset: str = "raw0",
    *,
    cache_path: Optional[Path] = None,
    n_samples: int = 200_000,
    iters: int = 40,
    seed: int = 1103,
) -> Dict[str, Any]:
    """Load cached unit 256-entry 4D codebook or train deterministically, returning packed tables."""
    if preset not in SRD3BI8_PRESETS:
        raise ValueError(f"Unknown SRD3BI8 preset={preset!r}; expected one of {tuple(SRD3BI8_PRESETS)}")
    cfg = SRD3BI8_PRESETS[preset]
    if cache_path is None:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        cache_path = CACHE_DIR / f"srd3b_i8_unit_cb256_n{n_samples}_it{iters}_s{seed}.npy"
    if cache_path.is_file():
        cb_unit = np.load(str(cache_path)).astype(np.float32)
    else:
        cb_unit = train_4d_unit_codebook_256(n_samples=n_samples, iters=iters, seed=seed)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(str(cache_path), cb_unit)
    tp_i8 = quantize_codebook_3b_i8(cb_unit, float(cfg["scale_fp16"]), float(cfg["sp"]))
    tp_biased = pack_biased_tp_3b_u32(tp_i8)
    return {
        "preset": preset,
        "dmode": int(cfg["dmode"]),
        "scale_fp16": float(cfg["scale_fp16"]),
        "sp": float(cfg["sp"]),
        "cb_unit": cb_unit,
        "tp_i8": tp_i8,
        "tp_biased_u32": tp_biased,
    }


# =============================================================================
# 3. 12 B WMMA-Aligned Pack/Unpack & Bit-Exact Reference / NumPy / GPU Decoders
# =============================================================================
def pack_srd3b_i8_block(seed_u32: int, priv8: Sequence[int] | np.ndarray) -> np.ndarray:
    """Pack ``(U: uint32, priv[8]: 8-bit ints)`` into WMMA-aligned ``3 x uint32`` (12 B).

    Layout:
      * ``w0 = U`` (split-seed 10|12|10)
      * ``w1 = p0 | (p1 << 8) | (p4 << 16) | (p5 << 24)``  (sub_half=0)
      * ``w2 = p2 | (p3 << 8) | (p6 << 16) | (p7 << 24)``  (sub_half=1)
    """
    u = int(seed_u32) & 0xFFFFFFFF
    p = [int(v) for v in priv8]
    if len(p) != 8:
        raise ValueError("priv8 must have length 8")
    for idx, v in enumerate(p):
        if not (0 <= v < SRD3BI8_CODEBOOK_SIZE):
            raise ValueError(f"priv[{idx}]={v} out of range [0, {SRD3BI8_CODEBOOK_SIZE})")
    w0 = u
    w1 = p[0] | (p[1] << 8) | (p[4] << 16) | (p[5] << 24)
    w2 = p[2] | (p[3] << 8) | (p[6] << 16) | (p[7] << 24)
    return np.array([w0, w1, w2], dtype=np.uint32)


def unpack_srd3b_i8_block(words: np.ndarray) -> Tuple[int, np.ndarray]:
    """Unpack WMMA-aligned ``3 x uint32`` (12 B) payload into ``(U, priv[8])``."""
    w = np.asarray(words, dtype=np.uint32).reshape(3)
    w0, w1, w2 = int(w[0]), int(w[1]), int(w[2])
    p = np.array([
        w1 & 0xFF,
        (w1 >> 8) & 0xFF,
        w2 & 0xFF,
        (w2 >> 8) & 0xFF,
        (w1 >> 16) & 0xFF,
        (w1 >> 24) & 0xFF,
        (w2 >> 16) & 0xFF,
        (w2 >> 24) & 0xFF,
    ], dtype=np.uint8)
    return w0, p


def decode_srd3b_i8_reference(
    payloads: np.ndarray,
    tp_biased_u32: np.ndarray,
    dmode: int = 0,
) -> np.ndarray:
    """Independent bit-exact Python reference decoder matching ``kernels/srd3b_i8.hip``."""
    arr = np.asarray(payloads)
    if arr.dtype == np.int32:
        arr = np.ascontiguousarray(arr).view(np.uint32).reshape(-1, 3)
    elif arr.dtype == np.uint8:
        arr = np.ascontiguousarray(arr).view(np.uint32).reshape(-1, 3)
    else:
        arr = np.asarray(arr, dtype=np.uint32).reshape(-1, 3)
    B = arr.shape[0]
    tp = np.asarray(tp_biased_u32).view(np.uint32).reshape(SRD3BI8_CODEBOOK_SIZE)
    out = np.empty((B, SRD3BI8_BLOCK_WEIGHTS), dtype=np.int8)
    for b in range(B):
        u, priv = unpack_srd3b_i8_block(arr[b])
        sa = u & 0x3FFFFF
        sb = u >> 10
        for g in range(SRD3BI8_GROUPS_PER_BLOCK):
            s = sa if g < 4 else sb
            d = swar_dither_u32(s, g & 3, dmode)
            vp = int(tp[int(priv[g])])
            q4 = ((vp + d) & 0xFFFFFFFF) ^ 0x80808080
            for j in range(4):
                bv = (q4 >> (8 * j)) & 0xFF
                out[b, 4 * g + j] = np.int8(bv - 256 if bv >= 128 else bv)
    return out


def decode_srd3b_i8_numpy(
    payloads: np.ndarray,
    tp_biased_u32: np.ndarray,
    dmode: int = 0,
) -> np.ndarray:
    """Fast vectorized NumPy decoder (bit-identical to ``decode_srd3b_i8_reference``)."""
    arr = np.asarray(payloads)
    orig_shape = arr.shape[:-1]
    if arr.dtype == np.int32:
        arr = np.ascontiguousarray(arr).view(np.uint32).reshape(-1, 3)
    elif arr.dtype == np.uint8:
        arr = np.ascontiguousarray(arr).view(np.uint32).reshape(-1, 3)
    else:
        arr = np.asarray(arr, dtype=np.uint32).reshape(-1, 3)
    B = arr.shape[0]
    if B == 0:
        return np.empty((*orig_shape, SRD3BI8_BLOCK_WEIGHTS), dtype=np.int8)
    tp = np.asarray(tp_biased_u32).view(np.uint32).reshape(SRD3BI8_CODEBOOK_SIZE)

    w0, w1, w2 = arr[:, 0], arr[:, 1], arr[:, 2]
    p = np.stack([
        w1 & 0xFF,
        (w1 >> 8) & 0xFF,
        w2 & 0xFF,
        (w2 >> 8) & 0xFF,
        (w1 >> 16) & 0xFF,
        (w1 >> 24) & 0xFF,
        (w2 >> 16) & 0xFF,
        (w2 >> 24) & 0xFF,
    ], axis=1)  # [B, 8]

    sa = (w0 & np.uint32(0x3FFFFF)).astype(np.uint64)
    sb = (w0 >> np.uint32(10)).astype(np.uint64)
    out_u32 = np.empty((B, 8), dtype=np.uint32)
    shift = np.uint64(2 if dmode == 1 else 0)
    mask = np.uint64(0x3F3F3F3F)
    for g in range(8):
        s = sa if g < 4 else sb
        prod = (s * np.uint64(M0[g & 3])) & np.uint64(0xFFFFFFFF)
        d = ((prod >> shift) & mask).astype(np.uint32)
        out_u32[:, g] = (tp[p[:, g]] + d) ^ np.uint32(0x80808080)
    out_i8 = np.ascontiguousarray(out_u32).view(np.int8).reshape(*orig_shape, SRD3BI8_BLOCK_WEIGHTS)
    return out_i8


def decode_srd3b_i8_gpu(
    payloads_d: torch.Tensor,
    tp_biased_d: torch.Tensor,
    dmode: int = 0,
    *,
    lib: Optional[ctypes.CDLL] = None,
) -> torch.Tensor:
    """Bit-exact GPU standalone decoder returning ``int8`` tensor ``(..., 32)``."""
    orig_shape = payloads_d.shape[:-1]
    pay = payloads_d.reshape(-1, 3).contiguous()
    nb = int(pay.shape[0])
    dev = pay.device
    if nb == 0:
        return torch.empty((*orig_shape, SRD3BI8_BLOCK_WEIGHTS), dtype=torch.int8, device=dev)
    tp = tp_biased_d.to(device=dev, dtype=torch.int32).contiguous()
    out_u32 = torch.empty((nb, 8), dtype=torch.int32, device=dev)
    if lib is None:
        lib = load_srd3b_i8_lib()
    torch.cuda.synchronize(dev)
    with _HIP3BI8_LOCK:
        with torch.cuda.device(dev):
            rc = lib.srd3b_i8_decode_launch(
                int(dmode), pay.data_ptr(), tp.data_ptr(), out_u32.data_ptr(), nb, 256
            )
    if rc != 0:
        raise RuntimeError(f"srd3b_i8_decode_launch failed with HIP error {rc}")
    torch.cuda.synchronize(dev)
    return out_u32.view(torch.int8).reshape(*orig_shape, SRD3BI8_BLOCK_WEIGHTS)


# =============================================================================
# 4. SoA Tile Packing & Encoder Bridges
# =============================================================================
def pack_srd3b_i8_soa_tiles(payload_nk: Any) -> Any:
    """Repack ``[N, K//32, 3]`` into SoA GPU tiles ``[N//16, K//32, 48]`` (192 B / 16x32 tile)."""
    if isinstance(payload_nk, torch.Tensor):
        N, K32, C = payload_nk.shape
        if N % 16 != 0 or C != 3:
            raise ValueError(f"Expected [N, K//32, 3] with N%16==0, got {tuple(payload_nk.shape)}")
        return payload_nk.reshape(N // 16, 16, K32, 3).permute(0, 2, 3, 1).contiguous().reshape(N // 16, K32, 48)
    arr = np.asarray(payload_nk, dtype=np.uint32)
    N, K32, C = arr.shape
    if N % 16 != 0 or C != 3:
        raise ValueError(f"Expected [N, K//32, 3] with N%16==0, got {arr.shape}")
    return np.ascontiguousarray(
        arr.reshape(N // 16, 16, K32, 3).transpose(0, 2, 3, 1).reshape(N // 16, K32, 48)
    )


def pack_dense_i8_wmma_tiles(dense_q_i8: Any) -> Any:
    """Repack ``[N_dense, K]`` ``int8`` into WMMA tiles ``[N_dense//16, K//32, 16, 32]`` (512 B)."""
    if isinstance(dense_q_i8, torch.Tensor):
        N, K = dense_q_i8.shape
        if N % 16 != 0 or K % 32 != 0:
            raise ValueError(f"Expected [N, K] with N%16==0 and K%32==0, got {tuple(dense_q_i8.shape)}")
        return dense_q_i8.reshape(N // 16, 16, K // 32, 32).permute(0, 2, 1, 3).contiguous()
    arr = np.asarray(dense_q_i8, dtype=np.int8)
    N, K = arr.shape
    if N % 16 != 0 or K % 32 != 0:
        raise ValueError(f"Expected [N, K] with N%16==0 and K%32==0, got {arr.shape}")
    return np.ascontiguousarray(arr.reshape(N // 16, 16, K // 32, 32).transpose(0, 2, 1, 3))


def build_srd3b_i8_grid_lut(
    tp_i8: np.ndarray,
    *,
    k_grid: int = 2,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build 32^4 non-uniform LUT and 256-entry axis LUT for ``srd3b_i8_encode_fast_kernel``."""
    tp = np.asarray(tp_i8, dtype=np.int8)
    if tp.shape != (SRD3BI8_CODEBOOK_SIZE, 4):
        raise ValueError(f"Expected ({SRD3BI8_CODEBOOK_SIZE}, 4), got {tp.shape}")
    if k_grid not in (1, 2):
        raise ValueError(f"k_grid must be 1 or 2, got {k_grid}")

    edges = SRD_NU32_EDGES
    centers = 0.5 * (edges[:-1] + edges[1:])  # [32]
    axis_vals = np.arange(-128, 128, dtype=np.float32)
    axis_lut = np.clip(np.searchsorted(edges, axis_vals, side="right") - 1, 0, 31).astype(np.uint8)

    tp_f = tp.astype(np.float64)
    tp_n2 = sum64_rows(torch.from_numpy(tp_f * tp_f)).numpy()  # [256]
    tp_u32 = np.ascontiguousarray(tp).view(np.uint32).reshape(SRD3BI8_CODEBOOK_SIZE)

    c0, c1, c2, c3 = np.meshgrid(centers, centers, centers, centers, indexing="ij")
    pts = np.stack([c0.ravel(), c1.ravel(), c2.ravel(), c3.ravel()], axis=1).astype(np.float64)  # [1048576, 4]
    n_pts = pts.shape[0]
    lut = np.empty((n_pts, k_grid), dtype=np.uint32)
    tp_t = torch.from_numpy(tp_f.T.copy())
    bs = 32768
    for i in range(0, n_pts, bs):
        xb = torch.from_numpy(pts[i : i + bs])
        dots = mm64(xb, tp_t).numpy()  # [bs, 256]
        d = tp_n2[None, :] - 2.0 * dots
        if k_grid == 1:
            idx = np.argmin(d, axis=1)
            lut[i : i + bs, 0] = tp_u32[idx]
        else:
            top2 = np.argpartition(d, 2, axis=1)[:, :2]
            lut[i : i + bs, 0] = tp_u32[top2[:, 0]]
            lut[i : i + bs, 1] = tp_u32[top2[:, 1]]
    return (lut[:, 0].copy() if k_grid == 1 else lut.copy()), axis_lut


def encode_srd3b_i8_exact_cpu(
    x_scale_units: np.ndarray,
    tp_i8: np.ndarray,
    dmode: int = 0,
    *,
    g_lim: int = 16,
    local_lim: int = 16,
    col_weights_32: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministic exact CPU reference encoder over split-seed subset ``[0..g_lim) x [0..local_lim)``.

    Intended for CPU unit testing and reference verification (full ``4096 x 1024``
    runs on GPU via :func:`encode_srd3b_i8_fast`).
    """
    X = np.asarray(x_scale_units, dtype=np.float64).reshape(-1, 32)
    B = X.shape[0]
    tp = np.asarray(tp_i8, dtype=np.float64).reshape(SRD3BI8_CODEBOOK_SIZE, 4)
    w_col = (
        np.ones((32,), dtype=np.float64)
        if col_weights_32 is None
        else np.asarray(col_weights_32, dtype=np.float64).reshape(32)
    )

    out_pay = np.empty((B, 3), dtype=np.uint32)
    out_err = np.empty((B,), dtype=np.float64)

    # Precompute dither table for all candidate half-seeds
    # sA = (g << 10) | a, sB = (b << 12) | g
    g_arr = np.arange(g_lim, dtype=np.uint32)
    loc_arr = np.arange(local_lim, dtype=np.uint32)
    sA_grid = ((g_arr[:, None] << np.uint32(10)) | loc_arr[None, :]).reshape(-1)
    sB_grid = ((loc_arr[None, :] << np.uint32(12)) | g_arr[:, None]).reshape(-1)

    def _dither_table(seeds: np.ndarray) -> np.ndarray:
        S = len(seeds)
        tbl = np.empty((S, 4, 4), dtype=np.float64)
        shift = np.uint64(2 if dmode == 1 else 0)
        for q in range(4):
            prod = ((seeds.astype(np.uint64) * np.uint64(M0[q])) & np.uint64(0xFFFFFFFF)) >> shift
            for j in range(4):
                tbl[:, q, j] = ((prod >> np.uint64(8 * j)) & np.uint64(0x3F)).astype(np.float64) - 31.0
        return tbl

    dA = _dither_table(sA_grid)  # [g_lim * local_lim, 4, 4]
    dB = _dither_table(sB_grid)

    for bi in range(B):
        xb = X[bi]
        # Half A
        errA = np.zeros((g_lim * local_lim,), dtype=np.float64)
        privA = np.empty((g_lim * local_lim, 4), dtype=np.uint8)
        for q in range(4):
            wq = w_col[4 * q : 4 * q + 4]
            y = xb[4 * q : 4 * q + 4][None, :] - dA[:, q, :]  # [S, 4]
            diff = y[:, None, :] - tp[None, :, :]  # [S, 256, 4]
            sq = (diff * diff) * wq[None, None, :]
            dist = ((sq[:, :, 0] + sq[:, :, 1]) + sq[:, :, 2]) + sq[:, :, 3]  # exact ascending 4-term sum
            p_best = np.argmin(dist, axis=1)
            errA += dist[np.arange(len(sA_grid)), p_best]
            privA[:, q] = p_best.astype(np.uint8)
        errA_gl = errA.reshape(g_lim, local_lim)
        best_a_for_g = np.argmin(errA_gl, axis=1)
        best_eA_for_g = errA_gl[np.arange(g_lim), best_a_for_g]

        # Half B
        errB = np.zeros((g_lim * local_lim,), dtype=np.float64)
        privB = np.empty((g_lim * local_lim, 4), dtype=np.uint8)
        for q in range(4):
            wq = w_col[16 + 4 * q : 16 + 4 * q + 4]
            y = xb[16 + 4 * q : 16 + 4 * q + 4][None, :] - dB[:, q, :]
            diff = y[:, None, :] - tp[None, :, :]
            sq = (diff * diff) * wq[None, None, :]
            dist = ((sq[:, :, 0] + sq[:, :, 1]) + sq[:, :, 2]) + sq[:, :, 3]
            p_best = np.argmin(dist, axis=1)
            errB += dist[np.arange(len(sB_grid)), p_best]
            privB[:, q] = p_best.astype(np.uint8)
        errB_gl = errB.reshape(g_lim, local_lim)
        best_b_for_g = np.argmin(errB_gl, axis=1)
        best_eB_for_g = errB_gl[np.arange(g_lim), best_b_for_g]

        tot_g = best_eA_for_g + best_eB_for_g
        best_g = int(np.argmin(tot_g))
        ba = int(best_a_for_g[best_g])
        bb = int(best_b_for_g[best_g])
        u = ba | (best_g << 10) | (bb << 22)
        p8 = np.concatenate([
            privA[best_g * local_lim + ba],
            privB[best_g * local_lim + bb],
        ])
        out_pay[bi] = pack_srd3b_i8_block(u, p8)
        out_err[bi] = float(tot_g[best_g])

    return out_pay, out_err


def encode_srd3b_i8_fast(
    x_scale_units: torch.Tensor,
    grid_lut_d: torch.Tensor,
    axis_lut_d: torch.Tensor,
    tp_i8x4_d: torch.Tensor,
    dmode: int = 0,
    *,
    preset: str = "balanced",
    col_weights_32_d: Optional[torch.Tensor] = None,
    lib: Optional[ctypes.CDLL] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Run ``srd3b_i8_encode_fast_kernel`` on GPU -> ``(payload [B, 3] int32, err [B] float32)``."""
    cfg = SRD3BI8_ENCODER_PRESETS[preset]
    x2d = x_scale_units.reshape(-1, 32).to(dtype=torch.float32).contiguous()
    B = int(x2d.shape[0])
    dev = x2d.device
    out_pay = torch.empty((B, 3), dtype=torch.int32, device=dev)
    out_err = torch.empty((B,), dtype=torch.float32, device=dev)
    if B == 0:
        return out_pay, out_err
    if lib is None:
        lib = load_srd3b_i8_lib()
    cw_ptr = 0 if col_weights_32_d is None else col_weights_32_d.to(device=dev, dtype=torch.float32).contiguous().data_ptr()
    torch.cuda.synchronize(dev)
    with _HIP3BI8_LOCK:
        with torch.cuda.device(dev):
            rc = lib.srd3b_i8_encode_fast_launch(
                int(dmode), int(cfg["k_grid"]),
                x2d.data_ptr(), grid_lut_d.data_ptr(), axis_lut_d.data_ptr(), tp_i8x4_d.data_ptr(),
                cw_ptr, B,
                int(cfg["G_lim"]), int(cfg["A_lim"]), int(cfg["B_lim"]),
                int(cfg["S_init"]), int(cfg["K_g_target"]), int(cfg["refine_M"]),
                out_pay.data_ptr(), out_err.data_ptr(),
            )
    if rc != 0:
        raise RuntimeError(f"srd3b_i8_encode_fast_launch failed with HIP error {rc}")
    torch.cuda.synchronize(dev)
    return out_pay, out_err


# =============================================================================
# 5. Pure SRD-3b->i8 & 1-Launch Unified 3-Band iu8 WMMA GEMM GPU Bridges
# =============================================================================
def wmma_gemm_srd3b_i8(
    A_i8_d: torch.Tensor,
    W_soa_d: torch.Tensor,
    tp3b_biased_d: torch.Tensor,
    *,
    dmode: int = 0,
    mt: int = 2,
    lib: Optional[ctypes.CDLL] = None,
) -> torch.Tensor:
    """Fused ``SRD-3b -> i8`` ``iu8`` WMMA GEMM: ``C[M, N] = A[M, K] @ B_deq[N, K]^T``."""
    M, K = int(A_i8_d.shape[0]), int(A_i8_d.shape[1])
    N = int(W_soa_d.shape[0]) * 16
    if M % (mt * 16) != 0 or N % 16 != 0 or K % 32 != 0:
        raise ValueError(f"Invalid shapes M={M}, N={N}, K={K} for mt={mt}")
    dev = A_i8_d.device
    C = torch.empty((M, N), dtype=torch.int32, device=dev)
    if lib is None:
        lib = load_srd3b_i8_lib()
    torch.cuda.synchronize(dev)
    with _HIP3BI8_LOCK:
        with torch.cuda.device(dev):
            rc = lib.srd3b_i8_wmma_launch(
                int(dmode), int(mt),
                A_i8_d.contiguous().data_ptr(),
                W_soa_d.contiguous().data_ptr(),
                tp3b_biased_d.to(device=dev, dtype=torch.int32).contiguous().data_ptr(),
                C.data_ptr(), M, N, K,
            )
    if rc != 0:
        raise RuntimeError(f"srd3b_i8_wmma_launch failed with HIP error {rc}")
    torch.cuda.synchronize(dev)
    return C


def wmma_gemm_3band_iu8(
    A_i8_d: torch.Tensor,
    *,
    W_dense_d: Optional[torch.Tensor] = None,
    W_4b_tiles_d: Optional[torch.Tensor] = None,
    W_3b_soa_d: Optional[torch.Tensor] = None,
    tp4b_biased_d: Optional[torch.Tensor] = None,
    tp3b_biased_d: Optional[torch.Tensor] = None,
    dmode: int = 0,
    mt: int = 2,
    lib: Optional[ctypes.CDLL] = None,
) -> torch.Tensor:
    """1-Launch unified 3-band ``iu8`` WMMA GEMM: Dense INT8 + SRD-4b + SRD-3b -> i8.

    Output ``C[M, N_dense + N_4b + N_3b]`` is ordered heavy-first:
      ``[0..N_dense)`` = Dense INT8, ``[N_dense..N_dense+N_4b)`` = SRD-4b,
      ``[N_dense+N_4b..N)`` = SRD-3b -> i8.
    Any band may have 0 rows (pass ``None``).
    """
    M, K = int(A_i8_d.shape[0]), int(A_i8_d.shape[1])
    N_dense = 0 if W_dense_d is None else int(W_dense_d.shape[0]) * 16
    N_4b = 0 if W_4b_tiles_d is None else int(W_4b_tiles_d.shape[0]) * 16
    N_3b = 0 if W_3b_soa_d is None else int(W_3b_soa_d.shape[0]) * 16
    N = N_dense + N_4b + N_3b
    if N == 0:
        return torch.empty((M, 0), dtype=torch.int32, device=A_i8_d.device)
    if M % (mt * 16) != 0 or K % 32 != 0:
        raise ValueError(f"Invalid shapes M={M}, K={K} for mt={mt}")
    if N_4b > 0 and tp4b_biased_d is None:
        raise ValueError("tp4b_biased_d is required when N_4b > 0")
    if N_3b > 0 and tp3b_biased_d is None:
        raise ValueError("tp3b_biased_d is required when N_3b > 0")

    dev = A_i8_d.device
    C = torch.empty((M, N), dtype=torch.int32, device=dev)
    if lib is None:
        lib = load_srd3b_i8_lib()

    p_den = 0 if W_dense_d is None else W_dense_d.contiguous().data_ptr()
    p_4b = 0 if W_4b_tiles_d is None else W_4b_tiles_d.contiguous().data_ptr()
    p_3b = 0 if W_3b_soa_d is None else W_3b_soa_d.contiguous().data_ptr()
    p_tp4 = 0 if tp4b_biased_d is None else tp4b_biased_d.to(device=dev, dtype=torch.int32).contiguous().data_ptr()
    p_tp3 = 0 if tp3b_biased_d is None else tp3b_biased_d.to(device=dev, dtype=torch.int32).contiguous().data_ptr()

    torch.cuda.synchronize(dev)
    with _HIP3BI8_LOCK:
        with torch.cuda.device(dev):
            rc = lib.srd_3band_iu8_wmma_launch(
                int(dmode), int(mt),
                A_i8_d.contiguous().data_ptr(),
                p_den, p_4b, p_3b, p_tp4, p_tp3,
                C.data_ptr(), M, N_dense, N_4b, N_3b, K,
            )
    if rc != 0:
        raise RuntimeError(f"srd_3band_iu8_wmma_launch failed with HIP error {rc}")
    torch.cuda.synchronize(dev)
    return C


# =============================================================================
# 6. 1-Layer 3-Band Plan (Plan A TP=1/TP=2) & Unified ThreeBandSRDLinear Module
# =============================================================================
@dataclass(frozen=True)
class ThreeBandPlan:
    """Deterministic Plan-A 3-band layout (Dense INT8 + SRD-4b + SRD-3b -> i8)."""

    row_perm: np.ndarray        # [N] int64: banded_row -> original_row
    inv_row_perm: np.ndarray    # [N] int64: original_row -> banded_row
    dense_shards: int
    shard_n: int
    dense_per_shard: int
    srd4b_per_shard: int
    srd3b_per_shard: int
    align: int

    @property
    def total_dense_rows(self) -> int:
        return self.dense_shards * self.dense_per_shard

    @property
    def total_srd4b_rows(self) -> int:
        return self.dense_shards * self.srd4b_per_shard

    @property
    def total_srd3b_rows(self) -> int:
        return self.dense_shards * self.srd3b_per_shard

    @property
    def effective_payload_bpw(self) -> float:
        n = float(self.dense_shards * self.shard_n)
        return (
            8.0 * self.total_dense_rows
            + 4.0 * self.total_srd4b_rows
            + 3.0 * self.total_srd3b_rows
        ) / n


def build_three_band_plan(
    sensitivity: torch.Tensor | np.ndarray,
    *,
    had_n: int = 32,
    dense_shards: int = 1,
    dense_frac: float = 0.02,
    srd4b_frac: float = 0.10,
    align: Optional[int] = None,
    srd_row_order: str = "orig",
) -> ThreeBandPlan:
    """Build deterministic ``had_n``-aligned 3-band Plan A layout for one layer.

    Within each of the ``dense_shards`` output shards (1 for Row-Parallel, 2 for
    Column-Parallel TP=2), rows are partitioned into:
      * Band 0 (top ``dense_frac``):  Dense INT8 (8 bpw)
      * Band 1 (next ``srd4b_frac``): pure SRD-4b (4 bpw, Dense 0%)
      * Band 2 (remainder):           pure SRD-3b -> i8 (3 bpw, Dense 0%)

    All three band widths per shard are multiples of ``align = resolve_n_band_align(had_n)``
    so ``had_n`` output Hadamard blocks never straddle band boundaries.
    """
    sens_np = torch.as_tensor(sensitivity, dtype=torch.float64).detach().cpu().reshape(-1).numpy()
    N = int(sens_np.shape[0])
    S = int(dense_shards)
    if S <= 0 or N % S != 0:
        raise ValueError(f"N={N} must be divisible by dense_shards={S}")
    shard_n = N // S
    a = resolve_n_band_align(had_n, align)
    if shard_n % a != 0:
        raise ValueError(f"shard_n={shard_n} must be a multiple of align={a}")
    if not (0.0 <= dense_frac <= 1.0 and 0.0 <= srd4b_frac <= 1.0):
        raise ValueError(f"Fractions must be in [0, 1], got dense={dense_frac}, srd4b={srd4b_frac}")

    def _align_up(cnt_f: float, cap: int) -> int:
        if cnt_f <= 0.0:
            return 0
        raw = int(math.ceil(cnt_f))
        al = ((raw + a - 1) // a) * a
        return min(cap, max(a, al))

    def _align_round(cnt_f: float, cap: int) -> int:
        if cnt_f <= 0.0:
            return 0
        al = int(round(cnt_f / float(a))) * a
        if al == 0 and cnt_f > 0.0:
            al = a
        return min(cap, al)

    n_dense = _align_up(shard_n * float(dense_frac), shard_n)
    rem_after_dense = shard_n - n_dense
    if dense_frac + srd4b_frac >= 1.0 - 1e-12:
        n_4b = rem_after_dense
    else:
        n_4b = _align_round(shard_n * float(srd4b_frac), rem_after_dense)
    n_3b = shard_n - n_dense - n_4b

    # Concatenate per-shard indices in band-grouped order across shards:
    # For single-launch 3-band GEMM (TP=1), placing all dense rows, then all 4b rows,
    # then all 3b rows gives contiguous band slices; within each shard (TP=2), each
    # shard independently has exact (n_dense, n_4b, n_3b) rows!
    shard_perms: List[np.ndarray] = []
    for s in range(S):
        r0 = s * shard_n
        local_sens = sens_np[r0 : r0 + shard_n]
        local_orig = np.arange(shard_n, dtype=np.int64)
        order = np.lexsort((local_orig, -local_sens)).astype(np.int64)

        p_den = order[:n_dense]
        p_4b = order[n_dense : n_dense + n_4b]
        p_3b = order[n_dense + n_4b :]
        if srd_row_order == "orig":
            p_4b = np.sort(p_4b)
            p_3b = np.sort(p_3b)
        shard_perms.append(r0 + np.concatenate([p_den, p_4b, p_3b]))

    row_perm = np.concatenate(shard_perms).astype(np.int64)
    inv_row_perm = np.empty((N,), dtype=np.int64)
    inv_row_perm[row_perm] = np.arange(N, dtype=np.int64)

    return ThreeBandPlan(
        row_perm=row_perm,
        inv_row_perm=inv_row_perm,
        dense_shards=S,
        shard_n=shard_n,
        dense_per_shard=n_dense,
        srd4b_per_shard=n_4b,
        srd3b_per_shard=n_3b,
        align=a,
    )


class ThreeBandSRDLinear(nn.Module):
    """Unified 1-layer 3-band ``iu8`` linear: Dense INT8 + SRD-4b + SRD-3b -> i8.

    Supports any combination of ``(dense_per_shard, srd4b_per_shard, srd3b_per_shard)``
    under Plan A (``dense_shards = 1`` or ``2``), with full Mean-sub + clamped
    ``sqrt(sigma)`` whitening + bilateral ``(had_k, had_n)`` rotation.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        dense_shards: int = 1,
        dense_per_shard: int = 0,
        srd4b_per_shard: int = 0,
        srd3b_per_shard: int = 0,
        dmode: int = 0,
        scale_dtype: str = "fp16",
        had_k: int = 128,
        had_n: int = 32,
        has_su: bool = True,
        has_sv: bool = True,
        has_act_mu: bool = True,
        has_mean_bias: bool = True,
        has_bias: bool = False,
        use_wmma: bool = False,
    ) -> None:
        super().__init__()
        if in_features <= 0 or in_features % BLOCK_WEIGHTS != 0:
            raise ValueError(f"in_features must be a positive multiple of {BLOCK_WEIGHTS}, got {in_features}")
        shard_n = dense_per_shard + srd4b_per_shard + srd3b_per_shard
        if shard_n * dense_shards != out_features:
            raise ValueError(
                f"dense_shards * (dense+4b+3b) = {dense_shards}*{shard_n} != out_features={out_features}"
            )

        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.dense_shards = int(dense_shards)
        self.shard_n = int(shard_n)
        self.dense_per_shard = int(dense_per_shard)
        self.srd4b_per_shard = int(srd4b_per_shard)
        self.srd3b_per_shard = int(srd3b_per_shard)
        self.dmode = int(dmode)
        self.had_k = int(had_k)
        self.had_n = int(had_n)
        self.use_wmma = bool(use_wmma)

        s_dtype = torch.float16 if scale_dtype == "fp16" else torch.float32
        K32 = self.in_features // BLOCK_WEIGHTS
        n_den = self.dense_shards * self.dense_per_shard
        n_4b = self.dense_shards * self.srd4b_per_shard
        n_3b = self.dense_shards * self.srd3b_per_shard

        if n_den > 0:
            self.register_buffer("dense_q_i8", torch.zeros((n_den, self.in_features), dtype=torch.int8))
            self.register_buffer("dense_scales", torch.ones((n_den,), dtype=s_dtype))
        else:
            self.register_buffer("dense_q_i8", None)
            self.register_buffer("dense_scales", None)

        if n_4b > 0:
            self.register_buffer("payload_4b", torch.zeros((n_4b, K32, 4), dtype=torch.int32))
            self.register_buffer("scales_4b", torch.ones((n_4b,), dtype=s_dtype))
            self.register_buffer("tp4b_biased", torch.zeros((SRD4B_CODEBOOK_SIZE,), dtype=torch.int32))
        else:
            self.register_buffer("payload_4b", None)
            self.register_buffer("scales_4b", None)
            self.register_buffer("tp4b_biased", None)

        if n_3b > 0:
            self.register_buffer("payload_3b", torch.zeros((n_3b, K32, 3), dtype=torch.int32))
            self.register_buffer("scales_3b", torch.ones((n_3b,), dtype=s_dtype))
            self.register_buffer("tp3b_biased", torch.zeros((SRD3BI8_CODEBOOK_SIZE,), dtype=torch.int32))
        else:
            self.register_buffer("payload_3b", None)
            self.register_buffer("scales_3b", None)
            self.register_buffer("tp3b_biased", None)

        self.register_buffer("inv_row_perm", torch.arange(self.out_features, dtype=torch.int64))
        self.register_buffer("su", torch.ones((self.in_features,), dtype=s_dtype) if has_su else None)
        self.register_buffer("sv", torch.ones((self.out_features,), dtype=s_dtype) if has_sv else None)
        self.register_buffer("act_mu", torch.zeros((self.in_features,), dtype=torch.float32) if has_act_mu else None)
        self.register_buffer("mean_bias", torch.zeros((self.out_features,), dtype=torch.float32) if has_mean_bias else None)
        if has_bias:
            self.bias = nn.Parameter(torch.zeros((self.out_features,), dtype=torch.float32), requires_grad=False)
        else:
            self.register_parameter("bias", None)

    def effective_bpw(self) -> float:
        """Return effective payload + per-row scale bpw (exact)."""
        S = self.dense_shards
        n_den = S * self.dense_per_shard
        n_4b = S * self.srd4b_per_shard
        n_3b = S * self.srd3b_per_shard
        payload_bits = 8.0 * n_den * self.in_features + 4.0 * n_4b * self.in_features + 3.0 * n_3b * self.in_features
        scale_bits = 16.0 * self.out_features
        return (payload_bits + scale_bits) / float(self.out_features * self.in_features)

    @torch.no_grad()
    def dequantize_rotated_weight(self, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        """Reconstruct ``[out_features, in_features]`` in shard-banded rotated order."""
        S = self.dense_shards
        D, B4, B3 = self.dense_per_shard, self.srd4b_per_shard, self.srd3b_per_shard

        den_f = (
            self.dense_q_i8.to(dtype=torch.float32) * self.dense_scales.to(dtype=torch.float32).unsqueeze(1)
            if self.dense_q_i8 is not None
            else None
        )
        if self.payload_4b is not None:
            q4 = decode_srd_numpy(
                self.payload_4b.detach().cpu().numpy(),
                self.tp4b_biased.detach().cpu().numpy(),
                self.dmode,
            ).reshape(S * B4, self.in_features)
            w4_f = torch.from_numpy(q4).to(device=self.payload_4b.device, dtype=torch.float32) * self.scales_4b.to(dtype=torch.float32).unsqueeze(1)
        else:
            w4_f = None

        if self.payload_3b is not None:
            q3 = decode_srd3b_i8_numpy(
                self.payload_3b.detach().cpu().numpy(),
                self.tp3b_biased.detach().cpu().numpy(),
                self.dmode,
            ).reshape(S * B3, self.in_features)
            w3_f = torch.from_numpy(q3).to(device=self.payload_3b.device, dtype=torch.float32) * self.scales_3b.to(dtype=torch.float32).unsqueeze(1)
        else:
            w3_f = None

        parts: List[torch.Tensor] = []
        for s in range(S):
            if D > 0 and den_f is not None:
                parts.append(den_f[s * D : (s + 1) * D])
            if B4 > 0 and w4_f is not None:
                parts.append(w4_f[s * B4 : (s + 1) * B4])
            if B3 > 0 and w3_f is not None:
                parts.append(w3_f[s * B3 : (s + 1) * B3])
        return torch.cat(parts, dim=0).to(dtype=dtype)

    @torch.no_grad()
    def dequantize_weight(
        self,
        dtype: torch.dtype = torch.float32,
        *,
        include_rotation: bool = True,
    ) -> torch.Tensor:
        """Reconstruct effective unrotated linear weight ``[out_features, in_features]``."""
        w_rot = self.dequantize_rotated_weight(dtype=torch.float32)
        if not include_rotation:
            return w_rot.to(dtype=dtype)
        w_unrot = unrotate_weight(
            w_rot,
            self.su,
            self.sv,
            self.had_k,
            self.had_n,
        )
        if self.inv_row_perm is not None:
            w_unrot = w_unrot.index_select(0, self.inv_row_perm.to(device=w_unrot.device))
        return w_unrot.to(dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        orig_shape = x.shape
        x2d = x.reshape(-1, self.in_features).to(dtype=torch.float32)
        if self.act_mu is not None:
            x2d = x2d - self.act_mu.to(device=x2d.device, dtype=torch.float32).unsqueeze(0)
        x_rot = apply_input_rotation(x2d, self.su, self.had_k)

        w_rot = self.dequantize_rotated_weight(dtype=torch.float32).to(device=x_rot.device)
        if x_rot.device.type == "cpu":
            y_rot = mm64(x_rot, w_rot.t()).to(dtype=torch.float32)
        else:
            y_rot = F.linear(x_rot, w_rot)

        y = apply_output_unrotation(y_rot, self.sv, self.had_n)
        if self.inv_row_perm is not None:
            y = y.index_select(1, self.inv_row_perm.to(device=y.device))
        if self.mean_bias is not None:
            y = y + self.mean_bias.to(device=y.device, dtype=torch.float32).unsqueeze(0)
        if self.bias is not None:
            y = y + self.bias.to(device=y.device, dtype=torch.float32).unsqueeze(0)
        return y.reshape(*orig_shape[:-1], self.out_features).to(dtype=orig_dtype)

    @torch.no_grad()
    def wmma_gemm_int32_gpu(
        self,
        A_i8_d: torch.Tensor,
        *,
        mt: int = 2,
        lib: Optional[ctypes.CDLL] = None,
    ) -> torch.Tensor:
        """Execute 1-launch 3-band ``iu8`` WMMA GEMM on GPU -> ``int32[M, N_banded]``.

        Requires ``dense_shards == 1`` (or per-shard slice in TP=2) and
        ``M % (mt*16) == 0``, ``N_band % 16 == 0``.
        """
        if self.dense_shards != 1:
            raise ValueError("Direct 1-launch 3-band WMMA expects dense_shards==1 (per-shard slice)")
        dev = A_i8_d.device
        w_den = (
            pack_dense_i8_wmma_tiles(self.dense_q_i8.to(device=dev))
            if self.dense_q_i8 is not None
            else None
        )
        w_4b = (
            pack_srd4b_wmma_tiles(self.payload_4b.to(device=dev))
            if self.payload_4b is not None
            else None
        )
        w_3b = (
            pack_srd3b_i8_soa_tiles(self.payload_3b.to(device=dev))
            if self.payload_3b is not None
            else None
        )
        return wmma_gemm_3band_iu8(
            A_i8_d,
            W_dense_d=w_den,
            W_4b_tiles_d=w_4b,
            W_3b_soa_d=w_3b,
            tp4b_biased_d=self.tp4b_biased.to(device=dev) if self.tp4b_biased is not None else None,
            tp3b_biased_d=self.tp3b_biased.to(device=dev) if self.tp3b_biased is not None else None,
            dmode=self.dmode,
            mt=mt,
            lib=lib,
        )
