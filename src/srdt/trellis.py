"""SRD-Trellis v3.1 SWAR unified codec, single nested Tp[4096], RDNA 4 kernels, and CPU reference.

Architecture summary (v3.1)
---------------------------
* Tile size: ``32`` rows x ``32`` cols = ``1,024`` weights (``256`` quads) per independent
  continuous ``v=16`` trellis (matches RDNA 4 Wave32, 32-col Block-LDLQ, ``had_n=32``
  N-band alignment, and arbitrary TP ``K_shard`` multiples of 32 such as ``K_shard=320``).
* Single Nested 16 KiB ``Tp[4096]`` codebook shared across ALL bitrates (0 B extra LDS):
  - ``srdt4b`` / ``srdt5b``: ``Tp[0..4095]`` quantized at ``(SRDT_SHARED_SCALE=0.0320, SRDT_SHARED_SP=0.96)``
  - ``srdt3b``             : ``Tp[0..255]`` (256 unique entries nearest to 3b centroids @ ``0.0350, 0.85``)
* Asymmetric Window + ``2-mul24 (>>16)`` Fast Byte-SWAR Dither (6 VALU / 4w):
  - ``srdt3b`` / ``srdt4b``: 16-bit Moore window (``kb=1``, 1.0x fast encode, ``bp_all [256, B, 4096]``)
  - ``srdt5b``             : 24-bit Mealy window (zero-mask ``alignbyte``, Stratified Bucket DP ``kb in {4, 8, 16}``)
* One single Word-Major ``[K/32, N]`` weight layout serves all inference paths:
  - ``M == 1``       : 1-launch 3-band Wave32 Unsigned-B Decode GEMV (``v_dot4_i32_iu8``, Split-K exact)
  - ``1 < M <= 256`` : 1-launch 3-band 1-step fused Unsigned-B ``iu8`` WMMA (``v_permlanex16_b32``, zero scratch)
  - ``M > 256``      : 1-launch 3-band Signed-B Unpack -> Row-Major INT8 + ``torch._int_mm`` W8A8
"""
from __future__ import annotations

import ctypes
import hashlib
import os
import subprocess
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch

from .codec import (
    ARCH,
    CACHE_DIR,
    DITHER_BIAS,
    HIPCC,
    PACK_BIAS,
    build_srd_grid_lut,
    load_or_train_codebook,
)
from .numeric import sum64_rows
from .srd3b_i8 import (
    SRD3BI8_PRESETS,
    build_srd3b_i8_grid_lut,
    load_or_train_codebook_3b_i8,
)

PKG_ROOT = Path(__file__).resolve().parent
REPO_ROOT = PKG_ROOT.parents[1]
TRELLIS_KERNEL_PATH = PKG_ROOT / "kernels" / "srd_trellis.hip"
DEFAULT_CB4_UNIT_PATH = REPO_ROOT / "research/results/pass1_muse_glimmer_30b/srd4b_unit_cb_seed1103.npy"

# Optimal large-sample (131k N(0,1)) shared Tp[4096] parameters for srdt3b/4b/5b.
SRDT_SHARED_SCALE: float = float(np.float16(0.0320))
SRDT_SHARED_SP: float = 0.96
SRDT_3B_SCALE: float = float(SRD3BI8_PRESETS["raw0"]["scale_fp16"])
SRDT_3B_SP: float = float(SRD3BI8_PRESETS["raw0"]["sp"])

SRDT_KSALTS: Tuple[int, ...] = (
    0x85EBCD, 0x0BD79A, 0x91C367, 0x17AF34,
    0x9D9B01, 0x2386CE, 0xA9729B, 0x2F5E68,
)

_LIB_CACHE: Dict[str, ctypes.CDLL] = {}
_NESTED_TP_CACHE: Dict[Tuple[str, float, float, float, float], Tuple[np.ndarray, np.ndarray]] = {}
_BUILD_LOCK = threading.Lock()


def build_nested_shared_tp4096(
    cb4_unit: np.ndarray,
    cb3_unit: np.ndarray,
    scale4: float = SRDT_SHARED_SCALE,
    sp4: float = SRDT_SHARED_SP,
    scale3: float = SRDT_3B_SCALE,
    sp3: float = SRDT_3B_SP,
) -> Tuple[np.ndarray, np.ndarray]:
    """Permute ``Tp[4096]`` so ``Tp[0..255]`` match 3b centroids while preserving the exact 4,096-point set.

    Uses ascending sequential float64 coordinate sums for platform-deterministic distance tie-breaking.

    Returns:
        ``(tp_nested_i8 [4096, 4], tp_biased_u32 [4096])`` shared across ``mode = 3, 4, 5``.
    """
    sc4 = float(np.float16(scale4))
    sc3 = float(np.float16(scale3))
    key = (
        hashlib.sha256(np.ascontiguousarray(cb4_unit, dtype=np.float32).tobytes()
                       + np.ascontiguousarray(cb3_unit, dtype=np.float32).tobytes()).hexdigest()[:16],
        sc4, float(sp4), sc3, float(sp3),
    )
    cached = _NESTED_TP_CACHE.get(key)
    if cached is not None:
        return cached[0].copy(), cached[1].copy()

    tp4_raw = np.clip(np.rint((np.asarray(cb4_unit, dtype=np.float64) * float(sp4)) / sc4), -95, 95).astype(np.int8)
    target3_i8 = (np.asarray(cb3_unit, dtype=np.float64) * (float(sp3) / sc3)).astype(np.float64)

    used = np.zeros(4096, dtype=bool)
    perm = np.empty(4096, dtype=np.int32)
    tp4_f = tp4_raw.astype(np.float64)

    for i in range(256):
        diff = tp4_f - target3_i8[i]
        sq = diff * diff
        dist2 = ((sq[:, 0] + sq[:, 1]) + sq[:, 2]) + sq[:, 3]
        dist2[used] = np.inf
        best_k = int(np.argmin(dist2))
        used[best_k] = True
        perm[i] = best_k

    perm[256:] = np.flatnonzero(~used)
    tp_nested_i8 = np.ascontiguousarray(tp4_raw[perm])

    tp_u32 = (tp_nested_i8.astype(np.int32) + int(PACK_BIAS)).astype(np.uint32)
    tp_biased_u32 = np.ascontiguousarray(
        tp_u32[:, 0]
        | (tp_u32[:, 1] << 8)
        | (tp_u32[:, 2] << 16)
        | (tp_u32[:, 3] << 24),
        dtype=np.uint32,
    )
    _NESTED_TP_CACHE[key] = (tp_nested_i8, tp_biased_u32)
    return tp_nested_i8.copy(), tp_biased_u32.copy()


def build_srdt_kernel(arch: str = ARCH, force: bool = False) -> Path:
    """Compile ``kernels/srd_trellis.hip`` into a content-hashed shared library."""
    src = TRELLIS_KERNEL_PATH.read_bytes()
    h = hashlib.sha256(src + arch.encode("utf-8")).hexdigest()[:16]
    out_dir = Path(os.environ.get("SRDT_CACHE_DIR", str(CACHE_DIR)))
    out_dir.mkdir(parents=True, exist_ok=True)
    so_path = out_dir / f"libsrd_trellis_{arch}_{h}.so"
    if so_path.is_file() and not force:
        return so_path
    with _BUILD_LOCK:
        if so_path.is_file() and not force:
            return so_path
        tmp_so = out_dir / f"libsrd_trellis_{arch}_{h}.{os.getpid()}.tmp.so"
        cmd = [
            HIPCC,
            "-O3",
            f"--offload-arch={arch}",
            "-shared",
            "-fPIC",
            str(TRELLIS_KERNEL_PATH),
            "-o",
            str(tmp_so),
        ]
        subprocess.run(cmd, check=True)
        os.replace(tmp_so, so_path)
    return so_path


def load_srdt_lib(arch: str = ARCH) -> ctypes.CDLL:
    """Load and bind the compiled ``srd_trellis.hip`` v3.1 C ABI."""
    so_path = build_srdt_kernel(arch=arch)
    key = str(so_path)
    if key in _LIB_CACHE:
        return _LIB_CACHE[key]
    lib = ctypes.CDLL(key)
    lib.srdt_encode_batch.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
    ]
    lib.srdt_encode_batch.restype = ctypes.c_int

    lib.srdt_launch_gemv_3band_4b.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
    ]
    lib.srdt_launch_gemv_3band_4b.restype = ctypes.c_int

    lib.srdt_launch_wmma_3band_4b.argtypes = [
        ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
    ]
    lib.srdt_launch_wmma_3band_4b.restype = ctypes.c_int

    lib.srdt_launch_unpack_3band_4b.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
    ]
    lib.srdt_launch_unpack_3band_4b.restype = ctypes.c_int

    lib.srdt_launch_gemv_3band_3b.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
    ]
    lib.srdt_launch_gemv_3band_3b.restype = ctypes.c_int

    lib.srdt_launch_wmma_3band_3b.argtypes = [
        ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
    ]
    lib.srdt_launch_wmma_3band_3b.restype = ctypes.c_int

    lib.srdt_launch_unpack_3band_3b.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
    ]
    lib.srdt_launch_unpack_3band_3b.restype = ctypes.c_int

    _LIB_CACHE[key] = lib
    return lib


# ============================================================================
# Pure CPU Bit-Exact Reference Decoders (matches srd_trellis.hip 0-ULP)
# ============================================================================
def _dither6x4_v31_cpu(st_raw: int, lane: int, q: int) -> int:
    lane_salt = (lane * 0x9E3779) & 0xFFFFFF
    u24 = (st_raw ^ lane_salt ^ SRDT_KSALTS[q]) & 0xFFFFFF
    h1 = (u24 * 0x9E3779) & 0xFFFFFFFF
    u2 = (h1 ^ (h1 >> 16)) & 0xFFFFFF
    h2 = (u2 * 0x85EBCD) & 0xFFFFFFFF
    return h2 & 0x3F3F3F3F


def _swar_add_signed_quad_cpu(tp_biased_u32: int, d_u32: int) -> Tuple[int, int, int, int]:
    w = ((tp_biased_u32 + d_u32) & 0xFFFFFFFF) ^ 0x80808080
    out = []
    for j in range(4):
        b = (w >> (8 * j)) & 0xFF
        out.append(b - 256 if (b & 0x80) else b)
    return out[0], out[1], out[2], out[3]


def decode_srdt_reference_cpu(
    mode: int,
    payload: Dict[str, np.ndarray],
    tp_biased_u32: np.ndarray,
    N: int,
    K: int,
) -> np.ndarray:
    """Bit-exact CPU reference decoder for Wave32 32x32 Word-Major v3.1 payloads.

    Args:
        mode: ``3`` (srdt3b, 16b Moore), ``4`` (srdt4b, 16b Moore), or ``5`` (srdt5b, 24b Mealy).
        payload: Word-Major ``[K/32, N, ...]`` numpy arrays matching GPU layout.
        tp_biased_u32: Shared ``[4096]`` (or ``[256]`` prefix for mode=3) uint32 biased table.
        N, K: Matrix dimensions (multiples of 32).

    Returns:
        ``int8[N, K]`` exact reconstructed quantized weights.
    """
    if N % 32 != 0 or K % 32 != 0:
        raise ValueError(f"N={N} and K={K} must be multiples of 32")
    tp_u32 = np.asarray(tp_biased_u32, dtype=np.uint32)
    out = np.empty((N, K), dtype=np.int8)
    n_words = K // 32
    n_rg = N // 32

    for w in range(n_words):
        for rg in range(n_rg):
            r_base = rg * 32
            if mode == 3:
                st_arr = payload["s3_st"][w, r_base : r_base + 32].astype(np.uint32)
                pv_arr = payload["s3_pv"][w, r_base : r_base + 32].astype(np.uint32)
                for lane in range(32):
                    prev_lo = 0 if lane == 0 else int(st_arr[lane - 1])
                    lo = int(st_arr[lane])
                    pair64 = (prev_lo << 32) | lo
                    px, py = int(pv_arr[lane, 0]), int(pv_arr[lane, 1])
                    for q in range(8):
                        st16 = (pair64 >> (28 - 4 * q)) & 0xFFFF
                        p8 = ((px >> (q * 8)) & 0xFF) if q < 4 else ((py >> ((q - 4) * 8)) & 0xFF)
                        d = _dither6x4_v31_cpu(st16, lane, q)
                        out[r_base + lane, w * 32 + q * 4 : w * 32 + q * 4 + 4] = _swar_add_signed_quad_cpu(int(tp_u32[p8]), d)
            elif mode == 4:
                u4_arr = payload["s4_u4"][w, r_base : r_base + 32].astype(np.uint32)
                for lane in range(32):
                    prev_lo = 0 if lane == 0 else int(u4_arr[lane - 1, 0])
                    lo = int(u4_arr[lane, 0])
                    pair64 = (prev_lo << 32) | lo
                    m0, m1, m2 = int(u4_arr[lane, 1]), int(u4_arr[lane, 2]), int(u4_arr[lane, 3])
                    p12s = (
                        m0 & 0xFFF,
                        (m0 >> 12) & 0xFFF,
                        ((m0 >> 24) | (m1 << 8)) & 0xFFF,
                        (m1 >> 4) & 0xFFF,
                        (m1 >> 16) & 0xFFF,
                        ((m1 >> 28) | (m2 << 4)) & 0xFFF,
                        (m2 >> 8) & 0xFFF,
                        (m2 >> 20) & 0xFFF,
                    )
                    for q in range(8):
                        st16 = (pair64 >> (28 - 4 * q)) & 0xFFFF
                        d = _dither6x4_v31_cpu(st16, lane, q)
                        out[r_base + lane, w * 32 + q * 4 : w * 32 + q * 4 + 4] = _swar_add_signed_quad_cpu(int(tp_u32[p12s[q]]), d)
            elif mode == 5:
                st2_arr = payload["s5_st2"][w, r_base : r_base + 32].astype(np.uint32)
                m0_arr = payload["s5_m0"][w, r_base : r_base + 32].astype(np.uint32)
                m12_arr = payload["s5_m12"][w, r_base : r_base + 32].astype(np.uint32)
                for lane in range(32):
                    prev_sy = 0 if lane == 0 else int(st2_arr[lane - 1, 1])
                    sx, sy = int(st2_arr[lane, 0]), int(st2_arr[lane, 1])
                    tri96 = (prev_sy << 64) | (sx << 32) | sy
                    m0 = int(m0_arr[lane])
                    m1, m2 = int(m12_arr[lane, 0]), int(m12_arr[lane, 1])
                    p12s = (
                        m0 & 0xFFF,
                        (m0 >> 12) & 0xFFF,
                        ((m0 >> 24) | (m1 << 8)) & 0xFFF,
                        (m1 >> 4) & 0xFFF,
                        (m1 >> 16) & 0xFFF,
                        ((m1 >> 28) | (m2 << 4)) & 0xFFF,
                        (m2 >> 8) & 0xFFF,
                        (m2 >> 20) & 0xFFF,
                    )
                    for q in range(8):
                        st24 = (tri96 >> (56 - 8 * q)) & 0xFFFFFF
                        d = _dither6x4_v31_cpu(st24, lane, q)
                        out[r_base + lane, w * 32 + q * 4 : w * 32 + q * 4 + 4] = _swar_add_signed_quad_cpu(int(tp_u32[p12s[q]]), d)
            else:
                raise ValueError(f"Unsupported mode={mode}; expected 3, 4, or 5")
    return out


# ============================================================================
# GPU Context & Wave32 32x32 Tile Encoder / 3-Band Pack & Inference
# ============================================================================
@dataclass
class SRDTCodecContext:
    mode: int
    device: torch.device
    k_grid: int
    kb: int
    base_scale: float
    tp_i8: np.ndarray            # [4096, 4] shared nested int8 codebook (mode=3 uses [:256] prefix)
    tp_biased_u32: np.ndarray    # [4096] shared nested biased uint32 codebook
    tp_i8x4_d: torch.Tensor
    tp_biased_d: torch.Tensor    # [4096] int32 GPU buffer shared across mode=3, 4, 5
    grid_d: torch.Tensor
    axis_d: torch.Tensor


def build_srdt_context(
    mode: int,
    device: str | torch.device = "cuda:0",
    *,
    cb4_unit: Optional[np.ndarray] = None,
    cb4_cache_path: Optional[str | Path] = None,
    cb3_unit: Optional[np.ndarray] = None,
    scale: Optional[float] = None,
    sp: Optional[float] = None,
    k_grid: int = 2,
    kb: Optional[int] = None,
) -> SRDTCodecContext:
    """Build GPU LUT & unified nested ``Tp[4096]`` buffers for ``mode = 3, 4, 5``."""
    if mode not in (3, 4, 5):
        raise ValueError(f"Unknown mode={mode}; expected 3, 4, or 5")
    dev = torch.device(device)
    sc4 = SRDT_SHARED_SCALE if scale is None else float(np.float16(scale))
    sp4 = SRDT_SHARED_SP if sp is None else float(sp)
    kb_eff = (16 if mode == 5 else 1) if kb is None else int(kb)

    with torch.cuda.device(dev):
        if cb4_unit is None:
            cpath = cb4_cache_path
            if cpath is None and DEFAULT_CB4_UNIT_PATH.is_file():
                cpath = DEFAULT_CB4_UNIT_PATH
            if cpath is not None and Path(cpath).is_file():
                cb4_unit = np.load(str(cpath))
            else:
                cb4_unit, _ = load_or_train_codebook(cpath, sc4, sp4, device=dev)
        if cb3_unit is None:
            cb3_unit = load_or_train_codebook_3b_i8("raw0")["cb_unit"]

        tp_nested_i8, tp_biased_u32 = build_nested_shared_tp4096(
            cb4_unit, cb3_unit, scale4=sc4, sp4=sp4, scale3=SRDT_3B_SCALE, sp3=SRDT_3B_SP,
        )
        tp_biased_d = torch.from_numpy(tp_biased_u32.view(np.int32)).to(dev).contiguous()

        if mode == 3:
            tp3_i8 = np.ascontiguousarray(tp_nested_i8[:256])
            tp3_i8x4 = tp3_i8.view(np.uint32).reshape(256).copy()
            grid_np, axis_np = build_srd3b_i8_grid_lut(tp3_i8, k_grid=k_grid)
            return SRDTCodecContext(
                mode=3,
                device=dev,
                k_grid=k_grid,
                kb=kb_eff,
                base_scale=SRDT_3B_SCALE,
                tp_i8=tp_nested_i8,
                tp_biased_u32=tp_biased_u32,
                tp_i8x4_d=torch.from_numpy(tp3_i8x4.view(np.int32)).to(dev).contiguous(),
                tp_biased_d=tp_biased_d,
                grid_d=torch.from_numpy(grid_np.view(np.int32)).to(dev).contiguous(),
                axis_d=torch.from_numpy(axis_np).to(dev).contiguous(),
            )

        lut = build_srd_grid_lut(tp_nested_i8, k_grid=k_grid, device=dev)
        return SRDTCodecContext(
            mode=mode,
            device=dev,
            k_grid=k_grid,
            kb=kb_eff,
            base_scale=sc4,
            tp_i8=tp_nested_i8,
            tp_biased_u32=tp_biased_u32,
            tp_i8x4_d=lut["tp_i8x4"],
            tp_biased_d=tp_biased_d,
            grid_d=lut["grid_lut"],
            axis_d=lut["axis_lut"],
        )


@torch.no_grad()
def encode_srdt_matrix(
    W_unit: torch.Tensor,
    ctx: SRDTCodecContext,
    *,
    lib: Optional[ctypes.CDLL] = None,
    pack_payload: bool = True,
    batch_tiles: Optional[int] = None,
    kb: Optional[int] = None,
    stream: Optional[torch.cuda.Stream] = None,
) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
    """Encode a normalized ``[N, K]`` matrix into Wave32 32x32 SRD-Trellis v3.1 tiles."""
    N, K = int(W_unit.shape[0]), int(W_unit.shape[1])
    if N % 32 != 0 or K % 32 != 0:
        raise ValueError(f"Expected N and K multiples of 32, got ({N}, {K})")
    lib = load_srdt_lib() if lib is None else lib
    dev = ctx.device
    mode = ctx.mode
    kb_eff = ctx.kb if kb is None else int(kb)
    n_rg, n_cb = N // 32, K // 32
    B = n_rg * n_cb
    default_cap = 32 if mode == 5 else 128
    B_chunk = min(B, default_cap if batch_tiles is None else int(batch_tiles))
    n_bp = 65536 if mode == 5 else 4096

    with torch.cuda.device(dev):
        st_ptr = int(stream.cuda_stream) if stream is not None else 0
        W_d = W_unit.to(device=dev, dtype=torch.float32)
        tiles = W_d.view(n_rg, 32, n_cb, 32).permute(0, 2, 1, 3).contiguous().view(B, 256, 4)
        x_q1 = (torch.round(2.0 * tiles).to(torch.int32) + 2 * DITHER_BIAS).contiguous()

        cost0 = torch.empty((B_chunk, 65536), dtype=torch.int32, device=dev)
        cost1 = torch.empty((B_chunk, 65536), dtype=torch.int32, device=dev)
        bp_all = torch.empty((256, B_chunk, n_bp), dtype=torch.uint8, device=dev)
        out_i8x4 = torch.empty((B, 256), dtype=torch.int32, device=dev)

        p0_t = p1_t = None
        if pack_payload:
            if mode == 3:
                p0_t = torch.empty((B, 32), dtype=torch.int32, device=dev)
                p1_t = torch.empty((B, 32, 2), dtype=torch.int32, device=dev)
            elif mode == 4:
                p0_t = torch.empty((B, 32, 4), dtype=torch.int32, device=dev)
            else:
                p0_t = torch.empty((B, 32, 2), dtype=torch.int32, device=dev)
                p1_t = torch.empty((B, 32, 3), dtype=torch.int32, device=dev)

        for b0 in range(0, B, B_chunk):
            b1 = min(B, b0 + B_chunk)
            bc = b1 - b0
            rc = lib.srdt_encode_batch(
                mode,
                ctx.k_grid,
                kb_eff,
                x_q1[b0:b1].data_ptr(),
                ctx.grid_d.data_ptr(),
                ctx.axis_d.data_ptr(),
                ctx.tp_i8x4_d.data_ptr(),
                ctx.tp_biased_d.data_ptr(),
                cost0.data_ptr(),
                cost1.data_ptr(),
                bp_all.data_ptr(),
                out_i8x4[b0:b1].data_ptr(),
                p0_t[b0:b1].data_ptr() if p0_t is not None else 0,
                p1_t[b0:b1].data_ptr() if p1_t is not None else 0,
                bc,
                256,
                st_ptr,
            )
            if rc != 0:
                raise RuntimeError(f"srdt_encode_batch(mode={mode}, kb={kb_eff}) failed with rc={rc}")

        W_i8 = out_i8x4.view(torch.int8).view(n_rg, n_cb, 32, 32).permute(0, 2, 1, 3).contiguous().view(N, K)
        if not pack_payload:
            return W_i8, None

        if mode == 3:
            assert p0_t is not None and p1_t is not None
            s3_st = p0_t.view(n_rg, n_cb, 32).permute(1, 0, 2).contiguous().view(n_cb, N)
            s3_pv = p1_t.view(n_rg, n_cb, 32, 2).permute(1, 0, 2, 3).contiguous().view(n_cb, N, 2)
            return W_i8, {"s3_st": s3_st, "s3_pv": s3_pv}
        if mode == 4:
            assert p0_t is not None
            s4_u4 = p0_t.view(n_rg, n_cb, 32, 4).permute(1, 0, 2, 3).contiguous().view(n_cb, N, 4)
            return W_i8, {"s4_u4": s4_u4}
        assert p0_t is not None and p1_t is not None
        s5_st2 = p0_t.view(n_rg, n_cb, 32, 2).permute(1, 0, 2, 3).contiguous().view(n_cb, N, 2)
        p3_wm = p1_t.view(n_rg, n_cb, 32, 3).permute(1, 0, 2, 3).contiguous().view(n_cb, N, 3)
        return W_i8, {
            "s5_st2": s5_st2,
            "s5_m0": p3_wm[:, :, 0].contiguous(),
            "s5_m12": p3_wm[:, :, 1:3].contiguous(),
        }


def pack_dense_int8_wm(W_i8: torch.Tensor) -> Dict[str, torch.Tensor]:
    """Pack ``int8[n_dense, K]`` into Word-Major ``den_lo / den_hi`` (``[K/32, n_dense, 4]`` int32)."""
    n_den, K = int(W_i8.shape[0]), int(W_i8.shape[1])
    if n_den == 0:
        dev = W_i8.device
        empty = torch.empty((K // 32, 0, 4), dtype=torch.int32, device=dev)
        return {"den_lo": empty, "den_hi": empty}
    if K % 32 != 0:
        raise ValueError(f"K={K} must be a multiple of 32")
    w_i32 = W_i8.contiguous().view(torch.int32).view(n_den, K // 32, 8).permute(1, 0, 2).contiguous()
    return {
        "den_lo": w_i32[:, :, 0:4].contiguous(),
        "den_hi": w_i32[:, :, 4:8].contiguous(),
    }


@torch.no_grad()
def quantize_matrix_srdt_ldlq(
    W_rot: torch.Tensor,
    L_d: Optional[torch.Tensor],
    ctx: SRDTCodecContext,
    *,
    lib: Optional[ctypes.CDLL] = None,
    pack_payload: bool = False,
    kb: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
    """Quantize ``W_rot[N, K]`` with 32-col Block-LDLQ (or RTN if ``L_d is None``) using Wave32 SRD-Trellis v3.1."""
    dev = ctx.device
    N, K = int(W_rot.shape[0]), int(W_rot.shape[1])
    if N % 32 != 0 or K % 32 != 0:
        raise ValueError(f"Expected N and K multiples of 32, got ({N}, {K})")
    lib = load_srdt_lib() if lib is None else lib
    kb_eff = ctx.kb if kb is None else int(kb)
    K32 = K // 32
    n_rg = N // 32

    with torch.cuda.device(dev):
        W_loc = W_rot.to(device=dev, dtype=torch.float32)
        L_loc = L_d.to(device=dev, dtype=torch.float32) if L_d is not None else None
        w_rms = torch.sqrt(sum64_rows(W_loc.to(torch.float64) ** 2) / float(K)).to(device=dev, dtype=torch.float32).clamp_min(1e-8)
        w_amax = W_loc.abs().amax(dim=1)
        row_scales = torch.maximum(w_rms * ctx.base_scale, w_amax / 126.0).clamp_min(1e-7).to(torch.float16).to(torch.float32)

        if L_loc is None:
            w_i8, pay = encode_srdt_matrix(W_loc / row_scales.unsqueeze(1), ctx, lib=lib, pack_payload=pack_payload, kb=kb_eff)
            return w_i8.float() * row_scales.unsqueeze(1), row_scales, pay

        W_hat = torch.empty_like(W_loc)
        E_raw = torch.zeros_like(W_loc)
        pay_chunks: Optional[Dict[str, list]] = None
        if pack_payload:
            if ctx.mode == 3:
                pay_chunks = {"s3_st": [None] * K32, "s3_pv": [None] * K32}
            elif ctx.mode == 4:
                pay_chunks = {"s4_u4": [None] * K32}
            else:
                pay_chunks = {"s5_st2": [None] * K32, "s5_m0": [None] * K32, "s5_m12": [None] * K32}

        B_chunk = min(n_rg, 32 if ctx.mode == 5 else 128)
        n_bp = 65536 if ctx.mode == 5 else 4096
        cost0 = torch.empty((B_chunk, 65536), dtype=torch.int32, device=dev)
        cost1 = torch.empty((B_chunk, 65536), dtype=torch.int32, device=dev)
        bp_all = torch.empty((256, B_chunk, n_bp), dtype=torch.uint8, device=dev)
        out_i8x4 = torch.empty((n_rg, 256), dtype=torch.int32, device=dev)

        p0_t = p1_t = None
        if pack_payload:
            if ctx.mode == 3:
                p0_t = torch.empty((n_rg, 32), dtype=torch.int32, device=dev)
                p1_t = torch.empty((n_rg, 32, 2), dtype=torch.int32, device=dev)
            elif ctx.mode == 4:
                p0_t = torch.empty((n_rg, 32, 4), dtype=torch.int32, device=dev)
            else:
                p0_t = torch.empty((n_rg, 32, 2), dtype=torch.int32, device=dev)
                p1_t = torch.empty((n_rg, 32, 3), dtype=torch.int32, device=dev)

        for bj in range(K32 - 1, -1, -1):
            c0, c1 = bj * 32, (bj + 1) * 32
            blk = W_loc[:, c0:c1] + E_raw[:, c1:] @ L_loc[c1:, c0:c1] if bj < K32 - 1 else W_loc[:, c0:c1]
            x_q1 = (torch.round(2.0 * (blk / row_scales.unsqueeze(1))).to(torch.int32) + 2 * DITHER_BIAS).view(n_rg, 256, 4).contiguous()
            for b0 in range(0, n_rg, B_chunk):
                b1 = min(n_rg, b0 + B_chunk)
                rc = lib.srdt_encode_batch(
                    ctx.mode, ctx.k_grid, kb_eff,
                    x_q1[b0:b1].data_ptr(), ctx.grid_d.data_ptr(), ctx.axis_d.data_ptr(),
                    ctx.tp_i8x4_d.data_ptr(), ctx.tp_biased_d.data_ptr(),
                    cost0.data_ptr(), cost1.data_ptr(), bp_all.data_ptr(),
                    out_i8x4[b0:b1].data_ptr(),
                    p0_t[b0:b1].data_ptr() if p0_t is not None else 0,
                    p1_t[b0:b1].data_ptr() if p1_t is not None else 0,
                    b1 - b0, 256, 0,
                )
                if rc != 0:
                    raise RuntimeError(f"srdt_encode_batch failed rc={rc}")
            q_i8 = out_i8x4.view(torch.int8).view(N, 32)
            q_blk = q_i8.float() * row_scales.unsqueeze(1)
            W_hat[:, c0:c1] = q_blk
            E_raw[:, c0:c1] = W_loc[:, c0:c1] - q_blk
            if pack_payload and pay_chunks is not None:
                if ctx.mode == 3:
                    assert p0_t is not None and p1_t is not None
                    pay_chunks["s3_st"][bj] = p0_t.reshape(N).clone()
                    pay_chunks["s3_pv"][bj] = p1_t.reshape(N, 2).clone()
                elif ctx.mode == 4:
                    assert p0_t is not None
                    pay_chunks["s4_u4"][bj] = p0_t.reshape(N, 4).clone()
                else:
                    assert p0_t is not None and p1_t is not None
                    pay_chunks["s5_st2"][bj] = p0_t.reshape(N, 2).clone()
                    p3 = p1_t.reshape(N, 3)
                    pay_chunks["s5_m0"][bj] = p3[:, 0].clone()
                    pay_chunks["s5_m12"][bj] = p3[:, 1:3].clone()

        if not pack_payload or pay_chunks is None:
            return W_hat, row_scales, None
        pay_wm = {k: torch.stack(v, dim=0).contiguous() for k, v in pay_chunks.items()}
        return W_hat, row_scales, pay_wm


@torch.no_grad()
def srdt_3band_matmul_i8(
    A_i8: torch.Tensor,
    family: str,
    payload: Dict[str, torch.Tensor],
    band_sizes: Tuple[int, int, int],
    tp4_biased_d: torch.Tensor,
    *,
    tp3_biased_d: Optional[torch.Tensor] = None,  # unused in v3.1 (single shared tp4_biased_d)
    row_sum_a_d: Optional[torch.Tensor] = None,
    split_k: int = 1,
    scratch_i8x4: Optional[torch.Tensor] = None,
    lib: Optional[ctypes.CDLL] = None,
    force_route: Optional[str] = None,
) -> torch.Tensor:
    """Exact integer ``C_i32[M, N] = A_i8[M, K] @ W_3band_i8[N, K]^T`` via optimal RDNA 4 v3.1 route."""
    del tp3_biased_d
    lib = load_srdt_lib() if lib is None else lib
    if A_i8.ndim == 1:
        A_i8 = A_i8.unsqueeze(0)
    M, K = int(A_i8.shape[0]), int(A_i8.shape[1])
    n0, n1, n2 = band_sizes
    N = n0 + n1 + n2
    dev = A_i8.device
    A_c = A_i8.contiguous()

    def _ptr(key: str) -> int:
        t = payload.get(key)
        return int(t.data_ptr()) if (t is not None and t.numel() > 0) else 0

    route = force_route
    if route is None:
        if M == 1:
            route = "gemv"
        elif family == "4b" and 128 <= M <= 256:
            route = "wmma128"
        elif M <= 256:
            route = "wmma"
        else:
            route = "2step"

    if route == "gemv":
        assert M == 1, "gemv route requires M == 1"
        sc = torch.ones((N,), dtype=torch.float32, device=dev)
        y = torch.empty((N,), dtype=torch.float32, device=dev)
        sk = max(1, int(split_k))
        if family == "4b":
            rc = lib.srdt_launch_gemv_3band_4b(
                _ptr("den_lo"), _ptr("den_hi"),
                _ptr("s5_st2"), _ptr("s5_m0"), _ptr("s5_m12"),
                _ptr("s4_u4"), tp4_biased_d.data_ptr(), sc.data_ptr(),
                A_c.view(torch.int32).data_ptr(), y.data_ptr(),
                n0, n1, n2, K, sk, 0,
            )
        else:
            rc = lib.srdt_launch_gemv_3band_3b(
                _ptr("den_lo"), _ptr("den_hi"),
                _ptr("s4_u4"), _ptr("s3_st"), _ptr("s3_pv"),
                tp4_biased_d.data_ptr(), sc.data_ptr(),
                A_c.view(torch.int32).data_ptr(), y.data_ptr(),
                n0, n1, n2, K, sk, 0,
            )
        if rc != 0:
            raise RuntimeError(f"srdt gemv failed rc={rc}")
        return torch.round(y).to(torch.int32).unsqueeze(0)

    if route in ("wmma", "wmma128"):
        C_i32 = torch.empty((M, N), dtype=torch.int32, device=dev)
        rsum_ptr = int(row_sum_a_d.contiguous().data_ptr()) if row_sum_a_d is not None else 0
        if family == "4b":
            variant = 128 if route == "wmma128" else (1 if M <= 16 else (2 if M <= 64 else 4))
            rc = lib.srdt_launch_wmma_3band_4b(
                variant, A_c.data_ptr(), rsum_ptr,
                _ptr("den_lo"), _ptr("den_hi"),
                _ptr("s5_st2"), _ptr("s5_m0"), _ptr("s5_m12"),
                _ptr("s4_u4"), tp4_biased_d.data_ptr(), C_i32.data_ptr(),
                M, n0, n1, n2, K, 0,
            )
        else:
            mt = 1 if M <= 16 else (2 if M <= 64 else 4)
            rc = lib.srdt_launch_wmma_3band_3b(
                mt, A_c.data_ptr(), rsum_ptr,
                _ptr("den_lo"), _ptr("den_hi"),
                _ptr("s4_u4"), _ptr("s3_st"), _ptr("s3_pv"),
                tp4_biased_d.data_ptr(), C_i32.data_ptr(),
                M, n0, n1, n2, K, 0,
            )
        if rc != 0:
            raise RuntimeError(f"srdt wmma failed rc={rc}")
        return C_i32

    # 2-Step Unpack (SIGNED_OUT=true) + torch._int_mm
    buf = scratch_i8x4 if scratch_i8x4 is not None else torch.empty((N, K // 4), dtype=torch.int32, device=dev)
    if family == "4b":
        rc = lib.srdt_launch_unpack_3band_4b(
            _ptr("den_lo"), _ptr("den_hi"),
            _ptr("s5_st2"), _ptr("s5_m0"), _ptr("s5_m12"),
            _ptr("s4_u4"), tp4_biased_d.data_ptr(), buf.data_ptr(),
            n0, n1, n2, K, 0,
        )
    else:
        rc = lib.srdt_launch_unpack_3band_3b(
            _ptr("den_lo"), _ptr("den_hi"),
            _ptr("s4_u4"), _ptr("s3_st"), _ptr("s3_pv"),
            tp4_biased_d.data_ptr(), buf.data_ptr(),
            n0, n1, n2, K, 0,
        )
    if rc != 0:
        raise RuntimeError(f"srdt unpack failed rc={rc}")
    W_rm_i8 = buf.view(torch.int8).view(N, K)
    return torch._int_mm(A_c, W_rm_i8.t())
