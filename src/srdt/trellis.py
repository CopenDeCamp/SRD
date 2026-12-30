"""SRD-Trellis SWAR (v=16) unified codec, 3-band 1-launch RDNA 4 kernels, and CPU reference.

Architecture summary
--------------------
* Tile size: ``32`` rows x ``32`` cols = ``1,024`` weights (``256`` quads) per independent
  continuous ``v=16`` trellis (matches RDNA 4 Wave32, 32-col Block-LDLQ, ``had_n=32``
  N-band alignment, and arbitrary TP ``K_shard`` multiples of 32 such as ``K_shard=320``).
* Shared codebook: ``srdt4b`` and ``srdt5b-A`` share the exact same 16 KiB ``Tp[4096]``
  codebook quantized at ``(SRDT_SHARED_SCALE=0.0320, SRDT_SHARED_SP=0.96)`` (0 B extra LDS).
  ``srdt3b`` uses ``Tp_3b[256]`` (1 KiB LDS).
* One single Word-Major ``[K/32, N]`` weight layout serves all three inference paths:
  - ``M == 1``     : 1-launch 3-band Wave32 Decode GEMV (``v_dot4_i32_iu8``)
  - ``1 < M <= 256``: 1-launch 3-band 1-step fused ``iu8`` WMMA (zero scratch)
  - ``M > 256``    : 1-launch 3-band Unpack -> Row-Major INT8 + ``torch._int_mm`` W8A8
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
    build_srd_grid_lut,
    load_or_train_codebook,
    pack_biased_tp_u32,
    quantize_codebook,
)
from .numeric import sum64_rows
from .srd3b_i8 import (
    build_srd3b_i8_grid_lut,
    load_or_train_codebook_3b_i8,
)

PKG_ROOT = Path(__file__).resolve().parent
TRELLIS_KERNEL_PATH = PKG_ROOT / "kernels" / "srd_trellis.hip"

# Optimal large-sample (131k N(0,1)) shared Tp[4096] parameters for BOTH srdt4b & srdt5b-A.
SRDT_SHARED_SCALE: float = float(np.float16(0.0320))
SRDT_SHARED_SP: float = 0.96

_LIB_CACHE: Dict[str, ctypes.CDLL] = {}
_BUILD_LOCK = threading.Lock()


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
    """Load and bind the compiled ``srd_trellis.hip`` C ABI."""
    so_path = build_srdt_kernel(arch=arch)
    key = str(so_path)
    if key in _LIB_CACHE:
        return _LIB_CACHE[key]
    lib = ctypes.CDLL(key)
    lib.srdt_encode_batch.argtypes = [
        ctypes.c_int, ctypes.c_int,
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
        ctypes.c_int, ctypes.c_void_p,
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
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
    ]
    lib.srdt_launch_gemv_3band_3b.restype = ctypes.c_int

    lib.srdt_launch_wmma_3band_3b.argtypes = [
        ctypes.c_int, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
    ]
    lib.srdt_launch_wmma_3band_3b.restype = ctypes.c_int

    lib.srdt_launch_unpack_3band_3b.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
    ]
    lib.srdt_launch_unpack_3band_3b.restype = ctypes.c_int

    _LIB_CACHE[key] = lib
    return lib


# ============================================================================
# Pure CPU Bit-Exact Reference Decoders (matches srd_trellis.hip 0-ULP)
# ============================================================================
def _hash24_cpu(state: int, pos_salt: int) -> int:
    h = (state ^ pos_salt) & 0xFFFFFF
    h = (((h ^ (h >> 12)) & 0xFFFFFF) * 0x9E3779) & 0xFFFFFF
    h = (((h ^ (h >> 11)) & 0xFFFFFF) * 0x85EBCD) & 0xFFFFFF
    return h


def _swar_decode_quad_cpu(tp_biased_u32: int, h: int) -> Tuple[int, int, int, int]:
    d = (
        (h & 0x3F)
        | (((h >> 6) & 0x3F) << 8)
        | (((h >> 12) & 0x3F) << 16)
        | (((h >> 18) & 0x3F) << 24)
    )
    w = ((tp_biased_u32 + d) & 0xFFFFFFFF) ^ 0x80808080
    out = []
    for i in range(4):
        b = (w >> (8 * i)) & 0xFF
        out.append(b - 256 if b >= 128 else b)
    return out[0], out[1], out[2], out[3]


def decode_srdt_reference_cpu(
    mode: int,
    payload: Dict[str, np.ndarray],
    tp_biased_u32: np.ndarray,
    N: int,
    K: int,
) -> np.ndarray:
    """Bit-exact CPU reference decoder for Wave32 32x32 Word-Major payloads.

    Args:
        mode: ``3`` (srdt3b), ``4`` (srdt4b), or ``5`` (srdt5b-A).
        payload: Word-Major ``[K/32, N, ...]`` numpy arrays matching GPU layout.
        tp_biased_u32: ``[256]`` (mode=3) or ``[4096]`` (mode=4/5) uint32 biased table.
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
                    hi = 0 if lane == 0 else int(st_arr[lane - 1])
                    lo = int(st_arr[lane])
                    px, py = int(pv_arr[lane, 0]), int(pv_arr[lane, 1])
                    pos = (((lane << 3) + 1) * 0x85EBCD) & 0xFFFFFF
                    for q in range(8):
                        hi = ((hi << 4) | (lo >> 28)) & 0xFFFFFFFF
                        lo = (lo << 4) & 0xFFFFFFFF
                        p8 = ((px >> (q * 8)) & 0xFF) if q < 4 else ((py >> ((q - 4) * 8)) & 0xFF)
                        h = _hash24_cpu(hi & 0xFFFF, pos)
                        pos = (pos + 0x85EBCD) & 0xFFFFFF
                        out[r_base + lane, w * 32 + q * 4 : w * 32 + q * 4 + 4] = _swar_decode_quad_cpu(int(tp_u32[p8]), h)
            elif mode == 4:
                u4_arr = payload["s4_u4"][w, r_base : r_base + 32].astype(np.uint32)
                for lane in range(32):
                    hi = 0 if lane == 0 else int(u4_arr[lane - 1, 0])
                    lo = int(u4_arr[lane, 0])
                    m0, m1, m2 = int(u4_arr[lane, 1]), int(u4_arr[lane, 2]), int(u4_arr[lane, 3])
                    pos = (((lane << 3) + 1) * 0x85EBCD) & 0xFFFFFF
                    p12s = [
                        m0 & 0xFFF,
                        (m0 >> 12) & 0xFFF,
                        ((m0 >> 24) | (m1 << 8)) & 0xFFF,
                        (m1 >> 4) & 0xFFF,
                        (m1 >> 16) & 0xFFF,
                        ((m1 >> 28) | (m2 << 4)) & 0xFFF,
                        (m2 >> 8) & 0xFFF,
                        (m2 >> 20) & 0xFFF,
                    ]
                    for q in range(8):
                        hi = ((hi << 4) | (lo >> 28)) & 0xFFFFFFFF
                        lo = (lo << 4) & 0xFFFFFFFF
                        h = _hash24_cpu(hi & 0xFFFF, pos)
                        pos = (pos + 0x85EBCD) & 0xFFFFFF
                        out[r_base + lane, w * 32 + q * 4 : w * 32 + q * 4 + 4] = _swar_decode_quad_cpu(int(tp_u32[p12s[q]]), h)
            elif mode == 5:
                st2_arr = payload["s5_st2"][w, r_base : r_base + 32].astype(np.uint32)
                m0_arr = payload["s5_m0"][w, r_base : r_base + 32].astype(np.uint32)
                m12_arr = payload["s5_m12"][w, r_base : r_base + 32].astype(np.uint32)
                for lane in range(32):
                    prev_u7 = 0 if lane == 0 else (int(st2_arr[lane - 1, 1]) & 0xFF)
                    sx, sy = int(st2_arr[lane, 0]), int(st2_arr[lane, 1])
                    m0 = int(m0_arr[lane])
                    m1, m2 = int(m12_arr[lane, 0]), int(m12_arr[lane, 1])
                    sts = [
                        ((prev_u7 << 8) | (sx >> 24)) & 0xFFFF,
                        (sx >> 16) & 0xFFFF,
                        (sx >> 8) & 0xFFFF,
                        sx & 0xFFFF,
                        (((sx & 0xFF) << 8) | (sy >> 24)) & 0xFFFF,
                        (sy >> 16) & 0xFFFF,
                        (sy >> 8) & 0xFFFF,
                        sy & 0xFFFF,
                    ]
                    p12s = [
                        m0 & 0xFFF,
                        (m0 >> 12) & 0xFFF,
                        ((m0 >> 24) | (m1 << 8)) & 0xFFF,
                        (m1 >> 4) & 0xFFF,
                        (m1 >> 16) & 0xFFF,
                        ((m1 >> 28) | (m2 << 4)) & 0xFFF,
                        (m2 >> 8) & 0xFFF,
                        (m2 >> 20) & 0xFFF,
                    ]
                    pos = (((lane << 3) + 1) * 0x85EBCD) & 0xFFFFFF
                    for q in range(8):
                        h = _hash24_cpu(sts[q], pos)
                        pos = (pos + 0x85EBCD) & 0xFFFFFF
                        out[r_base + lane, w * 32 + q * 4 : w * 32 + q * 4 + 4] = _swar_decode_quad_cpu(int(tp_u32[p12s[q]]), h)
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
    base_scale: float
    tp_i8: np.ndarray
    tp_biased_u32: np.ndarray
    tp_i8x4_d: torch.Tensor
    tp_biased_d: torch.Tensor
    grid_d: torch.Tensor
    axis_d: torch.Tensor


def build_srdt_context(
    mode: int,
    device: str | torch.device = "cuda:0",
    *,
    cb4_unit: Optional[np.ndarray] = None,
    cb4_cache_path: Optional[str | Path] = None,
    scale: Optional[float] = None,
    sp: Optional[float] = None,
    k_grid: int = 2,
) -> SRDTCodecContext:
    """Build GPU LUT & codebook buffers for ``srdt3b`` (mode=3), ``srdt4b`` (4), or ``srdt5b-A`` (5)."""
    dev = torch.device(device)
    with torch.cuda.device(dev):
        if mode == 3:
            cb3 = load_or_train_codebook_3b_i8("raw0")
            tp_i8 = cb3["tp_i8"]
            tp_biased = cb3["tp_biased_u32"]
            tp_i8x4 = np.ascontiguousarray(tp_i8).view(np.uint32).reshape(256).copy()
            grid_np, axis_np = build_srd3b_i8_grid_lut(tp_i8, k_grid=k_grid)
            return SRDTCodecContext(
                mode=3,
                device=dev,
                k_grid=k_grid,
                base_scale=float(cb3["scale_fp16"]),
                tp_i8=tp_i8,
                tp_biased_u32=tp_biased,
                tp_i8x4_d=torch.from_numpy(tp_i8x4.view(np.int32)).to(dev).contiguous(),
                tp_biased_d=torch.from_numpy(tp_biased.view(np.int32)).to(dev).contiguous(),
                grid_d=torch.from_numpy(grid_np.view(np.int32)).to(dev).contiguous(),
                axis_d=torch.from_numpy(axis_np).to(dev).contiguous(),
            )
        if mode not in (4, 5):
            raise ValueError(f"Unknown mode={mode}; expected 3, 4, or 5")
        sc = SRDT_SHARED_SCALE if scale is None else float(np.float16(scale))
        sp_v = SRDT_SHARED_SP if sp is None else float(sp)
        if cb4_unit is None:
            cb4_unit, tp_i8 = load_or_train_codebook(cb4_cache_path, sc, sp_v, device=dev)
        else:
            tp_i8 = quantize_codebook(cb4_unit, sc, sp_v)
        tp_biased = pack_biased_tp_u32(tp_i8)
        lut = build_srd_grid_lut(tp_i8, k_grid=k_grid, device=dev)
        return SRDTCodecContext(
            mode=mode,
            device=dev,
            k_grid=k_grid,
            base_scale=sc,
            tp_i8=tp_i8,
            tp_biased_u32=tp_biased,
            tp_i8x4_d=lut["tp_i8x4"],
            tp_biased_d=torch.from_numpy(tp_biased.view(np.int32)).to(dev).contiguous(),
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
    batch_tiles: int = 64,
    stream: Optional[torch.cuda.Stream] = None,
) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
    """Encode a normalized ``[N, K]`` matrix into Wave32 32x32 SRD-Trellis tiles.

    Args:
        W_unit: ``[N, K]`` FP32 tensor already divided by per-row ``scale`` (int8 units).
        ctx: ``SRDTCodecContext`` for mode 3, 4, or 5.
        pack_payload: If True, also return Word-Major ``[K/32, N, ...]`` packed GPU tensors.

    Returns:
        ``(W_i8, payload_wm)`` where ``W_i8`` is exact ``int8[N, K]``.
    """
    N, K = int(W_unit.shape[0]), int(W_unit.shape[1])
    if N % 32 != 0 or K % 32 != 0:
        raise ValueError(f"Expected N and K multiples of 32, got ({N}, {K})")
    lib = load_srdt_lib() if lib is None else lib
    dev = ctx.device
    mode = ctx.mode
    n_rg, n_cb = N // 32, K // 32
    B = n_rg * n_cb
    B_chunk = min(B, batch_tiles)
    n_mid = 256 if mode == 5 else 4096

    with torch.cuda.device(dev):
        st_ptr = int(stream.cuda_stream) if stream is not None else 0
        W_d = W_unit.to(device=dev, dtype=torch.float32)
        tiles = W_d.view(n_rg, 32, n_cb, 32).permute(0, 2, 1, 3).contiguous().view(B, 256, 4)
        x_q1 = (torch.round(2.0 * tiles).to(torch.int32) + 2 * DITHER_BIAS).contiguous()

        cost0 = torch.empty((B_chunk, 65536), dtype=torch.int32, device=dev)
        cost1 = torch.empty((B_chunk, 65536), dtype=torch.int32, device=dev)
        bp_all = torch.empty((256, B_chunk, n_mid), dtype=torch.uint8, device=dev)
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
                raise RuntimeError(f"srdt_encode_batch(mode={mode}) failed with rc={rc}")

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
) -> Tuple[torch.Tensor, torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
    """Quantize ``W_rot[N, K]`` with 32-col Block-LDLQ (or RTN if ``L_d is None``) using Wave32 SRD-Trellis.

    Returns:
        ``(W_hat_f32, row_scales_f32, payload_wm_or_None)``.
    """
    dev = ctx.device
    N, K = int(W_rot.shape[0]), int(W_rot.shape[1])
    if N % 32 != 0 or K % 32 != 0:
        raise ValueError(f"Expected N and K multiples of 32, got ({N}, {K})")
    lib = load_srdt_lib() if lib is None else lib
    K32 = K // 32
    n_rg = N // 32

    with torch.cuda.device(dev):
        W_loc = W_rot.to(device=dev, dtype=torch.float32)
        L_loc = L_d.to(device=dev, dtype=torch.float32) if L_d is not None else None
        w_rms = torch.sqrt(sum64_rows(W_loc.to(torch.float64) ** 2) / float(K)).to(device=dev, dtype=torch.float32).clamp_min(1e-8)
        row_scales = (w_rms * ctx.base_scale).clamp_min(1e-7).to(torch.float16).to(torch.float32)

        if L_loc is None:
            w_i8, pay = encode_srdt_matrix(W_loc / row_scales.unsqueeze(1), ctx, lib=lib, pack_payload=pack_payload)
            return w_i8.float() * row_scales.unsqueeze(1), row_scales, pay

        W_hat = torch.empty_like(W_loc)
        E_raw = torch.zeros_like(W_loc)
        W_i8_all = torch.empty((N, K), dtype=torch.int8, device=dev) if pack_payload else None
        pay_chunks: Optional[Dict[str, list]] = None
        if pack_payload:
            if ctx.mode == 3:
                pay_chunks = {"s3_st": [None] * K32, "s3_pv": [None] * K32}
            elif ctx.mode == 4:
                pay_chunks = {"s4_u4": [None] * K32}
            else:
                pay_chunks = {"s5_st2": [None] * K32, "s5_m0": [None] * K32, "s5_m12": [None] * K32}

        B_chunk = min(n_rg, 64)
        n_mid = 256 if ctx.mode == 5 else 4096
        cost0 = torch.empty((B_chunk, 65536), dtype=torch.int32, device=dev)
        cost1 = torch.empty((B_chunk, 65536), dtype=torch.int32, device=dev)
        bp_all = torch.empty((256, B_chunk, n_mid), dtype=torch.uint8, device=dev)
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
                    ctx.mode, ctx.k_grid,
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
                if W_i8_all is not None:
                    W_i8_all[:, c0:c1] = q_i8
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
    tp3_biased_d: Optional[torch.Tensor] = None,
    scratch_i8x4: Optional[torch.Tensor] = None,
    lib: Optional[ctypes.CDLL] = None,
    force_route: Optional[str] = None,
) -> torch.Tensor:
    """Exact integer ``C_i32[M, N] = A_i8[M, K] @ W_3band_i8[N, K]^T`` via optimal RDNA 4 route.

    Args:
        A_i8: ``int8[M, K]`` (or ``int8[K]`` for ``M=1``).
        family: ``"4b"`` (Dense + srdt5b-A + srdt4b) or ``"3b"`` (Dense + srdt4b + srdt3b).
        band_sizes: ``(n_dense, n_mid, n_base)``, each a multiple of 32.
        force_route: Optional override (``"gemv"``, ``"wmma"``, ``"wmma128"``, ``"2step"``).
    """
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
        if family == "4b":
            rc = lib.srdt_launch_gemv_3band_4b(
                _ptr("den_lo"), _ptr("den_hi"),
                _ptr("s5_st2"), _ptr("s5_m0"), _ptr("s5_m12"),
                _ptr("s4_u4"), tp4_biased_d.data_ptr(), sc.data_ptr(),
                A_c.view(torch.int32).data_ptr(), y.data_ptr(),
                n0, n1, n2, K, 1, 0,
            )
        else:
            assert tp3_biased_d is not None
            rc = lib.srdt_launch_gemv_3band_3b(
                _ptr("den_lo"), _ptr("den_hi"),
                _ptr("s4_u4"), _ptr("s3_st"), _ptr("s3_pv"),
                tp4_biased_d.data_ptr(), tp3_biased_d.data_ptr(), sc.data_ptr(),
                A_c.view(torch.int32).data_ptr(), y.data_ptr(),
                n0, n1, n2, K, 1, 0,
            )
        if rc != 0:
            raise RuntimeError(f"srdt gemv failed rc={rc}")
        return torch.round(y).to(torch.int32).unsqueeze(0)

    if route in ("wmma", "wmma128"):
        C_i32 = torch.empty((M, N), dtype=torch.int32, device=dev)
        if family == "4b":
            variant = 128 if route == "wmma128" else (1 if M <= 16 else (2 if M <= 64 else 4))
            rc = lib.srdt_launch_wmma_3band_4b(
                variant, A_c.data_ptr(),
                _ptr("den_lo"), _ptr("den_hi"),
                _ptr("s5_st2"), _ptr("s5_m0"), _ptr("s5_m12"),
                _ptr("s4_u4"), tp4_biased_d.data_ptr(), C_i32.data_ptr(),
                M, n0, n1, n2, K, 0,
            )
        else:
            assert tp3_biased_d is not None
            mt = 1 if M <= 16 else (2 if M <= 64 else 4)
            rc = lib.srdt_launch_wmma_3band_3b(
                mt, A_c.data_ptr(),
                _ptr("den_lo"), _ptr("den_hi"),
                _ptr("s4_u4"), _ptr("s3_st"), _ptr("s3_pv"),
                tp4_biased_d.data_ptr(), tp3_biased_d.data_ptr(), C_i32.data_ptr(),
                M, n0, n1, n2, K, 0,
            )
        if rc != 0:
            raise RuntimeError(f"srdt wmma failed rc={rc}")
        return C_i32

    # 2-Step Unpack + torch._int_mm
    buf = scratch_i8x4 if scratch_i8x4 is not None else torch.empty((N, K // 4), dtype=torch.int32, device=dev)
    if family == "4b":
        rc = lib.srdt_launch_unpack_3band_4b(
            _ptr("den_lo"), _ptr("den_hi"),
            _ptr("s5_st2"), _ptr("s5_m0"), _ptr("s5_m12"),
            _ptr("s4_u4"), tp4_biased_d.data_ptr(), buf.data_ptr(),
            n0, n1, n2, K, 0,
        )
    else:
        assert tp3_biased_d is not None
        rc = lib.srdt_launch_unpack_3band_3b(
            _ptr("den_lo"), _ptr("den_hi"),
            _ptr("s4_u4"), _ptr("s3_st"), _ptr("s3_pv"),
            tp4_biased_d.data_ptr(), tp3_biased_d.data_ptr(), buf.data_ptr(),
            n0, n1, n2, K, 0,
        )
    if rc != 0:
        raise RuntimeError(f"srdt unpack failed rc={rc}")
    W_rm_i8 = buf.view(torch.int8).view(N, K)
    return torch._int_mm(A_c, W_rm_i8.t())
