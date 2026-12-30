"""SRD-3b (3.000 payload bpw -> signed i4 W4A4 WMMA) codec & HIP bridge.

Implements the Tier 1 SRD-3b specification from
``docs/srd_hybrid_w4a4_w8a8_spec.md`` (v2.2):
  * 12 B / 32-weight contiguous iu4 payload (3 x uint32 little-endian)
  * SoA 48 x uint32 (192 B) GPU tiles per 16 x 32 block
  * 256-entry 4D nibble codebook ``T_nibble[256]`` (512 B LDS, center +6.5)
  * per8 2-bit dither ``0x33333333u`` (raw2) + ``^ 0x88888888u`` signed i4 [-8, +7]
  * gfx1201 ``v_wmma_i32_16x16x32_iu4`` fused GEMM (pure INT32 & group K=128 + had_n=32)
"""
from __future__ import annotations

import ctypes
import hashlib
import os
import re
import subprocess
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .banding import BandSpec, NBandPlan, build_n_bands, compute_dense_int8_scales, quantize_dense_int8_block, resolve_n_band_align
from .codec import ARCH, CACHE_DIR, HIPCC
from .ldlq import block_ldl, build_input_hessian
from .metrics import layer_mse, layer_nmse, sqnr_db
from .numeric import mm64, mv64, sum64, sum64_rows
from .rotation import (
    apply_hadamard_left_f64,
    apply_hadamard_right_f64,
    make_sign_vector,
    resolve_hadamard_pair,
    rotate_hessian,
)

PKG_ROOT = Path(__file__).resolve().parent
KERNEL3B_PATH = PKG_ROOT / "kernels" / "srd3b.hip"

SRD3B_BLOCK_WEIGHTS = 32
SRD3B_GROUPS_PER_BLOCK = 8
SRD3B_PAYLOAD_WORDS = 3
SRD3B_PAYLOAD_BYTES = 12
SRD3B_CODEBOOK_SIZE = 256
SRD3B_T_MIN = 0
SRD3B_T_MAX = 12
SRD3B_CENTER_BIAS = 8.0      # u = t + d in [0, 15], i4 = u - 8 in [-8, +7]
SRD3B_T_BIAS = 6.5           # t_signed = t - 6.5 in [-6.5, +5.5]
SRD3B_DITHER_BIAS = 1.5      # d_signed = d - 1.5 in [-1.5, +1.5]
SRD3B_M0 = (0x9E3779, 0x85EBCD)

SRD3B_DEFAULT_SCALE = 0.40
SRD3B_DEFAULT_SP = 0.95

SRD3B_ENCODER_PRESETS: Dict[str, Dict[str, int]] = {
    "quality": {"G_lim": 4096},   # Full exact 2 x 2^22 x 256 search (0.00% gap)
    "balanced": {"G_lim": 2048},  # 2x faster exact search over 2 x 2^21 x 256 (~540k w/s)
}

_LIB3B_CACHE: Dict[str, ctypes.CDLL] = {}
_HIP3B_LOCK = threading.Lock()


def _src3b_hash() -> str:
    return hashlib.sha256(KERNEL3B_PATH.read_bytes()).hexdigest()[:12]


def build_srd3b_kernel(rebuild: bool = False) -> Dict[str, Any]:
    """Compile ``kernels/srd3b.hip`` for ``ARCH`` (default ``gfx1201``)."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    lib_path = CACHE_DIR / f"libsrd3b_{ARCH}_{_src3b_hash()}.so"
    if rebuild or not lib_path.is_file():
        cmd = [
            HIPCC, f"--offload-arch={ARCH}", "-O3", "-fPIC", "-shared",
            str(KERNEL3B_PATH), "-o", str(lib_path),
        ]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
        if r.returncode != 0:
            raise RuntimeError(f"hipcc failed compiling srd3b.hip:\n{r.stderr}\n{r.stdout}")
    return {"available": True, "library": str(lib_path), "arch": ARCH}


def load_srd3b_lib(rebuild: bool = False) -> ctypes.CDLL:
    st = build_srd3b_kernel(rebuild=rebuild)
    key = st["library"]
    if not rebuild and key in _LIB3B_CACHE:
        return _LIB3B_CACHE[key]
    lib = ctypes.CDLL(key)
    P, I = ctypes.c_void_p, ctypes.c_int
    lib.srd3b_decode_launch.restype = I
    lib.srd3b_decode_launch.argtypes = [P, P, P, I, I]
    lib.srd3b_wmma_i32_launch.restype = I
    lib.srd3b_wmma_i32_launch.argtypes = [I, I, P, P, P, P, I, I, I]
    lib.srd3b_wmma_fused_launch.restype = I
    lib.srd3b_wmma_fused_launch.argtypes = [I, I, I, P, P, P, P, P, P, P, P, P, I, I, I]
    lib.srd3b_encode_exact_launch.restype = I
    lib.srd3b_encode_exact_launch.argtypes = [P, P, I, I, P, P, P]
    lib.srd3b_quantize_act_k128_launch.restype = I
    lib.srd3b_quantize_act_k128_launch.argtypes = [
        P, P, P, ctypes.c_float, ctypes.c_float, ctypes.c_float, P, P, P, P, I, I
    ]
    lib.srd3b_quantize_act_k64_launch.restype = I
    lib.srd3b_quantize_act_k64_launch.argtypes = [
        P, P, P, ctypes.c_float, ctypes.c_float, ctypes.c_float, P, P, P, P, I, I
    ]
    _LIB3B_CACHE[key] = lib
    return lib


def inspect_srd3b_kernel_stats() -> Dict[str, Dict[str, int]]:
    """Compile ``srd3b.hip`` to assembly and extract VGPR/SGPR/spill/LDS per kernel."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    asm_path = CACHE_DIR / f"srd3b_{ARCH}_{_src3b_hash()}.s"
    if not asm_path.is_file():
        subprocess.run(
            [HIPCC, f"--offload-arch={ARCH}", "-O3", "--cuda-device-only", "-S",
             str(KERNEL3B_PATH), "-o", str(asm_path)],
            check=True, capture_output=True, text=True, timeout=900,
        )
    asm = asm_path.read_text()
    stats: Dict[str, Dict[str, int]] = {}
    # Parse AMDGPU YAML metadata blocks (.amdhsa_next_free_vgpr etc.)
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


def pack_t_nibble_u16(t_u8: np.ndarray) -> np.ndarray:
    """Pack ``[256, 4]`` nibble codebook (values in ``[0, 12]``) into ``uint16[256]``."""
    arr = np.asarray(t_u8, dtype=np.int32)
    if arr.shape != (SRD3B_CODEBOOK_SIZE, 4):
        raise ValueError(f"Expected ({SRD3B_CODEBOOK_SIZE}, 4), got {arr.shape}")
    if int(arr.min()) < SRD3B_T_MIN or int(arr.max()) > SRD3B_T_MAX:
        raise ValueError(f"T_nibble entries must be in [{SRD3B_T_MIN}, {SRD3B_T_MAX}]")
    u16 = (
        (arr[:, 0] & 0xF)
        | ((arr[:, 1] & 0xF) << 4)
        | ((arr[:, 2] & 0xF) << 8)
        | ((arr[:, 3] & 0xF) << 12)
    ).astype(np.uint16)
    return np.ascontiguousarray(u16)


def unpack_t_nibble_u16(t_u16: np.ndarray) -> np.ndarray:
    """Unpack ``uint16[256]`` into ``int8[256, 4]`` with values in ``[0, 12]``."""
    u = np.asarray(t_u16, dtype=np.uint16).reshape(SRD3B_CODEBOOK_SIZE)
    out = np.empty((SRD3B_CODEBOOK_SIZE, 4), dtype=np.int8)
    for j in range(4):
        out[:, j] = ((u >> (4 * j)) & 0xF).astype(np.int8)
    return out


def pack_srd3b_block(seed_u32: int, priv8: np.ndarray) -> np.ndarray:
    """Pack ``(U: uint32, priv[8]: uint8)`` into contiguous 3 x uint32 (12 B)."""
    u = int(seed_u32) & 0xFFFFFFFF
    p = [int(v) for v in priv8]
    if len(p) != 8:
        raise ValueError("priv8 must have length 8")
    for idx, v in enumerate(p):
        if not (0 <= v < SRD3B_CODEBOOK_SIZE):
            raise ValueError(f"priv[{idx}]={v} out of range [0, {SRD3B_CODEBOOK_SIZE})")
    w0 = u
    w1 = p[0] | (p[1] << 8) | (p[2] << 16) | (p[3] << 24)
    w2 = p[4] | (p[5] << 8) | (p[6] << 16) | (p[7] << 24)
    return np.array([w0, w1, w2], dtype=np.uint32)


def unpack_srd3b_block(words: np.ndarray) -> Tuple[int, np.ndarray]:
    """Unpack 3 x uint32 (12 B) SRD-3b payload into ``(U, priv[8])``."""
    w = np.asarray(words, dtype=np.uint32).reshape(3)
    w0, w1, w2 = int(w[0]), int(w[1]), int(w[2])
    p = np.array([
        w1 & 0xFF, (w1 >> 8) & 0xFF, (w1 >> 16) & 0xFF, (w1 >> 24) & 0xFF,
        w2 & 0xFF, (w2 >> 8) & 0xFF, (w2 >> 16) & 0xFF, (w2 >> 24) & 0xFF,
    ], dtype=np.uint8)
    return w0, p


def srd3b_dither_nibbles_u32(s_half: int, q_pair: int) -> int:
    """Return 8 packed 2-bit dither nibbles (each in ``[0, 3]``) in one uint32."""
    prod = ((int(s_half) & 0xFFFFFF) * SRD3B_M0[q_pair]) & 0xFFFFFFFF
    return (prod >> 2) & 0x33333333


def decode_srd3b_reference(payloads: np.ndarray, t_nibble_u16: np.ndarray) -> np.ndarray:
    """Bit-exact Python reference decoder matching ``kernels/srd3b.hip``.

    Returns ``int8`` array of shape ``(..., 32)`` with signed values in ``[-8, +7]``.
    """
    orig_shape = payloads.shape[:-1]
    arr = np.asarray(payloads, dtype=np.uint32).reshape(-1, 3)
    tp = np.asarray(t_nibble_u16, dtype=np.uint16).reshape(SRD3B_CODEBOOK_SIZE)
    nb = arr.shape[0]
    out = np.empty((nb, 32), dtype=np.int8)
    for b in range(nb):
        u, p = unpack_srd3b_block(arr[b])
        sA = u & 0x3FFFFF
        sB = (u >> 10) & 0x3FFFFF
        for h, s in ((0, sA), (1, sB)):
            base_g = h * 4
            for qp in range(2):
                d_u32 = srd3b_dither_nibbles_u32(s, qp)
                t_u32 = (int(tp[p[base_g + qp * 2 + 1]]) << 16) | int(tp[p[base_g + qp * 2]])
                i4_u32 = ((t_u32 + d_u32) & 0xFFFFFFFF) ^ 0x88888888
                base_k = h * 16 + qp * 8
                for j in range(8):
                    nib = (i4_u32 >> (4 * j)) & 0xF
                    out[b, base_k + j] = nib - 16 if nib >= 8 else nib
    return out.reshape(*orig_shape, 32)


def decode_srd3b_numpy(payloads: np.ndarray, t_nibble_u16: np.ndarray) -> np.ndarray:
    """Vectorized NumPy decoder (bit-identical to ``decode_srd3b_reference``)."""
    orig_shape = payloads.shape[:-1]
    arr = np.asarray(payloads, dtype=np.uint32).reshape(-1, 3)
    nb = arr.shape[0]
    if nb == 0:
        return np.empty((*orig_shape, 32), dtype=np.int8)
    tp = np.asarray(t_nibble_u16, dtype=np.uint16).reshape(SRD3B_CODEBOOK_SIZE).astype(np.uint32)
    w0, w1, w2 = arr[:, 0], arr[:, 1], arr[:, 2]
    sA = (w0 & np.uint32(0x3FFFFF)).astype(np.uint64)
    sB = (w0 >> np.uint32(10)).astype(np.uint64)

    out = np.empty((nb, 32), dtype=np.int8)
    for h, s, wp in ((0, sA, w1), (1, sB, w2)):
        for qp in range(2):
            p_lo = (wp >> np.uint32(16 * qp)) & np.uint32(0xFF)
            p_hi = (wp >> np.uint32(16 * qp + 8)) & np.uint32(0xFF)
            t_u32 = (tp[p_hi] << np.uint32(16)) | tp[p_lo]
            prod = (s * np.uint64(SRD3B_M0[qp])) & np.uint64(0xFFFFFFFF)
            d_u32 = ((prod >> np.uint64(2)) & np.uint64(0x33333333)).astype(np.uint32)
            i4_u32 = (t_u32 + d_u32) ^ np.uint32(0x88888888)
            base_k = h * 16 + qp * 8
            for j in range(8):
                nib = ((i4_u32 >> np.uint32(4 * j)) & np.uint32(0xF)).astype(np.int16)
                out[:, base_k + j] = np.where(nib >= 8, nib - 16, nib).astype(np.int8)
    return out.reshape(*orig_shape, 32)


def decode_srd3b_gpu(payloads_d: Any, t_nibble_d: Any, *, lib: Optional[ctypes.CDLL] = None) -> Any:
    """Bit-exact GPU standalone decoder returning ``int8`` tensor ``(..., 32)``."""
    import torch

    orig_shape = payloads_d.shape[:-1]
    pay = payloads_d.reshape(-1, 3).contiguous()
    nb = int(pay.shape[0])
    dev = pay.device
    if nb == 0:
        return torch.empty((*orig_shape, 32), dtype=torch.int8, device=dev)
    tp = t_nibble_d.to(device=dev, dtype=torch.uint16).contiguous()
    out = torch.empty((nb, 32), dtype=torch.int8, device=dev)
    if lib is None:
        lib = load_srd3b_lib()
    torch.cuda.synchronize(dev)
    with _HIP3B_LOCK:
        with torch.cuda.device(dev):
            rc = lib.srd3b_decode_launch(pay.data_ptr(), tp.data_ptr(), out.data_ptr(), nb, 256)
    if rc != 0:
        raise RuntimeError(f"srd3b_decode_launch failed with HIP error {rc}")
    torch.cuda.synchronize(dev)
    return out.reshape(*orig_shape, 32)


def pack_srd3b_soa_tiles(payload_nk: Any) -> Any:
    """Repack ``[N, K//32, 3]`` into SoA GPU tiles ``[N//16, K//32, 48]`` uint32/int32.

    Each 16 x 32 tile stores ``[w0[0..15], w1[0..15], w2[0..15]]`` (192 B).
    """
    import torch

    if isinstance(payload_nk, torch.Tensor):
        N, K32, C = payload_nk.shape
        if N % 16 != 0 or C != 3:
            raise ValueError(f"Expected [N, K//32, 3] with N%16==0, got {tuple(payload_nk.shape)}")
        # [N//16, 16, K32, 3] -> [N//16, K32, 3, 16] -> [N//16, K32, 48]
        return payload_nk.reshape(N // 16, 16, K32, 3).permute(0, 2, 3, 1).contiguous().reshape(N // 16, K32, 48)
    arr = np.asarray(payload_nk, dtype=np.uint32)
    N, K32, C = arr.shape
    if N % 16 != 0 or C != 3:
        raise ValueError(f"Expected [N, K//32, 3] with N%16==0, got {arr.shape}")
    return np.ascontiguousarray(
        arr.reshape(N // 16, 16, K32, 3).transpose(0, 2, 3, 1).reshape(N // 16, K32, 48)
    )


def pack_i4_activations(a_i8: Any) -> Any:
    """Pack signed INT4 activations ``[M, K]`` (int8 in ``[-8, +7]``) into ``[M, K//8]`` int32."""
    import torch

    if isinstance(a_i8, torch.Tensor):
        M, K = a_i8.shape
        if K % 8 != 0:
            raise ValueError(f"K={K} must be divisible by 8")
        nib = (a_i8.to(torch.int32) & 0xF).reshape(M, K // 8, 8)
        shifts = torch.arange(0, 32, 4, device=a_i8.device, dtype=torch.int32).reshape(1, 1, 8)
        return (nib << shifts).sum(dim=-1, dtype=torch.int32).contiguous()
    arr = np.asarray(a_i8, dtype=np.int8)
    M, K = arr.shape
    if K % 8 != 0:
        raise ValueError(f"K={K} must be divisible by 8")
    nib = (arr.astype(np.uint32) & np.uint32(0xF)).reshape(M, K // 8, 8)
    out = np.zeros((M, K // 8), dtype=np.uint32)
    for j in range(8):
        out |= nib[:, :, j] << np.uint32(4 * j)
    return np.ascontiguousarray(out)


def wmma_gemm_srd3b_i32(
    A_packed: Any,
    W_tiles: Any,
    t_nibble_d: Any,
    *,
    mt: Optional[int] = None,
    nt: int = 2,
    lib: Optional[ctypes.CDLL] = None,
) -> Any:
    """Execute pure INT32 fused ``gfx1201`` ``iu4`` WMMA GEMM: ``C = A_i4 @ B_deq^T``."""
    import torch

    M, K8 = int(A_packed.shape[0]), int(A_packed.shape[1])
    K = K8 * 8
    N16, K32, T48 = (int(v) for v in W_tiles.shape)
    N = N16 * 16
    if T48 != 48 or K32 * 32 != K:
        raise ValueError(f"Incompatible W_tiles {tuple(W_tiles.shape)} for A_packed ({M}, {K8})")
    if M % 16 != 0 or N % (16 * nt) != 0 or K % 32 != 0:
        raise ValueError(f"Invalid shapes M={M}, N={N}, K={K} for nt={nt}")
    if mt is None:
        mt = 4 if (M % 64 == 0) else (2 if (M % 32 == 0) else 1)
    dev = A_packed.device
    A_c = A_packed.contiguous()
    W_c = W_tiles.to(device=dev).contiguous()
    tp_c = t_nibble_d.to(device=dev, dtype=torch.uint16).contiguous()
    C_out = torch.empty((M, N), dtype=torch.int32, device=dev)
    if lib is None:
        lib = load_srd3b_lib()
    torch.cuda.synchronize(dev)
    with _HIP3B_LOCK:
        with torch.cuda.device(dev):
            rc = lib.srd3b_wmma_i32_launch(
                int(mt), int(nt), A_c.data_ptr(), W_c.data_ptr(), tp_c.data_ptr(),
                C_out.data_ptr(), M, N, K,
            )
    if rc != 0:
        raise RuntimeError(f"srd3b_wmma_i32_launch failed with HIP error {rc}")
    torch.cuda.synchronize(dev)
    return C_out


def wmma_gemm_srd3b_fused(
    A_packed: Any,
    scale_A: Any,
    W_tiles: Any,
    t_nibble_d: Any,
    scale_W: Any,
    *,
    group_k128: bool = True,
    group_k: Optional[int] = None,
    had_n32: bool = True,
    sv: Optional[Any] = None,
    mean_bias: Optional[Any] = None,
    row_perm: Optional[Any] = None,
    mt: Optional[int] = None,
    lib: Optional[ctypes.CDLL] = None,
) -> Any:
    """Execute production fused ``SRD-3b`` ``iu4`` WMMA GEMM with §5.3 epilogue.

    Supports per-token (``group_k=0``), ``group_k=64`` (``K % 64 == 0``, e.g.
    ``K_shard = 320`` for 1:1 TP=2 split of ``K = 640``), and ``group_k=128``
    (``K % 128 == 0``, default when ``group_k is None`` and ``group_k128=True``).
    """
    import torch

    M, K8 = int(A_packed.shape[0]), int(A_packed.shape[1])
    K = K8 * 8
    N16, K32, T48 = (int(v) for v in W_tiles.shape)
    N = N16 * 16
    if T48 != 48 or K32 * 32 != K:
        raise ValueError(f"Incompatible W_tiles {tuple(W_tiles.shape)} for A_packed ({M}, {K8})")

    eff_group_k = (128 if group_k128 else 0) if group_k is None else int(group_k)
    if eff_group_k not in (0, 64, 128):
        raise ValueError(f"group_k must be 0, 64, or 128; got {eff_group_k}")
    k_align = eff_group_k if eff_group_k > 0 else 32
    if M % 16 != 0 or N % 32 != 0 or K % k_align != 0:
        raise ValueError(
            f"Fused kernel (group_k={eff_group_k}) requires M%16==0, N%32==0, K%{k_align}==0; got ({M}, {N}, {K})"
        )
    if mt is None:
        mt = 2 if (M % 32 == 0) else 1

    flags = (1 if had_n32 else 0) | (2 if sv is not None else 0) | (4 if mean_bias is not None else 0) | (8 if row_perm is not None else 0)
    if flags not in (0, 1, 7, 15):
        raise ValueError(f"Unsupported epilogue flag combination {flags}; supported: 0, 1, 7, 15")

    dev = A_packed.device
    A_c = A_packed.contiguous()
    sA_c = scale_A.to(device=dev, dtype=torch.float32).contiguous()
    W_c = W_tiles.to(device=dev).contiguous()
    tp_c = t_nibble_d.to(device=dev, dtype=torch.uint16).contiguous()
    sW_c = scale_W.to(device=dev, dtype=torch.float32).contiguous()
    sv_c = sv.to(device=dev, dtype=torch.float32).contiguous() if sv is not None else None
    mb_c = mean_bias.to(device=dev, dtype=torch.float32).contiguous() if mean_bias is not None else None
    pm_c = row_perm.to(device=dev, dtype=torch.int32).contiguous() if row_perm is not None else None
    sv_ptr = sv_c.data_ptr() if sv_c is not None else 0
    mb_ptr = mb_c.data_ptr() if mb_c is not None else 0
    pm_ptr = pm_c.data_ptr() if pm_c is not None else 0
    out = torch.empty((M, N), dtype=torch.float32, device=dev)
    if lib is None:
        lib = load_srd3b_lib()
    torch.cuda.synchronize(dev)
    with _HIP3B_LOCK:
        with torch.cuda.device(dev):
            rc = lib.srd3b_wmma_fused_launch(
                int(mt), int(eff_group_k), int(flags),
                A_c.data_ptr(), sA_c.data_ptr(), W_c.data_ptr(), tp_c.data_ptr(),
                sW_c.data_ptr(), sv_ptr, mb_ptr, pm_ptr, out.data_ptr(),
                M, N, K,
            )
    if rc != 0:
        raise RuntimeError(f"srd3b_wmma_fused_launch failed with HIP error {rc}")
    torch.cuda.synchronize(dev)
    return out


# =========================================================================
# Deterministic 256-entry 4D Nibble Codebook Training & Exact GPU Encoder
# =========================================================================
def train_srd3b_unit_codebook(
    n_samples: int = 1_000_000,
    n_iters: int = 50,
    seed: int = 1103,
    device: str = "cuda:0",
) -> np.ndarray:
    """Train a 256-entry 4D unit-Gaussian codebook deterministically (FP64 bincount)."""
    import torch

    rng = np.random.default_rng(seed)
    X_np = rng.standard_normal((int(n_samples), 4)).astype(np.float32)
    C_np = X_np[:SRD3B_CODEBOOK_SIZE].copy()

    use_gpu = torch.cuda.is_available() and str(device).startswith("cuda")
    if use_gpu:
        dev = torch.device(device)
        X_d = torch.from_numpy(X_np).to(dev)
        chunk = 250_000
        for _ in range(int(n_iters)):
            C_d = torch.from_numpy(C_np).to(dev)
            c_n2 = (C_d * C_d).sum(dim=1)
            labels_parts = []
            for s in range(0, int(n_samples), chunk):
                xb = X_d[s:s + chunk]
                dist = c_n2[None, :] - 2.0 * (xb @ C_d.t())
                labels_parts.append(dist.argmin(dim=1).cpu().numpy())
            labels = np.concatenate(labels_parts, axis=0)
            counts = np.bincount(labels, minlength=SRD3B_CODEBOOK_SIZE).astype(np.float64)
            new_C = np.zeros((SRD3B_CODEBOOK_SIZE, 4), dtype=np.float64)
            for j in range(4):
                new_C[:, j] = np.bincount(
                    labels, weights=X_np[:, j].astype(np.float64), minlength=SRD3B_CODEBOOK_SIZE
                )
            non_empty = counts > 0
            new_C[non_empty] /= counts[non_empty, None]
            new_C[~non_empty] = C_np[~non_empty].astype(np.float64)
            C_np = new_C.astype(np.float32)
    else:
        for _ in range(int(n_iters)):
            c_n2 = (C_np * C_np).sum(axis=1)
            dist = c_n2[None, :] - 2.0 * (X_np @ C_np.T)
            labels = dist.argmin(axis=1)
            counts = np.bincount(labels, minlength=SRD3B_CODEBOOK_SIZE).astype(np.float64)
            new_C = np.zeros((SRD3B_CODEBOOK_SIZE, 4), dtype=np.float64)
            for j in range(4):
                new_C[:, j] = np.bincount(
                    labels, weights=X_np[:, j].astype(np.float64), minlength=SRD3B_CODEBOOK_SIZE
                )
            non_empty = counts > 0
            new_C[non_empty] /= counts[non_empty, None]
            new_C[~non_empty] = C_np[~non_empty].astype(np.float64)
            C_np = new_C.astype(np.float32)

    return np.ascontiguousarray(C_np, dtype=np.float32)


def quantize_srd3b_codebook(
    cb_unit: np.ndarray,
    scale: float = SRD3B_DEFAULT_SCALE,
    sp: float = SRD3B_DEFAULT_SP,
) -> Tuple[np.ndarray, np.ndarray]:
    """Quantize unit 4D centroids ``[256, 4]`` to ``t_u8 in [0, 12]`` (center +6.5) and ``uint16[256]``."""
    t_u8 = np.clip(
        np.rint(np.asarray(cb_unit, dtype=np.float64) * (float(sp) / float(scale)) + SRD3B_T_BIAS),
        SRD3B_T_MIN,
        SRD3B_T_MAX,
    ).astype(np.int32)
    return t_u8.astype(np.uint8), pack_t_nibble_u16(t_u8)


def encode_srd3b_exact(
    X_blocks: Any,
    t_nibble_u16: Any,
    scale: float | np.ndarray | Any = SRD3B_DEFAULT_SCALE,
    *,
    preset: str = "quality",
    G_lim: Optional[int] = None,
    col_weights_32: Optional[Any] = None,
    batch_blocks: int = 4096,
    device: str | Any = "cuda:0",
    return_device: bool = False,
    lib: Optional[ctypes.CDLL] = None,
) -> Tuple[Any, Any]:
    """Exact deterministic GPU encoder for SRD-3b (0.00% approximation loss over G_lim x 1024).

    Parameters
    ----------
    X_blocks:
        ``[B, 32]`` float32 weights (CPU numpy/torch or GPU torch).
    t_nibble_u16:
        ``[256]`` ``uint16`` packed nibble codebook.
    scale:
        Scalar float or per-block ``[B, 1]`` / ``[B]`` positive scale.
    preset:
        ``"quality"`` (``G_lim=4096``, full exact ``2 x 2^22``),
        ``"balanced"`` (``G_lim=1024``), or ``"fast"`` (``G_lim=256``).
    col_weights_32:
        Optional ``[32]`` positive FP32 diagonal Hessian weights for LDLQ.
    """
    import torch

    if G_lim is None:
        if preset not in SRD3B_ENCODER_PRESETS:
            raise ValueError(f"Unknown SRD-3b preset={preset!r}; expected {list(SRD3B_ENCODER_PRESETS)}")
        G_lim = int(SRD3B_ENCODER_PRESETS[preset]["G_lim"])
    if not (1 <= int(G_lim) <= 4096):
        raise ValueError(f"G_lim must be in [1, 4096], got {G_lim}")

    dev = torch.device(device)
    if isinstance(X_blocks, torch.Tensor):
        X_t = X_blocks.detach().to(device=dev, dtype=torch.float32).reshape(-1, 32)
    else:
        X_t = torch.from_numpy(np.ascontiguousarray(X_blocks, dtype=np.float32).reshape(-1, 32)).to(dev)
    B = int(X_t.shape[0])
    if B == 0:
        if return_device:
            return (
                torch.empty((0, 3), dtype=torch.int32, device=dev),
                torch.empty((0,), dtype=torch.float32, device=dev),
            )
        return np.zeros((0, 3), dtype=np.uint32), np.zeros((0,), dtype=np.float32)

    if isinstance(scale, (float, int, np.floating, np.integer)):
        X_scaled = (X_t / float(scale)).contiguous()
    else:
        if isinstance(scale, torch.Tensor):
            sc_t = scale.detach().to(device=dev, dtype=torch.float32).reshape(B, 1)
        else:
            sc_t = torch.from_numpy(np.ascontiguousarray(scale, dtype=np.float32).reshape(B, 1)).to(dev)
        X_scaled = (X_t / sc_t.clamp_min(1e-8)).contiguous()

    if isinstance(t_nibble_u16, torch.Tensor):
        tp_d = t_nibble_u16.detach().to(device=dev, dtype=torch.uint16).contiguous()
    else:
        tp_d = torch.from_numpy(np.ascontiguousarray(t_nibble_u16, dtype=np.uint16)).to(dev)

    cw_ptr = 0
    cw_d = None
    if col_weights_32 is not None:
        if isinstance(col_weights_32, torch.Tensor):
            cw_d = col_weights_32.detach().to(device=dev, dtype=torch.float32).reshape(32).contiguous()
        else:
            cw_d = torch.from_numpy(np.ascontiguousarray(col_weights_32, dtype=np.float32).reshape(32)).to(dev)
        cw_ptr = cw_d.data_ptr()

    out_pay_d = torch.empty((B, 3), dtype=torch.int32, device=dev)
    out_err_d = torch.empty((B,), dtype=torch.float32, device=dev)
    if lib is None:
        lib = load_srd3b_lib()

    chunk = max(1, int(batch_blocks))
    for b0 in range(0, B, chunk):
        b1 = min(B, b0 + chunk)
        nb = b1 - b0
        xb = X_scaled[b0:b1].contiguous()
        torch.cuda.synchronize(dev)
        with _HIP3B_LOCK:
            with torch.cuda.device(dev):
                rc = lib.srd3b_encode_exact_launch(
                    xb.data_ptr(), tp_d.data_ptr(), int(nb), int(G_lim),
                    out_pay_d[b0:b1].data_ptr(), out_err_d[b0:b1].data_ptr(), cw_ptr,
                )
        if rc != 0:
            raise RuntimeError(f"srd3b_encode_exact_launch failed with HIP error {rc}")
        torch.cuda.synchronize(dev)

    if return_device:
        return out_pay_d, out_err_d
    return (
        out_pay_d.cpu().numpy().view(np.uint32).reshape(B, 3).copy(),
        out_err_d.cpu().numpy().reshape(B).copy(),
    )


def quantize_activations_k128_gpu(
    X: Any,
    *,
    mu: Optional[Any] = None,
    su_whitened: Optional[Any] = None,
    clip_ratio_a4: float = 1.0,
    rms_alpha_a4: Optional[float] = 2.7,
    rms_alpha_a8: Optional[float] = 0.0,
    also_a8: bool = False,
    lib: Optional[ctypes.CDLL] = None,
) -> Tuple[Any, ...]:
    """Run true 1-pass GPU ``Mean-sub -> sqrt(sigma) -> had_k=128 FWHT -> group K=128 A4(/A8)``.

    Uses RMS + ``amax`` guard for A4 by default (``bound4 = min(rms * rms_alpha_a4, amax)``)
    and pure ``amax`` scaling for A8 (``rms_alpha_a8=0.0``; pass ``> 0`` to opt in).
    """
    import torch

    if X.ndim != 2 or int(X.shape[1]) % 128 != 0:
        raise ValueError(f"Expected 2D X [M, K] with K%128==0, got {tuple(X.shape)}")
    dev = X.device
    M, K = int(X.shape[0]), int(X.shape[1])
    X_c = X.to(device=dev, dtype=torch.float32).contiguous()
    mu_c = mu.to(device=dev, dtype=torch.float32).contiguous() if mu is not None else None
    su_c = su_whitened.to(device=dev, dtype=torch.float32).contiguous() if su_whitened is not None else None
    mu_ptr = mu_c.data_ptr() if mu_c is not None else 0
    su_ptr = su_c.data_ptr() if su_c is not None else 0

    out_a4 = torch.empty((M, K // 8), dtype=torch.int32, device=dev)
    out_s4 = torch.empty((M, K // 128), dtype=torch.float32, device=dev)
    out_a8 = torch.empty((M, K), dtype=torch.int8, device=dev) if also_a8 else None
    out_s8 = torch.empty((M, K // 128), dtype=torch.float32, device=dev) if also_a8 else None
    a8_ptr = out_a8.data_ptr() if out_a8 is not None else 0
    s8_ptr = out_s8.data_ptr() if out_s8 is not None else 0

    ra4 = 0.0 if rms_alpha_a4 is None else float(rms_alpha_a4)
    ra8 = 0.0 if rms_alpha_a8 is None else float(rms_alpha_a8)

    if lib is None:
        lib = load_srd3b_lib()
    torch.cuda.synchronize(dev)
    with _HIP3B_LOCK:
        with torch.cuda.device(dev):
            rc = lib.srd3b_quantize_act_k128_launch(
                X_c.data_ptr(), mu_ptr, su_ptr, float(clip_ratio_a4), ra4, ra8,
                out_a4.data_ptr(), out_s4.data_ptr(), a8_ptr, s8_ptr, M, K,
            )
    if rc != 0:
        raise RuntimeError(f"srd3b_quantize_act_k128_launch failed with HIP error {rc}")
    torch.cuda.synchronize(dev)
    if also_a8:
        return out_a4, out_s4, out_a8, out_s8
    return out_a4, out_s4


def quantize_activations_k64_gpu(
    X: Any,
    *,
    mu: Optional[Any] = None,
    su_whitened: Optional[Any] = None,
    clip_ratio_a4: float = 1.0,
    rms_alpha_a4: Optional[float] = 2.7,
    rms_alpha_a8: Optional[float] = 0.0,
    also_a8: bool = False,
    lib: Optional[ctypes.CDLL] = None,
) -> Tuple[Any, ...]:
    """Run true 1-pass GPU ``Mean-sub -> sqrt(sigma) -> had_k=64 FWHT -> group K=64 A4(/A8)``.

    Supports ``K % 64 == 0`` (e.g. ``K_shard = 320`` from a 1:1 TP=2 split of ``K = 640``).
    Uses RMS + ``amax`` guard for A4 by default and pure ``amax`` scaling for A8 (``rms_alpha_a8=0.0``).
    """
    import torch

    if X.ndim != 2 or int(X.shape[1]) % 64 != 0:
        raise ValueError(f"Expected 2D X [M, K] with K%64==0, got {tuple(X.shape)}")
    dev = X.device
    M, K = int(X.shape[0]), int(X.shape[1])
    X_c = X.to(device=dev, dtype=torch.float32).contiguous()
    mu_c = mu.to(device=dev, dtype=torch.float32).contiguous() if mu is not None else None
    su_c = su_whitened.to(device=dev, dtype=torch.float32).contiguous() if su_whitened is not None else None
    mu_ptr = mu_c.data_ptr() if mu_c is not None else 0
    su_ptr = su_c.data_ptr() if su_c is not None else 0

    out_a4 = torch.empty((M, K // 8), dtype=torch.int32, device=dev)
    out_s4 = torch.empty((M, K // 64), dtype=torch.float32, device=dev)
    out_a8 = torch.empty((M, K), dtype=torch.int8, device=dev) if also_a8 else None
    out_s8 = torch.empty((M, K // 64), dtype=torch.float32, device=dev) if also_a8 else None
    a8_ptr = out_a8.data_ptr() if out_a8 is not None else 0
    s8_ptr = out_s8.data_ptr() if out_s8 is not None else 0

    ra4 = 0.0 if rms_alpha_a4 is None else float(rms_alpha_a4)
    ra8 = 0.0 if rms_alpha_a8 is None else float(rms_alpha_a8)

    if lib is None:
        lib = load_srd3b_lib()
    torch.cuda.synchronize(dev)
    with _HIP3B_LOCK:
        with torch.cuda.device(dev):
            rc = lib.srd3b_quantize_act_k64_launch(
                X_c.data_ptr(), mu_ptr, su_ptr, float(clip_ratio_a4), ra4, ra8,
                out_a4.data_ptr(), out_s4.data_ptr(), a8_ptr, s8_ptr, M, K,
            )
    if rc != 0:
        raise RuntimeError(f"srd3b_quantize_act_k64_launch failed with HIP error {rc}")
    torch.cuda.synchronize(dev)
    if also_a8:
        return out_a4, out_s4, out_a8, out_s8
    return out_a4, out_s4


def quantize_activations_gpu(
    X: Any,
    *,
    group_k: int = 128,
    mu: Optional[Any] = None,
    su_whitened: Optional[Any] = None,
    clip_ratio_a4: float = 1.0,
    rms_alpha_a4: Optional[float] = 2.7,
    rms_alpha_a8: Optional[float] = 0.0,
    also_a8: bool = False,
    lib: Optional[ctypes.CDLL] = None,
) -> Tuple[Any, ...]:
    """Dispatch 1-pass GPU activation FWHT + A4(/A8) quantization for ``group_k in (64, 128)``."""
    gk = int(group_k)
    if gk == 128:
        return quantize_activations_k128_gpu(
            X, mu=mu, su_whitened=su_whitened, clip_ratio_a4=clip_ratio_a4,
            rms_alpha_a4=rms_alpha_a4, rms_alpha_a8=rms_alpha_a8, also_a8=also_a8, lib=lib,
        )
    if gk == 64:
        return quantize_activations_k64_gpu(
            X, mu=mu, su_whitened=su_whitened, clip_ratio_a4=clip_ratio_a4,
            rms_alpha_a4=rms_alpha_a4, rms_alpha_a8=rms_alpha_a8, also_a8=also_a8, lib=lib,
        )
    raise ValueError(f"Unsupported group_k={group_k}; expected 64 or 128")


# =========================================================================
# §2 Activation Preprocessing (Mean-sub + Clamped sqrt(sigma) Whitening)
# =========================================================================
@dataclass(frozen=True)
class ActivationWhitening:
    """Offline/online parameters for §2 Mean-sub + clamped sqrt(sigma) whitening."""

    mu: np.ndarray            # [K] float32 channel mean
    sigma: np.ndarray         # [K] float32 post-mean-sub std
    d_eff: np.ndarray         # [K] float64 effective whitening diag D matching stored su_whitened
    su_whitened: np.ndarray   # [K] float16/float32 = su_sign / d_eff (for 1-FMA online path)
    mean_bias: np.ndarray     # [N] float32 = mu @ W^T (added in epilogue AFTER had_n and sv)


def compute_act_whitening(
    X_calib: Any,
    W: Any,
    *,
    hadamard_seed: int = 2026,
    layer_name: str = "",
    clamp_ratio: float = 0.05,
    min_sigma_floor: float = 1e-4,
    rot_scale_dtype: str = "fp16",
) -> ActivationWhitening:
    """Compute §2 Mean-sub + clamped ``sqrt(sigma)`` whitening using ordered FP64 sums.

    Uses ``hadamard_rms_scale=False`` pure ``{-1, +1}`` signs so ``su_whitened``
    depends solely on input activations ``X_calib`` and stays bit-identical across
    Plan A (``dense_shards = 2``) output-row shards.
    """
    import torch

    X64 = torch.as_tensor(X_calib, dtype=torch.float64, device="cpu")
    if X64.ndim != 2:
        X64 = X64.reshape(-1, int(X64.shape[-1]))
    W64 = torch.as_tensor(W, dtype=torch.float64, device="cpu")
    M, K = int(X64.shape[0]), int(X64.shape[1])
    N = int(W64.shape[0])
    if int(W64.shape[1]) != K:
        raise ValueError(f"X_calib K={K} != W K={int(W64.shape[1])}")

    # Ordered ascending FP64 channel mean & post-mean-sub std (sum64_rows along M).
    Xt = X64.transpose(0, 1).contiguous()  # [K, M]
    mu64 = sum64_rows(Xt) / float(M)       # [K]
    Xc_t = (Xt - mu64[:, None]).contiguous()
    var64 = (sum64_rows(Xc_t * Xc_t) / float(M)).clamp_min(0.0)
    sigma64 = torch.sqrt(var64)

    # v2.2 dead-channel lower-bound clamp + median normalization
    sigma_med = max(float(torch.median(sigma64).item()), float(min_sigma_floor))
    sigma_floor = max(float(clamp_ratio) * sigma_med, float(min_sigma_floor))
    d64 = torch.sqrt(sigma64.clamp_min(sigma_floor) / sigma_med)  # [K]

    # Combine with pure {-1, +1} sign vector (Plan A TP-invariant!)
    su_sign = make_sign_vector(K, hadamard_seed, f"{layer_name}:u").to(dtype=torch.float64)
    su_raw = su_sign / d64
    if rot_scale_dtype == "fp16":
        su_stored = su_raw.clamp(-65504.0, 65504.0).to(dtype=torch.float16)
        su_stored_f64 = su_stored.to(dtype=torch.float64)
        su_np = su_stored.numpy().copy()
    else:
        su_stored = su_raw.to(dtype=torch.float32)
        su_stored_f64 = su_stored.to(dtype=torch.float64)
        su_np = su_stored.numpy().copy()

    # Exact effective D matching stored su_whitened: (x - mu) * su_whitened == ((x - mu) * D_eff^-1) * su_sign
    d_eff = (su_sign / su_stored_f64).numpy().copy()

    # Offline mean bias: (mu @ W^T)[n] via ordered FP64 mv64
    mu_f32 = mu64.to(dtype=torch.float32)
    mean_bias = mv64(W64, mu_f32.to(dtype=torch.float64)).to(dtype=torch.float32).numpy().copy()

    return ActivationWhitening(
        mu=mu_f32.numpy().copy(),
        sigma=sigma64.to(dtype=torch.float32).numpy().copy(),
        d_eff=d_eff,
        su_whitened=su_np,
        mean_bias=mean_bias,
    )


# =========================================================================
# §5.2 Plan A (dense_shards = 1 or 2) Shard-Independent N-banding
# =========================================================================
@dataclass(frozen=True)
class PlanABandResult:
    """Concatenated shard-independent Plan A N-banding layout (TP=1 / TP=2 safe)."""

    dense_shards: int
    shard_n: int
    dense_per_shard: int
    shard_plans: Tuple[NBandPlan, ...]
    # Concatenated permuted order across shards: for shard s, rows [s*shard_n .. (s+1)*shard_n)
    row_perm: np.ndarray        # [N] int64: permuted_row -> orig_row
    inv_row_perm: np.ndarray    # [N] int64: orig_row -> permuted_row


def build_plan_a_n_bands(
    row_sensitivity: Any,
    *,
    had_n: int = 32,
    dense_shards: int = 1,
    dense_top_frac: float = 0.06,
    ratios: Sequence[float] = (0.20, 0.80),
    presets: Sequence[str] = ("quality", "balanced"),
    srd_row_order: str = "orig",
) -> PlanABandResult:
    """Build §5.2 Plan A shard-independent 3-band N-banding layout.

    Splits ``N`` output rows into ``S = dense_shards`` equal shards, runs
    ``build_n_bands`` independently inside each shard with ``align = had_n``,
    and concatenates permutations so TP=2 column-parallel splits get identical
    ``dense_per_shard`` rows on both ranks.
    """
    import torch

    sens = torch.as_tensor(row_sensitivity, dtype=torch.float64, device="cpu").reshape(-1)
    N = int(sens.shape[0])
    S = int(dense_shards)
    if S < 1 or N % S != 0:
        raise ValueError(f"N={N} must be divisible by dense_shards={S}")
    shard_n = N // S
    align = resolve_n_band_align(had_n)
    if shard_n % align != 0:
        raise ValueError(f"shard_n={shard_n} must be divisible by align={align}")

    plans: List[NBandPlan] = []
    row_perm_parts: List[np.ndarray] = []
    inv_perm_parts: List[np.ndarray] = []
    for s in range(S):
        s_sens = sens[s * shard_n:(s + 1) * shard_n]
        plan = build_n_bands(
            s_sens,
            align=align,
            dense_top_frac=dense_top_frac,
            ratios=ratios,
            presets=presets,
            scale_modes=("per_channel",) * len(presets),
            srd_row_order=srd_row_order,
        )
        plans.append(plan)
        row_perm_parts.append(plan.row_perm + s * shard_n)
        inv_perm_parts.append(plan.inv_row_perm + s * shard_n)

    dense_counts = {p.dense_rows for p in plans}
    assert len(dense_counts) == 1
    return PlanABandResult(
        dense_shards=S,
        shard_n=shard_n,
        dense_per_shard=plans[0].dense_rows,
        shard_plans=tuple(plans),
        row_perm=np.concatenate(row_perm_parts, axis=0),
        inv_row_perm=np.concatenate(inv_perm_parts, axis=0),
    )


# =========================================================================
# End-to-End SRD-3b Layer Quantizer (Whitening + Hadamard + Plan A + LDLQ)
# =========================================================================
@dataclass
class QuantizedSRD3BWeight:
    """Result of quantizing a ``[N, K]`` Linear weight with SRD-3b + 6% Dense INT8."""

    out_features: int
    in_features: int
    had_k: int
    had_n: int
    dense_shards: int
    dense_per_shard: int
    # Per-shard quantized payloads & scales (concatenated across shards)
    srd_payloads: np.ndarray     # [N_srd, K//32, 3] uint32 (3.000 payload bpw)
    srd_scales: np.ndarray       # [N_srd] float16
    dense_q_i8: np.ndarray       # [N_dense, K] int8
    dense_scales: np.ndarray     # [N_dense] float16
    # Rotated-domain dequantized weight [N, K] in permuted order (shard-concatenated)
    w_rot_hat: torch.Tensor
    # Original-domain reconstructed weight [N, K] float32
    w_hat: torch.Tensor
    # Rotation / preprocessing metadata
    whitening: Optional[ActivationWhitening]
    su: np.ndarray               # [K] effective input vector (su_whitened or su_sign)
    sv: np.ndarray               # [N] output sign vector (float16)
    row_perm: np.ndarray         # [N] int64 perm -> orig
    inv_row_perm: np.ndarray     # [N] int64 orig -> perm
    # Weight-space metrics (ordered FP64)
    mse: float
    nmse: float
    sqnr_db: float
    effective_bpw: float


def quantize_linear_weight_srd3b(
    W: Any,
    t_nibble_u16: np.ndarray,
    *,
    X_calib: Optional[Any] = None,
    row_sensitivity: Optional[Any] = None,
    had_k: int = 128,
    had_n: int = 32,
    hadamard_seed: int = 2026,
    layer_name: str = "",
    use_whitening: bool = True,
    dense_shards: int = 1,
    dense_top_frac: float = 0.06,
    use_ldlq: bool = True,
    ldlq_damp: float = 0.01,
    use_intra_block_weight: bool = True,
    base_scale: float = SRD3B_DEFAULT_SCALE,
    presets: Sequence[str] = ("quality", "balanced"),
    ratios: Sequence[float] = (0.20, 0.80),
    device: str = "cuda:0",
    lib: Optional[ctypes.CDLL] = None,
) -> QuantizedSRD3BWeight:
    """Quantize a ``[N, K]`` weight matrix with the full SRD-3b v2.2 pipeline.

    Pipeline:
      1. Optional §2 Mean-sub + clamped ``sqrt(sigma)`` whitening -> ``W_w = W * D_eff``
      2. Plan A shard-independent N-banding (``dense_top_frac`` ~6% Dense INT8 + ``1:4`` SRD-3b)
      3. Bilateral Sylvester Hadamard ``(had_k, had_n)`` with pure ``{-1,+1}`` signs (Plan A safe)
      4. Shared ``H1`` 32-column block LDLQ + ``srd3b_encode_exact`` (with optional ``col_weights_32``)
      5. Reconstruct original-domain ``w_hat`` and compute ordered FP64 MSE/NMSE/SQNR
    """
    import torch

    W64 = torch.as_tensor(W, dtype=torch.float64, device="cpu").contiguous()
    W_ref_f32 = W64.to(dtype=torch.float32).contiguous()
    N, K = int(W64.shape[0]), int(W64.shape[1])
    if K % 32 != 0:
        raise ValueError(f"K={K} must be divisible by 32")
    hk, hn = resolve_hadamard_pair(K, N // dense_shards, had_k, had_n)

    # 1. Activation preprocessing (Mean-sub + clamped sqrt(sigma) whitening)
    whitening: Optional[ActivationWhitening] = None
    if use_whitening and X_calib is not None:
        whitening = compute_act_whitening(
            X_calib, W64, hadamard_seed=hadamard_seed, layer_name=layer_name,
        )
        d_eff_t = torch.from_numpy(whitening.d_eff).to(dtype=torch.float64)
        W_pre = W64 * d_eff_t.reshape(1, K)
        del W64
        su_f64 = make_sign_vector(K, hadamard_seed, f"{layer_name}:u").to(dtype=torch.float64)
        su_export = whitening.su_whitened
        # Whitened centered calibration activations for input Hessian H_I:
        # X_w = (X - mu) * D_eff^-1
        X64 = torch.as_tensor(X_calib, dtype=torch.float64, device="cpu").reshape(-1, K)
        mu64 = torch.from_numpy(whitening.mu.astype(np.float64))
        X_for_H = (X64 - mu64.reshape(1, K)) / d_eff_t.reshape(1, K)
        del X64
    else:
        W_pre = W64
        del W64
        su_f64 = make_sign_vector(K, hadamard_seed, f"{layer_name}:u").to(dtype=torch.float64)
        su_export = su_f64.to(dtype=torch.float16).numpy().copy()
        X_for_H = (
            torch.as_tensor(X_calib, dtype=torch.float64, device="cpu").reshape(-1, K)
            if X_calib is not None
            else None
        )

    # 2. Plan A shard-independent N-banding
    if row_sensitivity is None:
        # Proxy sensitivity: per-row weight L2 energy (ordered sum64_rows)
        row_sens = sum64_rows(W_pre * W_pre)
    else:
        row_sens = torch.as_tensor(row_sensitivity, dtype=torch.float64, device="cpu").reshape(N)
    plan_a = build_plan_a_n_bands(
        row_sens,
        had_n=hn,
        dense_shards=dense_shards,
        dense_top_frac=dense_top_frac,
        ratios=ratios,
        presets=presets,
        srd_row_order="orig",
    )
    W_perm = W_pre[torch.from_numpy(plan_a.row_perm)].contiguous()
    del W_pre

    # 3. Bilateral Hadamard rotation (pure {-1, +1} signs on both input & output)
    sv_f64 = make_sign_vector(N, hadamard_seed, f"{layer_name}:v").to(dtype=torch.float64)
    sv_export = sv_f64.to(dtype=torch.float16).numpy().copy()
    W_rot = W_perm * sv_f64.reshape(N, 1) * su_f64.reshape(1, K)
    del W_perm
    W_rot = apply_hadamard_left_f64(W_rot, hn, device=device)
    W_rot = apply_hadamard_right_f64(W_rot, hk, device=device).cpu().contiguous()  # [N, K] FP64 CPU

    # 4. Shared block LDL decomposition on rotated input Hessian H' = H_K D_u H_I D_u H_K^T
    use_gpu_ldlq = bool(use_ldlq and X_for_H is not None)
    L_blocks = None
    d_diag_1d = None
    if use_gpu_ldlq:
        H_I = build_input_hessian(X_for_H, damp=0.0, device=device)
        del X_for_H
        H_rot = rotate_hessian(H_I, su_f64, hk, device=device)
        del H_I
        if use_intra_block_weight:
            L_blocks, _, d_diag_1d = block_ldl(
                H_rot, block_size=32, damp=ldlq_damp, return_d_diag=True, device=device,
            )
        else:
            L_blocks, _ = block_ldl(
                H_rot, block_size=32, damp=ldlq_damp, return_d_diag=False, device=device,
            )
        del H_rot
    else:
        del X_for_H

    # 5. Quantize each shard & band (Dense INT8 + SRD-3b with optional LDLQ)
    if lib is None:
        lib = load_srd3b_lib()
    dev = torch.device(device)
    tp_d = torch.from_numpy(np.ascontiguousarray(t_nibble_u16, dtype=np.uint16)).to(dev)
    K32 = K // 32

    srd_pay_parts: List[np.ndarray] = []
    srd_scl_parts: List[np.ndarray] = []
    dense_q_parts: List[np.ndarray] = []
    dense_s_parts: List[np.ndarray] = []
    W_rot_hat = torch.zeros((N, K), dtype=torch.float64)

    for s, plan in enumerate(plan_a.shard_plans):
        s_off = s * plan_a.shard_n
        for band in plan.bands:
            r0 = s_off + band.start
            r1 = s_off + band.end
            nb_rows = r1 - r0
            if nb_rows == 0:
                continue
            Wb = W_rot[r0:r1].clone()  # [nb_rows, K] FP64

            if band.is_dense_int8:
                d_scales = compute_dense_int8_scales(Wb, scale_dtype="fp16").to(dtype=torch.float64)
                d_q_cols = torch.empty((nb_rows, K), dtype=torch.int8)
                if use_gpu_ldlq and L_blocks is not None:
                    # Raw residual buffer E_j = W_j - W_hat_j (exact block LDLQ!)
                    E_raw = torch.zeros((nb_rows, K), dtype=torch.float64)
                    for bj in range(K32 - 1, -1, -1):
                        c0, c1 = bj * 32, (bj + 1) * 32
                        if bj < K32 - 1:
                            blk = Wb[:, c0:c1] + mm64(E_raw[:, c1:].contiguous(), L_blocks[c1:, c0:c1].contiguous())
                        else:
                            blk = Wb[:, c0:c1]
                        q_blk, q_hat = quantize_dense_int8_block(blk, d_scales)
                        d_q_cols[:, c0:c1] = q_blk
                        q_hat64 = q_hat.to(dtype=torch.float64)
                        W_rot_hat[r0:r1, c0:c1] = q_hat64
                        E_raw[:, c0:c1] = Wb[:, c0:c1] - q_hat64
                    del E_raw
                else:
                    q_all, q_hat_all = quantize_dense_int8_block(Wb, d_scales)
                    d_q_cols.copy_(q_all)
                    W_rot_hat[r0:r1].copy_(q_hat_all.to(dtype=torch.float64))
                dense_q_parts.append(d_q_cols.numpy().copy())
                dense_s_parts.append(d_scales.to(dtype=torch.float16).numpy().copy())
                del d_q_cols
            else:
                # Per-channel scale for SRD-3b rows: row_rms * base_scale (FP16)
                row_energy = sum64_rows(Wb * Wb)
                row_rms = torch.sqrt((row_energy / float(K)).clamp_min(1e-16))
                s_fp16 = (row_rms * float(base_scale)).clamp_min(1e-7).to(dtype=torch.float16)
                s_f64 = s_fp16.to(dtype=torch.float64)

                band_pay = np.empty((nb_rows, K32, 3), dtype=np.uint32)
                if use_gpu_ldlq and L_blocks is not None:
                    E_raw = torch.zeros((nb_rows, K), dtype=torch.float64)
                    for bj in range(K32 - 1, -1, -1):
                        c0, c1 = bj * 32, (bj + 1) * 32
                        if bj < K32 - 1:
                            blk = Wb[:, c0:c1] + mm64(E_raw[:, c1:].contiguous(), L_blocks[c1:, c0:c1].contiguous())
                        else:
                            blk = Wb[:, c0:c1]
                        cw = (
                            d_diag_1d[c0:c1].to(dtype=torch.float32)
                            if (use_intra_block_weight and d_diag_1d is not None)
                            else None
                        )
                        pay_d, _ = encode_srd3b_exact(
                            blk.to(dtype=torch.float32),
                            tp_d,
                            s_f64.to(dtype=torch.float32),
                            preset=band.preset,
                            col_weights_32=cw,
                            device=dev,
                            return_device=True,
                            lib=lib,
                        )
                        q_i8_d = decode_srd3b_gpu(pay_d, tp_d, lib=lib).reshape(nb_rows, 32)
                        band_pay[:, bj, :] = pay_d.cpu().numpy().view(np.uint32)
                        q_hat64 = q_i8_d.cpu().to(dtype=torch.float64) * s_f64[:, None]
                        W_rot_hat[r0:r1, c0:c1] = q_hat64
                        E_raw[:, c0:c1] = Wb[:, c0:c1] - q_hat64
                        del pay_d, q_i8_d
                    del E_raw
                else:
                    blk_all = Wb.reshape(nb_rows * K32, 32).to(dtype=torch.float32)
                    sc_rep = s_f64.to(dtype=torch.float32).repeat_interleave(K32)
                    pay_d, _ = encode_srd3b_exact(
                        blk_all, tp_d, sc_rep, preset=band.preset,
                        device=dev, return_device=True, lib=lib,
                    )
                    q_i8_d = decode_srd3b_gpu(pay_d, tp_d, lib=lib).reshape(nb_rows, K)
                    band_pay = pay_d.cpu().numpy().view(np.uint32).reshape(nb_rows, K32, 3).copy()
                    W_rot_hat[r0:r1] = q_i8_d.cpu().to(dtype=torch.float64) * s_f64[:, None]
                    del blk_all, sc_rep, pay_d, q_i8_d

                srd_pay_parts.append(band_pay)
                srd_scl_parts.append(s_fp16.numpy().copy())
            del Wb

    del W_rot, L_blocks, d_diag_1d, tp_d

    # 6. Unrotate & unpermute back to original weight domain for exact weight MSE/SQNR
    W_unrot = apply_hadamard_right_f64(W_rot_hat, hk, device=device)
    W_unrot = apply_hadamard_left_f64(W_unrot, hn, device=device).cpu().contiguous()
    W_unrot.mul_(sv_f64.reshape(N, 1))
    W_unrot.mul_(su_f64.reshape(1, K))
    W_unperm = W_unrot[torch.from_numpy(plan_a.inv_row_perm)].contiguous()
    del W_unrot
    if whitening is not None:
        d_eff_t = torch.from_numpy(whitening.d_eff).to(dtype=torch.float64)
        W_unperm.div_(d_eff_t.reshape(1, K))
    W_hat_f32 = W_unperm.to(dtype=torch.float32).contiguous()
    del W_unperm

    # Exact ordered FP64 distortion metrics
    mse_val = layer_mse(W_ref_f32, W_hat_f32)
    nmse_val = layer_nmse(W_ref_f32, W_hat_f32)
    sqnr_val = sqnr_db(W_ref_f32, W_hat_f32)
    del W_ref_f32

    srd_payloads = np.concatenate(srd_pay_parts, axis=0) if srd_pay_parts else np.zeros((0, K32, 3), dtype=np.uint32)
    srd_scales = np.concatenate(srd_scl_parts, axis=0) if srd_scl_parts else np.zeros((0,), dtype=np.float16)
    dense_q_i8 = np.concatenate(dense_q_parts, axis=0) if dense_q_parts else np.zeros((0, K), dtype=np.int8)
    dense_scales = np.concatenate(dense_s_parts, axis=0) if dense_s_parts else np.zeros((0,), dtype=np.float16)

    n_dense = int(dense_q_i8.shape[0])
    n_srd = int(srd_payloads.shape[0])
    total_bits = (
        3.0 * n_srd * K + 8.0 * n_dense * K
        + 16.0 * (n_srd + n_dense)  # FP16 scales
        + 16.0 * (K + N)            # su_whitened + sv
        + (32.0 * (K + N) if whitening is not None else 0.0)  # mu + mean_bias
    )
    eff_bpw = total_bits / float(N * K)

    return QuantizedSRD3BWeight(
        out_features=N,
        in_features=K,
        had_k=hk,
        had_n=hn,
        dense_shards=dense_shards,
        dense_per_shard=plan_a.dense_per_shard,
        srd_payloads=srd_payloads,
        srd_scales=srd_scales,
        dense_q_i8=dense_q_i8,
        dense_scales=dense_scales,
        w_rot_hat=W_rot_hat.to(dtype=torch.float32),
        w_hat=W_hat_f32,
        whitening=whitening,
        su=su_export,
        sv=sv_export,
        row_perm=plan_a.row_perm,
        inv_row_perm=plan_a.inv_row_perm,
        mse=mse_val,
        nmse=nmse_val,
        sqnr_db=sqnr_val,
        effective_bpw=eff_bpw,
    )


def forward_srd3b_w4a4_gpu(
    X: Any,
    q: QuantizedSRD3BWeight,
    t_nibble_u16: np.ndarray,
    *,
    clip_ratio_a4: float = 0.85,
    rms_alpha_a4: Optional[float] = 2.7,
    rms_alpha_a8: Optional[float] = 0.0,
    lib: Optional[ctypes.CDLL] = None,
) -> Any:
    """Execute end-to-end W4A4 (SRD-3b i4 + Dense INT8 W8A8) forward on GPU.

    Uses the 1-pass ``group K=128`` or ``group K=64`` activation quantizer
    (``srd3b_quantize_act_k128_kernel`` / ``srd3b_quantize_act_k64_kernel``)
    followed by ``wmma_gemm_srd3b_fused`` for SRD-3b rows and INT8 W8A8 for Dense rows,
    with exact §5.3 epilogue order (``had_n=32 -> sv -> + mean_bias -> row_perm``).
    """
    import torch

    if lib is None:
        lib = load_srd3b_lib()
    dev = X.device
    M, K = int(X.shape[0]), int(X.shape[1])
    N = q.out_features
    group_k = int(q.had_k)
    if group_k not in (64, 128) or K % group_k != 0 or q.had_n != 32:
        raise ValueError(
            f"GPU W4A4 path requires had_k in (64, 128), K%had_k==0, had_n=32; got K={K}, ({q.had_k},{q.had_n})"
        )

    M_pad = ((M + 15) // 16) * 16
    if M_pad != M:
        X_pad = torch.zeros((M_pad, K), dtype=torch.float32, device=dev)
        X_pad[:M] = X.to(dtype=torch.float32)
    else:
        X_pad = X.to(dtype=torch.float32).contiguous()

    mu_d = torch.from_numpy(q.whitening.mu).to(dev) if q.whitening is not None else None
    su_d = torch.from_numpy(q.su.astype(np.float32)).to(dev)
    has_dense = q.dense_q_i8.shape[0] > 0

    A4_d, sA4_d, *rest = quantize_activations_gpu(
        X_pad, group_k=group_k, mu=mu_d, su_whitened=su_d, clip_ratio_a4=clip_ratio_a4,
        rms_alpha_a4=rms_alpha_a4, rms_alpha_a8=rms_alpha_a8, also_a8=has_dense, lib=lib,
    )
    A8_d, sA8_d = (rest[0], rest[1]) if has_dense else (None, None)

    tp_d = torch.from_numpy(np.ascontiguousarray(t_nibble_u16, dtype=np.uint16)).to(dev)

    # Compute per-shard pre-epilogue outputs [M_pad, N] in rotated-permuted order:
    # Dense rows [0 .. dense_per_shard) use W8A8 (A8 * dense_q_i8), SRD-3b rows use iu4 WMMA!
    y_rot = torch.empty((M_pad, N), dtype=torch.float32, device=dev)
    shard_n = N // q.dense_shards
    srd_per_shard = shard_n - q.dense_per_shard
    K_groups = K // group_k

    for s in range(q.dense_shards):
        dst_base = s * shard_n
        if q.dense_per_shard > 0:
            d0 = s * q.dense_per_shard
            d1 = d0 + q.dense_per_shard
            dq_d = torch.from_numpy(q.dense_q_i8[d0:d1]).to(device=dev, dtype=torch.float32)  # [D, K]
            ds_d = torch.from_numpy(q.dense_scales[d0:d1].astype(np.float32)).to(device=dev)  # [D]
            # Exact group K=64/128 W8A8 dot product with ordered FP64 group reduction
            a8_g = A8_d.to(dtype=torch.float32).reshape(M_pad, K_groups, group_k)
            dq_g = dq_d.reshape(q.dense_per_shard, K_groups, group_k)
            acc_g = torch.bmm(a8_g.transpose(0, 1), dq_g.permute(1, 2, 0))  # [K_groups, M_pad, D]
            scaled_g = (acc_g * sA8_d.transpose(0, 1).unsqueeze(-1)).permute(1, 2, 0).contiguous()
            acc_d = sum64_rows(scaled_g.to(dtype=torch.float64)).to(dtype=torch.float32)
            y_rot[:, dst_base:dst_base + q.dense_per_shard] = acc_d * ds_d.reshape(1, -1)

        if srd_per_shard > 0:
            r0 = s * srd_per_shard
            r1 = r0 + srd_per_shard
            pay_s = torch.from_numpy(q.srd_payloads[r0:r1].view(np.int32).copy()).to(dev)
            tiles_s = pack_srd3b_soa_tiles(pay_s)
            sw_s = torch.from_numpy(q.srd_scales[r0:r1].astype(np.float32)).to(dev)
            # Run fused iu4 WMMA with group K=64/128 + scale_W (flags=0 -> pre-had_n=32)
            y_srd = wmma_gemm_srd3b_fused(
                A4_d, sA4_d, tiles_s, tp_d, sw_s,
                group_k=group_k, had_n32=False, lib=lib,
            )
            y_rot[:, dst_base + q.dense_per_shard:dst_base + shard_n] = y_srd
            del pay_s, tiles_s, sw_s, y_srd

    del X_pad, A4_d, sA4_d, A8_d, sA8_d, tp_d
    # Epilogue (strict §5.3 order): had_n=32 -> sv -> scatter row_perm -> + mean_bias[orig_n]
    from .rotation import apply_output_unrotation
    sv_d = torch.from_numpy(q.sv.astype(np.float32)).to(dev)
    y_out = apply_output_unrotation(y_rot[:M], sv_d, q.had_n, use_fast_gpu=True)
    out = torch.empty_like(y_out)
    out[:, torch.from_numpy(q.row_perm).to(dev)] = y_out
    if q.whitening is not None:
        mb_d = torch.from_numpy(q.whitening.mean_bias).to(dev)
        out = out + mb_d.reshape(1, N)
    return out

