"""Standalone EXL3-INT8 (mul24, 0x00DCD12D) quantizer ported from shelf/tools/quantize/exl3_int8.

Faithfully mirrors ``exllamav3/modules/quant/exl3_lib/quantize.py`` (Hadamard
128x128, ``su``/``sv`` sign-flip + channel scaling, global scale search, block
LDL + LDLQ or uncalibrated fallback, tail-biting Viterbi trellis quantization
with ``EXL3_MUL1_MULT = 0x00DCD12D``, bit-stream packing, and exact INT8 grid
reconstruction ``exl3_int8_ref.decode_q(..., mult=MUL24) * S_FIX``).

All reported quantization error metrics strictly use ordered FP64 ``sum64`` /
``sum64_rows`` from ``srd_quark_plugin.numeric``.
"""
from __future__ import annotations

import ctypes
import hashlib
import math
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch

from srd_quark_plugin.metrics import layer_mse, layer_nmse, sqnr_db
from srd_quark_plugin.numeric import sum64, sum64_rows

from .exl3_int8_ref import MUL24, S_FIX, decode_q

__all__ = [
    "CODEBOOK_SCALE",
    "HAD_K",
    "HAD_N",
    "MUL24",
    "S_FIX",
    "EXL3Int8Result",
    "build_exl3_int8_kernel",
    "decode_trellis_int8",
    "load_exl3_int8_lib",
    "pack_trellis_exl3_int8",
    "quantize_linear_exl3_int8",
    "quantize_tiles_exl3_int8",
    "quantize_unit_blocks_exl3_int8",
    "sylvester_hadamard",
    "tensor_core_perm",
    "tensor_core_perm_i",
]

HAD_K = 128
HAD_N = 128
CODEBOOK_SCALE = 1.24371088

_PKG_ROOT = Path(__file__).resolve().parent
_KERNEL_PATH = _PKG_ROOT / "kernels" / "exl3_int8.hip"
_BUILD_DIR = Path("/tmp/axioq_exl3_int8_build")

_LIB_CACHE: Optional[ctypes.CDLL] = None
_LIB_PATH_CACHE: Optional[Path] = None


def _resolve_hipcc() -> Optional[str]:
    for cand in (
        os.environ.get("SRD_HIPCC"),
        os.environ.get("HIPCC"),
        shutil.which("hipcc"),
        str(Path(sys.executable).resolve().parent / "hipcc"),
        "/opt/rocm/bin/hipcc",
    ):
        if cand and Path(cand).is_file():
            return str(cand)
    return None


def _detect_offload_arch() -> str:
    env_arch = os.environ.get("SRD_HIP_ARCH") or os.environ.get("EXL3_HIP_ARCH")
    if env_arch:
        return env_arch.strip()
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        gcn = getattr(props, "gcnArchName", "")
        if gcn:
            return str(gcn).split(":")[0]
    return "gfx1201"


def build_exl3_int8_kernel(force: bool = False) -> Path:
    """Compile ``kernels/exl3_int8.hip`` to a shared library with ``EXL3_MUL1_MULT=0x00DCD12Du``."""
    global _LIB_PATH_CACHE
    if _LIB_PATH_CACHE is not None and _LIB_PATH_CACHE.is_file() and not force:
        return _LIB_PATH_CACHE
    hipcc = _resolve_hipcc()
    if hipcc is None:
        raise RuntimeError("hipcc not found; cannot build exl3_int8.hip")
    if not _KERNEL_PATH.is_file():
        raise FileNotFoundError(f"missing HIP kernel source: {_KERNEL_PATH}")

    arch = _detect_offload_arch()
    src_hash = hashlib.sha256(_KERNEL_PATH.read_bytes()).hexdigest()[:12]
    _BUILD_DIR.mkdir(parents=True, exist_ok=True)
    so_path = _BUILD_DIR / f"libexl3_int8_{arch}_mul24_{src_hash}.so"
    if so_path.is_file() and not force:
        _LIB_PATH_CACHE = so_path
        return so_path

    tmp_so = _BUILD_DIR / f".tmp_{os.getpid()}_{so_path.name}"
    cmd = [
        hipcc,
        "-O3",
        "-shared",
        "-fPIC",
        "-std=c++17",
        f"--offload-arch={arch}",
        f"-DEXL3_MUL1_MULT={MUL24:#010x}u",
        str(_KERNEL_PATH),
        "-o",
        str(tmp_so),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        tmp_so.unlink(missing_ok=True)
        raise RuntimeError(f"hipcc failed building exl3_int8.hip:\n{res.stderr}")
    os.replace(tmp_so, so_path)
    _LIB_PATH_CACHE = so_path
    return so_path


def load_exl3_int8_lib(force: bool = False) -> ctypes.CDLL:
    """Load and bind the compiled ``exl3_int8`` HIP shared library."""
    global _LIB_CACHE
    if _LIB_CACHE is not None and not force:
        return _LIB_CACHE
    so_path = build_exl3_int8_kernel(force=force)
    lib = ctypes.CDLL(str(so_path))

    lib.exl3_int8_mul1_multiplier.argtypes = []
    lib.exl3_int8_mul1_multiplier.restype = ctypes.c_uint32

    lib.exl3_int8_quantize_tiles.argtypes = [
        ctypes.c_void_p,  # in_tiles (float*)
        ctypes.c_void_p,  # out_tiles (float*)
        ctypes.c_void_p,  # out_idx (uint16_t*)
        ctypes.c_void_p,  # temp_costs (half*)
        ctypes.c_void_p,  # temp_edges (uint16_t*)
        ctypes.c_int,     # num_tiles
        ctypes.c_int,     # K
        ctypes.c_int,     # half_bit
        ctypes.c_int,     # exact_int8_score
        ctypes.c_float,   # s0
        ctypes.c_int,     # max_batch
    ]
    lib.exl3_int8_quantize_tiles.restype = ctypes.c_int

    lib.exl3_int8_pack_trellis.argtypes = [
        ctypes.c_void_p,  # packed (uint16_t*)
        ctypes.c_void_p,  # unpacked (uint16_t*)
        ctypes.c_int,     # kt
        ctypes.c_int,     # nt
        ctypes.c_int,     # K
        ctypes.c_int,     # half_bit
    ]
    lib.exl3_int8_pack_trellis.restype = ctypes.c_int

    mult = int(lib.exl3_int8_mul1_multiplier())
    if mult != MUL24:
        raise RuntimeError(f"EXL3-INT8 multiplier mismatch: got {mult:#010x}, expected {MUL24:#010x}")

    _LIB_CACHE = lib
    return lib


def _perm_frag() -> list[int]:
    """WMMA int8 B-fragment stream order used by EXL3-INT8 mul24."""
    return [(8 * (t // 8 // 16) + t % 8) * 16 + (t // 8) % 16 for t in range(256)]


@lru_cache(maxsize=16)
def tensor_core_perm(device: torch.device | str) -> torch.Tensor:
    return torch.tensor(_perm_frag(), dtype=torch.long, device=torch.device(device))


@lru_cache(maxsize=16)
def tensor_core_perm_i(device: torch.device | str) -> torch.Tensor:
    return torch.argsort(tensor_core_perm(device))


@lru_cache(maxsize=32)
def sylvester_hadamard(n: int, device: torch.device | str, dtype: torch.dtype, scale: float = 1.0) -> torch.Tensor:
    """Power-of-two Sylvester Hadamard matrix matching ``exllamav3/util/hadamard.py``."""
    if n <= 0 or (n & (n - 1)) != 0:
        raise ValueError(f"Sylvester Hadamard requires power-of-two n, got {n}")
    h = torch.ones((1, 1), dtype=torch.float32)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return (h * float(scale)).to(device=torch.device(device), dtype=dtype).contiguous()


def preapply_had_l(x: torch.Tensor, had_dim: int) -> torch.Tensor:
    k, n = x.shape
    dtype = x.dtype
    xf = x.to(torch.float32)
    had = sylvester_hadamard(had_dim, xf.device, torch.float32, 1.0 / math.sqrt(had_dim))
    out = (had @ xf.view(-1, had_dim, n)).view(k, n)
    return out.to(dtype)


def preapply_had_r(x: torch.Tensor, had_dim: int) -> torch.Tensor:
    k, n = x.shape
    dtype = x.dtype
    xf = x.to(torch.float32)
    had = sylvester_hadamard(had_dim, xf.device, torch.float32, 1.0 / math.sqrt(had_dim))
    out = (xf.view(k, -1, had_dim) @ had).view(k, n)
    return out.to(dtype)


def blockwise_preapply_had_l_(x: torch.Tensor, had_dim: int) -> None:
    k, n = x.shape
    assert k % had_dim == 0 and x.dtype == torch.float32
    had = sylvester_hadamard(had_dim, x.device, torch.float32, 1.0 / math.sqrt(had_dim))
    for start in range(0, k, had_dim):
        end = start + had_dim
        x[start:end, :] = had @ x[start:end, :]


def blockwise_preapply_had_r_(x: torch.Tensor, had_dim: int) -> None:
    k, n = x.shape
    assert n % had_dim == 0 and x.dtype == torch.float32
    had = sylvester_hadamard(had_dim, x.device, torch.float32, 1.0 / math.sqrt(had_dim))
    for start in range(0, n, had_dim):
        end = start + had_dim
        x[:, start:end] = x[:, start:end] @ had


def _get_scratch_buffers(
    device: torch.device,
    K: int,
    num_tiles: int,
    max_batch: int = 256,
) -> Tuple[torch.Tensor, torch.Tensor]:
    edges = 65536 >> K
    if K >= 4:
        mp_count = torch.cuda.get_device_properties(device).multi_processor_count
        blocks_per_sm = {7: 4, 8: 8}.get(K, 2)
        max_batch = max(max_batch, blocks_per_sm * mp_count)
    max_batch = max(1, min(max_batch, int(num_tiles)))
    bytes_per_tile = (2 + 256) * edges * 2
    try:
        free_bytes, _ = torch.cuda.mem_get_info(device)
        vram_cap = max(1, int((free_bytes * 0.5) // bytes_per_tile))
        max_batch = min(max_batch, vram_cap)
    except Exception:
        pass
    temp_costs = torch.empty((max_batch, 2, edges), dtype=torch.float16, device=device)
    temp_edges = torch.empty((max_batch, 256, edges), dtype=torch.uint16, device=device)
    return temp_costs, temp_edges


def quantize_tiles_exl3_int8(
    tiles: torch.Tensor,
    *,
    K: int = 4,
    half_bit: bool = False,
    exact_int8_score: bool = False,
    s0: float = 0.0,
    lib: Optional[ctypes.CDLL] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantize ``(num_tiles, 256)`` FP32 tiles in stream order on GPU via EXL3-INT8 mul24."""
    if tiles.ndim != 2 or int(tiles.shape[1]) != 256:
        raise ValueError(f"Expected tiles shape (num_tiles, 256), got {tuple(tiles.shape)}")
    if not tiles.is_cuda:
        raise ValueError("quantize_tiles_exl3_int8 requires a CUDA/HIP tensor")
    if lib is None:
        lib = load_exl3_int8_lib()

    dev = tiles.device
    tiles_c = tiles.to(dtype=torch.float32).contiguous()
    num_tiles = int(tiles_c.shape[0])
    out_tiles = torch.empty_like(tiles_c)
    out_idx = torch.empty((num_tiles, 256), dtype=torch.uint16, device=dev)

    max_batch = min(num_tiles, 512 if K >= 4 else 256)
    temp_costs, temp_edges = _get_scratch_buffers(dev, K, num_tiles=num_tiles, max_batch=max_batch)
    actual_batch = int(temp_edges.shape[0])

    torch.cuda.synchronize(dev)
    rc = lib.exl3_int8_quantize_tiles(
        ctypes.c_void_p(tiles_c.data_ptr()),
        ctypes.c_void_p(out_tiles.data_ptr()),
        ctypes.c_void_p(out_idx.data_ptr()),
        ctypes.c_void_p(temp_costs.data_ptr()),
        ctypes.c_void_p(temp_edges.data_ptr()),
        int(num_tiles),
        int(K),
        1 if half_bit else 0,
        1 if exact_int8_score else 0,
        float(s0),
        int(actual_batch),
    )
    torch.cuda.synchronize(dev)
    if rc != 0:
        raise RuntimeError(f"exl3_int8_quantize_tiles failed with HIP error {rc}")
    return out_tiles, out_idx


def pack_trellis_exl3_int8(
    encoded: torch.Tensor,
    *,
    K: int = 4,
    half_bit: bool = False,
    lib: Optional[ctypes.CDLL] = None,
) -> torch.Tensor:
    """Pack ``(kt, nt, 256)`` uint16/int16 stream indices into ``(kt, nt, 16*K + 8*half_bit)`` uint16 trellis."""
    if encoded.ndim != 3 or int(encoded.shape[2]) != 256:
        raise ValueError(f"Expected encoded shape (kt, nt, 256), got {tuple(encoded.shape)}")
    if not encoded.is_cuda:
        raise ValueError("pack_trellis_exl3_int8 requires a CUDA/HIP tensor")
    if lib is None:
        lib = load_exl3_int8_lib()

    dev = encoded.device
    kt, nt, _ = encoded.shape
    packed_words = 16 * K + (8 if half_bit else 0)
    enc_u16 = encoded.view(torch.uint16).contiguous()
    packed = torch.empty((kt, nt, packed_words), dtype=torch.uint16, device=dev)

    torch.cuda.synchronize(dev)
    rc = lib.exl3_int8_pack_trellis(
        ctypes.c_void_p(packed.data_ptr()),
        ctypes.c_void_p(enc_u16.data_ptr()),
        int(kt),
        int(nt),
        int(K),
        1 if half_bit else 0,
    )
    torch.cuda.synchronize(dev)
    if rc != 0:
        raise RuntimeError(f"exl3_int8_pack_trellis failed with HIP error {rc}")
    return packed


def decode_trellis_int8(
    trellis: torch.Tensor | np.ndarray,
    *,
    suh: Optional[torch.Tensor | np.ndarray] = None,
    svh: Optional[torch.Tensor | np.ndarray] = None,
    had_k: int = HAD_K,
    had_n: int = HAD_N,
    mult: int = MUL24,
) -> torch.Tensor:
    """Decode packed ``trellis[kt, nt, 16*K]`` via ``exl3_int8_ref.decode_q`` (INT8 fixed grid ``q * S_FIX``).

    Returns FP32 weight matrix in PyTorch ``nn.Linear`` layout ``[out_features, in_features]`` (``[N, K]``).
    """
    if isinstance(trellis, torch.Tensor):
        tr_np = trellis.detach().cpu().view(torch.uint16).numpy()
    else:
        tr_np = np.asarray(trellis, dtype=np.uint16)

    # decode_q returns int8 [N, K] (row = output n, col = input k).
    q_nk = decode_q(tr_np, mult=mult)
    w_kn = torch.from_numpy(q_nk.astype(np.float32).T.copy()) * float(S_FIX)  # [K, N]
    if suh is not None and svh is not None:
        su = torch.as_tensor(suh, dtype=torch.float32).reshape(-1, 1)
        sv = torch.as_tensor(svh, dtype=torch.float32).reshape(1, -1)
        w_kn = preapply_had_l(w_kn, had_k)
        w_kn = w_kn * su
        w_kn = preapply_had_r(w_kn, had_n)
        w_kn = w_kn * sv
    return w_kn.T.contiguous()  # [N, K]


def _sample_scale_tiles(weight_r: torch.Tensor, width: int = 3) -> torch.Tensor:
    device = weight_r.device
    tiles_k = weight_r.shape[0] // 16
    tiles_n = weight_r.shape[1] // 16
    w4 = weight_r.view(tiles_k, 16, tiles_n, 16)

    diag_len = max(tiles_k, tiles_n)
    ii = torch.arange(diag_len, device=device).repeat_interleave(width)
    ww = torch.arange(width, device=device).repeat(diag_len)
    kk = ii % tiles_k
    nn = (ii + ww) % tiles_n

    num_x = max(8, (diag_len * width) // 16)
    tile_ms = w4.square().mean(dim=(1, 3)).flatten()
    num_x = min(num_x, max(1, (tile_ms.shape[0] + 1) // 2))
    hi = torch.topk(tile_ms, num_x).indices
    lo = torch.topk(tile_ms, num_x, largest=False).indices
    xk = torch.cat((hi, lo)) // tiles_n
    xn = torch.cat((hi, lo)) % tiles_n

    tiles = w4[torch.cat((kk, xk)), :, torch.cat((nn, xn)), :].reshape(-1, 256)
    return tiles[:, tensor_core_perm(device)].contiguous()


def _g_scale_search(
    tiles: torch.Tensor,
    *,
    K: int,
    half_bit: bool,
    exact_int8_score: bool,
    lib: ctypes.CDLL,
) -> Tuple[float, float]:
    def _eval_scales(scales: list[float], sample_tiles: torch.Tensor) -> list[float]:
        batch = torch.cat([sample_tiles * s for s in scales], dim=0)
        q_batch, _ = quantize_tiles_exl3_int8(
            batch, K=K, half_bit=half_bit, exact_int8_score=exact_int8_score, lib=lib
        )
        cnt = int(sample_tiles.shape[0])
        mses: list[float] = []
        for idx, s in enumerate(scales):
            q_slice = q_batch[idx * cnt : (idx + 1) * cnt]
            err = (q_slice / s - sample_tiles).square().mean().item()
            mses.append(float(err))
        return mses

    coarse = [0.1 + 0.2 * i for i in range(10)]
    sub = tiles[::3] if tiles.shape[0] >= 6 else tiles
    mse1 = _eval_scales(coarse, sub)
    center = coarse[min(range(len(coarse)), key=lambda i: mse1[i])]

    step = 0.075
    fine = [center + step * (i - 2) for i in range(5)]
    mse2 = _eval_scales(fine, tiles)
    best = min(range(5), key=lambda i: mse2[i])
    if 0 < best < 4:
        y0, y1, y2 = mse2[best - 1], mse2[best], mse2[best + 1]
        denom = y0 - 2.0 * y1 + y2
        offset = 0.5 * (y0 - y2) / denom if denom > 0 else 0.0
        offset = max(-0.5, min(0.5, offset))
    else:
        offset = 0.0
    best_scale = max(fine[best] + offset * step, 0.01)
    return float(best_scale), float(mse2[best])


def _block_ldl(H: torch.Tensor, b: int = 16, sigma_reg: float = 0.025) -> Tuple[torch.Tensor, torch.Tensor]:
    n = int(H.shape[0])
    assert n % b == 0
    m = n // b

    H_work = H.clone()
    for _ in range(11):
        try:
            L = torch.linalg.cholesky(H_work)
            break
        except RuntimeError:
            H_work.diagonal().add_(2.0 * sigma_reg * H_work.diagonal().mean())
    else:
        raise RuntimeError("EXL3-INT8 Cholesky decomposition failed after retries")

    DL = torch.diagonal(L.reshape(m, b, m, b), dim1=0, dim2=2).permute(2, 0, 1)
    DL_inv = torch.linalg.inv(DL)
    L_v = L.view(n, m, b).clone()
    for i in range(m):
        L_v[:, i, :] = L_v[:, i, :] @ DL_inv[i]
    L_out = L_v.reshape(n, n).contiguous()
    L_block = L_out.view(m, b, m, b).permute(0, 2, 1, 3)
    dr = torch.arange(m, device=L_out.device)
    L_block[dr, dr] = torch.eye(b, device=L_out.device, dtype=L_out.dtype).unsqueeze(0).expand(m, -1, -1)
    idx = torch.arange(n, device=L_out.device)
    L_out[idx, idx] = 0.0
    return L_out, H_work


def _ldlq(
    weight_r: torch.Tensor,
    L: torch.Tensor,
    *,
    K: int,
    half_bit: bool,
    exact_int8_score: bool,
    lib: ctypes.CDLL,
    buf_size_k: int = 128,
) -> Tuple[torch.Tensor, torch.Tensor]:
    device = weight_r.device
    size_k, size_n = weight_r.shape
    tiles_k = size_k // 16
    tiles_n = size_n // 16
    buf_size_k = min(buf_size_k, size_k)
    while size_k % buf_size_k != 0:
        buf_size_k = math.gcd(size_k, 16)

    perm = tensor_core_perm(device)
    perm_i = tensor_core_perm_i(device)

    prod_cache = torch.zeros((size_k, size_n), dtype=torch.float32, device=device)
    weight_q = torch.zeros((size_k, size_n), dtype=torch.float32, device=device)
    encoded = torch.zeros((tiles_k, tiles_n, 256), dtype=torch.uint16, device=device)

    for j in range(size_k, 0, -buf_size_k):
        i = j - buf_size_k
        b_weight = weight_r[i:j]
        b_weight_q = weight_q[i:j]
        b_encoded = encoded[i // 16 : j // 16]
        b_prod_cache = prod_cache[i:j]
        b_L = L[i:j]

        for bj in range(buf_size_k, 0, -16):
            bi = bj - 16
            bb_err = b_weight[bj:] - b_weight_q[bj:]
            bb_L = b_L[bj:, i + bi : i + bj]
            comp = b_prod_cache[bi:bj]
            if bb_err.shape[0] > 0:
                comp.addmm_(bb_L.T, bb_err, alpha=1.0, beta=1.0)
            rows = b_weight[bi:bj] + comp

            tiles = rows.reshape(16, tiles_n, 16).permute(1, 0, 2).reshape(tiles_n, 256)
            tiles = tiles[:, perm]
            q_w, q_i = quantize_tiles_exl3_int8(
                tiles, K=K, half_bit=half_bit, exact_int8_score=exact_int8_score, lib=lib
            )
            q_w = q_w[:, perm_i]
            q_w = q_w.reshape(tiles_n, 16, 16).permute(1, 0, 2).reshape(16, size_n)
            b_weight_q[bi:bj] = q_w
            b_encoded[bi // 16 : bj // 16] = q_i.unsqueeze(0)

        b_err = b_weight - b_weight_q
        prod_cache.addmm_(b_L.T, b_err, alpha=1.0, beta=1.0)

    return weight_q, encoded


def _fallback_quant(
    weight_r: torch.Tensor,
    *,
    K: int,
    half_bit: bool,
    exact_int8_score: bool,
    lib: ctypes.CDLL,
) -> Tuple[torch.Tensor, torch.Tensor]:
    device = weight_r.device
    size_k, size_n = weight_r.shape
    tiles_k = size_k // 16
    tiles_n = size_n // 16
    perm = tensor_core_perm(device)
    perm_i = tensor_core_perm_i(device)

    tiles = weight_r.reshape(tiles_k, 16, tiles_n, 16).permute(0, 2, 1, 3).reshape(tiles_k * tiles_n, 256)
    tiles = tiles[:, perm]
    q_w, q_i = quantize_tiles_exl3_int8(
        tiles, K=K, half_bit=half_bit, exact_int8_score=exact_int8_score, lib=lib
    )
    q_w = q_w[:, perm_i]
    weight_q = q_w.reshape(tiles_k, tiles_n, 16, 16).permute(0, 2, 1, 3).reshape(size_k, size_n)
    encoded = q_i.reshape(tiles_k, tiles_n, 256)
    return weight_q, encoded


def _largest_pow2_divisor(n: int, cap: int = 128) -> int:
    d = cap
    while d > 1 and (n % d != 0):
        d //= 2
    return d


@dataclass
class EXL3Int8Result:
    """Quantization output for one ``nn.Linear`` layer in EXL3-INT8 (mul24)."""

    trellis: torch.Tensor       # uint16 [K//16, N//16, 16*K_bits + 8*half_bit] (CPU)
    suh: torch.Tensor           # float16 [K] (CPU)
    svh: torch.Tensor           # float16 [N] (CPU)
    w_hat_int8: torch.Tensor    # float32 [N, K] exact INT8 fixed-grid decode (decode_q * S_FIX)
    w_hat_fp16: torch.Tensor    # float32 [N, K] kernel FP16 codebook decode
    K_bits: int
    half_bit: bool
    had_k: int
    had_n: int
    g_scale: float
    apply_out_scales: bool
    used_hessian: bool
    effective_bpw: float
    mse_int8: float
    nmse_int8: float
    sqnr_db_int8: float
    mse_fp16: float
    nmse_fp16: float
    sqnr_db_fp16: float
    elapsed_s: float


def quantize_linear_exl3_int8(
    weight_nk: torch.Tensor,
    *,
    K_bits: int = 4,
    half_bit: bool = False,
    H: Optional[torch.Tensor] = None,
    apply_out_scales: Optional[bool] = True,
    seed: int = 0,
    sigma_reg: float = 0.025,
    exact_int8_score: bool = False,
    allow_small_hadamard: bool = False,
    device: str | torch.device = "cuda:0",
    lib: Optional[ctypes.CDLL] = None,
) -> EXL3Int8Result:
    """Quantize a PyTorch ``nn.Linear`` weight ``[N, K]`` using EXL3-INT8 (``mul24``).

    Parameters
    ----------
    weight_nk:
        Weight tensor of shape ``(out_features, in_features)`` = ``(N, K)``.
    K_bits:
        Integer trellis bitrate (default ``4`` -> 4.000 payload bpw; ``half_bit=True`` adds +0.5).
    H:
        Optional input Hessian ``[K, K]`` (e.g. ``(X^T X) / count``). When provided, runs
        full Hadamard-rotated ``block_ldl`` + ``ldlq``; when ``None``, runs uncalibrated
        ``fallback_quant`` (still with Hadamard + ``su``/``sv`` + global scale search).
    exact_int8_score:
        ``False`` (default) matches ``shelf/tools/quantize/exl3_int8`` verbatim (Viterbi scores
        ``decode_mul1_product_2`` FP16 while runtime decodes INT8 ``((B - 509) >> 2) * S_FIX``).
        ``True`` scores ``((B - 509) >> 2) * S_FIX`` directly inside Viterbi.
    """
    if weight_nk.ndim != 2:
        raise ValueError(f"Expected 2D weight [N, K], got {tuple(weight_nk.shape)}")
    N, K = int(weight_nk.shape[0]), int(weight_nk.shape[1])
    if K % 16 != 0 or N % 16 != 0:
        raise ValueError(f"EXL3-INT8 requires (N, K) divisible by 16, got ({N}, {K})")
    if allow_small_hadamard:
        had_k = _largest_pow2_divisor(K, HAD_K)
        had_n = _largest_pow2_divisor(N, HAD_N)
    else:
        if K % HAD_K != 0 or N % HAD_N != 0:
            raise ValueError(
                f"EXL3-INT8 standard Hadamard requires (N, K) divisible by 128, got ({N}, {K}) "
                "(pass allow_small_hadamard=True for smaller test layers)"
            )
        had_k, had_n = HAD_K, HAD_N

    if lib is None:
        lib = load_exl3_int8_lib()
    dev = torch.device(device)
    t0 = time.perf_counter()

    # EXL3 internal convention is [K, N] (in_features, out_features).
    w_orig_nk = weight_nk.detach().to(device="cpu", dtype=torch.float32)
    weight = w_orig_nk.T.contiguous().to(dev)

    gen = torch.Generator(device=dev).manual_seed(int(seed))
    su = (torch.randn((K,), generator=gen, device=dev).sign() + 1e-5).sign().to(torch.float32).unsqueeze(1)
    sv = (torch.randn((N,), generator=gen, device=dev).sign() + 1e-5).sign().to(torch.float32).unsqueeze(0)

    L = None
    H_diag = None
    used_hessian = False
    if H is not None:
        H_dev = H.detach().to(device=dev, dtype=torch.float32).clone()
        diag_mean = float(torch.diag(H_dev).mean().item())
        if math.isfinite(diag_mean) and diag_mean >= 1e-20:
            H_dev.diagonal().add_(float(sigma_reg) * diag_mean)
            H_diag = H_dev.diagonal().clone()
            H_dev *= su.T
            blockwise_preapply_had_r_(H_dev, had_k)
            H_dev *= su
            blockwise_preapply_had_l_(H_dev, had_k)
            L, _ = _block_ldl(H_dev, b=16, sigma_reg=sigma_reg)
            used_hessian = True

    # Output-channel scale decision (verbatim from regularize())
    if apply_out_scales is None:
        if used_hessian and H_diag is not None:
            diag = H_diag.sqrt()
            diag_sorted, _ = torch.sort(diag, descending=True)
            cutoff = max(1, diag_sorted.shape[0] // 50)
            skew = float((diag_sorted[:cutoff].sum() / diag_sorted.sum()).item())
            do_out_scales = skew < 0.15
        else:
            do_out_scales = True
    else:
        do_out_scales = bool(apply_out_scales)

    # Regularize (verbatim from exl3_lib/quantize.py)
    out_channel_scales = weight.square().mean(dim=0, keepdim=True).sqrt()
    mean_out = float(out_channel_scales.mean().item())
    if mean_out > 1e-30:
        out_channel_scales = out_channel_scales / mean_out
    zero_out = out_channel_scales.abs() < 1e-30
    if do_out_scales:
        out_channel_scales[zero_out] = 0.1
        sv = (sv * out_channel_scales + 1e-10).to(torch.float32)

    weight_r = weight / sv
    sv[zero_out] = 0.0
    blockwise_preapply_had_r_(weight_r, had_n)

    in_channel_scales = weight_r.square().mean(dim=1, keepdim=True).sqrt()
    in_channel_scales[in_channel_scales.abs() < 1e-30] = 0.1
    su = (su * in_channel_scales / (-CODEBOOK_SCALE) + 1e-10).to(torch.float32)
    weight_r = weight_r / su

    sample_tiles = _sample_scale_tiles(weight_r, width=3)
    g_scale, _ = _g_scale_search(
        sample_tiles, K=K_bits, half_bit=half_bit, exact_int8_score=exact_int8_score, lib=lib
    )
    weight_r = weight_r * g_scale
    su = su / g_scale
    blockwise_preapply_had_l_(weight_r, had_k)

    # Quantize
    if used_hessian and L is not None:
        weight_q_kn, encoded = _ldlq(
            weight_r, L, K=K_bits, half_bit=half_bit, exact_int8_score=exact_int8_score, lib=lib
        )
    else:
        weight_q_kn, encoded = _fallback_quant(
            weight_r, K=K_bits, half_bit=half_bit, exact_int8_score=exact_int8_score, lib=lib
        )

    trellis_gpu = pack_trellis_exl3_int8(encoded, K=K_bits, half_bit=half_bit, lib=lib)
    trellis_cpu = trellis_gpu.cpu()
    suh_cpu = su.flatten().contiguous().to(dtype=torch.float16).cpu()
    svh_cpu = sv.flatten().contiguous().to(dtype=torch.float16).cpu()

    # 1. FP16 codebook reconstruction (using stored fp16 suh/svh to match actual checkpoint)
    su_f32 = suh_cpu.to(device=dev, dtype=torch.float32).unsqueeze(1)
    sv_f32 = svh_cpu.to(device=dev, dtype=torch.float32).unsqueeze(0)
    w_hat_fp16_kn = preapply_had_l(weight_q_kn, had_k) * su_f32
    w_hat_fp16_kn = preapply_had_r(w_hat_fp16_kn, had_n) * sv_f32
    w_hat_fp16_nk = w_hat_fp16_kn.T.contiguous().cpu()

    # 2. Exact EXL3-INT8 packed-trellis fixed-grid reconstruction (decode_q * S_FIX)
    w_hat_int8_nk = decode_trellis_int8(
        trellis_cpu, suh=suh_cpu, svh=svh_cpu, had_k=had_k, had_n=had_n, mult=MUL24
    )

    elapsed = time.perf_counter() - t0

    # Ordered FP64 metrics
    mse_i8 = layer_mse(w_orig_nk, w_hat_int8_nk)
    nmse_i8 = layer_nmse(w_orig_nk, w_hat_int8_nk)
    sqnr_i8 = sqnr_db(w_orig_nk, w_hat_int8_nk)

    mse_f16 = layer_mse(w_orig_nk, w_hat_fp16_nk)
    nmse_f16 = layer_nmse(w_orig_nk, w_hat_fp16_nk)
    sqnr_f16 = sqnr_db(w_orig_nk, w_hat_fp16_nk)

    payload_bpw = float(K_bits) + (0.5 if half_bit else 0.0)
    overhead_bits = (K + N) * 16  # suh (fp16) + svh (fp16)
    eff_bpw = payload_bpw + float(overhead_bits) / float(N * K)

    return EXL3Int8Result(
        trellis=trellis_cpu,
        suh=suh_cpu,
        svh=svh_cpu,
        w_hat_int8=w_hat_int8_nk,
        w_hat_fp16=w_hat_fp16_nk,
        K_bits=K_bits,
        half_bit=half_bit,
        had_k=had_k,
        had_n=had_n,
        g_scale=g_scale,
        apply_out_scales=do_out_scales,
        used_hessian=used_hessian,
        effective_bpw=eff_bpw,
        mse_int8=mse_i8,
        nmse_int8=nmse_i8,
        sqnr_db_int8=sqnr_i8,
        mse_fp16=mse_f16,
        nmse_fp16=nmse_f16,
        sqnr_db_fp16=sqnr_f16,
        elapsed_s=elapsed,
    )


def quantize_unit_blocks_exl3_int8(
    x_blocks: np.ndarray | torch.Tensor,
    *,
    K_bits: int = 4,
    half_bit: bool = False,
    opt_scale: bool = True,
    exact_int8_score: bool = False,
    device: str | torch.device = "cuda:0",
    lib: Optional[ctypes.CDLL] = None,
) -> Dict[str, object]:
    """Quantize synthetic ``(B, 32)`` blocks (must have ``B % 8 == 0`` -> ``B // 8`` 16x16 tiles) on EXL3-INT8.

    Packs every 16x16 tile into an actual ``trellis`` and independently re-decodes it via
    ``exl3_int8_ref.decode_q(..., mult=MUL24) * S_FIX`` so block-wise MSE can be paired directly
    against SRD on the exact same ``(B, 32)`` held-out blocks.
    """
    x_np = np.asarray(x_blocks, dtype=np.float32)
    if x_np.ndim != 2 or x_np.shape[1] != 32 or (x_np.shape[0] % 8) != 0:
        raise ValueError(f"Expected x_blocks shape (B, 32) with B % 8 == 0, got {x_np.shape}")
    if lib is None:
        lib = load_exl3_int8_lib()
    dev = torch.device(device)

    B = int(x_np.shape[0])
    num_tiles = B // 8
    tiles_raw = torch.from_numpy(x_np.reshape(num_tiles, 256).copy()).to(dev)
    perm = tensor_core_perm(dev)
    perm_i = tensor_core_perm_i(dev)
    tiles_perm = tiles_raw[:, perm].contiguous()

    t0 = time.perf_counter()
    if opt_scale:
        scale, _ = _g_scale_search(
            tiles_perm, K=K_bits, half_bit=half_bit, exact_int8_score=exact_int8_score, lib=lib
        )
    else:
        scale = 1.0 / CODEBOOK_SCALE

    q_w_perm, q_idx = quantize_tiles_exl3_int8(
        tiles_perm * scale, K=K_bits, half_bit=half_bit, exact_int8_score=exact_int8_score, lib=lib
    )
    trellis = pack_trellis_exl3_int8(
        q_idx.reshape(num_tiles, 1, 256), K=K_bits, half_bit=half_bit, lib=lib
    ).cpu()
    elapsed = time.perf_counter() - t0

    # Kernel FP16 reconstruction
    q_w_fp16 = (q_w_perm[:, perm_i] / scale).cpu().numpy().reshape(B, 32)

    # Exact packed-trellis INT8 fixed-grid reconstruction (decode_q returns [16, num_tiles*16])
    q_i8_nk = decode_q(trellis.view(torch.uint16).numpy(), mult=MUL24)  # [16, num_tiles*16]
    # Transpose back to [num_tiles, 16, 16] row-major (tile row = k, tile col = n)
    q_i8_tiles = q_i8_nk.T.reshape(num_tiles, 16, 16)
    q_w_int8 = (q_i8_tiles.astype(np.float32) * float(S_FIX) / float(scale)).reshape(B, 32)

    # Ordered per-block MSE via sum64_rows
    err_i8 = (x_np.astype(np.float64) - q_w_int8.astype(np.float64)) ** 2
    bmse_i8 = sum64_rows(torch.from_numpy(err_i8)).numpy() / 32.0
    err_f16 = (x_np.astype(np.float64) - q_w_fp16.astype(np.float64)) ** 2
    bmse_f16 = sum64_rows(torch.from_numpy(err_f16)).numpy() / 32.0

    return {
        "scale": float(scale),
        "trellis": trellis,
        "w_hat_int8": q_w_int8,
        "w_hat_fp16": q_w_fp16,
        "block_mse_int8": bmse_i8,
        "block_mse_fp16": bmse_f16,
        "mse_int8": float(sum64(bmse_i8) / B),
        "mse_fp16": float(sum64(bmse_f16) / B),
        "elapsed_s": float(elapsed),
    }
