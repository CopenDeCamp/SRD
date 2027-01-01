#!/usr/bin/env python3
"""End-to-end SRD-Trellis v3.2 PTQ & shelf-ready ``srdt_v3`` exporter for DFlash2 Draft Models
(e.g. ``Muse-Glimmer-1.5-30B-assistant``).

Follows SRD-Trellis v3.2 rules strictly:
  - Pure orthogonal balancing ONLY: ``no_whitening=True``, ``sv_row_balance=True``,
    ``two_pass_h128=True`` on ``self_attn.o_proj`` and ``mlp.down_proj`` (1-pass ``H128`` on
    ``fc``, ``q/k/v``, ``conv.kernel_projection``, ``mlp.gate/up``).
  - Shared pure-sign ``su`` across ``{q_proj, k_proj, v_proj}`` and ``{mlp.gate_proj, mlp.up_proj}``
    for 1-launch ``wmma_kcoop_multi`` fusion in ``shelf`` ``DFlash2Executor``.
  - ``--propagate-quant`` across ``fc`` and all 5 DFlash2 layers using real Target 5-tap hidden
    states and exact non-causal GQA + dynamic grouped convolution block-drafting activations.
  - All floating-point scalar/row reductions use ``srdt.numeric.sum64`` / ``sum64_rows``.
  - Bit-exact CPU decode verification on all 46/46 quantized modules at export.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers
from safetensors import safe_open
from safetensors.torch import save_file
from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask

ROOT = Path("/home/zen/work/SRD")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from export_srdt_v3_muse import _decode_srdt_v3_band_cpu
from quantize_muse_srdt_418 import (
    CB4_UNIT_PATH,
    SRDTFrozenQADLinear,
    align_3band_counts,
    atomic_torch_save,
)
from srdt.codec import CODEBOOK_SIZE, DITHER_BIAS, load_or_train_codebook
from srdt.export import (
    SRDT_V3_FORMAT_VERSION,
    compute_srdt_v3_band_perm,
    pack_srdt_v3_payload_bytes,
)
from srdt.ldlq import block_ldl
from srdt.numeric import mm64, sum64, sum64_rows
from srdt.rotation import (
    apply_hadamard_2pass_right_f64,
    apply_hadamard_left_f64,
    apply_hadamard_right_f64,
    make_sign_vector,
    rotate_hessian,
    rotate_hessian_2pass,
    sylvester_hadamard,
)
from srdt.srd3b_i8 import load_or_train_codebook_3b_i8
from srdt.trellis import (
    DEFAULT_CB4_UNIT_PATH,
    build_nested_shared_tp4096,
    build_srdt_context,
    load_srdt_lib,
    pack_dense_int8_wm,
)

# High-acceptance SRDT-v3.2 tier table for DFlash2 2.77B block drafter (~4.74 bpw)
TIER_SPECS: Dict[str, Tuple[str, float, float]] = {
    "dense_i8": ("dense", 1.0, 0.0),
    "srdt5b_2d": ("4b", 0.02, 0.98),
    "srdt5b": ("4b", 0.0, 1.0),
    "srdt4b_1d50m": ("4b", 0.01, 0.50),
    "srdt4b_1d20m": ("4b", 0.01, 0.20),
}

CAL_BLOCK_STARTS: Tuple[int, ...] = (
    64, 128, 192, 256, 320, 384, 448, 512, 576, 640, 704, 768, 832, 896,
)
HOLDOUT_BLOCK_STARTS: Tuple[int, ...] = (352, 672, 960)


def dflash2_rmsnorm_bf16(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Exact match to ``shelf`` ``dflash2_rmsnorm_group_body`` (direct ``w * round_bf16(x * rsqrt)``)."""
    orig_shape = x.shape
    g = int(weight.shape[-1])
    xf = x.reshape(-1, g).to(torch.float32)
    ms = sum64_rows((xf * xf).to(torch.float64)).to( device=x.device, dtype=torch.float32) / float(g)
    inv = torch.rsqrt(ms + eps).unsqueeze(-1)
    norm_bf16 = (xf * inv).to(torch.bfloat16).to(torch.float32)
    wf = weight.to(device=x.device, dtype=torch.bfloat16).to(torch.float32)
    out = (norm_bf16 * wf.unsqueeze(0)).to(torch.bfloat16)
    return out.reshape(orig_shape)


def dflash2_rope_bf16(
    x: torch.Tensor,
    positions: torch.Tensor,
    head_dim: int,
    theta: float,
) -> torch.Tensor:
    """Exact match to ``shelf`` ``dflash2_rope_pair_values`` (NeoX half-split, FP64 inv_freq)."""
    # x: [..., n_heads, head_dim], positions: [...]
    half = head_dim // 2
    pairs = torch.arange(half, device=x.device, dtype=torch.float64)
    inv_freq = torch.pow(float(theta), -2.0 * pairs / float(head_dim))
    angles = positions.to(torch.float64).unsqueeze(-1) * inv_freq  # [..., half]
    cos_b = torch.cos(angles).to(torch.bfloat16).to(torch.float32).unsqueeze(-2)
    sin_b = torch.sin(angles).to(torch.bfloat16).to(torch.float32).unsqueeze(-2)
    xf = x.to(torch.float32)
    x1 = xf[..., :half]
    x2 = xf[..., half:]
    p1 = (x1 * cos_b).to(torch.bfloat16).to(torch.float32)
    p2 = (x2 * sin_b).to(torch.bfloat16).to(torch.float32)
    p3 = (x2 * cos_b).to(torch.bfloat16).to(torch.float32)
    p4 = (x1 * sin_b).to(torch.bfloat16).to(torch.float32)
    y1 = (p1 - p2).to(torch.bfloat16)
    y2 = (p3 + p4).to(torch.bfloat16)
    return torch.cat([y1, y2], dim=-1)


def dflash2_dynamic_conv_step(
    inp: torch.Tensor,          # [B_blk, L_blk, H] BF16
    dyn: torch.Tensor,          # [B_blk, L_blk, 2, 2, G] BF16
    base_kernel: torch.Tensor,  # [2, 2, H] BF16
    group_size: int,
    phase: int,
) -> torch.Tensor:
    """Exact match to ``shelf`` ``grouped_dynamic_conv_vec4_kernel`` (row 0 has_prev=False, row>=1 True)."""
    xf = inp.to(torch.float32)
    bk = base_kernel.to(device=inp.device, dtype=torch.bfloat16).to(torch.float32)
    d0 = dyn[:, :, phase, 0, :].to(torch.float32).repeat_interleave(group_size, dim=-1)
    t0 = (xf * bk[phase, 0].view(1, 1, -1)).to(torch.bfloat16).to(torch.float32)
    acc = (t0 + d0 * xf).to(torch.bfloat16).to(torch.float32)
    if inp.shape[1] > 1:
        x_prev = xf[:, :-1, :]
        d1 = dyn[:, 1:, phase, 1, :].to(torch.float32).repeat_interleave(group_size, dim=-1)
        t1 = (x_prev * bk[phase, 1].view(1, 1, -1)).to(torch.bfloat16).to(torch.float32)
        o1 = (acc[:, 1:, :] + t1).to(torch.bfloat16).to(torch.float32)
        acc_tail = (o1 + d1 * x_prev).to(torch.bfloat16)
        return torch.cat([acc[:, :1, :].to(torch.bfloat16), acc_tail], dim=1)
    return acc.to(torch.bfloat16)


def dflash2_attention_batch(
    q_proj_out: torch.Tensor,      # [N_blk, B_sz, Q_dim] BF16
    k_blk_out: torch.Tensor,       # [N_blk, B_sz, KV_dim] BF16
    v_blk_out: torch.Tensor,       # [N_blk, B_sz, KV_dim] BF16
    k_ctx_all: torch.Tensor,       # [N_seq, S, KV_dim] BF16 (already k_norm + rope applied!)
    v_ctx_all: torch.Tensor,       # [N_seq, S, KV_dim] BF16
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    block_starts: Tuple[int, ...],
    q_heads: int,
    kv_heads: int,
    head_dim: int,
    eps: float,
    rope_theta: float,
    sliding_window: int,
) -> torch.Tensor:
    """Exact DFlash2 non-causal GQA attention over ``[0..b0-1]`` context + ``[b0..b0+B_sz-1]`` block."""
    dev = q_proj_out.device
    n_seq = int(k_ctx_all.shape[0])
    n_win = len(block_starts)
    b_sz = int(q_proj_out.shape[1])
    assert int(q_proj_out.shape[0]) == n_seq * n_win
    gqa = q_heads // kv_heads
    scale = 1.0 / math.sqrt(float(head_dim))

    q_shaped = q_proj_out.view(n_seq, n_win, b_sz, q_heads, head_dim)
    kb_shaped = k_blk_out.view(n_seq, n_win, b_sz, kv_heads, head_dim)
    vb_shaped = v_blk_out.view(n_seq, n_win, b_sz, kv_heads, head_dim)

    out_chunks: List[torch.Tensor] = []
    for w_idx, b0 in enumerate(block_starts):
        pos_b = torch.arange(b0, b0 + b_sz, device=dev, dtype=torch.long).unsqueeze(0).expand(n_seq, b_sz)
        qw = dflash2_rmsnorm_bf16(q_shaped[:, w_idx], q_norm_w, eps)
        qw = dflash2_rope_bf16(qw, pos_b, head_dim, rope_theta)  # [n_seq, b_sz, q_heads, D]

        kbw = dflash2_rmsnorm_bf16(kb_shaped[:, w_idx], k_norm_w, eps)
        kbw = dflash2_rope_bf16(kbw, pos_b, head_dim, rope_theta)  # [n_seq, b_sz, kv_heads, D]
        vbw = vb_shaped[:, w_idx]

        c_start = max(0, b0 + b_sz - sliding_window)
        kc = k_ctx_all[:, c_start:b0].view(n_seq, b0 - c_start, kv_heads, head_dim)
        vc = v_ctx_all[:, c_start:b0].view(n_seq, b0 - c_start, kv_heads, head_dim)

        k_cat = torch.cat([kc, kbw], dim=1)  # [n_seq, L_kv, kv_heads, D]
        v_cat = torch.cat([vc, vbw], dim=1)
        if gqa > 1:
            k_cat = k_cat.repeat_interleave(gqa, dim=2)
            v_cat = v_cat.repeat_interleave(gqa, dim=2)

        # [n_seq, q_heads, b_sz, D]
        qt = qw.permute(0, 2, 1, 3).contiguous()
        kt = k_cat.permute(0, 2, 1, 3).contiguous()
        vt = v_cat.permute(0, 2, 1, 3).contiguous()
        ctx_w = F.scaled_dot_product_attention(qt, kt, vt, attn_mask=None, dropout_p=0.0, is_causal=False, scale=scale)
        out_chunks.append(ctx_w.permute(0, 2, 1, 3).reshape(n_seq, b_sz, q_heads * head_dim))

    # Stack back in [n_seq, n_win, b_sz, Q_dim] -> [n_seq * n_win, b_sz, Q_dim]
    return torch.stack(out_chunks, dim=1).reshape(n_seq * n_win, b_sz, q_heads * head_dim).to(torch.bfloat16)


def fast_blocked_ldl_gpu(
    H_in: torch.Tensor,
    block_size: int = 32,
    damp: float = 0.01,
    panel_size: int = 1024,
    max_retries: int = 6,
) -> torch.Tensor:
    """Right-looking blocked Cholesky + batched ``bmm`` block-LDL on GPU (1.6s at K=33,280 vs 25m rocSOLVER)."""
    dev = H_in.device
    K = int(H_in.shape[0])
    m = K // block_size
    H_sym = (0.5 * (H_in.to(torch.float32) + H_in.to(torch.float32).t())).contiguous()
    diag_mean = sum64(torch.diag(H_sym).to(torch.float64)) / float(K)
    if not math.isfinite(diag_mean) or diag_mean <= 0.0:
        return torch.eye(K, dtype=torch.float32, device=dev)

    cur_damp = float(damp)
    chol: Optional[torch.Tensor] = None
    for _ in range(max_retries):
        L = H_sym.clone()
        L.diagonal().add_(cur_damp * diag_mean)
        ok = True
        for j in range(0, K, panel_size):
            jb = min(j + panel_size, K)
            L_jj, info = torch.linalg.cholesky_ex(L[j:jb, j:jb])
            if int(info.item()) != 0:
                ok = False
                break
            L[j:jb, j:jb] = L_jj
            if jb < K:
                L_21 = torch.linalg.solve_triangular(L_jj, L[jb:, j:jb].t(), upper=False).t()
                L[jb:, j:jb] = L_21
                L[jb:, jb:].addmm_(L_21, L_21.t(), beta=1.0, alpha=-1.0)
        if ok:
            L.tril_()
            chol = L
            break
        del L
        cur_damp *= 2.0

    if chol is None:
        L_fallback, _ = block_ldl(H_sym, block_size=block_size, damp=cur_damp, math_mode="fast_fp32")
        return L_fallback.cpu()

    idx = torch.arange(m, device=dev)
    c_diags = chol.view(m, block_size, m, block_size)[idx, :, idx, :]
    c_invs = torch.linalg.inv(c_diags)
    L_out = (
        torch.bmm(chol.view(K, m, block_size).transpose(0, 1).contiguous(), c_invs)
        .transpose(0, 1)
        .reshape(K, K)
        .contiguous()
    )
    del chol, c_diags, c_invs, H_sym
    L_blk = L_out.view(m, block_size, m, block_size)
    mask_upper = torch.triu(torch.ones((m, m), dtype=torch.bool, device=dev), diagonal=0)
    L_blk.masked_fill_(mask_upper[:, None, :, None], 0.0)
    L_blk[idx, :, idx, :] = torch.eye(block_size, dtype=torch.float32, device=dev)
    return L_out.cpu()


@torch.no_grad()
def quantize_3band_sharded_multigpu(
    W_rot_cpu: torch.Tensor,
    L_d_cpu: torch.Tensor,
    family: str,
    dense_frac: float,
    mid_frac: float,
    dense_shards: int,
    ctx_by_gpu: Dict[int, Dict[int, Any]],
    streams_by_gpu: Dict[int, torch.cuda.Stream],
    lib: Any,
) -> Dict[str, Any]:
    """Bit-exact 4-GPU row-group-sharded 3-Band 32-col Block-LDLQ encoder."""
    n_gpus = len(ctx_by_gpu)
    N, K = int(W_rot_cpu.shape[0]), int(W_rot_cpu.shape[1])
    K32 = K // 32
    S = int(dense_shards)
    shard_n = N // S

    if family == "dense":
        nd_s, nm_s, nb_s = shard_n, 0, 0
        mid_mode, base_mode = 5, 4
    elif family == "4b":
        nd_s, nm_s, nb_s = align_3band_counts(shard_n, dense_frac, mid_frac, align=32)
        mid_mode, base_mode = 5, 4
    elif family == "3b":
        nd_s, nm_s, nb_s = align_3band_counts(shard_n, dense_frac, mid_frac, align=32)
        mid_mode, base_mode = 4, 3
    else:
        raise ValueError(f"Unknown family={family!r}")

    eff_bpw = (8.0 * nd_s + float(mid_mode) * nm_s + float(base_mode) * nb_s) / float(shard_n)

    den_rows: List[int] = []
    mid_rows: List[int] = []
    base_rows: List[int] = []
    for s in range(S):
        r0 = s * shard_n
        if nd_s > 0:
            den_rows.extend(range(r0, r0 + nd_s))
        if nm_s > 0:
            mid_rows.extend(range(r0 + nd_s, r0 + nd_s + nm_s))
        if nb_s > 0:
            base_rows.extend(range(r0 + nd_s + nm_s, r0 + shard_n))

    n_den_tot = len(den_rows)
    n_mid_tot = len(mid_rows)
    n_base_tot = len(base_rows)

    dev0 = torch.device("cuda:0")
    W0 = W_rot_cpu.to(dev0, torch.float32)
    w_rms = torch.sqrt(sum64_rows(W0.to(torch.float64).pow(2)) / float(K)).to(dev0, torch.float32).clamp_min(1e-8)
    row_scales = torch.empty((N,), dtype=torch.float32, device=dev0)
    if n_den_tot > 0:
        di = torch.tensor(den_rows, dtype=torch.long, device=dev0)
        sd = (W0.index_select(0, di).abs().amax(dim=1) / 127.0).clamp_min(1e-7).to(torch.float16).to(torch.float32)
        row_scales.index_copy_(0, di, sd)
    if n_mid_tot > 0:
        mi = torch.tensor(mid_rows, dtype=torch.long, device=dev0)
        sm = (w_rms.index_select(0, mi) * ctx_by_gpu[0][mid_mode].base_scale).clamp_min(1e-7).to(torch.float16).to(torch.float32)
        row_scales.index_copy_(0, mi, sm)
    if n_base_tot > 0:
        bi = torch.tensor(base_rows, dtype=torch.long, device=dev0)
        sb = (w_rms.index_select(0, bi) * ctx_by_gpu[0][base_mode].base_scale).clamp_min(1e-7).to(torch.float16).to(torch.float32)
        row_scales.index_copy_(0, bi, sb)
    row_scales_cpu = row_scales.cpu()
    del W0, w_rms, row_scales

    def _encode_single_band_sharded(row_indices: List[int], mode_or_dense: int) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        n_tot = len(row_indices)
        idx_t = torch.tensor(row_indices, dtype=torch.long)
        W_band = W_rot_cpu.index_select(0, idx_t).contiguous()
        sc_band = row_scales_cpu.index_select(0, idx_t).contiguous()
        n_rg_tot = n_tot // 32
        active_gpus = min(n_gpus, max(1, n_rg_tot))
        rg_splits = [(g * n_rg_tot) // active_gpus for g in range(active_gpus + 1)]

        def _worker(g_id: int) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
            rg0, rg1 = rg_splits[g_id], rg_splits[g_id + 1]
            r0, r1 = rg0 * 32, rg1 * 32
            n_r = r1 - r0
            n_rg = rg1 - rg0
            if n_r == 0:
                return torch.empty((0, K), dtype=torch.int8), {}
            dev = torch.device(f"cuda:{g_id}")
            st = streams_by_gpu[g_id]
            with torch.cuda.device(dev):
                with torch.cuda.stream(st):
                    W_sub = W_band[r0:r1].to(dev, torch.float32)
                    sc_sub = sc_band[r0:r1].to(dev, torch.float32)
                    L_loc = L_d_cpu.to(dev, torch.float32)
                    E_sub = torch.zeros_like(W_sub)
                    Q_i8 = torch.empty((n_r, K), dtype=torch.int8, device=dev)

                    if mode_or_dense == 8:
                        for bj in range(K32 - 1, -1, -1):
                            c0, c1 = bj * 32, (bj + 1) * 32
                            blk = W_sub[:, c0:c1] + E_sub[:, c1:] @ L_loc[c1:, c0:c1] if bj < K32 - 1 else W_sub[:, c0:c1]
                            qd = torch.round(blk / sc_sub.unsqueeze(1)).clamp(-127.0, 127.0)
                            qd_i8 = qd.to(torch.int8)
                            Q_i8[:, c0:c1] = qd_i8
                            E_sub[:, c0:c1] = W_sub[:, c0:c1] - qd * sc_sub.unsqueeze(1)
                        st.synchronize()
                        q_cpu = Q_i8.cpu()
                        del W_sub, sc_sub, L_loc, E_sub, Q_i8
                        return q_cpu, {}

                    mode = mode_or_dense
                    ctx = ctx_by_gpu[g_id][mode]
                    b_cap = 32 if mode == 5 else 128
                    cost0 = torch.empty((min(b_cap, n_rg), 65536), dtype=torch.int32, device=dev)
                    cost1 = torch.empty((min(b_cap, n_rg), 65536), dtype=torch.int32, device=dev)
                    bp_buf = torch.empty((256, min(b_cap, n_rg), 65536 if mode == 5 else 4096), dtype=torch.uint8, device=dev)
                    out_i8 = torch.empty((n_rg, 256), dtype=torch.int32, device=dev)
                    if mode == 3:
                        p0 = torch.empty((n_rg, 32), dtype=torch.int32, device=dev)
                        p1 = torch.empty((n_rg, 32, 2), dtype=torch.int32, device=dev)
                        chunks: Dict[str, List[Any]] = {"s3_st": [None] * K32, "s3_pv": [None] * K32}
                    elif mode == 4:
                        p0 = torch.empty((n_rg, 32, 4), dtype=torch.int32, device=dev)
                        p1 = None
                        chunks = {"s4_u4": [None] * K32}
                    else:
                        p0 = torch.empty((n_rg, 32, 2), dtype=torch.int32, device=dev)
                        p1 = torch.empty((n_rg, 32, 3), dtype=torch.int32, device=dev)
                        chunks = {"s5_st2": [None] * K32, "s5_m0": [None] * K32, "s5_m12": [None] * K32}

                    st_ptr = int(st.cuda_stream)
                    for bj in range(K32 - 1, -1, -1):
                        c0, c1 = bj * 32, (bj + 1) * 32
                        blk = W_sub[:, c0:c1] + E_sub[:, c1:] @ L_loc[c1:, c0:c1] if bj < K32 - 1 else W_sub[:, c0:c1]
                        x_q1 = (torch.round(2.0 * (blk / sc_sub.unsqueeze(1))).to(torch.int32) + 2 * DITHER_BIAS).view(n_rg, 256, 4).contiguous()
                        for b0 in range(0, n_rg, b_cap):
                            b1 = min(n_rg, b0 + b_cap)
                            rc = lib.srdt_encode_batch(
                                mode, ctx.k_grid, ctx.kb,
                                x_q1[b0:b1].data_ptr(), ctx.grid_d.data_ptr(), ctx.axis_d.data_ptr(),
                                ctx.tp_i8x4_d.data_ptr(), ctx.tp_biased_d.data_ptr(),
                                cost0.data_ptr(), cost1.data_ptr(), bp_buf.data_ptr(),
                                out_i8[b0:b1].data_ptr(),
                                p0[b0:b1].data_ptr(),
                                p1[b0:b1].data_ptr() if p1 is not None else 0,
                                b1 - b0, 256, st_ptr,
                            )
                            if rc != 0:
                                raise RuntimeError(f"srdt_encode_batch(mode={mode}, kb={ctx.kb}) failed rc={rc}")
                        if mode == 3:
                            chunks["s3_st"][bj] = p0.reshape(n_r).cpu()
                            chunks["s3_pv"][bj] = p1.reshape(n_r, 2).cpu()
                        elif mode == 4:
                            chunks["s4_u4"][bj] = p0.reshape(n_r, 4).cpu()
                        else:
                            chunks["s5_st2"][bj] = p0.reshape(n_r, 2).cpu()
                            p3 = p1.reshape(n_r, 3)
                            chunks["s5_m0"][bj] = p3[:, 0].cpu()
                            chunks["s5_m12"][bj] = p3[:, 1:3].cpu()
                        qi8_b = out_i8.view(torch.int8).view(n_r, 32)
                        Q_i8[:, c0:c1] = qi8_b
                        E_sub[:, c0:c1] = W_sub[:, c0:c1] - qi8_b.to(torch.float32) * sc_sub.unsqueeze(1)

                    st.synchronize()
                    packed_sub = {k: torch.stack(v, dim=0).contiguous() for k, v in chunks.items()}
                    q_cpu = Q_i8.cpu()
                    del W_sub, sc_sub, L_loc, E_sub, Q_i8, cost0, cost1, bp_buf, out_i8, p0, p1
                    return q_cpu, packed_sub

        with ThreadPoolExecutor(max_workers=active_gpus) as pool:
            parts = list(pool.map(_worker, range(active_gpus)))
        non_empty = [p for p in parts if p[0].shape[0] > 0]
        q_band_i8 = torch.cat([p[0] for p in non_empty], dim=0).contiguous()
        if mode_or_dense == 8:
            d_pack = pack_dense_int8_wm(q_band_i8.to(dev0))
            return q_band_i8, {"den_lo": d_pack["den_lo"].cpu(), "den_hi": d_pack["den_hi"].cpu()}
        keys = list(non_empty[0][1].keys())
        merged_wm = {k: torch.cat([p[1][k] for p in non_empty], dim=1).contiguous() for k in keys}
        return q_band_i8, merged_wm

    W_hat_i8_cpu = torch.empty((N, K), dtype=torch.int8)
    payload_wm: Dict[str, torch.Tensor] = {}
    if n_den_tot > 0:
        qd_i8, d_wm = _encode_single_band_sharded(den_rows, 8)
        W_hat_i8_cpu.index_copy_(0, torch.tensor(den_rows, dtype=torch.long), qd_i8)
        payload_wm.update(d_wm)
    if n_mid_tot > 0:
        qm_i8, m_wm = _encode_single_band_sharded(mid_rows, mid_mode)
        W_hat_i8_cpu.index_copy_(0, torch.tensor(mid_rows, dtype=torch.long), qm_i8)
        payload_wm.update(m_wm)
    if n_base_tot > 0:
        qb_i8, b_wm = _encode_single_band_sharded(base_rows, base_mode)
        W_hat_i8_cpu.index_copy_(0, torch.tensor(base_rows, dtype=torch.long), qb_i8)
        payload_wm.update(b_wm)

    for g in range(n_gpus):
        with torch.cuda.device(g):
            torch.cuda.empty_cache()

    return {
        "w_hat_i8": W_hat_i8_cpu,
        "row_scales": row_scales_cpu.to(torch.float16),
        "payload_wm": payload_wm,
        "band_counts_per_shard": (nd_s, nm_s, nb_s),
        "band_sizes": (n_den_tot, n_mid_tot, n_base_tot),
        "family": family,
        "eff_bpw": eff_bpw,
    }


@torch.no_grad()
def quantize_single_srdt_v32_matrix(
    name: str,
    W_orig_cpu: torch.Tensor,    # [N, K] BF16 or FP32
    H_w_cpu: torch.Tensor,       # [K, K] FP32 symmetric Gram (E[x x^T])
    su_tag: str,
    tier: str,
    two_pass_h128: bool,
    dense_shards: int,
    worker_gpu: int,
    ctx_by_gpu: Dict[int, Dict[int, Any]],
    lib: Any,
    streams_by_gpu: Dict[int, torch.cuda.Stream],
    H128_dev: torch.Tensor,
    H32_dev: torch.Tensor,
) -> Tuple[Dict[str, Any], SRDTFrozenQADLinear]:
    """Quantize one matrix under pure-orthogonal SRDT-v3.2 (sv_row_balance + optional h128_2pass)."""
    wdev = torch.device(f"cuda:{worker_gpu}")
    family, dense_frac, mid_frac = TIER_SPECS[tier]
    N, K = int(W_orig_cpu.shape[0]), int(W_orig_cpu.shape[1])
    shard_n = N // dense_shards

    with torch.cuda.device(wdev):
        su_sign64 = make_sign_vector(K, 2026, su_tag).to(dtype=torch.float64)
        su_fp16 = su_sign64.to(dtype=torch.float16)
        su_f32_dev = su_sign64.to(device=wdev, dtype=torch.float32)

        H_w_d = 0.5 * (H_w_cpu.to(wdev, torch.float32) + H_w_cpu.to(wdev, torch.float32).t())
        if two_pass_h128:
            H_rot = rotate_hessian_2pass(
                H_w_d, su_f32_dev, 128, device=wdev, return_device=True, math_mode="fast_fp32",
            ).to(wdev, torch.float32)
        else:
            H_rot = rotate_hessian(
                H_w_d, su_f32_dev, 128, device=wdev, return_device=True, math_mode="fast_fp32",
            ).to(wdev, torch.float32)
        L0_cpu = fast_blocked_ldl_gpu(H_rot, block_size=32, damp=0.01)

        W_orig = W_orig_cpu.to(device=wdev, dtype=torch.float32)
        wh = F.linear(W_orig, H_w_d)  # W_orig @ H_w_d^T == W_orig @ H_w_d (symmetric)
        row_sens = sum64_rows((wh * W_orig).to(torch.float64)).clamp_min(0.0).cpu().numpy()
        del wh, H_w_d

        row_perm = np.empty(N, dtype=np.int64)
        for s in range(dense_shards):
            r0, r1 = s * shard_n, (s + 1) * shard_n
            order = np.argsort(-row_sens[r0:r1], kind="stable")
            row_perm[r0:r1] = r0 + order
        inv_perm = np.empty(N, dtype=np.int64)
        inv_perm[row_perm] = np.arange(N, dtype=np.int64)

        W_perm = W_orig.index_select(0, torch.from_numpy(row_perm).to(wdev))
        sv_sign = make_sign_vector(N, 2026, f"{name}:v").to(wdev, torch.float32)
        r_rms = torch.sqrt(sum64_rows(W_perm.to(torch.float64).pow(2)) / float(K)).to(wdev, torch.float32).clamp_min(1e-8)
        r_blk = r_rms.view(N // 32, 32)
        r_med = r_blk.median(dim=1, keepdim=True).values.clamp_min(1e-8)
        sv_mag = torch.clamp(r_blk / r_med, 0.25, 4.0).reshape(N)
        sv_fp16 = (sv_sign * sv_mag).to(torch.float16)
        sv_f32 = sv_fp16.to(torch.float32)

        W_rot = (W_perm / sv_f32.unsqueeze(1)) * su_f32_dev.unsqueeze(0)
        W_rot = apply_hadamard_left_f64(W_rot, 32, device=wdev, math_mode="fast_fp32")
        if two_pass_h128:
            W_rot = apply_hadamard_2pass_right_f64(W_rot, 128, device=wdev, math_mode="fast_fp32").contiguous()
        else:
            W_rot = apply_hadamard_right_f64(W_rot, 128, device=wdev, math_mode="fast_fp32").contiguous()

        qres = quantize_3band_sharded_multigpu(
            W_rot.cpu(), L0_cpu,
            family=family,
            dense_frac=dense_frac,
            mid_frac=mid_frac,
            dense_shards=dense_shards,
            ctx_by_gpu=ctx_by_gpu,
            streams_by_gpu=streams_by_gpu,
            lib=lib,
        )

        w_hat_f32 = qres["w_hat_i8"].to(wdev, torch.float32) * qres["row_scales"].to(wdev, torch.float32).unsqueeze(1)
        df = W_rot - w_hat_f32
        W_eval = apply_hadamard_left_f64(W_rot, 32, device=wdev, math_mode="fast_fp32") * sv_f32.unsqueeze(1)
        df_eval = apply_hadamard_left_f64(df, 32, device=wdev, math_mode="fast_fp32") * sv_f32.unsqueeze(1)
        lsig = sum64(sum64_rows((F.linear(W_eval, H_rot) * W_eval).to(torch.float64)))
        lerr = sum64(sum64_rows((F.linear(df_eval, H_rot) * df_eval).to(torch.float64)))
        lwsig = sum64(sum64_rows(W_eval.to(torch.float64).pow(2)))
        lwerr = sum64(sum64_rows(df_eval.to(torch.float64).pow(2)))
        h_sqnr = 10.0 * math.log10(max(lsig, 1e-30) / max(lerr, 1e-30))
        w_sqnr = 10.0 * math.log10(max(lwsig, 1e-30) / max(lwerr, 1e-30))
        del H_rot, W_orig, W_perm, W_rot, w_hat_f32, df, W_eval, df_eval, L0_cpu

        mu_zero = torch.zeros((K,), dtype=torch.float32)
        mb_zero = torch.zeros((N,), dtype=torch.float32)
        inv_perm_t = torch.from_numpy(inv_perm)
        qmod = SRDTFrozenQADLinear(
            K, N, qres["w_hat_i8"], qres["row_scales"],
            mu_zero, su_fp16.to(torch.float32), sv_fp16.to(torch.float32), mb_zero, inv_perm_t,
            H128_dev, H32_dev, wdev,
            use_whitening=False,
            two_pass_h128=two_pass_h128,
        )
        rec = {
            "name": name,
            "N": N,
            "K": K,
            "dense_shards": dense_shards,
            "two_pass_h128": two_pass_h128,
            "codec_version": "srdt_v3.1",
            "w_hat_i8": qres["w_hat_i8"].cpu(),
            "row_scales": qres["row_scales"].cpu(),
            "su_fp16": su_fp16.cpu(),
            "sv": sv_fp16.cpu(),
            "inv_perm": inv_perm_t.cpu(),
            "payload_wm": {pk: pv.cpu() for pk, pv in qres["payload_wm"].items()},
            "meta": {
                "tier": tier,
                "family": family,
                "band_sizes": qres["band_sizes"],
                "eff_bpw": qres["eff_bpw"],
                "w_sqnr_db": round(w_sqnr, 3),
                "h_sqnr_db": round(h_sqnr, 3),
            },
        }
        torch.cuda.empty_cache()
        return rec, qmod


def compute_gram_gpu(x_bf16: torch.Tensor, dev: torch.device, chunk_rows: int = 8192) -> torch.Tensor:
    """Compute ``(X^T X) / N_rows`` in FP32 on ``dev`` with bounded transient VRAM."""
    K = int(x_bf16.shape[-1])
    x2d = x_bf16.reshape(-1, K)
    n_rows = int(x2d.shape[0])
    gram = torch.zeros((K, K), dtype=torch.float32, device=dev)
    alpha = 1.0 / float(max(n_rows, 1))
    for r0 in range(0, n_rows, chunk_rows):
        xc = x2d[r0 : r0 + chunk_rows].to(device=dev, dtype=torch.float32)
        gram.addmm_(xc.t(), xc, beta=1.0, alpha=alpha)
        del xc
    return 0.5 * (gram + gram.t()).cpu()


def export_dflash2_srdt_v3(
    all_records: Dict[str, Dict[str, Any]],
    draft_tensors: Dict[str, torch.Tensor],
    cb4_unit: np.ndarray,
    cb3_unit: np.ndarray,
    e2e_sqnr_db: float,
    mean_cos: float,
    draft_dir: Path,
    work_dir: Path,
    out_dir: Path,
    t_start: float,
) -> None:
    """Export shelf-ready ``srdt_v3`` directory with 46/46 CPU bit-exact decode verification."""
    _, tp_biased_u32 = build_nested_shared_tp4096(cb4_unit, cb3_unit)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_tensors: Dict[str, torch.Tensor] = {
        "srd.tp_biased": torch.from_numpy(np.ascontiguousarray(tp_biased_u32.view(np.int32)).copy()),
    }
    quantized_layers_meta: Dict[str, Dict[str, Any]] = {}
    quantized_weight_keys: set[str] = set()
    weighted_bits_list: List[float] = []
    total_params = 0

    for prefix, md in sorted(all_records.items()):
        quantized_weight_keys.add(f"{prefix}.weight")
        N = int(md["N"])
        K = int(md["K"])
        dense_shards = int(md["dense_shards"])
        meta = md["meta"]
        n_den, n_mid, n_base = (int(x) for x in meta["band_sizes"])
        base_bits = 3 if str(meta["family"]) == "3b" else 4
        mid_bits = 4 if base_bits == 3 else 5

        band_perm = compute_srdt_v3_band_perm(N, dense_shards, n_den, n_mid, n_base)
        band_perm_t = torch.from_numpy(band_perm)
        inv_band_perm = np.argsort(band_perm).astype(np.int64)

        scales_fp16 = md["row_scales"].cpu().to(torch.float32).index_select(0, band_perm_t).to(torch.float16).contiguous()
        sv_fp16 = md["sv"].cpu().to(torch.float32).index_select(0, band_perm_t).to(torch.float16).contiguous()
        su_fp16 = md["su_fp16"].cpu().to(torch.float16).contiguous()
        orig_inv_perm = md["inv_perm"].cpu().to(torch.int64).numpy()
        exp_inv_perm = np.ascontiguousarray(inv_band_perm[orig_inv_perm], dtype=np.int64)
        has_inv_row_perm = not np.array_equal(exp_inv_perm, np.arange(N, dtype=np.int64))

        payload_wm_cpu = {pk: pv.cpu() for pk, pv in md["payload_wm"].items()}
        payload_u8 = pack_srdt_v3_payload_bytes(payload_wm_cpu, K, n_den, n_mid, n_base, base_bits)
        dec_i8 = _decode_srdt_v3_band_cpu(payload_u8.numpy(), tp_biased_u32, K, n_den, n_mid, n_base, base_bits)
        ref_i8 = md["w_hat_i8"].cpu().numpy()[band_perm]
        if not np.array_equal(dec_i8, ref_i8):
            n_diff = int(np.sum(dec_i8 != ref_i8))
            raise RuntimeError(f"CPU bit-exact decode FAILED on {prefix}: {n_diff}/{dec_i8.size} mismatches")

        out_tensors[f"{prefix}.weight_payload"] = payload_u8
        out_tensors[f"{prefix}.scales"] = scales_fp16
        out_tensors[f"{prefix}.su"] = su_fp16
        out_tensors[f"{prefix}.sv"] = sv_fp16
        if has_inv_row_perm:
            out_tensors[f"{prefix}.inv_row_perm"] = torch.from_numpy(exp_inv_perm)

        eff_bpw = (8.0 * n_den + float(mid_bits) * n_mid + float(base_bits) * n_base) / float(N)
        total_params += N * K
        weighted_bits_list.append(float(N * K) * eff_bpw)
        two_pass = bool(md["two_pass_h128"])
        quantized_layers_meta[prefix] = {
            "in_features": K,
            "out_features": N,
            "had_k": 128,
            "had_n": 32,
            "input_transform": "h128_2pass" if two_pass else "h128",
            "dmode": 0,
            "scale_mode": "per_channel",
            "scale_dtype": "fp16",
            "rot_scale_dtype": "fp16",
            "trellis_version": 3,
            "base_bits": base_bits,
            "mid_bits": mid_bits,
            "dense_rows": n_den,
            "mid_rows": n_mid,
            "base_rows": n_base,
            "has_su": True,
            "has_sv": True,
            "has_inv_row_perm": has_inv_row_perm,
            "has_act_mu": False,
            "has_mean_bias": False,
            "has_s_in": False,
            "has_bias": False,
            "heterogeneous_bands": False,
            "tier": str(meta["tier"]),
            "effective_bpw": round(eff_bpw, 6),
        }

    other_keys: List[str] = []
    for k, t_cpu in sorted(draft_tensors.items()):
        if k in quantized_weight_keys:
            continue
        out_tensors[k] = t_cpu.cpu()
        other_keys.append(k)

    avg_bpw = sum64(torch.tensor(weighted_bits_list, dtype=torch.float64)) / float(total_params)
    weights_path = out_dir / "srd_model.safetensors"
    save_file(out_tensors, str(weights_path), metadata={"format": SRDT_V3_FORMAT_VERSION, "codec": "srdt_v3.2"})
    weights_gib = weights_path.stat().st_size / (1024.0 ** 3)

    srd_cfg = {
        "format_version": SRDT_V3_FORMAT_VERSION,
        "codec_version": "srdt_v3.2",
        "codebook_size": CODEBOOK_SIZE,
        "average_bpw": round(avg_bpw, 5),
        "e2e_holdout_sqnr_db": round(e2e_sqnr_db, 3),
        "e2e_holdout_cosine": round(mean_cos, 6),
        "quantized_layers": quantized_layers_meta,
        "other_keys": sorted(other_keys),
    }
    (out_dir / "srd_config.json").write_text(json.dumps(srd_cfg, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    for fname in ("config.json", "LICENSE", "README.md", "USAGE_POLICY.md"):
        src = draft_dir / fname
        if src.is_file():
            shutil.copy2(src, out_dir / fname)

    report = {
        "average_bpw": round(avg_bpw, 5),
        "total_quantized_params": total_params,
        "srd_model_gib": round(weights_gib, 4),
        "e2e_holdout_sqnr_db": round(e2e_sqnr_db, 3),
        "e2e_holdout_cosine": round(mean_cos, 6),
        "modules": {k: v["meta"] for k, v in sorted(all_records.items())},
    }
    (work_dir / "dflash2_srdt_v32_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(
        f"[Export Done] {len(all_records)}/{len(all_records)} modules CPU bit-exact verified! "
        f"avg_bpw={avg_bpw:.4f} | srd_model.safetensors={weights_gib:.3f} GiB | "
        f"total_time={time.perf_counter() - t_start:.1f}s -> {out_dir}",
        flush=True,
    )


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser(description="Quantize DFlash2 Draft Model with SRD-Trellis v3.2 and export srdt_v3.")
    ap.add_argument("--draft-model", type=str, default="models/meta-models/Muse-Glimmer-1.5-30B-assistant")
    ap.add_argument("--target-model", type=str, default="models/meta-models/Muse-Glimmer-1.5-30B")
    ap.add_argument("--corpus-path", type=str, default="datasets/exl3_standard_512k/exl3_standard_512k.u32")
    ap.add_argument("--cal-seqs", type=int, default=128, help="Evenly strided sequences across 512k multi-domain corpus")
    ap.add_argument("--cal-batch-size", type=int, default=4)
    ap.add_argument("--kb-5b", type=int, default=16)
    ap.add_argument("--mlp-tier", type=str, default="srdt4b_1d50m", choices=tuple(TIER_SPECS.keys()))
    ap.add_argument("--work-dir", type=str, default="research/results/MuseGlimmer-1.5-assistant-SRDT-v3.2")
    ap.add_argument("--out-dir", type=str, default="models/srdt/Muse-Glimmer-1.5-30B-assistant-SRDT-v3.2-4.74bpw")
    ap.add_argument(
        "--export-only",
        action="store_true",
        help="Skip Phase A/B and export directly from existing <work-dir>/dflash2_srdt_v32.pt on CPU.",
    )
    args = ap.parse_args()

    t_start = time.perf_counter()
    draft_dir = ROOT / args.draft_model if not Path(args.draft_model).is_absolute() else Path(args.draft_model)
    target_dir = ROOT / args.target_model if not Path(args.target_model).is_absolute() else Path(args.target_model)
    work_dir = ROOT / args.work_dir if not Path(args.work_dir).is_absolute() else Path(args.work_dir)
    out_dir = ROOT / args.out_dir if not Path(args.out_dir).is_absolute() else Path(args.out_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    cb4_path = DEFAULT_CB4_UNIT_PATH if DEFAULT_CB4_UNIT_PATH.is_file() else CB4_UNIT_PATH
    cb4_unit = np.load(cb4_path) if cb4_path.is_file() else load_or_train_codebook(None, 0.0320, 0.96)[0]
    cb3_unit = load_or_train_codebook_3b_i8("raw0")["cb_unit"]

    saved_pt_path = work_dir / "dflash2_srdt_v32.pt"
    if args.export_only:
        if not saved_pt_path.is_file():
            raise FileNotFoundError(f"--export-only requested, but {saved_pt_path} does not exist")
        print(f"[Export-Only] Loading saved quantized checkpoint {saved_pt_path} on CPU...", flush=True)
        ckpt_obj = torch.load(str(saved_pt_path), map_location="cpu", weights_only=False)
        all_records = ckpt_obj["records"]
        e2e_sqnr_db = float(ckpt_obj["e2e_sqnr_db"])
        mean_cos = float(ckpt_obj["e2e_cosine"])
        draft_tensors: Dict[str, torch.Tensor] = {}
        with safe_open(str(draft_dir / "model.safetensors"), framework="pt", device="cpu") as f:
            for k in f.keys():
                draft_tensors[k] = f.get_tensor(k).contiguous()
        export_dflash2_srdt_v3(
            all_records=all_records,
            draft_tensors=draft_tensors,
            cb4_unit=cb4_unit,
            cb3_unit=cb3_unit,
            e2e_sqnr_db=e2e_sqnr_db,
            mean_cos=mean_cos,
            draft_dir=draft_dir,
            work_dir=work_dir,
            out_dir=out_dir,
            t_start=t_start,
        )
        return

    dcfg = json.loads((draft_dir / "config.json").read_text(encoding="utf-8"))
    df_sub = dcfg["dflash_config"]
    tap_layers: List[int] = [int(x) for x in df_sub["target_layer_ids"]]
    max_tap_layer = max(tap_layers)
    block_size = int(df_sub["block_size"])
    mask_token_id = int(df_sub["mask_token_id"])
    conv_group_size = int(df_sub["conv_group_size"])
    hidden_size = int(dcfg["hidden_size"])
    inter_size = int(dcfg["intermediate_size"])
    n_draft_layers = int(dcfg["num_hidden_layers"])
    q_heads = int(dcfg["num_attention_heads"])
    kv_heads = int(dcfg["num_key_value_heads"])
    head_dim = int(dcfg["head_dim"])
    rms_eps = float(dcfg["rms_norm_eps"])
    rope_theta = float(dcfg["rope_parameters"]["rope_theta"])
    sliding_window = int(dcfg.get("sliding_window", 2048))

    n_gpus = min(4, torch.cuda.device_count())
    assert n_gpus >= 1, "Requires at least 1 HIP/CUDA GPU"
    print(
        f"[DFlash2-SRDT-v3.2] GPUs={n_gpus} | draft={draft_dir.name} ({n_draft_layers}L, H={hidden_size}, I={inter_size}) "
        f"| taps={tap_layers} | kb_5b={args.kb_5b} | mlp_tier={args.mlp_tier}",
        flush=True,
    )

    # Load multi-domain calibration token IDs (evenly strided across all 512 sequences = all 6 domains!)
    corpus_path = ROOT / args.corpus_path if not Path(args.corpus_path).is_absolute() else Path(args.corpus_path)
    manifest = json.loads((corpus_path.parent / "manifest.json").read_text(encoding="utf-8"))
    seq_len = int(manifest["seq_len"])
    total_seqs = int(manifest["total_seqs"])
    n_seqs = min(int(args.cal_seqs), total_seqs)
    stride = max(1, total_seqs // n_seqs)
    sel_indices = [i * stride for i in range(n_seqs)]
    arr_u32 = np.memmap(corpus_path, dtype=np.uint32, mode="r").reshape(total_seqs, seq_len)
    cal_ids_cpu = torch.from_numpy(np.array(arr_u32[sel_indices], dtype=np.int64, copy=True))
    print(f"[Phase A] Selected {n_seqs} x {seq_len} = {n_seqs * seq_len:,} multi-domain tokens (stride={stride})", flush=True)

    # Phase A: Capture 5-tap concatenated features + embed_tokens from 30B Target across 4 GPUs
    t_a0 = time.perf_counter()
    target_hf_cfg = json.loads((target_dir / "config.json").read_text(encoding="utf-8"))
    n_target_layers = int(target_hf_cfg.get("text_config", target_hf_cfg)["num_hidden_layers"])
    gpu_splits = [12, 26, 40, n_target_layers] if n_gpus >= 4 else [n_target_layers]
    dmap: Dict[str, int] = {
        "model.language_model.embed_tokens": 0,
        "model.language_model.rotary_emb": 0,
        "model.language_model.norm": n_gpus - 1,
        "lm_head": n_gpus - 1,
        "model.vision_tower": 0,
        "model.vision_adapter": 0,
        "model.vision_projection": 0,
    }
    for i in range(n_target_layers):
        g_idx = 0
        while g_idx + 1 < len(gpu_splits) and i >= gpu_splits[g_idx]:
            g_idx += 1
        dmap[f"model.language_model.layers.{i}"] = min(g_idx, n_gpus - 1)

    print(f"[Phase A] Loading Target {target_dir.name} across {n_gpus} GPUs to extract taps {tap_layers}...", flush=True)
    target_model = transformers.AutoModelForImageTextToText.from_pretrained(
        str(target_dir), dtype=torch.bfloat16, device_map=dmap, low_cpu_mem_usage=True,
    )
    target_model.eval()
    if hasattr(target_model.model, "vision_tower"):
        target_model.model.vision_tower = None
        target_model.model.vision_adapter = None
        target_model.model.vision_projection = None
        gc.collect()
        torch.cuda.empty_cache()

    lm = target_model.model.language_model
    tcfg = lm.config
    embed_weight_cpu = lm.embed_tokens.weight.detach().to(torch.bfloat16).cpu().clone()

    bs = max(1, int(args.cal_batch_size))
    dummy_emb = lm.embed_tokens(cal_ids_cpu[:bs].to("cuda:0"))
    pids = torch.arange(seq_len, device="cuda:0").unsqueeze(0).expand(bs, seq_len).contiguous()
    mkw = {"config": tcfg, "inputs_embeds": dummy_emb, "attention_mask": None, "cache": None, "position_ids": pids}
    masks_cpu = {
        "full_attention": create_causal_mask(**mkw),
        "sliding_attention": create_sliding_window_causal_mask(**mkw),
    }
    masks_cpu = {k: (v.detach().cpu() if v is not None else None) for k, v in masks_cpu.items()}
    pe = lm.rotary_emb(dummy_emb, pids)
    pe_cpu = (pe[0].detach().cpu(), pe[1].detach().cpu())
    pids_cpu = pids.detach().cpu()
    del dummy_emb, pids, pe

    meta_by_dev = {}
    for g in range(n_gpus):
        dev = torch.device(f"cuda:{g}")
        meta_by_dev[g] = {
            "pos_ids": pids_cpu.to(dev),
            "pos_emb": (pe_cpu[0].to(dev), pe_cpu[1].to(dev)),
            "masks": {k: (v.to(dev) if v is not None else None) for k, v in masks_cpu.items()},
        }

    tap_set = set(tap_layers)
    concat_dim = len(tap_layers) * hidden_size
    taps_concat_cpu = torch.empty((n_seqs, seq_len, concat_dim), dtype=torch.bfloat16, device="cpu")
    gram_fc_dev = torch.device(f"cuda:{n_gpus - 1}")
    gram_fc = torch.zeros((concat_dim, concat_dim), dtype=torch.float32, device=gram_fc_dev)
    fc_alpha = 1.0 / float(n_seqs * seq_len)

    for b0 in range(0, n_seqs, bs):
        b1 = min(n_seqs, b0 + bs)
        cur_bs = b1 - b0
        h = lm.embed_tokens(cal_ids_cpu[b0:b1].to("cuda:0"))
        cur_g = 0
        captured: Dict[int, torch.Tensor] = {}
        for li in range(max_tap_layer + 1):
            lg = int(dmap[f"model.language_model.layers.{li}"])
            if lg != cur_g:
                h = h.to(f"cuda:{lg}")
                cur_g = lg
            mg = meta_by_dev[lg]
            m_in = mg["masks"][tcfg.layer_types[li]]
            if m_in is not None and cur_bs < bs:
                m_in = m_in[:cur_bs]
            pe_in = (mg["pos_emb"][0][:cur_bs], mg["pos_emb"][1][:cur_bs]) if tcfg.layer_rope_theta[li] else None
            h = lm.layers[li](h, attention_mask=m_in, position_embeddings=pe_in, position_ids=mg["pos_ids"][:cur_bs], cache=None)
            if li in tap_set:
                captured[li] = h.detach().to(gram_fc_dev)
        cat_gpu = torch.cat([captured[t] for t in tap_layers], dim=-1)
        taps_concat_cpu[b0:b1].copy_(cat_gpu.cpu())
        cat_f32 = cat_gpu.reshape(-1, concat_dim).to(torch.float32)
        gram_fc.addmm_(cat_f32.t(), cat_f32, beta=1.0, alpha=fc_alpha)
        del h, captured, cat_gpu, cat_f32

    H_fc_cpu = (0.5 * (gram_fc + gram_fc.t())).cpu()
    del gram_fc, meta_by_dev, lm, target_model
    gc.collect()
    for g in range(n_gpus):
        with torch.cuda.device(g):
            torch.cuda.empty_cache()
    print(f"[Phase A] Captured {n_seqs * seq_len:,} 5-tap vectors & unloaded 30B Target in {time.perf_counter() - t_a0:.1f}s", flush=True)

    # Load all BF16 tensors from DFlash2 Drafter checkpoint
    draft_tensors: Dict[str, torch.Tensor] = {}
    with safe_open(str(draft_dir / "model.safetensors"), framework="pt", device="cpu") as f:
        for k in f.keys():
            draft_tensors[k] = f.get_tensor(k).contiguous()

    # Initialize SRDT-v3.2 codec contexts across worker GPUs
    lib = load_srdt_lib()
    cb4_path = DEFAULT_CB4_UNIT_PATH if DEFAULT_CB4_UNIT_PATH.is_file() else CB4_UNIT_PATH
    cb4_unit = np.load(cb4_path) if cb4_path.is_file() else load_or_train_codebook(None, 0.0320, 0.96)[0]
    cb3_unit = load_or_train_codebook_3b_i8("raw0")["cb_unit"]
    ctx_by_gpu: Dict[int, Dict[int, Any]] = {}
    streams_by_gpu: Dict[int, torch.cuda.Stream] = {}
    H128_by_dev: Dict[int, torch.Tensor] = {}
    H32_by_dev: Dict[int, torch.Tensor] = {}
    for g in range(n_gpus):
        dev = torch.device(f"cuda:{g}")
        with torch.cuda.device(dev):
            streams_by_gpu[g] = torch.cuda.Stream(device=dev)
            H128_by_dev[g] = sylvester_hadamard(128).to(device=dev, dtype=torch.float32)
            H32_by_dev[g] = sylvester_hadamard(32).to(device=dev, dtype=torch.float32)
            ctx_by_gpu[g] = {
                3: build_srdt_context(3, device=dev, cb4_unit=cb4_unit, cb3_unit=cb3_unit, kb=1),
                4: build_srdt_context(4, device=dev, cb4_unit=cb4_unit, cb3_unit=cb3_unit, kb=1),
                5: build_srdt_context(5, device=dev, cb4_unit=cb4_unit, cb3_unit=cb3_unit, kb=int(args.kb_5b)),
            }

    all_records: Dict[str, Dict[str, Any]] = {}

    # Prepare initial BF16 vs Quantized forward state for both Calibration windows and Holdout windows
    def _build_initial_blocks(starts: Tuple[int, ...]) -> torch.Tensor:
        blocks: List[torch.Tensor] = []
        for s_i in range(n_seqs):
            for b0 in starts:
                tok_ids = torch.full((block_size,), mask_token_id, dtype=torch.long)
                tok_ids[0] = cal_ids_cpu[s_i, b0]
                blocks.append(embed_weight_cpu.index_select(0, tok_ids))
        return torch.stack(blocks, dim=0).contiguous()  # [n_seqs * len(starts), 16, H]

    blk_q = _build_initial_blocks(CAL_BLOCK_STARTS).to("cuda:0")
    hold_bf16 = _build_initial_blocks(HOLDOUT_BLOCK_STARTS).to("cuda:0")
    hold_q = hold_bf16.clone()

    # Step B0: Quantize fc.weight [6656, 33280] (`srdt5b_2d`, 1-pass H128)
    t_fc0 = time.perf_counter()
    fc_rec, fc_qmod = quantize_single_srdt_v32_matrix(
        "fc", draft_tensors["fc.weight"], H_fc_cpu,
        su_tag="DFlash.fc:u", tier="srdt5b_2d", two_pass_h128=False, dense_shards=1,
        worker_gpu=0, ctx_by_gpu=ctx_by_gpu, lib=lib, streams_by_gpu=streams_by_gpu,
        H128_dev=H128_by_dev[0], H32_dev=H32_by_dev[0],
    )
    all_records["fc"] = fc_rec
    del H_fc_cpu
    print(
        f"  [fc] tier={fc_rec['meta']['tier']} bpw={fc_rec['meta']['eff_bpw']:.3f} "
        f"W-SQNR={fc_rec['meta']['w_sqnr_db']:.2f} dB H-SQNR={fc_rec['meta']['h_sqnr_db']:.2f} dB "
        f"({time.perf_counter() - t_fc0:.1f}s)",
        flush=True,
    )

    # Compute target_feature [n_seqs, seq_len, H] for both quantized fc (propagate-quant) and BF16 reference (holdout check)
    hidden_norm_w = draft_tensors["hidden_norm.weight"].to("cuda:0")
    fc_bf16_w = draft_tensors["fc.weight"].to("cuda:0", dtype=torch.bfloat16)
    tfeat_q = torch.empty((n_seqs, seq_len, hidden_size), dtype=torch.bfloat16, device="cuda:0")
    tfeat_bf16 = torch.empty((n_seqs, seq_len, hidden_size), dtype=torch.bfloat16, device="cuda:0")
    for s0 in range(0, n_seqs, 4):
        s1 = min(n_seqs, s0 + 4)
        tc = taps_concat_cpu[s0:s1].to("cuda:0")
        tfeat_q[s0:s1] = dflash2_rmsnorm_bf16(fc_qmod(tc), hidden_norm_w, rms_eps)
        tfeat_bf16[s0:s1] = dflash2_rmsnorm_bf16(F.linear(tc, fc_bf16_w), hidden_norm_w, rms_eps)
        del tc
    del taps_concat_cpu, fc_bf16_w, fc_qmod
    gc.collect()
    torch.cuda.empty_cache()

    pos_ctx = torch.arange(seq_len, device="cuda:0", dtype=torch.long).unsqueeze(0).expand(n_seqs, seq_len)

    # Step B1..B5: Quantize all 5 DFlash2 layers sequentially with --propagate-quant & multi-GPU parallelism
    for li in range(n_draft_layers):
        t_l0 = time.perf_counter()
        pre = f"layers.{li}"
        in_norm_w = draft_tensors[f"{pre}.input_layernorm.weight"].to("cuda:0")
        post_norm_w = draft_tensors[f"{pre}.post_attention_layernorm.weight"].to("cuda:0")
        q_norm_w = draft_tensors[f"{pre}.self_attn.q_norm.weight"].to("cuda:0")
        k_norm_w = draft_tensors[f"{pre}.self_attn.k_norm.weight"].to("cuda:0")
        ac_base = draft_tensors[f"{pre}.attention_conv.base_kernel"].to("cuda:0")
        mc_base = draft_tensors[f"{pre}.mlp_conv.base_kernel"].to("cuda:0")

        # 1) BF16 reference layer step on holdout blocks
        h_ln1_ref = dflash2_rmsnorm_bf16(hold_bf16, in_norm_w, rms_eps)
        dyn_ac_ref = F.linear(h_ln1_ref, draft_tensors[f"{pre}.attention_conv.kernel_projection.weight"].to("cuda:0", torch.bfloat16)).view(
            hold_bf16.shape[0], block_size, 2, 2, hidden_size // conv_group_size
        )
        ap_ref = dflash2_dynamic_conv_step(h_ln1_ref, dyn_ac_ref, ac_base, conv_group_size, phase=0)
        qw_bf16 = draft_tensors[f"{pre}.self_attn.q_proj.weight"].to("cuda:0", torch.bfloat16)
        kw_bf16 = draft_tensors[f"{pre}.self_attn.k_proj.weight"].to("cuda:0", torch.bfloat16)
        vw_bf16 = draft_tensors[f"{pre}.self_attn.v_proj.weight"].to("cuda:0", torch.bfloat16)
        ow_bf16 = draft_tensors[f"{pre}.self_attn.o_proj.weight"].to("cuda:0", torch.bfloat16)
        k_ctx_ref = dflash2_rmsnorm_bf16(F.linear(tfeat_bf16, kw_bf16).view(n_seqs, seq_len, kv_heads, head_dim), k_norm_w, rms_eps)
        k_ctx_ref = dflash2_rope_bf16(k_ctx_ref, pos_ctx, head_dim, rope_theta).reshape(n_seqs, seq_len, kv_heads * head_dim)
        v_ctx_ref = F.linear(tfeat_bf16, vw_bf16)
        attn_ctx_ref = dflash2_attention_batch(
            F.linear(ap_ref, qw_bf16), F.linear(ap_ref, kw_bf16), F.linear(ap_ref, vw_bf16),
            k_ctx_ref, v_ctx_ref, q_norm_w, k_norm_w, HOLDOUT_BLOCK_STARTS,
            q_heads, kv_heads, head_dim, rms_eps, rope_theta, sliding_window,
        )
        del qw_bf16, kw_bf16, vw_bf16, k_ctx_ref, v_ctx_ref
        af_ref = dflash2_dynamic_conv_step(F.linear(attn_ctx_ref, ow_bf16), dyn_ac_ref, ac_base, conv_group_size, phase=1)
        del ow_bf16, attn_ctx_ref, dyn_ac_ref
        ares_ref = (hold_bf16.to(torch.float32) + af_ref.to(torch.float32)).to(torch.bfloat16)
        h_ln2_ref = dflash2_rmsnorm_bf16(ares_ref, post_norm_w, rms_eps)
        dyn_mc_ref = F.linear(h_ln2_ref, draft_tensors[f"{pre}.mlp_conv.kernel_projection.weight"].to("cuda:0", torch.bfloat16)).view(
            hold_bf16.shape[0], block_size, 2, 2, hidden_size // conv_group_size
        )
        mp_ref = dflash2_dynamic_conv_step(h_ln2_ref, dyn_mc_ref, mc_base, conv_group_size, phase=0)
        gw_bf16 = draft_tensors[f"{pre}.mlp.gate_proj.weight"].to("cuda:0", torch.bfloat16)
        uw_bf16 = draft_tensors[f"{pre}.mlp.up_proj.weight"].to("cuda:0", torch.bfloat16)
        dw_bf16 = draft_tensors[f"{pre}.mlp.down_proj.weight"].to("cuda:0", torch.bfloat16)
        sw_ref = (F.silu(F.linear(mp_ref, gw_bf16).to(torch.float32)) * F.linear(mp_ref, uw_bf16).to(torch.float32)).to(torch.bfloat16)
        mf_ref = dflash2_dynamic_conv_step(F.linear(sw_ref, dw_bf16), dyn_mc_ref, mc_base, conv_group_size, phase=1)
        hold_bf16 = (ares_ref.to(torch.float32) + mf_ref.to(torch.float32)).to(torch.bfloat16)
        del gw_bf16, uw_bf16, dw_bf16, sw_ref, mf_ref, dyn_mc_ref, mp_ref, h_ln1_ref, h_ln2_ref, ap_ref, af_ref, ares_ref
        torch.cuda.empty_cache()

        # 2) Quantized --propagate-quant path for Layer li
        ln1_q = dflash2_rmsnorm_bf16(blk_q, in_norm_w, rms_eps)
        H_ac = compute_gram_gpu(ln1_q, torch.device("cuda:0"))
        ac_name = f"{pre}.attention_conv.kernel_projection"
        ac_rec, ac_qmod = quantize_single_srdt_v32_matrix(
            ac_name, draft_tensors[f"{ac_name}.weight"], H_ac,
            su_tag=f"DFlash.L{li}.ac:u", tier="srdt5b_2d", two_pass_h128=False, dense_shards=1,
            worker_gpu=0, ctx_by_gpu=ctx_by_gpu, lib=lib, streams_by_gpu=streams_by_gpu,
            H128_dev=H128_by_dev[0], H32_dev=H32_by_dev[0],
        )
        all_records[ac_name] = ac_rec
        del H_ac

        dyn_ac_q = ac_qmod(ln1_q).view(blk_q.shape[0], block_size, 2, 2, hidden_size // conv_group_size)
        ap_q = dflash2_dynamic_conv_step(ln1_q, dyn_ac_q, ac_base, conv_group_size, phase=0)

        # Holdout step through quantized ac_qmod
        h_ln1_q = dflash2_rmsnorm_bf16(hold_q, in_norm_w, rms_eps)
        h_dyn_ac_q = ac_qmod(h_ln1_q).view(hold_q.shape[0], block_size, 2, 2, hidden_size // conv_group_size)
        h_ap_q = dflash2_dynamic_conv_step(h_ln1_q, h_dyn_ac_q, ac_base, conv_group_size, phase=0)
        del ac_qmod, ln1_q, h_ln1_q

        # Q, K, V in parallel across GPUs (sharing su_tag=DFlash.L{li}.qkv:u!)
        H_q = compute_gram_gpu(ap_q, torch.device("cuda:0"))
        H_ctx = compute_gram_gpu(tfeat_q, torch.device("cuda:0"))
        H_kv = 0.5 * H_ctx + 0.5 * H_q
        del H_ctx

        qkv_specs = [
            (f"{pre}.self_attn.q_proj", H_q, "srdt5b"),
            (f"{pre}.self_attn.k_proj", H_kv, "dense_i8"),
            (f"{pre}.self_attn.v_proj", H_kv, "dense_i8"),
        ]
        qkv_out: Dict[str, Tuple[Dict[str, Any], SRDTFrozenQADLinear]] = {}
        for m_n, h_mat, m_tier in qkv_specs:
            rec_m, qmod_m = quantize_single_srdt_v32_matrix(
                m_n, draft_tensors[f"{m_n}.weight"], h_mat,
                f"DFlash.L{li}.qkv:u", m_tier, False, 1,
                0, ctx_by_gpu, lib, streams_by_gpu,
                H128_by_dev[0], H32_by_dev[0],
            )
            all_records[m_n] = rec_m
            qkv_out[m_n] = (rec_m, qmod_m)
        del H_q, H_kv

        q_qmod = qkv_out[f"{pre}.self_attn.q_proj"][1]
        k_qmod = qkv_out[f"{pre}.self_attn.k_proj"][1]
        v_qmod = qkv_out[f"{pre}.self_attn.v_proj"][1]

        k_ctx_q = dflash2_rmsnorm_bf16(
            k_qmod(tfeat_q).to("cuda:0").view(n_seqs, seq_len, kv_heads, head_dim), k_norm_w, rms_eps,
        )
        k_ctx_q = dflash2_rope_bf16(k_ctx_q, pos_ctx, head_dim, rope_theta).reshape(n_seqs, seq_len, kv_heads * head_dim)
        v_ctx_q = v_qmod(tfeat_q).to("cuda:0")

        attn_ctx_q = dflash2_attention_batch(
            q_qmod(ap_q).to("cuda:0"), k_qmod(ap_q).to("cuda:0"), v_qmod(ap_q).to("cuda:0"),
            k_ctx_q, v_ctx_q, q_norm_w, k_norm_w, CAL_BLOCK_STARTS,
            q_heads, kv_heads, head_dim, rms_eps, rope_theta, sliding_window,
        )
        h_attn_ctx_q = dflash2_attention_batch(
            q_qmod(h_ap_q).to("cuda:0"), k_qmod(h_ap_q).to("cuda:0"), v_qmod(h_ap_q).to("cuda:0"),
            k_ctx_q, v_ctx_q, q_norm_w, k_norm_w, HOLDOUT_BLOCK_STARTS,
            q_heads, kv_heads, head_dim, rms_eps, rope_theta, sliding_window,
        )
        del q_qmod, k_qmod, v_qmod, qkv_out, k_ctx_q, v_ctx_q, ap_q, h_ap_q

        # o_proj (`srdt5b_2d` + `h128_2pass`!)
        H_o = compute_gram_gpu(attn_ctx_q, torch.device("cuda:0"))
        o_name = f"{pre}.self_attn.o_proj"
        o_rec, o_qmod = quantize_single_srdt_v32_matrix(
            o_name, draft_tensors[f"{o_name}.weight"], H_o,
            su_tag=f"DFlash.L{li}.o:u", tier="srdt5b_2d", two_pass_h128=True, dense_shards=1,
            worker_gpu=0, ctx_by_gpu=ctx_by_gpu, lib=lib, streams_by_gpu=streams_by_gpu,
            H128_dev=H128_by_dev[0], H32_dev=H32_by_dev[0],
        )
        all_records[o_name] = o_rec
        del H_o

        af_q = dflash2_dynamic_conv_step(o_qmod(attn_ctx_q), dyn_ac_q, ac_base, conv_group_size, phase=1)
        ares_q = (blk_q.to(torch.float32) + af_q.to(torch.float32)).to(torch.bfloat16)
        h_af_q = dflash2_dynamic_conv_step(o_qmod(h_attn_ctx_q), h_dyn_ac_q, ac_base, conv_group_size, phase=1)
        h_ares_q = (hold_q.to(torch.float32) + h_af_q.to(torch.float32)).to(torch.bfloat16)
        del o_qmod, attn_ctx_q, h_attn_ctx_q, dyn_ac_q, h_dyn_ac_q, af_q, h_af_q

        # mlp_conv.kernel_projection (`srdt5b_2d`, 1-pass H128)
        ln2_q = dflash2_rmsnorm_bf16(ares_q, post_norm_w, rms_eps)
        H_mc = compute_gram_gpu(ln2_q, torch.device("cuda:0"))
        mc_name = f"{pre}.mlp_conv.kernel_projection"
        mc_rec, mc_qmod = quantize_single_srdt_v32_matrix(
            mc_name, draft_tensors[f"{mc_name}.weight"], H_mc,
            su_tag=f"DFlash.L{li}.mc:u", tier="srdt5b_2d", two_pass_h128=False, dense_shards=1,
            worker_gpu=0, ctx_by_gpu=ctx_by_gpu, lib=lib, streams_by_gpu=streams_by_gpu,
            H128_dev=H128_by_dev[0], H32_dev=H32_by_dev[0],
        )
        all_records[mc_name] = mc_rec
        del H_mc

        dyn_mc_q = mc_qmod(ln2_q).view(blk_q.shape[0], block_size, 2, 2, hidden_size // conv_group_size)
        mp_q = dflash2_dynamic_conv_step(ln2_q, dyn_mc_q, mc_base, conv_group_size, phase=0)
        h_ln2_q = dflash2_rmsnorm_bf16(h_ares_q, post_norm_w, rms_eps)
        h_dyn_mc_q = mc_qmod(h_ln2_q).view(hold_q.shape[0], block_size, 2, 2, hidden_size // conv_group_size)
        h_mp_q = dflash2_dynamic_conv_step(h_ln2_q, h_dyn_mc_q, mc_base, conv_group_size, phase=0)
        del mc_qmod, ln2_q, h_ln2_q

        # mlp.gate_proj & mlp.up_proj in parallel across GPUs 0 & 1 (sharing su_tag=DFlash.L{li}.gu:u!)
        H_gu = compute_gram_gpu(mp_q, torch.device("cuda:0"))
        gu_out: Dict[str, Tuple[Dict[str, Any], SRDTFrozenQADLinear]] = {}
        for m_n in (f"{pre}.mlp.gate_proj", f"{pre}.mlp.up_proj"):
            rec_m, qmod_m = quantize_single_srdt_v32_matrix(
                m_n, draft_tensors[f"{m_n}.weight"], H_gu,
                f"DFlash.L{li}.gu:u", args.mlp_tier, False, 2,
                0, ctx_by_gpu, lib, streams_by_gpu,
                H128_by_dev[0], H32_by_dev[0],
            )
            all_records[m_n] = rec_m
            gu_out[m_n] = (rec_m, qmod_m)
        del H_gu

        g_qmod = gu_out[f"{pre}.mlp.gate_proj"][1]
        u_qmod = gu_out[f"{pre}.mlp.up_proj"][1]
        sw_q = (F.silu(g_qmod(mp_q).to("cuda:0", torch.float32)) * u_qmod(mp_q).to("cuda:0", torch.float32)).to(torch.bfloat16)
        h_sw_q = (F.silu(g_qmod(h_mp_q).to("cuda:0", torch.float32)) * u_qmod(h_mp_q).to("cuda:0", torch.float32)).to(torch.bfloat16)
        del g_qmod, u_qmod, gu_out, mp_q, h_mp_q

        # mlp.down_proj (`mlp_tier` + `h128_2pass`!) on GPU with max free VRAM
        for g_c in range(n_gpus):
            with torch.cuda.device(g_c):
                torch.cuda.empty_cache()
        down_gpu = max(range(n_gpus), key=lambda g: torch.cuda.mem_get_info(g)[0])
        H_down = compute_gram_gpu(sw_q, torch.device(f"cuda:{down_gpu}"), chunk_rows=4096)
        down_name = f"{pre}.mlp.down_proj"
        down_rec, down_qmod = quantize_single_srdt_v32_matrix(
            down_name, draft_tensors[f"{down_name}.weight"], H_down,
            su_tag=f"DFlash.L{li}.down:u", tier=args.mlp_tier, two_pass_h128=True, dense_shards=1,
            worker_gpu=down_gpu, ctx_by_gpu=ctx_by_gpu, lib=lib, streams_by_gpu=streams_by_gpu,
            H128_dev=H128_by_dev[down_gpu], H32_dev=H32_by_dev[down_gpu],
        )
        all_records[down_name] = down_rec
        del H_down

        mf_q = dflash2_dynamic_conv_step(down_qmod(sw_q).to("cuda:0"), dyn_mc_q, mc_base, conv_group_size, phase=1)
        blk_q = (ares_q.to(torch.float32) + mf_q.to(torch.float32)).to(torch.bfloat16)
        h_mf_q = dflash2_dynamic_conv_step(down_qmod(h_sw_q).to("cuda:0"), h_dyn_mc_q, mc_base, conv_group_size, phase=1)
        hold_q = (h_ares_q.to(torch.float32) + h_mf_q.to(torch.float32)).to(torch.bfloat16)
        del down_qmod, sw_q, h_sw_q, dyn_mc_q, h_dyn_mc_q, mf_q, h_mf_q, ares_q, h_ares_q
        torch.cuda.empty_cache()

        print(
            f"  [L{li}/4] o_proj H-SQNR={o_rec['meta']['h_sqnr_db']:.2f} dB | "
            f"gate/up/down H-SQNR={all_records[f'{pre}.mlp.gate_proj']['meta']['h_sqnr_db']:.2f}/"
            f"{all_records[f'{pre}.mlp.up_proj']['meta']['h_sqnr_db']:.2f}/"
            f"{down_rec['meta']['h_sqnr_db']:.2f} dB ({time.perf_counter() - t_l0:.1f}s)",
            flush=True,
        )

    # Evaluate final holdout backbone output (ordered FP64 sum64!)
    final_norm_w = draft_tensors["norm.weight"].to("cuda:0")
    out_ref64 = dflash2_rmsnorm_bf16(hold_bf16, final_norm_w, rms_eps).reshape(-1, hidden_size).to(torch.float64)
    out_q64 = dflash2_rmsnorm_bf16(hold_q, final_norm_w, rms_eps).reshape(-1, hidden_size).to(torch.float64)
    diff64 = out_ref64 - out_q64
    e2e_sig = sum64(sum64_rows(out_ref64 * out_ref64))
    e2e_err = sum64(sum64_rows(diff64 * diff64))
    e2e_sqnr_db = 10.0 * math.log10(max(e2e_sig, 1e-30) / max(e2e_err, 1e-30))
    dot_rq = sum64_rows(out_ref64 * out_q64)
    n_r = torch.sqrt(sum64_rows(out_ref64 * out_ref64).clamp_min(1e-30))
    n_q = torch.sqrt(sum64_rows(out_q64 * out_q64).clamp_min(1e-30))
    mean_cos = sum64(dot_rq / (n_r * n_q)) / float(out_ref64.shape[0])
    print(
        f"[Holdout E2E] Disjoint draft blocks ({out_ref64.shape[0]} tokens): "
        f"Backbone Output SQNR = {e2e_sqnr_db:.2f} dB | Cosine = {mean_cos:.6f}",
        flush=True,
    )

    atomic_torch_save({"records": all_records, "e2e_sqnr_db": e2e_sqnr_db, "e2e_cosine": mean_cos}, work_dir / "dflash2_srdt_v32.pt")
    export_dflash2_srdt_v3(
        all_records=all_records,
        draft_tensors=draft_tensors,
        cb4_unit=cb4_unit,
        cb3_unit=cb3_unit,
        e2e_sqnr_db=e2e_sqnr_db,
        mean_cos=mean_cos,
        draft_dir=draft_dir,
        work_dir=work_dir,
        out_dir=out_dir,
        t_start=t_start,
    )


if __name__ == "__main__":
    main()
