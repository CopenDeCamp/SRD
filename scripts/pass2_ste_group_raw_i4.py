#!/usr/bin/env python3
"""Pass 2 (v2.5): Group-Scaled Raw-INT4 (W=K128, A=K128, 4% Dense) + Pass 1 SRD-4b
Full-Parameter STE Verification & Production Checkpoint Builder (40% W4A4 default).

Key upgrades over v2.4 per-channel Raw-INT4:
  * W-side group block scales ``i4_scales [S, R, K // w_group_size]`` (FP16, +0.125 bpw
    at K=128) paired 1:1 with A4 ``group K=128`` in the WMMA inner loop (zero extra K-loop
    splits -> preserves ~1.85x single-layer WMMA throughput).
  * Gives 52x-156x more continuous LSQ scale parameters (~76M at 40% W4A4) and ~1.5x finer
    INT4 bin width (~2.3x lower bin-flip MSE) for vastly larger STE headroom.
  * Parameterized ``--w4a4-target-frac`` (default 0.40 -> top 76 L14..49 MLP mods = 40.14%
    params + 340 frozen Pass 1 SRD-4b mods, 100% covered by pass1_ptq_state.pt).
  * Reuses cached eval_teachers.pt, multi-domain teacher_shards_train_mixed_1024/, and
    pass1_ptq_state.pt automatically.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers
from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from srd_quark_plugin.corpus import read_corpus
from srd_quark_plugin.ldlq import block_ldl
from srd_quark_plugin.numeric import sum64, sum64_rows
from srd_quark_plugin.optim8bit import Blockwise8BitAdamW, MemoryEfficientAdafactor
from srd_quark_plugin.pipeline_qad import (
    chunked_lm_head_kl_backward,
    run_1f1b_pipeline_step,
)
from srd_quark_plugin.rotation import (
    apply_hadamard_left_f64,
    apply_hadamard_right_f64,
    make_sign_vector,
    rotate_hessian,
    sylvester_hadamard,
)
from srd_quark_plugin.srd3b import build_plan_a_n_bands
from step3_muse_glimmer_scan import (
    ALL_MODS,
    MOD_TO_STREAM,
    STREAM_GROUPS,
    StreamStats,
    apply_muse_lm_head,
    get_submodule,
    set_submodule,
)
from pass1_muse_glimmer_hybrid import (
    SRD4BFrozenQADLinear,
    atomic_json_save,
    atomic_torch_save,
    build_qad_1f1b_stages,
    deserialize_srd_linear,
    load_ckpt,
    precompute_teacher_topk_batched,
)
from pass2_ste_50pct_raw_i4 import (
    DEFAULT_OUT_DIR as PASS2_BASE_DIR,
    MODEL_PATH,
    PASS1_PTQ_PATH,
    SCAN_JSON_PATH,
    _pack_i4_signed,
    _unpack_i4_to_bf16,
    evaluate_cached_set_multigpu,
    load_skeleton_model_for_ste,
)

DEFAULT_OUT_DIR = ROOT / "research/results/pass2_ste_40pct_w128_raw_i4"


# =============================================================================
# 1. Group-Scaled Raw-INT4 32-col Block LDLQ Initialization (W=K128/K64/K32)
# =============================================================================
@torch.no_grad()
def init_raw_i4_group_ldlq_state(
    layer_idx: int,
    mod_name: str,
    W_orig: torch.Tensor,
    stats: StreamStats,
    L_d: torch.Tensor,
    H_rot_d: torch.Tensor,
    dev: torch.device,
    *,
    w_group_size: int = 128,
    dense_top_frac: float = 0.04,
) -> Dict[str, Any]:
    """Build exact group-scaled Raw-INT4 + Dense INT8 continuous LDLQ initialization."""
    N, K = int(W_orig.shape[0]), int(W_orig.shape[1])
    assert K % w_group_size == 0 and w_group_size % 32 == 0, f"Invalid w_group_size={w_group_size} for K={K}"
    G_w = K // w_group_size
    dense_shards = 2 if ("gate_proj" in mod_name or "up_proj" in mod_name) else 1

    W_f32 = W_orig.detach().to(device=dev, dtype=torch.float32)
    mu_d = torch.from_numpy(stats.mu.astype(np.float32)).to(device=dev, dtype=torch.float64)
    mean_bias = (
        sum64_rows(W_f32.to(dtype=torch.float64) * mu_d.unsqueeze(0))
        .to(dtype=torch.float32)
        .cpu()
        .numpy()
        .copy()
    )
    del mu_d

    d_eff_d = torch.from_numpy(stats.d_eff.astype(np.float32)).to(device=dev)
    W_pre = W_f32 * d_eff_d.unsqueeze(0)
    del W_f32

    H_w = stats.H_I_whitened.to(device=dev, dtype=torch.float32)
    WH = W_pre @ H_w
    row_sens = sum64_rows((WH * W_pre).to(dtype=torch.float64)).clamp_min(0.0).cpu()
    del WH, H_w

    plan_a = build_plan_a_n_bands(
        row_sens,
        had_n=32,
        dense_shards=dense_shards,
        dense_top_frac=dense_top_frac,
        ratios=(0.20, 0.80),
        presets=("quality", "balanced"),
        srd_row_order="orig",
    )
    row_perm = plan_a.row_perm
    perm_t = torch.from_numpy(row_perm).to(device=dev)
    W_perm = W_pre.index_select(0, perm_t)
    del W_pre

    layer_tag = f"L{layer_idx}.{mod_name}"
    sv_f32 = make_sign_vector(N, 2026, f"{layer_tag}:v").to(device=dev, dtype=torch.float32)
    su_sign_d = torch.from_numpy(stats.su_sign.astype(np.float32)).to(device=dev)
    W_rot = W_perm * sv_f32.unsqueeze(1) * su_sign_d.unsqueeze(0)
    del W_perm
    W_rot = apply_hadamard_left_f64(W_rot, 32, device=dev, math_mode="fast_fp32")
    W_rot = apply_hadamard_right_f64(W_rot, 128, device=dev, math_mode="fast_fp32").contiguous()

    shard_n = N // dense_shards
    D = int(plan_a.dense_per_shard)
    R = shard_n - D
    is_dense = torch.zeros((N,), dtype=torch.bool, device=dev)
    for s in range(dense_shards):
        if D > 0:
            is_dense[s * shard_n : s * shard_n + D] = True

    # Dense INT8 per-row scales (FP16)
    dense_s_all = (W_rot.abs().amax(dim=1) / 127.0).clamp_min(1e-7).to(dtype=torch.float16).to(dtype=torch.float32)

    # MSE-optimal per-(row, group_w) signed i4 [-8, +7] scales (FP16)
    W_g = W_rot.reshape(N, G_w, w_group_size)
    g_amax = W_g.abs().amax(dim=-1).clamp_min(1e-7)  # [N, G_w]
    best_err = torch.full((N, G_w), float("inf"), dtype=torch.float32, device=dev)
    best_s = (g_amax / 7.5).to(dtype=torch.float16).to(dtype=torch.float32)
    for ratio in (0.72, 0.78, 0.84, 0.90, 0.96, 1.00):
        s_cand = (g_amax * ratio / 7.5).clamp_min(1e-7).to(dtype=torch.float16).to(dtype=torch.float32)
        q_cand = torch.round(W_g / s_cand.unsqueeze(-1)).clamp(-8.0, 7.0)
        diff_g = W_g - q_cand * s_cand.unsqueeze(-1)
        err = sum64_rows((diff_g * diff_g).reshape(N * G_w, w_group_size).to(dtype=torch.float64)).to(
            device=dev, dtype=torch.float32
        ).reshape(N, G_w)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_s = torch.where(better, s_cand, best_s)
    i4_s_all = best_s  # [N, G_w] FP16-rounded FP32
    del W_g, g_amax, best_err

    # Reverse 32-column block LDLQ sweep using exact group scale per 32-col block
    K32 = K // 32
    blk_per_grp = w_group_size // 32
    W_rot_adj = torch.empty_like(W_rot)
    W_hat_rot = torch.empty_like(W_rot)
    E_raw = torch.zeros_like(W_rot)
    for bj in range(K32 - 1, -1, -1):
        c0, c1 = bj * 32, (bj + 1) * 32
        if bj < K32 - 1:
            blk = W_rot[:, c0:c1] + E_raw[:, c1:] @ L_d[c1:, c0:c1]
        else:
            blk = W_rot[:, c0:c1]
        W_rot_adj[:, c0:c1] = blk
        s_blk = i4_s_all[:, bj // blk_per_grp].unsqueeze(1)
        q_i4 = torch.round(blk / s_blk).clamp(-8.0, 7.0) * s_blk
        if D > 0:
            q_d = torch.round(blk / dense_s_all.unsqueeze(1)).clamp(-127.0, 127.0) * dense_s_all.unsqueeze(1)
            q_blk = torch.where(is_dense.unsqueeze(1), q_d, q_i4)
        else:
            q_blk = q_i4
        W_hat_rot[:, c0:c1] = q_blk
        E_raw[:, c0:c1] = W_rot[:, c0:c1] - q_blk
    del E_raw

    diff = W_rot - W_hat_rot
    sig_e = sum64(sum64_rows(((W_rot @ H_rot_d) * W_rot).to(dtype=torch.float64)))
    err_e = sum64(sum64_rows(((diff @ H_rot_d) * diff).to(dtype=torch.float64)))
    h_sqnr = 10.0 * math.log10(max(sig_e, 1e-30) / max(err_e, 1e-30))
    del diff, W_rot, W_hat_rot

    dense_scales_list: List[np.ndarray] = []
    i4_scales_list: List[np.ndarray] = []
    for s in range(dense_shards):
        r0 = s * shard_n
        if D > 0:
            dense_scales_list.append(dense_s_all[r0 : r0 + D].to(dtype=torch.float16).cpu().numpy().copy())
        i4_scales_list.append(i4_s_all[r0 + D : r0 + shard_n].to(dtype=torch.float16).cpu().numpy().copy())

    return {
        "layer_idx": int(layer_idx),
        "mod_name": str(mod_name),
        "out_features": N,
        "in_features": K,
        "w_group_size": int(w_group_size),
        "dense_shards": dense_shards,
        "dense_per_shard": D,
        "W_rot_adj": W_rot_adj.to(dtype=torch.bfloat16).cpu().contiguous(),
        "i4_scales": np.stack(i4_scales_list, axis=0),  # [S, R, G_w] FP16
        "dense_scales": np.stack(dense_scales_list, axis=0) if D > 0 else np.zeros((dense_shards, 0), dtype=np.float16),
        "mu": stats.mu.astype(np.float32).copy(),
        "su_whitened": stats.su_whitened.astype(np.float16).copy(),
        "sv": sv_f32.to(dtype=torch.float16).cpu().numpy().copy(),
        "mean_bias": mean_bias,
        "row_perm": row_perm.astype(np.int64).copy(),
        "h_sqnr_db": round(float(h_sqnr), 3),
    }


# =============================================================================
# 2. Exact Group-Scaled LSQ/STE Autograd Function & Module (Zero Re-Quant Gap)
# =============================================================================
class _GroupQuantLinearSTEFn(torch.autograd.Function):
    """Memory-minimal fused group-scaled LSQ/STE linear: y = x @ (q_i4 * sW[r, g])^T.

    When ``q_packed_u8`` (``[R, K // 2]`` uint8) is provided, forward and ``grad_x`` unpack
    exact signed INT4 codes computed directly from the FP32 CPU master weight during
    ``Blockwise8BitAdamW.step()`` -> zero BF16 ULP rounding cliff at 0.5 B/param VRAM.
    """

    @staticmethod
    def forward(
        ctx,
        x_bf16: torch.Tensor,            # [M, K] BF16
        w_bf16: torch.Tensor,            # [R, K] BF16
        scale_rg: torch.Tensor,          # [R, G_w] FP32
        q_packed_u8: Optional[torch.Tensor],
        w_group_size: int,
        qmin: float,
        qmax: float,
    ) -> torch.Tensor:
        R, K = int(w_bf16.shape[0]), int(w_bf16.shape[1])
        G_w = K // w_group_size
        chunk_r = 2048 if K > 8192 else 4096
        y_f32 = torch.empty((int(x_bf16.shape[0]), R), dtype=torch.float32, device=x_bf16.device)

        for r0 in range(0, R, chunk_r):
            r1 = min(r0 + chunk_r, R)
            rc = r1 - r0
            s_c = scale_rg[r0:r1]  # [rc, G_w] FP32
            if q_packed_u8 is not None:
                q_c = _unpack_i4_to_bf16(q_packed_u8[r0:r1]).float().reshape(rc, G_w, w_group_size)
            else:
                u = w_bf16[r0:r1].float().reshape(rc, G_w, w_group_size) / s_c.unsqueeze(-1)
                q_c = u.clamp_(qmin, qmax).round_()
            w_hat_bf16 = (q_c * s_c.unsqueeze(-1)).reshape(rc, K).to(dtype=torch.bfloat16)
            y_f32[:, r0:r1] = F.linear(x_bf16, w_hat_bf16).to(dtype=torch.float32)
            del q_c, w_hat_bf16

        ctx.save_for_backward(x_bf16, w_bf16, scale_rg.detach())
        ctx.q_packed_u8 = q_packed_u8
        ctx.w_group_size = int(w_group_size)
        ctx.qmin = float(qmin)
        ctx.qmax = float(qmax)
        ctx.chunk_r = chunk_r
        return y_f32

    @staticmethod
    def backward(ctx, grad_y_f32: torch.Tensor):
        x_bf16, w_bf16, scale_rg = ctx.saved_tensors
        q_packed_u8 = ctx.q_packed_u8
        w_group_size = ctx.w_group_size
        qmin, qmax, chunk_r = ctx.qmin, ctx.qmax, ctx.chunk_r
        R, K = int(w_bf16.shape[0]), int(w_bf16.shape[1])
        G_w = K // w_group_size

        need_x = ctx.needs_input_grad[0]
        need_w = ctx.needs_input_grad[1]
        need_s = ctx.needs_input_grad[2]
        gy_f32 = grad_y_f32.to(dtype=torch.float32)

        grad_x_f32 = torch.zeros(x_bf16.shape, dtype=torch.float32, device=x_bf16.device) if need_x else None
        grad_w = torch.empty_like(w_bf16) if need_w else None
        grad_s = torch.empty_like(scale_rg, dtype=torch.float32) if need_s else None

        for r0 in range(0, R, chunk_r):
            r1 = min(r0 + chunk_r, R)
            rc = r1 - r0
            s_c = scale_rg[r0:r1]  # [rc, G_w] FP32
            u_c = w_bf16[r0:r1].float().reshape(rc, G_w, w_group_size) / s_c.unsqueeze(-1)
            in_range_c = (u_c >= qmin) & (u_c <= qmax)
            if q_packed_u8 is not None:
                q_c = _unpack_i4_to_bf16(q_packed_u8[r0:r1]).float().reshape(rc, G_w, w_group_size)
            else:
                q_c = u_c.clamp(qmin, qmax).round()

            gy_c_bf16 = gy_f32[:, r0:r1].to(dtype=torch.bfloat16)

            if need_x and grad_x_f32 is not None:
                w_hat_bf16 = (q_c * s_c.unsqueeze(-1)).reshape(rc, K).to(dtype=torch.bfloat16)
                grad_x_f32.add_(torch.matmul(gy_c_bf16, w_hat_bf16))
                del w_hat_bf16

            if (need_w and grad_w is not None) or (need_s and grad_s is not None):
                gw_hat_c = torch.matmul(gy_c_bf16.t(), x_bf16).float().reshape(rc, G_w, w_group_size)
                if need_s and grad_s is not None:
                    ds_factor = torch.where(in_range_c, q_c - u_c, q_c)
                    prod_f64 = (gw_hat_c * ds_factor).reshape(rc * G_w, w_group_size).to(dtype=torch.float64)
                    grad_s[r0:r1] = sum64_rows(prod_f64).to(device=scale_rg.device, dtype=torch.float32).reshape(rc, G_w)
                    del ds_factor, prod_f64
                if need_w and grad_w is not None:
                    gw_hat_c.mul_(in_range_c)
                    grad_w[r0:r1].copy_(gw_hat_c.reshape(rc, K).to(dtype=torch.bfloat16))
                del gw_hat_c

            del u_c, q_c, in_range_c, gy_c_bf16

        grad_x = grad_x_f32.to(dtype=x_bf16.dtype) if grad_x_f32 is not None else None
        return grad_x, grad_w, grad_s, None, None, None, None


class RawInt4GroupSTELinear(nn.Module):
    """Full-parameter STE W4A4 (+ 4% Dense INT8 W8A8) linear with W-side group block scales."""

    def __init__(
        self,
        init_rec: Dict[str, Any],
        H128_d: torch.Tensor,
        H32_d: torch.Tensor,
        device: torch.device,
        *,
        a_group_size: int = 128,
        init_rms_alpha_a4: float = 2.7,
        rms_alpha_a8: float = 0.0,
    ) -> None:
        super().__init__()
        self.dev = device
        self.layer_idx = int(init_rec["layer_idx"])
        self.mod_name = str(init_rec["mod_name"])
        self.out_features = int(init_rec["out_features"])
        self.in_features = int(init_rec["in_features"])
        self.w_group_size = int(init_rec["w_group_size"])
        self.a_group_size = int(a_group_size)
        self.dense_shards = int(init_rec["dense_shards"])
        self.dense_per_shard = int(init_rec["dense_per_shard"])
        self.shard_n = self.out_features // self.dense_shards
        self.i4_per_shard = self.shard_n - self.dense_per_shard
        self.H128 = H128_d
        self.H32 = H32_d

        N, K = self.out_features, self.in_features
        S, D, R = self.dense_shards, self.dense_per_shard, self.i4_per_shard
        G_w = K // self.w_group_size
        W_adj = init_rec["W_rot_adj"]  # [N, K] BF16 on CPU

        i4_scl_init = torch.from_numpy(init_rec["i4_scales"].astype(np.float32)).to(device=device)  # [S, R, G_w]
        self.register_buffer("orig_i4_scales", i4_scl_init)
        self.i4_scale_delta = nn.Parameter(torch.zeros_like(i4_scl_init))

        w_i4_shards: List[torch.Tensor] = []
        w_den_shards: List[torch.Tensor] = []
        if D > 0:
            den_scl_init = torch.from_numpy(init_rec["dense_scales"].astype(np.float32)).to(device=device)
            self.register_buffer("orig_dense_scales", den_scl_init)
            self.dense_scale_delta = nn.Parameter(torch.zeros_like(den_scl_init))
            den_scl_cpu = torch.from_numpy(init_rec["dense_scales"].astype(np.float32))
        else:
            self.register_buffer("orig_dense_scales", None)
            self.dense_scale_delta = None
            den_scl_cpu = None

        for s in range(S):
            r0 = s * self.shard_n
            if D > 0 and den_scl_cpu is not None:
                wd = W_adj[r0 : r0 + D].float()
                qd = torch.round(wd / den_scl_cpu[s].unsqueeze(1)).clamp(-127.0, 127.0).to(dtype=torch.int8)
                w_den_shards.append(qd)
            w_i4_shards.append(W_adj[r0 + D : r0 + self.shard_n].to(dtype=torch.bfloat16))

        w_i4_dev = torch.stack(w_i4_shards, dim=0).to(device=device, dtype=torch.bfloat16).contiguous()
        self.W_i4_rot = nn.Parameter(w_i4_dev)

        # Packed signed INT4 [S, R, K // 2] uint8 synced from FP32 master chunks
        q_init_list = []
        for s in range(S):
            ws_g = w_i4_dev[s].float().reshape(R, G_w, self.w_group_size)
            q_s = torch.round(ws_g / i4_scl_init[s].unsqueeze(-1)).clamp(-8.0, 7.0).reshape(R, K).to(dtype=torch.int8)
            q_init_list.append(_pack_i4_signed(q_s))
        self.register_buffer("q_i4_packed", torch.stack(q_init_list, dim=0).contiguous())
        self.W_i4_rot._on_fp32_chunk = self._update_q_i4_from_fp32_chunk  # type: ignore[attr-defined]

        if D > 0:
            self.register_buffer("W_dense_i8", torch.stack(w_den_shards, dim=0).to(device=device, dtype=torch.int8).contiguous())
        else:
            self.register_buffer("W_dense_i8", None)

        self.register_buffer("mu", torch.from_numpy(init_rec["mu"].astype(np.float32)).to(device=device))
        inv_perm = np.empty(N, dtype=np.int64)
        inv_perm[init_rec["row_perm"]] = np.arange(N, dtype=np.int64)
        self.register_buffer("inv_row_perm", torch.from_numpy(inv_perm).to(device=device))

        su_init = torch.from_numpy(init_rec["su_whitened"].astype(np.float32)).to(device=device)
        sv_init = torch.from_numpy(init_rec["sv"].astype(np.float32)).to(device=device)
        self.register_buffer("orig_su", su_init)
        self.register_buffer("orig_sv", sv_init)
        self.su_delta = nn.Parameter(torch.zeros_like(su_init))
        self.sv_delta = nn.Parameter(torch.zeros_like(sv_init))
        self.mean_bias = nn.Parameter(torch.from_numpy(init_rec["mean_bias"].astype(np.float32)).to(device=device))

        self.rms_alpha_a8: float = float(rms_alpha_a8)
        p = max(min((init_rms_alpha_a4 - 1.8) / 2.7, 0.99), 0.01)
        self.clip_logit = nn.Parameter(torch.tensor(math.log(p / (1.0 - p)), dtype=torch.float32, device=device))

        self.eval_fp16_round: bool = False

    @torch.no_grad()
    def set_rms_alpha_a4(self, val: float) -> None:
        p = max(min((float(val) - 1.8) / 2.7, 0.99), 0.01)
        self.clip_logit.fill_(math.log(p / (1.0 - p)))

    @torch.no_grad()
    def _update_q_i4_from_fp32_chunk(self, e0: int, e1: int, w_c_f32: torch.Tensor) -> None:
        """Re-quantize flat FP32 master chunk ``[e0:e1]`` using exact group scales into ``q_i4_packed``."""
        gw = self.w_group_size
        eff_s_flat = self.effective_i4_scales().detach().to(dtype=torch.float16).to(dtype=torch.float32).reshape(-1)
        g0 = e0 // gw
        g1 = (e1 - 1) // gw + 1
        sc_c = eff_s_flat[g0:g1].repeat_interleave(gw)[e0 - g0 * gw : e1 - g0 * gw]
        q_c = torch.round(w_c_f32 / sc_c).clamp(-8.0, 7.0).to(dtype=torch.int8)
        self.q_i4_packed.view(-1)[e0 // 2 : e1 // 2].copy_(_pack_i4_signed(q_c))

    def rms_alpha_a4(self) -> torch.Tensor:
        return 1.8 + 2.7 * torch.sigmoid(self.clip_logit)

    def effective_i4_scales(self) -> torch.Tensor:
        s = self.orig_i4_scales * torch.exp(self.i4_scale_delta.clamp(-1.0, 1.0))
        if self.eval_fp16_round:
            s = s.to(dtype=torch.float16).to(dtype=torch.float32)
        return s

    def effective_dense_scales(self) -> Optional[torch.Tensor]:
        if self.dense_scale_delta is None or self.orig_dense_scales is None:
            return None
        s = self.orig_dense_scales * torch.exp(self.dense_scale_delta.clamp(-1.0, 1.0))
        if self.eval_fp16_round:
            s = s.to(dtype=torch.float16).to(dtype=torch.float32)
        return s

    def effective_su(self) -> torch.Tensor:
        s = self.orig_su * torch.exp(self.su_delta.clamp(-1.0, 1.0))
        if self.eval_fp16_round:
            s = s.to(dtype=torch.float16).to(dtype=torch.float32)
        return s

    def effective_sv(self) -> torch.Tensor:
        s = self.orig_sv * torch.exp(self.sv_delta.clamp(-1.0, 1.0))
        if self.eval_fp16_round:
            s = s.to(dtype=torch.float16).to(dtype=torch.float32)
        return s

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        orig_shape = x.shape
        K = self.in_features
        N = self.out_features
        x2d = x.reshape(-1, K).to(device=self.dev, dtype=torch.float32)
        M = int(x2d.shape[0])
        if M == 0:
            return torch.empty((*orig_shape[:-1], N), dtype=orig_dtype, device=x.device)

        eff_su = self.effective_su()
        x_w = (x2d - self.mu.unsqueeze(0)) * eff_su.unsqueeze(0)
        x_rot_128 = F.linear(x_w.reshape(M, K // 128, 128), self.H128).reshape(M, K)

        ga = self.a_group_size
        x_ag = x_rot_128.reshape(M, K // ga, ga)
        x_ag_det = x_ag.detach()
        amax = x_ag_det.abs().amax(dim=-1, keepdim=True)
        x_sq_f64 = (x_ag_det * x_ag_det).reshape(-1, ga).to(dtype=torch.float64)
        rms = torch.sqrt(sum64_rows(x_sq_f64).to(device=self.dev, dtype=torch.float32) / float(ga)).reshape(M, K // ga, 1)

        alpha_a4 = self.rms_alpha_a4()
        scale4 = torch.minimum(rms * alpha_a4, amax).clamp_min(1e-8) / 7.0
        u4 = torch.clamp(x_ag / scale4, -7.0, 7.0)
        u4_q = u4 + (torch.round(u4) - u4).detach()
        a4_hat = (u4_q * scale4).reshape(M, K).to(dtype=torch.bfloat16)

        D = self.dense_per_shard
        R = self.i4_per_shard
        S = self.dense_shards
        if D > 0 and self.W_dense_i8 is not None:
            bound8 = torch.minimum(rms * self.rms_alpha_a8, amax) if self.rms_alpha_a8 > 0.0 else amax
            scale8 = bound8.clamp_min(1e-8) / 127.0
            u8 = torch.clamp(x_ag / scale8, -127.0, 127.0)
            u8_q = u8 + (torch.round(u8) - u8).detach()
            a8_hat = (u8_q * scale8).reshape(M, K).to(dtype=torch.bfloat16)
            eff_den_scales = self.effective_dense_scales()
        else:
            a8_hat = None
            eff_den_scales = None

        eff_i4_scales = self.effective_i4_scales()  # [S, R, G_w]
        shard_outs: List[torch.Tensor] = []
        for s in range(S):
            if D > 0 and a8_hat is not None and eff_den_scales is not None and self.W_dense_i8 is not None:
                raw_d = F.linear(a8_hat, self.W_dense_i8[s].to(dtype=torch.bfloat16)).to(dtype=torch.float32)
                shard_outs.append(raw_d * eff_den_scales[s].unsqueeze(0))
            if R > 0:
                y_i4 = _GroupQuantLinearSTEFn.apply(
                    a4_hat,
                    self.W_i4_rot[s],
                    eff_i4_scales[s],
                    self.q_i4_packed[s],
                    self.w_group_size,
                    -8.0,
                    7.0,
                )
                shard_outs.append(y_i4)

        y_rot = torch.cat(shard_outs, dim=1)
        eff_sv = self.effective_sv()
        y_unrot = F.linear(y_rot.reshape(M, N // 32, 32), self.H32).reshape(M, N) * eff_sv.unsqueeze(0)
        out = y_unrot.index_select(1, self.inv_row_perm) + self.mean_bias.unsqueeze(0)
        return out.reshape(*orig_shape[:-1], N).to(device=x.device, dtype=orig_dtype)

    @torch.no_grad()
    def export_production_int4_payload(self) -> Dict[str, Any]:
        """Export exact production INT4 [-8,+7] + FP16 group scales [S, R, G_w] as CPU Tensors (zero pickle-buffer RAM spike)."""
        S, D, R = self.dense_shards, self.dense_per_shard, self.i4_per_shard
        eff_i4_s = self.effective_i4_scales().detach().to(dtype=torch.float16).cpu().contiguous()
        i4_packed_cpu = self.q_i4_packed.detach().cpu().contiguous()

        if D > 0 and self.W_dense_i8 is not None:
            eff_den_s = self.effective_dense_scales().detach().to(dtype=torch.float16).cpu().contiguous()
            den_q_t = self.W_dense_i8.detach().cpu().contiguous()
        else:
            den_q_t = torch.zeros((S, 0, self.in_features), dtype=torch.int8)
            eff_den_s = torch.zeros((S, 0), dtype=torch.float16)

        return {
            "layer_idx": self.layer_idx,
            "mod_name": self.mod_name,
            "out_features": self.out_features,
            "in_features": self.in_features,
            "w_group_size": self.w_group_size,
            "a_group_size": self.a_group_size,
            "dense_shards": S,
            "dense_per_shard": D,
            "i4_packed_u8": i4_packed_cpu,                                                  # [S, R, K // 2] uint8
            "i4_scales_fp16": eff_i4_s,                                                     # [S, R, G_w] FP16
            "dense_q_i8": den_q_t,
            "dense_scales_fp16": eff_den_s,
            "mu": self.mu.detach().cpu().contiguous(),
            "su_whitened_fp16": self.effective_su().detach().to(dtype=torch.float16).cpu().contiguous(),
            "sv_fp16": self.effective_sv().detach().to(dtype=torch.float16).cpu().contiguous(),
            "mean_bias": self.mean_bias.detach().cpu().contiguous(),
            "inv_row_perm": self.inv_row_perm.detach().cpu().contiguous(),
            "rms_alpha_a4": float(self.rms_alpha_a4().item()),
            "rms_alpha_a8": float(self.rms_alpha_a8),
        }


def self_test_group_ste_parity() -> None:
    """Verify exact forward, LSQ/STE analytical backward, and zero-requant-gap for group K=128."""
    dev = torch.device("cuda:0")
    torch.manual_seed(2026)
    N, K, G_w = 256, 512, 128
    M = 16
    W = torch.randn((N, K), device=dev, dtype=torch.bfloat16) * 0.03
    sW = (W.float().reshape(N, K // G_w, G_w).abs().amax(-1) / 7.5).clamp_min(1e-5).to(torch.float16).to(torch.float32)
    x = torch.randn((M, K), device=dev, dtype=torch.bfloat16)
    q_init = torch.round(W.float().reshape(N, K // G_w, G_w) / sW.unsqueeze(-1)).clamp(-8.0, 7.0).reshape(N, K).to(torch.int8)
    q_pk = _pack_i4_signed(q_init)

    # 1. Compare _GroupQuantLinearSTEFn against explicit PyTorch autograd reference
    x1 = x.clone().requires_grad_(True)
    w1 = W.clone().requires_grad_(True)
    s1 = sW.clone().requires_grad_(True)
    y1 = _GroupQuantLinearSTEFn.apply(x1, w1, s1, q_pk, G_w, -8.0, 7.0)
    gy = torch.randn_like(y1)
    (y1 * gy).sum().backward()

    x2 = x.clone().requires_grad_(True)
    w2 = W.clone().requires_grad_(True)
    s2 = sW.clone().requires_grad_(True)
    u2 = w2.float().reshape(N, K // G_w, G_w) / s2.unsqueeze(-1)
    q2 = u2 + (torch.round(u2.clamp(-8.0, 7.0)) - u2).detach()
    # Mask STE outside [-8, 7]
    in_r = (u2 >= -8.0) & (u2 <= 7.0)
    q2_ste = torch.where(in_r, q2, q2.detach())
    w_hat2 = (q2_ste * s2.unsqueeze(-1)).reshape(N, K).to(dtype=torch.bfloat16)
    y2 = F.linear(x2, w_hat2).float()
    (y2 * gy).sum().backward()

    rel_y = float((y1 - y2).norm().item() / y2.norm().clamp_min(1e-8).item())
    rel_gx = float((x1.grad.float() - x2.grad.float()).norm().item() / x2.grad.float().norm().clamp_min(1e-8).item())
    rel_gw = float((w1.grad.float() - w2.grad.float()).norm().item() / w2.grad.float().norm().clamp_min(1e-8).item())
    rel_gs = float((s1.grad - s2.grad).norm().item() / s2.grad.norm().clamp_min(1e-8).item())
    assert rel_y < 1e-5 and rel_gx < 1e-2 and rel_gw < 1e-2 and rel_gs < 1e-2, (
        f"Group STE grad parity mismatch: y={rel_y}, gx={rel_gx}, gw={rel_gw}, gs={rel_gs}"
    )

    # 2. Verify full RawInt4GroupSTELinear zero-requant-gap
    H128 = sylvester_hadamard(128).to(device=dev, dtype=torch.float32)
    H32 = sylvester_hadamard(32).to(device=dev, dtype=torch.float32)
    S, D, R = 2, 32, 96
    init_rec = {
        "layer_idx": 20, "mod_name": "mlp.gate_proj", "out_features": N, "in_features": K,
        "w_group_size": G_w, "dense_shards": S, "dense_per_shard": D,
        "W_rot_adj": W.cpu(),
        "i4_scales": np.ones((S, R, K // G_w), dtype=np.float16) * np.float16(0.01),
        "dense_scales": np.ones((S, D), dtype=np.float16) * np.float16(0.001),
        "mu": np.zeros((K,), dtype=np.float32),
        "su_whitened": np.ones((K,), dtype=np.float16),
        "sv": np.ones((N,), dtype=np.float16),
        "mean_bias": np.zeros((N,), dtype=np.float32),
        "row_perm": np.arange(N, dtype=np.int64),
    }
    mod = RawInt4GroupSTELinear(init_rec, H128, H32, dev, a_group_size=128)
    mod.eval_fp16_round = True
    with torch.no_grad():
        ya = mod(x)
        pay = mod.export_production_int4_payload()
        # Re-run exact production forward from exported payload
        x_w = (x.float() - pay["mu"].to(dev)) * pay["su_whitened_fp16"].to(dev, dtype=torch.float32)
        xr = F.linear(x_w.reshape(M, K // 128, 128), H128)
        am = xr.abs().amax(dim=-1, keepdim=True)
        rm = torch.sqrt(sum64_rows((xr * xr).reshape(-1, 128).to(torch.float64)).to(dev, torch.float32) / 128.0).reshape(M, K // 128, 1)
        s4 = torch.minimum(rm * pay["rms_alpha_a4"], am).clamp_min(1e-8) / 7.0
        a4 = (torch.round(torch.clamp(xr / s4, -7.0, 7.0)) * s4).reshape(M, K).to(torch.bfloat16)
        b8 = torch.minimum(rm * pay["rms_alpha_a8"], am) if pay["rms_alpha_a8"] > 0.0 else am
        s8 = b8.clamp_min(1e-8) / 127.0
        a8 = (torch.round(torch.clamp(xr / s8, -127.0, 127.0)) * s8).reshape(M, K).to(torch.bfloat16)
        outs = []
        for s in range(S):
            wd = pay["dense_q_i8"][s].to(dev, dtype=torch.bfloat16)
            sd = pay["dense_scales_fp16"][s].to(dev, dtype=torch.float32)
            outs.append(F.linear(a8, wd).float() * sd.unsqueeze(0))
            qi = _unpack_i4_to_bf16(pay["i4_packed_u8"][s].to(dev)).float().reshape(R, K // G_w, G_w)
            si = pay["i4_scales_fp16"][s].to(dev, dtype=torch.float32)
            wi = (qi * si.unsqueeze(-1)).reshape(R, K).to(torch.bfloat16)
            outs.append(F.linear(a4, wi).float())
        yr = torch.cat(outs, dim=1)
        yu = F.linear(yr.reshape(M, N // 32, 32), H32).reshape(M, N) * pay["sv_fp16"].to(dev, dtype=torch.float32)
        yb = (yu.index_select(1, pay["inv_row_perm"].to(dev)) + pay["mean_bias"].to(dev)).to(torch.bfloat16)
    rel_p = float((ya.float() - yb.float()).norm().item() / yb.float().norm().clamp_min(1e-8).item())
    assert rel_p == 0.0, f"Zero-requant-gap mismatch: rel_p={rel_p}"
    print(
        f"[SelfTest] RawInt4GroupSTELinear (W=K128) parity & zero-requant-gap verified "
        f"(y={rel_y:.1e}, gx={rel_gx:.4f}, gw={rel_gw:.4f}, gs={rel_gs:.4f}, prod_gap={rel_p:.6f})",
        flush=True,
    )


def build_vram_balanced_dmap(target_set: set[Tuple[int, str]], n_layers: int = 52) -> Dict[str, Any]:
    """Partition 52 layers across 4 GPUs balancing static VRAM (BF16 W_i4_rot + SRD4B)."""
    layer_w = []
    for l_idx in range(n_layers):
        n_i4 = sum(1 for m in ALL_MODS if (l_idx, m) in target_set)
        # Rough static GiB/layer: ~0.62 GiB for 3x SRD-4b MLP + ~0.16 GiB for Attn; +0.16 GiB per Raw-INT4 mod (BF16+packed+scales)
        w = 1.15 + 0.25 * n_i4
        if l_idx == 0:
            w += 2.7
        if l_idx == n_layers - 1:
            w += 2.7
        layer_w.append(w)
    tot = sum(layer_w)
    target_per_gpu = tot / 4.0
    dmap: Dict[str, Any] = {
        "model.vision_tower": "cpu",
        "model.vision_adapter": "cpu",
        "model.vision_projection": "cpu",
        "model.language_model.embed_tokens": 0,
        "model.language_model.norm": 3,
        "model.language_model.rotary_emb": 0,
        "lm_head": 3,
    }
    cur_g = 0
    acc = 0.0
    for l_idx in range(n_layers):
        if cur_g < 3 and acc >= target_per_gpu * (cur_g + 1) - 0.5 * layer_w[l_idx]:
            cur_g += 1
        dmap[f"model.language_model.layers.{l_idx}"] = cur_g
        acc += layer_w[l_idx]
    return dmap


# =============================================================================
# 3. Main Pipeline
# =============================================================================
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--init-dir", type=Path, default=None, help="Optional override directory for cached LDLQ init chunks")
    parser.add_argument("--train-corpus", type=Path, default=ROOT / "datasets/pass2_mixed_1024/train_mixed_1024.u32")
    parser.add_argument("--teacher-dir", type=Path, default=PASS2_BASE_DIR / "teacher_shards_train_mixed_1024")
    parser.add_argument("--eval-cache", type=Path, default=PASS2_BASE_DIR / "eval_teachers.pt")
    parser.add_argument("--w-group-size", type=int, default=128, choices=(32, 64, 128))
    parser.add_argument("--a-group-size", type=int, default=128, choices=(32, 64, 128))
    parser.add_argument("--w4a4-target-frac", type=float, default=0.40, help="Target W4A4 param fraction (0.40 -> top 76 MLP mods)")
    parser.add_argument("--dense-frac", type=float, default=0.04)
    parser.add_argument("--train-tokens", type=int, default=2_097_152, help="Total STE tokens (default 2.10M = 32 steps x 64K)")
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--seqs-per-step", type=int, default=64)
    parser.add_argument("--micro-bs", type=int, default=2)
    parser.add_argument("--lm-chunk", type=int, default=512)
    parser.add_argument("--lr-weight", type=float, default=1.5e-6)
    parser.add_argument("--eps-weight", type=float, default=1.5e-5)
    parser.add_argument("--lr-i4-scale", type=float, default=4.0e-4, help="Peak LR for ~76M continuous W block scales")
    parser.add_argument("--lr-aux-scale", type=float, default=2.5, help="Multiplier for other continuous aux params")
    parser.add_argument("--freeze-w-steps", type=int, default=0, help="0 = smooth lr_w warmup from step 1 (no catch-up jump)")
    parser.add_argument("--eval-every", type=int, default=4)
    parser.add_argument("--ckpt-every", type=int, default=8, help="Save full resumable STE checkpoint every N steps (0=off)")
    parser.add_argument("--vram-fraction", type=float, default=0.88, help="Cap PyTorch VRAM allocator so hipBLASLt always retains raw headroom")
    parser.add_argument("--no-resume", action="store_true", help="Ignore existing ste_ckpt_latest.pt and start from step 0")
    parser.add_argument("--save-final-payload", action="store_true")
    args = parser.parse_args()

    # Cap PyTorch caching allocator per GPU so hipBLASLt workspaces never hit raw hipMalloc OOM
    if 0.0 < float(args.vram_fraction) < 1.0 and torch.cuda.is_available():
        for gi in range(torch.cuda.device_count()):
            torch.cuda.set_per_process_memory_fraction(float(args.vram_fraction), gi)

    t_all = time.perf_counter()
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    assert args.train_tokens % (args.seqs_per_step * args.seq_len) == 0
    assert args.seqs_per_step % args.micro_bs == 0
    n_train_seqs = args.train_tokens // args.seq_len
    total_opt_steps = n_train_seqs // args.seqs_per_step
    grad_accum = args.seqs_per_step // args.micro_bs

    self_test_group_ste_parity()

    # Select minimal prefix of L14..49 MLP mods reaching >= w4a4_target_frac
    scan_json = json.loads(SCAN_JSON_PATH.read_text())
    total_params = int(scan_json["total_text_params"])
    mlp_14_49 = [
        m for m in scan_json["per_module_ranked"]
        if 14 <= int(m["layer"]) <= 49 and str(m["module"]).startswith("mlp.")
    ]
    mlp_14_49.sort(key=lambda x: x["delta_kld"] / x["params"])

    target_mods: List[Tuple[int, str]] = []
    cum_p = 0
    for m in mlp_14_49:
        target_mods.append((int(m["layer"]), str(m["module"])))
        cum_p += int(m["params"])
        if cum_p / float(total_params) >= args.w4a4_target_frac:
            break
    target_set = set(target_mods)
    w4a4_frac = cum_p / float(total_params)
    n_srd4b = 52 * 8 - len(target_mods)
    print(
        f"[Plan] Pass 2 v2.5 Group-STE: {len(target_mods)} Raw-INT4 (W=K{args.w_group_size}, A=K{args.a_group_size}, "
        f"{100*args.dense_frac:.0f}% Dense) = {100*w4a4_frac:.2f}% params + {n_srd4b} frozen Pass 1 SRD-4b mods | "
        f"{total_opt_steps} steps x {args.seqs_per_step*args.seq_len:,} tok = {args.train_tokens:,} tok "
        f"(lr_w={args.lr_weight:.1e}, eps_w={args.eps_weight:.1e}, lr_i4_s={args.lr_i4_scale:.1e}, aux={args.lr_aux_scale:.1f}x)",
        flush=True,
    )

    # Load packed multi-domain corpus
    manifest = json.loads((args.train_corpus.parent / "manifest.json").read_text(encoding="utf-8"))
    arr_u32 = np.memmap(args.train_corpus, dtype=np.uint32, mode="r").reshape(int(manifest["total_seqs"]), int(manifest["seq_len"]))
    train_seqs = [torch.from_numpy(np.array(arr_u32[i], dtype=np.int64, copy=True)) for i in range(n_train_seqs)]

    teacher_dir = args.teacher_dir
    teacher_dir.mkdir(parents=True, exist_ok=True)
    init_dir = args.init_dir if args.init_dir is not None else (out_dir / f"raw_i4_w{args.w_group_size}_init_chunks")
    init_dir.mkdir(parents=True, exist_ok=True)
    resume_meta_path = out_dir / "ste_resume_meta.json"
    resume_ckpt_dir = out_dir / "ste_ckpt_latest"
    best_pay_path = out_dir / "pass2_group_raw_i4_best.pt"
    report_path = out_dir / "pass2_group_ste_report.json"

    chunk_ranges = [(c0, min(50, c0 + 6)) for c0 in range(14, 50, 6)]
    all_init_cached = all((init_dir / f"raw_i4_L{c0:02d}_L{c1-1:02d}.pt").is_file() for c0, c1 in chunk_ranges)

    def _find_shard(s: int) -> Optional[Path]:
        p1 = teacher_dir / f"teacher_shard_{s:04d}_{min(s + 512, n_train_seqs):04d}.pt"
        if p1.is_file():
            return p1
        p2 = teacher_dir / f"teacher_shard_{s:04d}_{s + 512:04d}.pt"
        return p2 if p2.is_file() else None

    all_teachers_cached = all(_find_shard(s) is not None for s in range(0, n_train_seqs, 512))

    # --- Phase 1 & 2: Compute missing teacher shards and/or W=K128 LDLQ init chunks ---
    if not (all_init_cached and all_teachers_cached):
        print(f"\n[Phase 1 & 2] Loading BF16 Muse-Glimmer-1.5-30B for missing init/teachers (init_cached={all_init_cached}, teachers_cached={all_teachers_cached})...", flush=True)
        cfg_hf = transformers.AutoConfig.from_pretrained(str(MODEL_PATH))
        n_layers = int(cfg_hf.text_config.num_hidden_layers)
        uniform_dmap = {
            "model.vision_tower": "cpu", "model.vision_adapter": "cpu", "model.vision_projection": "cpu",
            "model.language_model.embed_tokens": 0, "model.language_model.norm": 3,
            "model.language_model.rotary_emb": 0, "lm_head": 3,
        }
        for i in range(n_layers):
            uniform_dmap[f"model.language_model.layers.{i}"] = (i * 4) // n_layers

        bf16_model = transformers.AutoModelForImageTextToText.from_pretrained(
            str(MODEL_PATH), dtype=torch.bfloat16, device_map=uniform_dmap, low_cpu_mem_usage=True,
        )
        bf16_model.eval()
        if hasattr(bf16_model.model, "vision_tower"):
            bf16_model.model.vision_tower = None
            bf16_model.model.vision_adapter = None
            bf16_model.model.vision_projection = None
        gc.collect()
        lm_b = bf16_model.model.language_model
        tcfg_b = lm_b.config

        if not all_teachers_cached:
            _tmp = precompute_teacher_topk_batched(bf16_model, train_seqs, batch_size=4, top_k=64, shard_dir=teacher_dir, shard_size=512)
            del _tmp
            gc.collect()
            torch.cuda.empty_cache()

        if not all_init_cached:
            t_i0 = time.perf_counter()
            print(f"  Building Raw-INT4 W=K{args.w_group_size} {100*args.dense_frac:.0f}% Dense LDLQ init chunks for {len(target_mods)} MLP mods...", flush=True)
            calib_docs = read_corpus(str(ROOT / "datasets/muse_glimmer_128k"), "calibration", max_length=256)
            cal_state = []
            for doc in list(calib_docs[:64]):
                ids_d = doc.ids[:, :256].to("cuda:0")
                T = int(ids_d.shape[1])
                emb = lm_b.embed_tokens(ids_d)
                pos_ids = torch.arange(T, device=emb.device).unsqueeze(0)
                mask_kwargs = {"config": tcfg_b, "inputs_embeds": emb, "attention_mask": None, "cache": None, "position_ids": pos_ids}
                masks = {
                    "full_attention": create_causal_mask(**mask_kwargs),
                    "sliding_attention": create_sliding_window_causal_mask(**mask_kwargs),
                }
                pos_emb = lm_b.rotary_emb(emb, pos_ids)
                cal_state.append({
                    "h": emb.detach().cpu(),
                    "pos_ids": pos_ids.cpu(),
                    "pos_emb": (pos_emb[0].cpu(), pos_emb[1].cpu()),
                    "masks": {k: (v.cpu() if v is not None else None) for k, v in masks.items()},
                })

            with torch.no_grad():
                for l_idx in range(14):
                    layer = lm_b.layers[l_idx]
                    ldev = next(layer.parameters()).device
                    ltype = tcfg_b.layer_types[l_idx]
                    has_rope = bool(tcfg_b.layer_rope_theta[l_idx])
                    for st in cal_state:
                        h_d = st["h"].to(ldev)
                        m_d = st["masks"][ltype].to(ldev) if st["masks"][ltype] is not None else None
                        pe_d = (st["pos_emb"][0].to(ldev), st["pos_emb"][1].to(ldev)) if has_rope else None
                        st["h"] = layer(h_d, attention_mask=m_d, position_embeddings=pe_d, position_ids=st["pos_ids"].to(ldev), cache=None).detach().cpu()

            for c0, c1 in chunk_ranges:
                c_path = init_dir / f"raw_i4_L{c0:02d}_L{c1-1:02d}.pt"
                if c_path.is_file():
                    with torch.no_grad():
                        for l_idx in range(c0, c1):
                            layer = lm_b.layers[l_idx]
                            ldev = next(layer.parameters()).device
                            ltype = tcfg_b.layer_types[l_idx]
                            has_rope = bool(tcfg_b.layer_rope_theta[l_idx])
                            for st in cal_state:
                                h_d = st["h"].to(ldev)
                                m_d = st["masks"][ltype].to(ldev) if st["masks"][ltype] is not None else None
                                pe_d = (st["pos_emb"][0].to(ldev), st["pos_emb"][1].to(ldev)) if has_rope else None
                                st["h"] = layer(h_d, attention_mask=m_d, position_embeddings=pe_d, position_ids=st["pos_ids"].to(ldev), cache=None).detach().cpu()
                    continue

                chunk_out: Dict[Tuple[int, str], Dict[str, Any]] = {}
                for l_idx in range(c0, c1):
                    layer = lm_b.layers[l_idx]
                    ldev = next(layer.parameters()).device
                    ltype = tcfg_b.layer_types[l_idx]
                    has_rope = bool(tcfg_b.layer_rope_theta[l_idx])

                    acc: Dict[str, Dict[str, Any]] = {}
                    hooks = []
                    for s_name in ("mlp_in", "mlp_out"):
                        def make_hook(sn: str):
                            def _hook(_mod: nn.Module, inp: Tuple[torch.Tensor, ...]) -> None:
                                x = inp[0].detach()
                                K = int(x.shape[-1])
                                x2d = x.reshape(-1, K)
                                st_a = acc.get(sn)
                                if st_a is None:
                                    st_a = {
                                        "count": 0,
                                        "sum": torch.zeros((K,), dtype=torch.float64, device=ldev),
                                        "sumsq": torch.zeros((K,), dtype=torch.float64, device=ldev),
                                        "gram": torch.zeros((K, K), dtype=torch.float32, device=ldev),
                                    }
                                    acc[sn] = st_a
                                xt = x2d.to(dtype=torch.float64).transpose(0, 1).contiguous()
                                st_a["sum"] += sum64_rows(xt).to(ldev)
                                st_a["sumsq"] += sum64_rows(xt * xt).to(ldev)
                                xf32 = x2d.to(dtype=torch.float32)
                                st_a["gram"].addmm_(xf32.t(), xf32)
                                st_a["count"] += int(x2d.shape[0])
                            return _hook
                        hooks.append(get_submodule(layer, STREAM_GROUPS[s_name][0]).register_forward_pre_hook(make_hook(s_name)))

                    with torch.no_grad():
                        for st in cal_state:
                            h_d = st["h"].to(ldev)
                            m_d = st["masks"][ltype].to(ldev) if st["masks"][ltype] is not None else None
                            pe_d = (st["pos_emb"][0].to(ldev), st["pos_emb"][1].to(ldev)) if has_rope else None
                            st["h"] = layer(h_d, attention_mask=m_d, position_embeddings=pe_d, position_ids=st["pos_ids"].to(ldev), cache=None).detach().cpu()

                    for h in hooks:
                        h.remove()

                    for s_name in ("mlp_in", "mlp_out"):
                        m_list = [m for m in STREAM_GROUPS[s_name] if (l_idx, m) in target_set]
                        if not m_list:
                            continue
                        st_a = acc[s_name]
                        cnt = int(st_a["count"])
                        mu64 = st_a["sum"].cpu() / float(cnt)
                        var64 = (st_a["sumsq"].cpu() / float(cnt) - mu64 * mu64).clamp_min(0.0)
                        sigma64 = torch.sqrt(var64)
                        K = int(mu64.shape[0])
                        sigma_med = max(float(torch.median(sigma64).item()), 1e-4)
                        sigma_floor = max(0.05 * sigma_med, 1e-4)
                        d64 = torch.sqrt(sigma64.clamp_min(sigma_floor) / sigma_med)
                        su_sign = make_sign_vector(K, 2026, f"L{l_idx}.{s_name}:u").to(dtype=torch.float64)
                        su_fp16 = (su_sign / d64).clamp(-65504.0, 65504.0).to(dtype=torch.float16)
                        d_eff = su_sign / su_fp16.to(dtype=torch.float64)

                        gram = st_a["gram"] / float(cnt)
                        mu_d = mu64.to(device=ldev, dtype=torch.float32)
                        gram.addr_(mu_d, mu_d, alpha=-1.0)
                        inv_d = (1.0 / d_eff).to(device=ldev, dtype=torch.float32)
                        gram.mul_(inv_d[:, None]).mul_(inv_d[None, :])
                        gram = 0.5 * (gram + gram.t())
                        H_white_cpu = gram.cpu()

                        stats_obj = StreamStats(
                            count=cnt,
                            mu=mu64.to(dtype=torch.float32).numpy().copy(),
                            sigma=sigma64.to(dtype=torch.float32).numpy().copy(),
                            d_eff=d_eff.numpy().copy(),
                            su_whitened=su_fp16.numpy().copy(),
                            su_sign=su_sign.to(dtype=torch.float32).numpy().copy(),
                            H_I_whitened=H_white_cpu,
                        )
                        H_rot_d = rotate_hessian(
                            gram, su_sign.to(device=ldev, dtype=torch.float32), 128, device=ldev, math_mode="fast_fp32"
                        ).to(device=ldev, dtype=torch.float32)
                        L_d, _ = block_ldl(H_rot_d, block_size=32, damp=0.01, math_mode="fast_fp32")
                        L_d = L_d.to(device=ldev, dtype=torch.float32)

                        for m_name in m_list:
                            lin = get_submodule(layer, m_name)
                            rec = init_raw_i4_group_ldlq_state(
                                l_idx, m_name, lin.weight, stats_obj, L_d, H_rot_d, ldev,
                                w_group_size=args.w_group_size, dense_top_frac=args.dense_frac,
                            )
                            chunk_out[(l_idx, m_name)] = rec
                        del gram, H_rot_d, L_d
                    acc.clear()
                    torch.cuda.empty_cache()

                atomic_torch_save(chunk_out, c_path)
                sqnrs = [v["h_sqnr_db"] for v in chunk_out.values()]
                mean_sqnr = sum(sqnrs) / max(1, len(sqnrs))
                print(
                    f"    [Init Chunk L{c0:02d}..L{c1-1:02d}] {len(chunk_out)} mods, mean H-SQNR={mean_sqnr:.2f} dB -> {c_path.name} ({time.perf_counter()-t_i0:.1f}s)",
                    flush=True,
                )
                chunk_out.clear()
                gc.collect()
                torch.cuda.empty_cache()

        del bf16_model, lm_b
        gc.collect()
        torch.cuda.empty_cache()

    # --- Phase 3: Build 4-GPU VRAM-Balanced STE Model & Train ---
    # mmap=True keeps 26 GB eval_teachers.pt file-backed (~0 GB anonymous RSS instead of 26 GB!)
    eval_cache = torch.load(args.eval_cache, map_location="cpu", weights_only=False, mmap=True)
    test_cached = eval_cache["test_cached"]
    val16k_cached = eval_cache["val16k_cached"]
    bf16_test = eval_cache["bf16_test"]
    bf16_val = eval_cache["bf16_val"]

    dmap = build_vram_balanced_dmap(target_set, n_layers=52)
    print("\n[Phase 3] VRAM-balanced 4-GPU split:", flush=True)
    for g in range(4):
        ls = [i for i in range(52) if dmap[f"model.language_model.layers.{i}"] == g]
        ni4 = sum(1 for l in ls for m in ALL_MODS if (l, m) in target_set)
        print(f"  GPU {g}: L{ls[0]:02d}..L{ls[-1]:02d} ({len(ls):2d} layers, {ni4:2d} Raw-INT4 W=K{args.w_group_size} mods)", flush=True)

    model = load_skeleton_model_for_ste(MODEL_PATH, dmap)
    lm = model.model.language_model
    for p in model.parameters():
        p.requires_grad_(False)

    H128_by_dev = {g: sylvester_hadamard(128).to(device=f"cuda:{g}", dtype=torch.float32) for g in range(4)}
    H32_by_dev = {g: sylvester_hadamard(32).to(device=f"cuda:{g}", dtype=torch.float32) for g in range(4)}

    # Install 340 frozen Pass 1 SRD-4b modules
    print(f"  Installing {n_srd4b} frozen Pass 1 SRD-4b modules...", flush=True)
    ptq1 = load_ckpt(PASS1_PTQ_PATH)
    srd4b_ser = ptq1["srd4b_serialized"]
    ste_4b_mods: Dict[Tuple[int, str], SRD4BFrozenQADLinear] = {}
    for (l_idx, m_name) in sorted(srd4b_ser.keys()):
        if (l_idx, m_name) in target_set:
            continue
        g = int(dmap[f"model.language_model.layers.{l_idx}"])
        srd_mod = deserialize_srd_linear(srd4b_ser[(l_idx, m_name)])
        wdev = torch.device("cuda:2") if g == 0 else torch.device(f"cuda:{g}")
        qmod = SRD4BFrozenQADLinear(srd_mod, torch.device(f"cuda:{g}"), work_device=wdev)
        srd_mod.to("cpu")
        set_submodule(lm.layers[l_idx], m_name, qmod)
        ste_4b_mods[(l_idx, m_name)] = qmod
    del ptq1, srd4b_ser
    gc.collect()
    torch.cuda.empty_cache()
    assert len(ste_4b_mods) == n_srd4b, f"Expected {n_srd4b} SRD-4b mods, got {len(ste_4b_mods)}"

    # Install 76 group-scaled Raw-INT4 STE modules
    print(f"  Installing {len(target_mods)} group-scaled Raw-INT4 (W=K{args.w_group_size}, A=K{args.a_group_size}) STE modules...", flush=True)
    ste_i4_mods: Dict[Tuple[int, str], RawInt4GroupSTELinear] = {}
    for c0, c1 in chunk_ranges:
        ck = load_ckpt(init_dir / f"raw_i4_L{c0:02d}_L{c1-1:02d}.pt")
        for key in sorted(ck.keys()):
            if key not in target_set:
                continue
            l_idx, m_name = key
            g = int(dmap[f"model.language_model.layers.{l_idx}"])
            qmod = RawInt4GroupSTELinear(
                ck[key], H128_by_dev[g], H32_by_dev[g], torch.device(f"cuda:{g}"),
                a_group_size=args.a_group_size, init_rms_alpha_a4=2.7, rms_alpha_a8=0.0,
            )
            set_submodule(lm.layers[l_idx], m_name, qmod)
            ste_i4_mods[key] = qmod
        del ck
    gc.collect()
    torch.cuda.empty_cache()
    assert len(ste_i4_mods) == len(target_mods)

    norm_named: List[Tuple[str, nn.Parameter]] = []
    for name, mod in lm.named_modules():
        if "norm" in name.lower() and hasattr(mod, "weight") and isinstance(mod.weight, nn.Parameter):
            mod.weight.data = mod.weight.data.float()
            mod.weight.requires_grad_(True)
            norm_named.append((name, mod.weight))
    norm_params = [p for _, p in norm_named]

    p_i4_scl, p_den_scl, p_i4_rot, p_i4_bias, p_i4_clip, p_w_rot = [], [], [], [], [], []
    for key in sorted(ste_i4_mods.keys()):
        qm = ste_i4_mods[key]
        p_i4_scl.append(qm.i4_scale_delta)
        if qm.dense_scale_delta is not None:
            p_den_scl.append(qm.dense_scale_delta)
        p_i4_rot.extend([qm.su_delta, qm.sv_delta])
        p_i4_bias.append(qm.mean_bias)
        p_i4_clip.append(qm.clip_logit)
        p_w_rot.append(qm.W_i4_rot)

    p_4b_sv, p_4b_bias = [], []
    for key in sorted(ste_4b_mods.keys()):
        qm = ste_4b_mods[key]
        p_4b_sv.append(qm.sv_delta)
        p_4b_bias.append(qm.mean_bias)

    # Aux & continuous group scales FIRST so effective_i4_scales() updates BEFORE W_i4_rot._on_fp32_chunk!
    aux_s = float(args.lr_aux_scale)
    param_groups = [
        {"params": p_i4_scl,    "lr": args.lr_i4_scale,  "eps": 1e-8,            "weight_decay": 0.0},
        {"params": p_den_scl,   "lr": 8.0e-5 * aux_s,    "eps": 1e-8,            "weight_decay": 0.0},
        {"params": p_i4_rot,    "lr": 8.0e-5 * aux_s,    "eps": 1e-8,            "weight_decay": 0.0},
        {"params": p_i4_bias,   "lr": 4.0e-5 * aux_s,    "eps": 1e-8,            "weight_decay": 0.0},
        {"params": p_i4_clip,   "lr": 1.0e-3 * aux_s,    "eps": 1e-8,            "weight_decay": 0.0},
        {"params": p_4b_sv,     "lr": 8.0e-5 * aux_s,    "eps": 1e-8,            "weight_decay": 0.0},
        {"params": p_4b_bias,   "lr": 4.0e-5 * aux_s,    "eps": 1e-8,            "weight_decay": 0.0},
        {"params": norm_params, "lr": 4.0e-5 * aux_s,    "eps": 1e-8,            "weight_decay": 0.0},
        {"params": p_w_rot,     "lr": args.lr_weight,    "eps": args.eps_weight, "weight_decay": 0.0},
    ]
    w_group_idx = len(param_groups) - 1
    all_trainable = [p for g in param_groups for p in g["params"]]
    p_aux_trainable = [p for g in param_groups[:-1] for p in g["params"]]
    n_i4_scales = sum(p.numel() for p in p_i4_scl)
    n_train_params = sum(p.numel() for p in all_trainable)
    print(
        f"  Trainable params: {n_train_params:,} (including {n_i4_scales:,} continuous W=K{args.w_group_size} block scales; W_dense_i8 FROZEN)",
        flush=True,
    )
    for gi in range(4):
        print(f"  [VRAM pre-opt] GPU {gi}: {torch.cuda.memory_allocated(gi)/float(2**30):.2f} GiB allocated", flush=True)

    opt = Blockwise8BitAdamW(
        param_groups,
        betas=(0.9, 0.95),
        eps=1e-8,
        block_size=256,
        chunk_blocks=16384,
        stochastic_rounding=False,
        state_on_cpu=True,
        fp32_master_on_cpu=True,
    )

    freeze_w_steps = max(0, int(args.freeze_w_steps))
    warmup_aux = min(4, max(2, total_opt_steps // 8))
    warmup_w = min(6, max(2, (total_opt_steps - freeze_w_steps) // 5))

    def _lr_w_lambda(step: int) -> float:
        if step < freeze_w_steps:
            return 0.0
        s = step - freeze_w_steps
        if s < warmup_w:
            return float(s + 1) / float(warmup_w)
        prog = float(s - warmup_w) / float(max(1, total_opt_steps - freeze_w_steps - warmup_w))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    def _lr_aux_lambda(step: int) -> float:
        if step < warmup_aux:
            return float(step + 1) / float(warmup_aux)
        prog = float(step - warmup_aux) / float(max(1, total_opt_steps - warmup_aux))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, [_lr_aux_lambda] * (len(param_groups) - 1) + [_lr_w_lambda])

    probe_keys = [k for k in ((20, "mlp.up_proj"), (35, "mlp.down_proj"), (45, "mlp.up_proj")) if k in ste_i4_mods]
    probe_init_q = {pk: ste_i4_mods[pk].q_i4_packed.detach().cpu().clone() for pk in probe_keys}
    probe_prev_q = {pk: probe_init_q[pk].clone() for pk in probe_keys}

    def compute_probe_flip_pcts() -> Tuple[float, float]:
        if not probe_init_q:
            return 0.0, 0.0
        changed_cum, changed_step, total = 0, 0, 0
        with torch.no_grad():
            for pk in probe_keys:
                q_cur = ste_i4_mods[pk].q_i4_packed.detach().cpu()
                d0 = q_cur ^ probe_init_q[pk]
                dp = q_cur ^ probe_prev_q[pk]
                changed_cum += int(((d0 & 0x0F) != 0).sum().item()) + int(((d0 & 0xF0) != 0).sum().item())
                changed_step += int(((dp & 0x0F) != 0).sum().item()) + int(((dp & 0xF0) != 0).sum().item())
                total += int(q_cur.numel()) * 2
                probe_prev_q[pk] = q_cur.clone()
        return 100.0 * changed_step / max(1, total), 100.0 * changed_cum / max(1, total)

    def _clear_all_gpu_caches() -> None:
        for gi in range(torch.cuda.device_count()):
            with torch.cuda.device(gi):
                torch.cuda.empty_cache()

    def _export_prod_payload_dict(meta_report: Dict[str, Any]) -> Dict[str, Any]:
        packed_i4 = {k: ste_i4_mods[k].export_production_int4_payload() for k in sorted(ste_i4_mods)}
        srd4b_deltas = {
            k: {
                "sv_delta": ste_4b_mods[k].sv_delta.detach().cpu().clone(),
                "mean_bias": ste_4b_mods[k].mean_bias.detach().cpu().clone(),
            }
            for k in sorted(ste_4b_mods)
        }
        trained_norms = {name: p.detach().to(dtype=torch.bfloat16).cpu().clone() for name, p in norm_named}
        return {
            "raw_i4_packed": packed_i4,
            "srd4b_deltas": srd4b_deltas,
            "trained_norms": trained_norms,
            "pass1_ptq_path": str(PASS1_PTQ_PATH),
            "report": meta_report,
        }

    def _save_resume_ckpt(step_idx: int, best_comb: float, init_alpha: float, s0_t: Dict[str, Any], s0_v: Dict[str, Any], hist: List[Dict[str, Any]]) -> None:
        """Save sharded STE resume state into ``resume_ckpt_dir`` with bounded <7 GB host RAM peak."""
        t_ck0 = time.perf_counter()
        resume_ckpt_dir.mkdir(parents=True, exist_ok=True)
        # 1. Save Raw-INT4 modules sharded by GPU (only ~6 GB on host at a time)
        for gi in range(4):
            shard_i4 = {}
            for k in sorted(ste_i4_mods):
                qm = ste_i4_mods[k]
                if qm.dev.index != gi:
                    continue
                shard_i4[k] = {
                    "W_i4_rot": qm.W_i4_rot.detach().cpu(),
                    "q_i4_packed": qm.q_i4_packed.detach().cpu(),
                    "i4_scale_delta": qm.i4_scale_delta.detach().cpu(),
                    "dense_scale_delta": qm.dense_scale_delta.detach().cpu() if qm.dense_scale_delta is not None else None,
                    "su_delta": qm.su_delta.detach().cpu(),
                    "sv_delta": qm.sv_delta.detach().cpu(),
                    "mean_bias": qm.mean_bias.detach().cpu(),
                    "clip_logit": qm.clip_logit.detach().cpu(),
                }
            if shard_i4:
                atomic_torch_save(shard_i4, resume_ckpt_dir / f"raw_i4_gpu{gi}.pt")
                del shard_i4
                gc.collect()
        # 2. Save optimizer state zero-copy (8-bit states are already CPU tensors -> streamed straight to zip)
        opt_states = []
        for p in all_trainable:
            st_p = opt.state.get(p)
            if not st_p:
                opt_states.append(None)
            else:
                opt_states.append({
                    sk: (sv.detach() if (isinstance(sv, torch.Tensor) and sv.device.type == "cpu") else (sv.detach().cpu() if isinstance(sv, torch.Tensor) else sv))
                    for sk, sv in st_p.items()
                })
        atomic_torch_save(opt_states, resume_ckpt_dir / "opt_states.pt")
        del opt_states
        gc.collect()
        # 3. Write meta.pt LAST as atomic commit marker
        srd4b_st = {
            k: {
                "sv_delta": ste_4b_mods[k].sv_delta.detach().cpu(),
                "mean_bias": ste_4b_mods[k].mean_bias.detach().cpu(),
            }
            for k in sorted(ste_4b_mods)
        }
        norm_st = {name: p.detach().cpu() for name, p in norm_named}
        atomic_torch_save(
            {
                "step": int(step_idx),
                "best_comb_kld": float(best_comb),
                "best_alpha": float(init_alpha),
                "s0_test": s0_t,
                "s0_val": s0_v,
                "history": hist,
                "srd4b_state": srd4b_st,
                "norm_state": norm_st,
                "sched_state": sched.state_dict(),
            },
            resume_ckpt_dir / "meta.pt",
        )
        del srd4b_st, norm_st
        gc.collect()
        _clear_all_gpu_caches()
        print(f"  [Checkpoint] Saved sharded STE resume state @ step {step_idx} -> {resume_ckpt_dir.name}/ ({time.perf_counter()-t_ck0:.1f}s)", flush=True)

    def eval_both(*, fp16_round: bool = True) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        _clear_all_gpu_caches()
        for qm in ste_i4_mods.values():
            qm.eval_fp16_round = fp16_round
        with torch.no_grad():
            mt = evaluate_cached_set_multigpu(model, dmap, test_cached)
            mv = evaluate_cached_set_multigpu(model, dmap, val16k_cached)
        for qm in ste_i4_mods.values():
            qm.eval_fp16_round = False
        _clear_all_gpu_caches()
        return mt, mv

    start_step = 1
    best_comb_kld = float("inf")
    history: List[Dict[str, Any]] = []

    if (not args.no_resume) and (resume_ckpt_dir / "meta.pt").is_file():
        print(f"\n[Resume] Loading sharded STE checkpoint from {resume_ckpt_dir}/...", flush=True)
        ck = load_ckpt(resume_ckpt_dir / "meta.pt")
        start_step = int(ck["step"]) + 1
        best_comb_kld = float(ck["best_comb_kld"])
        best_alpha = float(ck["best_alpha"])
        s0_test = ck["s0_test"]
        s0_val = ck["s0_val"]
        history = list(ck["history"])
        with torch.no_grad():
            for gi in range(4):
                sh_p = resume_ckpt_dir / f"raw_i4_gpu{gi}.pt"
                if not sh_p.is_file():
                    continue
                sh_i4 = torch.load(sh_p, map_location="cpu", weights_only=False, mmap=True)
                for k, st_m in sh_i4.items():
                    qm = ste_i4_mods[k]
                    qm.W_i4_rot.copy_(st_m["W_i4_rot"].to(device=qm.dev, dtype=qm.W_i4_rot.dtype))
                    qm.q_i4_packed.copy_(st_m["q_i4_packed"].to(device=qm.dev, dtype=qm.q_i4_packed.dtype))
                    qm.i4_scale_delta.copy_(st_m["i4_scale_delta"].to(device=qm.dev, dtype=qm.i4_scale_delta.dtype))
                    if qm.dense_scale_delta is not None and st_m["dense_scale_delta"] is not None:
                        qm.dense_scale_delta.copy_(st_m["dense_scale_delta"].to(device=qm.dev, dtype=qm.dense_scale_delta.dtype))
                    qm.su_delta.copy_(st_m["su_delta"].to(device=qm.dev, dtype=qm.su_delta.dtype))
                    qm.sv_delta.copy_(st_m["sv_delta"].to(device=qm.dev, dtype=qm.sv_delta.dtype))
                    qm.mean_bias.copy_(st_m["mean_bias"].to(device=qm.dev, dtype=qm.mean_bias.dtype))
                    qm.clip_logit.copy_(st_m["clip_logit"].to(device=qm.dev, dtype=qm.clip_logit.dtype))
                del sh_i4
                gc.collect()
            for k, st_4b in ck["srd4b_state"].items():
                qm4 = ste_4b_mods[k]
                qm4.sv_delta.copy_(st_4b["sv_delta"].to(device=qm4.dev, dtype=qm4.sv_delta.dtype))
                qm4.mean_bias.copy_(st_4b["mean_bias"].to(device=qm4.dev, dtype=qm4.mean_bias.dtype))
            for name, p in norm_named:
                p.copy_(ck["norm_state"][name].to(device=p.device, dtype=p.dtype))
            # Restore Blockwise8BitAdamW state with mmap=True to avoid doubling 40 GB host RAM
            opt_states_loaded = torch.load(resume_ckpt_dir / "opt_states.pt", map_location="cpu", weights_only=False, mmap=True)
            for p, st_p in zip(all_trainable, opt_states_loaded):
                if st_p is None:
                    continue
                is_8b = bool(st_p.get("is_8bit", False))
                restored: Dict[str, Any] = {}
                for sk, sv in st_p.items():
                    if isinstance(sv, torch.Tensor):
                        target_dev = torch.device("cpu") if (is_8b or sk == "master_res_f16") else p.device
                        restored[sk] = sv.clone().to(device=target_dev).contiguous()
                    else:
                        restored[sk] = sv
                opt.state[p] = restored
            del opt_states_loaded
        sched.load_state_dict(ck["sched_state"])
        for pk in probe_keys:
            probe_prev_q[pk] = ste_i4_mods[pk].q_i4_packed.detach().cpu().clone()
        del ck
        gc.collect()
        _clear_all_gpu_caches()
        print(f"  [Resume] Restored step {start_step - 1}/{total_opt_steps} (best_comb_kld={best_comb_kld:.5f}); resuming at step {start_step}", flush=True)
    else:
        # Quick Step 0 RMS-alpha sweep on test.jsonl (~45s) to pick optimal initial rms_alpha_a4
        print("\n[Step 0 RMS+amax Guard Sweep] Selecting optimal initial rms_alpha_a4...", flush=True)
        best_alpha, best_kld = 2.7, float("inf")
        for cand_a in (2.5, 2.7, 2.9, 3.1, 3.4):
            for qm in ste_i4_mods.values():
                qm.set_rms_alpha_a4(cand_a)
                qm.eval_fp16_round = True
            with torch.no_grad():
                mt_c = evaluate_cached_set_multigpu(model, dmap, test_cached)
            print(f"  alpha_rms_a4={cand_a:.2f} -> test: KLD={mt_c['kld']:.5f} Top1={100*mt_c['top1']:5.2f}% PPL={mt_c['ppl']:.4f}", flush=True)
            if mt_c["kld"] < best_kld:
                best_kld = float(mt_c["kld"])
                best_alpha = cand_a
        for qm in ste_i4_mods.values():
            qm.set_rms_alpha_a4(best_alpha)
            qm.eval_fp16_round = False
        print(f"  -> Selected init rms_alpha_a4 = {best_alpha:.2f} (a8 guard = 5.0)", flush=True)

        s0_test, s0_val = eval_both(fp16_round=True)
        best_comb_kld = 0.5 * float(s0_test["kld"]) + 0.5 * float(s0_val["kld"])
        print(
            f"\n[Step 0 PTQ (40.1% Raw-INT4 W=K{args.w_group_size} A=K{args.a_group_size} RMS+amax a4={best_alpha:.2f}/a8=5.0 4%D LDLQ + 59.9% Pass 1 SRD-4b)]\n"
            f"  test:   KLD={s0_test['kld']:.5f} Top1={100*s0_test['top1']:5.2f}% Top5={100*s0_test['top5']:5.2f}% PPL={s0_test['ppl']:.4f}\n"
            f"  val16k: KLD={s0_val['kld']:.5f} Top1={100*s0_val['top1']:5.2f}% Top5={100*s0_val['top5']:5.2f}% PPL={s0_val['ppl']:.4f}",
            flush=True,
        )

    teacher_train: List[Dict[str, torch.Tensor]] = []
    for sh_start in range(0, n_train_seqs, 512):
        sh_end = min(sh_start + 512, n_train_seqs)
        sh_path = _find_shard(sh_start)
        assert sh_path is not None
        teacher_train.extend(load_ckpt(sh_path)[: sh_end - sh_start])
    print(f"  Loaded {len(teacher_train)} multi-domain teacher seqs ({len(teacher_train)*args.seq_len:,} tok)", flush=True)

    qad_stages, _stage_cache = build_qad_1f1b_stages(model, dmap, micro_bs=args.micro_bs, seq_len=args.seq_len)
    t_tr0 = time.perf_counter()
    steps_done_this_run = 0
    for gi in range(4):
        torch.cuda.reset_peak_memory_stats(gi)

    for opt_step in range(start_step, total_opt_steps + 1):
        opt.zero_grad(set_to_none=True)
        base_seq = (opt_step - 1) * args.seqs_per_step
        step_microbatches = [
            teacher_train[base_seq + acc_i * args.micro_bs : base_seq + (acc_i + 1) * args.micro_bs]
            for acc_i in range(grad_accum)
        ]

        mb_loss_acc = 0.0
        t_step0 = time.perf_counter()
        log_mb_every = max(1, grad_accum // 4)

        def _loss_bwd_mb(h_out: torch.Tensor, mb_idx: int) -> float:
            nonlocal mb_loss_acc
            val = chunked_lm_head_kl_backward(
                h_out,
                lambda hc: apply_muse_lm_head(model, hc),
                step_microbatches[mb_idx],
                grad_scale=1.0 / float(grad_accum),
                skip_first_pos=4,
                token_chunk_size=args.lm_chunk,
            )
            mb_loss_acc += val
            done_mb = mb_idx + 1
            if done_mb % log_mb_every == 0 or done_mb == grad_accum:
                print(
                    f"    [step {opt_step:3d}/{total_opt_steps} mb {done_mb:2d}/{grad_accum:2d}] "
                    f"running_KL={mb_loss_acc*(grad_accum/done_mb):.5f} | step_elapsed={time.perf_counter()-t_step0:5.1f}s",
                    flush=True,
                )
            return val

        step_loss = run_1f1b_pipeline_step(qad_stages, step_microbatches, _loss_bwd_mb, stage_via_cpu=True)

        if opt_step <= freeze_w_steps:
            for p in p_w_rot:
                p.grad = None

        gn_w_sq = sum(float(p.grad.detach().float().pow(2).sum().item()) for p in p_w_rot if p.grad is not None)
        gn_aux_sq = sum(float(p.grad.detach().float().pow(2).sum().item()) for p in p_aux_trainable if p.grad is not None)
        gn_w, gn_aux = math.sqrt(gn_w_sq), math.sqrt(gn_aux_sq)
        grad_norm = math.sqrt(gn_w_sq + gn_aux_sq)
        if not math.isfinite(grad_norm):
            print(f"  [WARN] Non-finite grad_norm at step {opt_step}; skipping", flush=True)
            opt.zero_grad(set_to_none=True)
            sched.step()
            continue
        if grad_norm > 1.0:
            scale = 1.0 / (grad_norm + 1e-6)
            for p in all_trainable:
                if p.grad is not None:
                    p.grad.mul_(scale)

        cur_lr_w = opt.param_groups[w_group_idx]["lr"]
        cur_lr_s = opt.param_groups[0]["lr"]
        opt.step()
        sched.step()
        steps_done_this_run += 1

        if opt_step in (start_step, start_step + 1):
            for gi in range(4):
                print(
                    f"  [VRAM after step {opt_step}] GPU {gi}: cur={torch.cuda.memory_allocated(gi)/2**30:.2f} GiB, "
                    f"res={torch.cuda.memory_reserved(gi)/2**30:.2f} GiB, "
                    f"peak={torch.cuda.max_memory_allocated(gi)/2**30:.2f} GiB / 31.86 GiB",
                    flush=True,
                )
        # Release fragmented cached blocks on EVERY GPU every step to prevent hipBLASLt raw OOM
        _clear_all_gpu_caches()

        flip_step, flip_cum = compute_probe_flip_pcts()
        s_delta_max = max(float(p.detach().abs().max().item()) for p in p_i4_scl)
        alphas = [float(qm.rms_alpha_a4().item()) for qm in ste_i4_mods.values()]
        dt = time.perf_counter() - t_tr0
        tok_done = opt_step * args.seqs_per_step * args.seq_len
        tok_run = steps_done_this_run * args.seqs_per_step * args.seq_len
        eta_min = (dt / float(max(1, steps_done_this_run))) * float(total_opt_steps - opt_step) / 60.0
        print(
            f"  step {opt_step:3d}/{total_opt_steps} ({tok_done/1e6:5.2f}M tok) | train_KL={step_loss:.5f} | "
            f"gn_w={gn_w:5.3f} gn_aux={gn_aux:5.3f} | lr_w={cur_lr_w:.2e} lr_s={cur_lr_s:.2e} | "
            f"max|ds|={s_delta_max:.2e} flip={flip_step:5.3f}% (cum={flip_cum:5.2f}%) | "
            f"a4_rms=[{min(alphas):.2f},{sum(alphas)/len(alphas):.2f},{max(alphas):.2f}] | {tok_run/dt:5.0f} tok/s | {dt/60:5.1f}m (eta {eta_min:4.1f}m)",
            flush=True,
        )

        if opt_step % args.eval_every == 0 or opt_step == total_opt_steps:
            mt, mv = eval_both(fp16_round=True)
            red_t = 100.0 * (1.0 - mt["kld"] / max(s0_test["kld"], 1e-9))
            red_v = 100.0 * (1.0 - mv["kld"] / max(s0_val["kld"], 1e-9))
            rec = {
                "step": opt_step,
                "tokens": tok_done,
                "elapsed_sec": round(dt, 1),
                "train_kl": round(float(step_loss), 6),
                "flip_cum_pct": round(flip_cum, 4),
                "max_i4_scale_delta": round(s_delta_max, 6),
                "test": mt,
                "val16k": mv,
                "kld_reduction_pct_test": round(red_t, 2),
                "kld_reduction_pct_val16k": round(red_v, 2),
            }
            history.append(rec)
            comb_kld = 0.5 * float(mt["kld"]) + 0.5 * float(mv["kld"])
            best_mark = ""
            if comb_kld < best_comb_kld:
                best_comb_kld = comb_kld
                best_mark = " *NEW BEST*"
                atomic_torch_save(_export_prod_payload_dict({"step": opt_step, "rec": rec}), best_pay_path)
                _clear_all_gpu_caches()
            print(
                f"  >>> [Eval step {opt_step:3d} ({tok_done/1e6:.2f}M tok)] "
                f"test: KLD={mt['kld']:.5f} ({red_t:+.1f}%) Top1={100*mt['top1']:5.2f}% Top5={100*mt['top5']:5.2f}% PPL={mt['ppl']:.4f} | "
                f"val16k: KLD={mv['kld']:.5f} ({red_v:+.1f}%) Top1={100*mv['top1']:5.2f}% Top5={100*mv['top5']:5.2f}% PPL={mv['ppl']:.4f}{best_mark}",
                flush=True,
            )
            atomic_json_save(
                {"status": "running" if opt_step < total_opt_steps else "completed", "best_comb_kld": round(best_comb_kld, 6), "step0_test": s0_test, "step0_val": s0_val, "history": history},
                resume_meta_path,
            )

        if args.ckpt_every > 0 and opt_step % args.ckpt_every == 0 and opt_step < total_opt_steps:
            _save_resume_ckpt(opt_step, best_comb_kld, best_alpha, s0_test, s0_val, history)

    final_rec = history[-1]
    report = {
        "pass": f"pass2_v2.5_group_w{args.w_group_size}_a{args.a_group_size}_{int(round(100*w4a4_frac))}pct",
        "model": str(MODEL_PATH),
        "train_corpus": str(args.train_corpus),
        "w_group_size": args.w_group_size,
        "a_group_size": args.a_group_size,
        "raw_i4_modules_count": len(ste_i4_mods),
        "raw_i4_param_frac": round(w4a4_frac, 4),
        "srd4b_modules_count": len(ste_4b_mods),
        "dense_frac": args.dense_frac,
        "num_continuous_w_scales": n_i4_scales,
        "lr_weight": args.lr_weight,
        "eps_weight": args.eps_weight,
        "lr_i4_scale": args.lr_i4_scale,
        "lr_aux_scale": args.lr_aux_scale,
        "train_tokens": args.train_tokens,
        "bf16_test": bf16_test,
        "bf16_val16k": bf16_val,
        "step0_ptq_test": s0_test,
        "step0_ptq_val16k": s0_val,
        "final_prod_rounded_test": final_rec["test"],
        "final_prod_rounded_val16k": final_rec["val16k"],
        "kld_reduction_pct_test": final_rec["kld_reduction_pct_test"],
        "kld_reduction_pct_val16k": final_rec["kld_reduction_pct_val16k"],
        "history": history,
        "total_sec": round(time.perf_counter() - t_all, 1),
    }
    atomic_json_save(report, report_path)
    print(f"\n=== PASS 2 v2.5 GROUP-STE COMPLETE ({report['total_sec']/60:.1f} min) -> {report_path} ===", flush=True)

    if args.save_final_payload:
        pay_path = out_dir / "pass2_group_raw_i4_packed.pt"
        atomic_torch_save(_export_prod_payload_dict(report), pay_path)
        print(f"  Saved complete production W4A4+W4A8 checkpoint -> {pay_path}", flush=True)


if __name__ == "__main__":
    main()
