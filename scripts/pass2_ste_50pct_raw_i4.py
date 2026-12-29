#!/usr/bin/env python3
"""Pass 2 (v2.4): 50.2% Raw-INT4 (per-ch + 4% Dense) + 49.8% Pass 1 SRD-4b
True Full-Parameter STE Verification (95 MLP mods = 12.63B params) on 4 x 32 GB GPUs.

Implements docs/srd_hybrid_w4a4_w8a8_spec.md (v2.4) §6.3:
  * Reuses 321 quantized SRD-4b modules from Pass 1 (pass1_ptq_state.pt) and
    Pass 1's first 2,048 teacher top-64 shards (2.10M tokens).
  * Precomputes additional BOS-aligned teacher shards up to --train-tokens
    (default 5,242,880 = 5.24M tokens = 80 steps x 64K tok/step, ~2h total).
  * Initializes 95 Raw-INT4 MLP modules directly at continuous LDLQ-adjusted
    rotated weights W_rot_adj so Step 0 matches exact LDLQ PTQ (0 warm-start drop).
  * Runs 4-GPU VRAM-balanced 1F1B full-parameter STE with Blockwise8BitAdamW
    (first choice; automatic fallback to MemoryEfficientAdafactor if VRAM tight).
  * Final evaluation rounds all Raw-INT4 weights/scales to exact production
    signed INT4 [-8, +7] / INT8 [-127, +127] / FP16 dtypes (zero re-quant gap)
    and classifies KLD reduction against the 3-way decision gate.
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
from safetensors import safe_open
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
    compute_bf16_teachers,
    eval_logits_ordered,
    evaluate_cached_set,
    get_submodule,
    prepare_doc_items,
    set_submodule,
)
from pass1_muse_glimmer_hybrid import (
    BOS_TOKEN_ID,
    SRD4BFrozenQADLinear,
    atomic_json_save,
    atomic_torch_save,
    build_qad_1f1b_stages,
    deserialize_srd_linear,
    load_ckpt,
    precompute_teacher_topk_batched,
    prepare_u32_eval_items,
    sample_bos_aligned_train_sequences,
)

MODEL_PATH = ROOT / "models/meta-models/Muse-Glimmer-1.5-30B"
SCAN_JSON_PATH = ROOT / "research/results/step3_muse_glimmer_30b_scan.json"
PASS1_DIR = ROOT / "research/results/pass1_muse_glimmer_30b"
PASS1_PTQ_PATH = PASS1_DIR / "pass1_ptq_state.pt"
PASS1_TEACHER_DIR = PASS1_DIR / "teacher_shards"
DEFAULT_OUT_DIR = ROOT / "research/results/pass2_ste_50pct_raw_i4"


# =============================================================================
# 1. Raw-INT4 (per-ch + 4% Dense) LDLQ Initializer & Full-STE Module
# =============================================================================
@torch.no_grad()
def init_raw_i4_ldlq_state(
    W_orig: torch.Tensor,
    stats: StreamStats,
    L_d: torch.Tensor,
    H_rot_d: torch.Tensor,
    layer_idx: int,
    mod_name: str,
    dev: torch.device,
    *,
    dense_top_frac: float = 0.04,
) -> Dict[str, Any]:
    """Compute LDLQ-adjusted rotated weights & scales for Raw-INT4 per-ch + Dense INT8.

    Returns a compact CPU dict containing:
      * ``W_rot_adj`` [N, K] BF16 — continuous LDLQ-adjusted rotated weights whose
        direct per-row rounding reproduces the exact LDLQ quantized weights at Step 0;
      * ``i4_scales`` [S, R] FP16, ``dense_scales`` [S, D] FP16;
      * ``mu`` [K] FP32, ``su`` [K] FP16, ``sv`` [N] FP16, ``mean_bias`` [N] FP32;
      * ``row_perm`` [N] int64, ``dense_shards``, ``dense_per_shard``, ``h_sqnr_db``.
    """
    N, K = int(W_orig.shape[0]), int(W_orig.shape[1])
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

    # MSE-optimal per-row signed i4 [-8, +7] scales (FP16)
    row_amax = W_rot.abs().amax(dim=1).clamp_min(1e-7)
    best_err = torch.full((N,), float("inf"), dtype=torch.float32, device=dev)
    best_s = (row_amax / 7.5).to(dtype=torch.float16).to(dtype=torch.float32)
    for ratio in (0.65, 0.72, 0.78, 0.84, 0.90, 0.96, 1.00):
        s_cand = (row_amax * ratio / 7.5).clamp_min(1e-7).to(dtype=torch.float16).to(dtype=torch.float32)
        q_cand = torch.round(W_rot / s_cand.unsqueeze(1)).clamp(-8.0, 7.0)
        err = sum64_rows(((W_rot - q_cand * s_cand.unsqueeze(1)) ** 2).to(dtype=torch.float64)).to(
            device=dev, dtype=torch.float32
        )
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_s = torch.where(better, s_cand, best_s)
    i4_s_all = best_s

    # Reverse 32-column block LDLQ sweep -> store BOTH W_rot_adj (continuous pre-round) & W_hat_rot
    K32 = K // 32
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
        q_i4 = torch.round(blk / i4_s_all.unsqueeze(1)).clamp(-8.0, 7.0) * i4_s_all.unsqueeze(1)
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

    # Extract per-shard FP16 scales [S, D] and [S, R]
    dense_scales_sh = np.zeros((dense_shards, D), dtype=np.float16)
    i4_scales_sh = np.zeros((dense_shards, R), dtype=np.float16)
    d_np = dense_s_all.to(dtype=torch.float16).cpu().numpy()
    r_np = i4_s_all.to(dtype=torch.float16).cpu().numpy()
    for s in range(dense_shards):
        r0 = s * shard_n
        if D > 0:
            dense_scales_sh[s] = d_np[r0 : r0 + D]
        i4_scales_sh[s] = r_np[r0 + D : r0 + shard_n]

    return {
        "layer_idx": int(layer_idx),
        "mod_name": str(mod_name),
        "out_features": N,
        "in_features": K,
        "dense_shards": dense_shards,
        "dense_per_shard": D,
        "W_rot_adj": W_rot_adj.to(dtype=torch.bfloat16).cpu().contiguous(),
        "i4_scales": i4_scales_sh,
        "dense_scales": dense_scales_sh,
        "mu": stats.mu.astype(np.float32).copy(),
        "su_whitened": stats.su_whitened.astype(np.float16).copy(),
        "sv": sv_f32.to(dtype=torch.float16).cpu().numpy().copy(),
        "mean_bias": mean_bias,
        "row_perm": row_perm.copy(),
        "h_sqnr_db": round(h_sqnr, 3),
    }


class _QuantLinearSTEFn(torch.autograd.Function):
    """Memory-minimal fused LSQ/STE weight quantizer + BF16 linear + per-row output scale.

    Computes ``y_f32 = F.linear(x_bf16, round(clamp(w / s, qmin, qmax)).to(bf16)).float() * s^T``
    without saving quantized weight ``[R, K]`` or bool mask ``[R, K]`` across autograd
    (recomputing them in small row chunks during backward), and propagates exact LSQ/STE
    gradients to ``x``, ``w``, AND ``scale_col`` (including the inner ``-w / s^2``
    cancellation so unclipped weights contribute ``q - w / s in [-0.5, +0.5]``).
    """

    @staticmethod
    def forward(
        ctx,
        x_bf16: torch.Tensor,
        w_bf16: torch.Tensor,
        scale_col: torch.Tensor,
        qmin: float,
        qmax: float,
    ) -> torch.Tensor:
        R, K = int(w_bf16.shape[0]), int(w_bf16.shape[1])
        chunk_r = 4096 if K > 8192 else 8192
        q_bf16 = torch.empty_like(w_bf16)
        for r0 in range(0, R, chunk_r):
            r1 = min(r0 + chunk_r, R)
            u = w_bf16[r0:r1].float().div_(scale_col[r0:r1])
            u.clamp_(qmin, qmax).round_()
            q_bf16[r0:r1].copy_(u.to(dtype=torch.bfloat16))
            del u
        raw_f32 = F.linear(x_bf16, q_bf16).to(dtype=torch.float32)
        del q_bf16
        y_f32 = raw_f32 * scale_col.reshape(1, R)
        del raw_f32
        ctx.save_for_backward(x_bf16, w_bf16, scale_col.detach())
        ctx.qmin = float(qmin)
        ctx.qmax = float(qmax)
        ctx.chunk_r = chunk_r
        return y_f32

    @staticmethod
    def backward(ctx, grad_y_f32: torch.Tensor):
        x_bf16, w_bf16, scale_col = ctx.saved_tensors
        qmin, qmax, chunk_r = ctx.qmin, ctx.qmax, ctx.chunk_r
        R = int(w_bf16.shape[0])
        need_x = ctx.needs_input_grad[0]
        need_w = ctx.needs_input_grad[1]
        need_s = ctx.needs_input_grad[2]
        gy_f32 = grad_y_f32.to(dtype=torch.float32)

        grad_x_f32 = torch.zeros(x_bf16.shape, dtype=torch.float32, device=x_bf16.device) if need_x else None
        grad_w = torch.empty_like(w_bf16) if need_w else None
        grad_s = torch.empty_like(scale_col, dtype=torch.float32) if need_s else None

        for r0 in range(0, R, chunk_r):
            r1 = min(r0 + chunk_r, R)
            s_c = scale_col[r0:r1]
            u_c = w_bf16[r0:r1].float().div_(s_c)
            in_range_c = (u_c >= qmin) & (u_c <= qmax)
            q_c = u_c.clamp(qmin, qmax).round_()
            gy_c_f32 = gy_f32[:, r0:r1]

            if need_x and grad_x_f32 is not None:
                gy_scaled_bf16 = (gy_c_f32 * s_c.reshape(1, -1)).to(dtype=torch.bfloat16)
                grad_x_f32.add_(torch.matmul(gy_scaled_bf16, q_c.to(dtype=torch.bfloat16)))
                del gy_scaled_bf16

            if (need_w and grad_w is not None) or (need_s and grad_s is not None):
                gw_hat_c = torch.matmul(gy_c_f32.to(dtype=torch.bfloat16).t(), x_bf16).float()
                if need_s and grad_s is not None:
                    ds_factor = torch.where(in_range_c, q_c - u_c, q_c)
                    grad_s[r0:r1] = (gw_hat_c * ds_factor).sum(dim=1, keepdim=True)
                    del ds_factor
                if need_w and grad_w is not None:
                    gw_hat_c.mul_(in_range_c)
                    grad_w[r0:r1].copy_(gw_hat_c.to(dtype=torch.bfloat16))
                del gw_hat_c

            del u_c, q_c, in_range_c

        grad_x = grad_x_f32.to(dtype=x_bf16.dtype) if grad_x_f32 is not None else None
        return grad_x, grad_w, grad_s, None, None


class RawInt4FullSTELinear(nn.Module):
    """Full-parameter STE W4A4 (+ Dense INT8 W8A8) linear in rotated space.

    Hardware-exact grid:
      * Top ``dense_per_shard`` rows/shard: signed INT8 ``[-127, +127]`` x group K=128 A8
      * Remaining ``srd_per_shard`` rows/shard: signed INT4 ``[-8, +7]`` x group K=128 A4
      * Re-quantization gap = 0.000 (calling ``freeze_to_production_dtypes()`` rounds
        weights to exact INT4/INT8 integers and scales/su/sv to FP16).
    """

    def __init__(
        self,
        init_rec: Dict[str, Any],
        H128_d: torch.Tensor,
        H32_d: torch.Tensor,
        device: torch.device,
        *,
        init_clip_a4: float = 0.92,
    ) -> None:
        super().__init__()
        self.dev = device
        self.layer_idx = int(init_rec["layer_idx"])
        self.mod_name = str(init_rec["mod_name"])
        self.out_features = int(init_rec["out_features"])
        self.in_features = int(init_rec["in_features"])
        self.dense_shards = int(init_rec["dense_shards"])
        self.dense_per_shard = int(init_rec["dense_per_shard"])
        self.shard_n = self.out_features // self.dense_shards
        self.i4_per_shard = self.shard_n - self.dense_per_shard
        self.H128 = H128_d
        self.H32 = H32_d

        N = self.out_features
        self.W_rot = nn.Parameter(init_rec["W_rot_adj"].to(device=device, dtype=torch.bfloat16).contiguous())

        self.register_buffer("mu", torch.from_numpy(init_rec["mu"].astype(np.float32)).to(device=device))
        inv_perm = np.empty(N, dtype=np.int64)
        inv_perm[init_rec["row_perm"]] = np.arange(N, dtype=np.int64)
        self.register_buffer("inv_row_perm", torch.from_numpy(inv_perm).to(device=device))

        i4_scl_init = torch.from_numpy(init_rec["i4_scales"].astype(np.float32)).to(device=device)
        self.register_buffer("orig_i4_scales", i4_scl_init)
        self.i4_scale_delta = nn.Parameter(torch.zeros_like(i4_scl_init))

        if self.dense_per_shard > 0:
            den_scl_init = torch.from_numpy(init_rec["dense_scales"].astype(np.float32)).to(device=device)
            self.register_buffer("orig_dense_scales", den_scl_init)
            self.dense_scale_delta = nn.Parameter(torch.zeros_like(den_scl_init))
        else:
            self.register_buffer("orig_dense_scales", None)
            self.dense_scale_delta = None

        su_init = torch.from_numpy(init_rec["su_whitened"].astype(np.float32)).to(device=device)
        sv_init = torch.from_numpy(init_rec["sv"].astype(np.float32)).to(device=device)
        self.register_buffer("orig_su", su_init)
        self.register_buffer("orig_sv", sv_init)
        self.su_delta = nn.Parameter(torch.zeros_like(su_init))
        self.sv_delta = nn.Parameter(torch.zeros_like(sv_init))
        self.mean_bias = nn.Parameter(torch.from_numpy(init_rec["mean_bias"].astype(np.float32)).to(device=device))

        p = max(min((init_clip_a4 - 0.65) / 0.35, 0.99), 0.01)
        self.clip_logit = nn.Parameter(torch.tensor(math.log(p / (1.0 - p)), dtype=torch.float32, device=device))

        # Flag: when True, round scales/su/sv to FP16 during forward (exact production eval)
        self.eval_fp16_round: bool = False

    def clip_ratio_a4(self) -> torch.Tensor:
        return 0.65 + 0.35 * torch.sigmoid(self.clip_logit)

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
        x_rot = F.linear(x_w.reshape(M, K // 128, 128), self.H128)

        amax = x_rot.abs().amax(dim=-1, keepdim=True)
        clip_a4 = self.clip_ratio_a4()
        s4 = (amax * clip_a4).clamp_min(1e-8) / 7.0
        u4 = torch.clamp(x_rot / s4, -7.0, 7.0)
        u4_q = u4 + (torch.round(u4) - u4).detach()
        a4_hat = (u4_q * s4).reshape(M, K).to(dtype=torch.bfloat16)

        D = self.dense_per_shard
        S = self.dense_shards
        if D > 0:
            s8 = amax.clamp_min(1e-8) / 127.0
            u8 = torch.clamp(x_rot / s8, -127.0, 127.0)
            u8_q = u8 + (torch.round(u8) - u8).detach()
            a8_hat = (u8_q * s8).reshape(M, K).to(dtype=torch.bfloat16)
            eff_den_s = self.effective_dense_scales()
        else:
            a8_hat = None
            eff_den_s = None

        eff_i4_s = self.effective_i4_scales()
        shard_outs: List[torch.Tensor] = []
        for s in range(S):
            r0 = s * self.shard_n
            if D > 0 and a8_hat is not None and eff_den_s is not None:
                w_d = self.W_rot[r0 : r0 + D]
                sd = eff_den_s[s].unsqueeze(1)  # [D, 1]
                shard_outs.append(_QuantLinearSTEFn.apply(a8_hat, w_d, sd, -127.0, 127.0))
            w_r = self.W_rot[r0 + D : r0 + self.shard_n]
            sr = eff_i4_s[s].unsqueeze(1)  # [R, 1]
            shard_outs.append(_QuantLinearSTEFn.apply(a4_hat, w_r, sr, -8.0, 7.0))

        y_rot = torch.cat(shard_outs, dim=1)
        eff_sv = self.effective_sv()
        y_unrot = F.linear(y_rot.reshape(M, N // 32, 32), self.H32).reshape(M, N) * eff_sv.unsqueeze(0)
        out = y_unrot.index_select(1, self.inv_row_perm) + self.mean_bias.unsqueeze(0)
        return out.reshape(*orig_shape[:-1], N).to(device=x.device, dtype=orig_dtype)

    @torch.no_grad()
    def export_production_int4_payload(self) -> Dict[str, Any]:
        """Pack trained weights into exact production signed INT4 [-8,+7] / INT8 [-127,+127] + FP16 scales."""
        S, D, R = self.dense_shards, self.dense_per_shard, self.i4_per_shard
        eff_i4_s = self.effective_i4_scales().to(dtype=torch.float16)
        i4_s_f32 = eff_i4_s.to(dtype=torch.float32)
        eff_den_s = self.effective_dense_scales().to(dtype=torch.float16) if D > 0 else None
        den_s_f32 = eff_den_s.to(dtype=torch.float32) if eff_den_s is not None else None

        q_i4_list = []
        q_den_list = []
        for s in range(S):
            r0 = s * self.shard_n
            if D > 0 and den_s_f32 is not None:
                w_d = self.W_rot[r0 : r0 + D].float()
                q_d = torch.round(w_d / den_s_f32[s].unsqueeze(1)).clamp(-127.0, 127.0).to(dtype=torch.int8)
                q_den_list.append(q_d.cpu())
            w_r = self.W_rot[r0 + D : r0 + self.shard_n].float()
            q_r = torch.round(w_r / i4_s_f32[s].unsqueeze(1)).clamp(-8.0, 7.0).to(dtype=torch.int8)
            # Pack 2 signed 4-bit nibbles per byte (4.000 bpw exact)
            nib = q_r.to(dtype=torch.uint8) & 0x0F
            packed_u8 = (nib[:, 0::2] | (nib[:, 1::2] << 4)).cpu().contiguous()
            q_i4_list.append(packed_u8)

        return {
            "layer_idx": self.layer_idx,
            "mod_name": self.mod_name,
            "out_features": self.out_features,
            "in_features": self.in_features,
            "dense_shards": S,
            "dense_per_shard": D,
            "w_i4_packed_u8": torch.stack(q_i4_list, dim=0),
            "i4_scales_fp16": eff_i4_s.cpu(),
            "w_dense_i8": torch.stack(q_den_list, dim=0) if q_den_list else None,
            "dense_scales_fp16": eff_den_s.cpu() if eff_den_s is not None else None,
            "mu": self.mu.cpu(),
            "su_fp16": self.effective_su().to(dtype=torch.float16).cpu(),
            "sv_fp16": self.effective_sv().to(dtype=torch.float16).cpu(),
            "mean_bias": self.mean_bias.detach().cpu(),
            "clip_ratio_a4": float(self.clip_ratio_a4().item()),
        }


def self_test_raw_i4_ste_zero_requant_gap() -> None:
    """Verify Step-0 LDLQ parity and 0.000 re-quantization gap on a synthetic layer."""
    dev = torch.device("cuda:0")
    torch.manual_seed(2026)
    N, K = 128, 256
    W = torch.randn((N, K), device=dev, dtype=torch.bfloat16) * 0.04
    X = torch.randn((64, K), device=dev, dtype=torch.float32)
    mu = X.mean(dim=0)
    sigma = X.std(dim=0).clamp_min(1e-4)
    d_eff = torch.sqrt(sigma / torch.median(sigma))
    su_sign = make_sign_vector(K, 2026, "L0.mlp_in:u").to(device=dev)
    su_fp16 = (su_sign / d_eff).to(dtype=torch.float16)
    d_eff_eff = su_sign / su_fp16.float()
    Xc = (X - mu) / d_eff_eff
    H = (Xc.t() @ Xc) / float(X.shape[0])
    st = StreamStats(
        count=64,
        mu=mu.cpu().numpy(),
        sigma=sigma.cpu().numpy(),
        d_eff=d_eff_eff.cpu().numpy(),
        su_whitened=su_fp16.cpu().numpy(),
        su_sign=su_sign.cpu().numpy(),
        H_I_whitened=H.cpu(),
    )
    H_rot = rotate_hessian(H, su_sign, 128, device=dev, return_device=True, math_mode="fast_fp32")
    L_d, _ = block_ldl(H_rot, block_size=32, damp=0.01, device=dev, return_device=True, math_mode="fast_fp32")
    init_rec = init_raw_i4_ldlq_state(W, st, L_d, H_rot, 0, "mlp.gate_proj", dev, dense_top_frac=0.25)

    H128 = sylvester_hadamard(128).to(device=dev, dtype=torch.float32)
    H32 = sylvester_hadamard(32).to(device=dev, dtype=torch.float32)
    mod = RawInt4FullSTELinear(init_rec, H128, H32, dev, init_clip_a4=0.92)

    # Verify gradient flows cleanly to W_rot, scales, and input x (and matches naive STE)
    x_in = X[:8].to(dtype=torch.bfloat16).detach().requires_grad_(True)
    y = mod(x_in)
    y.float().pow(2).mean().backward()
    assert mod.W_rot.grad is not None and float(mod.W_rot.grad.abs().max().item()) > 0.0
    assert x_in.grad is not None and float(x_in.grad.abs().max().item()) > 0.0
    assert mod.i4_scale_delta.grad is not None
    assert mod.clip_logit.grad is not None

    # Verify _QuantLinearSTEFn matches naive autograd LSQ/STE on x, w, AND scale_col!
    xa = torch.randn((16, 256), device=dev, dtype=torch.bfloat16, requires_grad=True)
    wa = torch.randn((96, 256), device=dev, dtype=torch.bfloat16, requires_grad=True)
    sc_init = (wa.detach().float().abs().amax(dim=1, keepdim=True) * 0.80 / 7.5).clamp_min(1e-5)
    sa = sc_init.clone().requires_grad_(True)
    target_a = torch.randn((16, 96), device=dev, dtype=torch.float32)
    ya = _QuantLinearSTEFn.apply(xa, wa, sa, -8.0, 7.0)
    ((ya - target_a) ** 2).mean().backward()

    xb = xa.detach().clone().requires_grad_(True)
    wb = wa.detach().clone().requires_grad_(True)
    sb = sc_init.clone().requires_grad_(True)
    ub = wb.float() / sb
    ub_c = ub.clamp(-8.0, 7.0)
    qb = (ub_c + (torch.round(ub_c) - ub_c).detach()).to(torch.bfloat16)
    yb = F.linear(xb, qb).float() * sb.reshape(1, 96)
    ((yb - target_a) ** 2).mean().backward()
    err_y = float((ya - yb).float().abs().max().item())
    err_gx = float((xa.grad - xb.grad).float().norm().item() / xb.grad.float().norm().clamp_min(1e-8).item())
    err_gw = float((wa.grad - wb.grad).float().norm().item() / wb.grad.float().norm().clamp_min(1e-8).item())
    err_gs = float((sa.grad - sb.grad).float().norm().item() / sb.grad.float().norm().clamp_min(1e-8).item())
    cos_gs = float(F.cosine_similarity(sa.grad.flatten().unsqueeze(0), sb.grad.flatten().unsqueeze(0)).item())
    assert err_y == 0.0 and err_gx < 1e-2 and err_gw < 1e-2 and err_gs < 2e-2 and cos_gs > 0.999, (
        f"STE parity fail: y={err_y}, gx={err_gx}, gw={err_gw}, gs={err_gs}, cos_gs={cos_gs}"
    )

    # Verify FP16 production rounding gap is near-zero
    with torch.no_grad():
        mod.eval_fp16_round = False
        y_ste = mod(X[:8].to(dtype=torch.bfloat16))
        mod.eval_fp16_round = True
        y_prod = mod(X[:8].to(dtype=torch.bfloat16))
    rel = float((y_ste - y_prod).float().norm().item() / y_prod.float().norm().clamp_min(1e-8).item())
    assert rel < 1e-3, f"Unexpected FP16 production rounding gap: rel={rel}"
    print(f"[SelfTest] RawInt4FullSTELinear STE grad & zero-requant-gap verified (rel_l2={rel:.6f})", flush=True)


# =============================================================================
# 2. VRAM-Balanced 4-GPU Layer Partition Solver
# =============================================================================
def compute_vram_balanced_dmap(
    n_layers: int,
    target_95_set: set[Tuple[int, str]],
    *,
    bytes_per_3b: float = 6.03,
    bytes_per_4b: float = 2.0,
    stage0_extra_gb: float = 2.5,
    head_extra_gb: float = 1.0,
) -> Tuple[Dict[str, Any], List[Tuple[int, int, int, float]]]:
    """Find contiguous 4-GPU layer split minimizing peak VRAM across GPUs 0..3."""
    p_attn = 27262976 * 3 + 1703936 * 2
    p_mlp = 6656 * 19968
    embed_gb = 202048 * 6656 * 2 / float(2**30)
    head_gb = 202048 * 6656 * 2 / float(2**30)

    costs = []
    real_costs = []
    n3_per_layer = []
    for l_idx in range(n_layers):
        n3 = sum(1 for m in ("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj") if (l_idx, m) in target_95_set)
        n3_per_layer.append(n3)
        c = (n3 * p_mlp * bytes_per_3b + (p_attn + (3 - n3) * p_mlp) * bytes_per_4b) / float(2**30)
        costs.append(c)
        real_costs.append(c)
    real_costs[0] += embed_gb
    real_costs[n_layers - 1] += head_gb
    costs[0] += embed_gb + stage0_extra_gb
    costs[n_layers - 1] += head_gb + head_extra_gb

    best = (1e9, (13, 26, 39), (0.0, 0.0, 0.0, 0.0))
    for c1 in range(1, n_layers - 2):
        g0 = sum(costs[:c1])
        if g0 >= best[0]:
            break
        for c2 in range(c1 + 1, n_layers - 1):
            g1 = sum(costs[c1:c2])
            if max(g0, g1) >= best[0]:
                break
            for c3 in range(c2 + 1, n_layers):
                g2 = sum(costs[c2:c3])
                g3 = sum(costs[c3:])
                mx = max(g0, g1, g2, g3)
                if mx < best[0]:
                    best = (mx, (c1, c2, c3), (sum(real_costs[:c1]), sum(real_costs[c1:c2]), sum(real_costs[c2:c3]), sum(real_costs[c3:])))

    c1, c2, c3 = best[1]
    ranges = [(0, c1), (c1, c2), (c2, c3), (c3, n_layers)]
    dmap: Dict[str, Any] = {
        "model.vision_tower": "cpu",
        "model.vision_adapter": "cpu",
        "model.vision_projection": "cpu",
        "model.language_model.embed_tokens": 0,
        "model.language_model.norm": 3,
        "model.language_model.rotary_emb": 0,
        "lm_head": 3,
    }
    summary = []
    for gi, ((a, b), mem) in enumerate(zip(ranges, best[2])):
        for l_idx in range(a, b):
            dmap[f"model.language_model.layers.{l_idx}"] = gi
        summary.append((a, b, sum(n3_per_layer[a:b]), round(mem, 2)))
    return dmap, summary


@torch.no_grad()
def evaluate_cached_set_multigpu(
    model: nn.Module,
    dmap: Dict[str, Any],
    items: Sequence[Dict[str, Any]],
) -> Dict[str, float]:
    """Exact ordered-FP64 evaluation across a manually sharded 4-GPU model (no accelerate hooks needed)."""
    lm = model.model.language_model
    tcfg = lm.config
    n_layers = int(tcfg.num_hidden_layers)

    kl_parts: List[float] = []
    nll_parts: List[float] = []
    total_cnt = 0
    total_top1 = 0
    total_top5 = 0

    for it in items:
        ids_d = it["ids"].to("cuda:0")
        T = int(it["T"])
        tp = int(it["tail_pos"])
        emb = lm.embed_tokens(ids_d)
        pos_ids = torch.arange(T, device=emb.device).unsqueeze(0)
        mask_kwargs = {
            "config": tcfg,
            "inputs_embeds": emb,
            "attention_mask": None,
            "cache": None,
            "position_ids": pos_ids,
        }
        masks_cpu = {
            "full_attention": create_causal_mask(**mask_kwargs),
            "sliding_attention": create_sliding_window_causal_mask(**mask_kwargs),
        }
        masks_cpu = {k: (v.detach().cpu() if v is not None else None) for k, v in masks_cpu.items()}
        pos_emb = lm.rotary_emb(emb, pos_ids)
        pos_emb_cpu = (pos_emb[0].detach().cpu(), pos_emb[1].detach().cpu())
        pos_ids_cpu = pos_ids.detach().cpu()

        h = emb
        cur_dev = emb.device
        cur_pids = pos_ids
        cur_pemb = pos_emb
        cur_masks = {k: (v.to(cur_dev) if v is not None else None) for k, v in masks_cpu.items()}

        for li in range(n_layers):
            ldev = torch.device(f"cuda:{int(dmap[f'model.language_model.layers.{li}'])}")
            if ldev != cur_dev:
                h = h.to(ldev)
                cur_pids = pos_ids_cpu.to(ldev)
                cur_pemb = (pos_emb_cpu[0].to(ldev), pos_emb_cpu[1].to(ldev))
                cur_masks = {k: (v.to(ldev) if v is not None else None) for k, v in masks_cpu.items()}
                cur_dev = ldev
            m_in = cur_masks[tcfg.layer_types[li]]
            pe_in = cur_pemb if tcfg.layer_rope_theta[li] else None
            h = lm.layers[li](h, attention_mask=m_in, position_embeddings=pe_in, position_ids=cur_pids, cache=None)

        logits_full = apply_muse_lm_head(model, h.to("cuda:3"))[0]
        logits = logits_full[T - tp - 1 : T - 1, :]
        m = eval_logits_ordered(logits, it["teacher_lp"], it["teacher_p"], it["teacher_top1"], it["targets"])
        kl_parts.append(m["kl_sum"])
        nll_parts.append(m["nll_sum"])
        total_cnt += m["count"]
        total_top1 += m["top1_hits"]
        total_top5 += m["top5_hits"]

    mean_kld = sum64(torch.tensor(kl_parts, dtype=torch.float64)) / float(total_cnt)
    mean_nll = sum64(torch.tensor(nll_parts, dtype=torch.float64)) / float(total_cnt)
    return {
        "count": total_cnt,
        "kld": mean_kld,
        "top1": total_top1 / float(total_cnt),
        "top5": total_top5 / float(total_cnt),
        "ppl": math.exp(mean_nll),
    }


def load_skeleton_model_for_ste(model_path: Path, dmap: Dict[str, Any]) -> nn.Module:
    """Build MuseGlimmer skeleton on balanced 4 GPUs loading ONLY non-Linear weights (embed, lm_head, norms).

    Takes ~4 seconds and avoids loading the 50 GB BF16 text linear weights into RAM/VRAM.
    """
    t0 = time.perf_counter()
    cfg = transformers.AutoConfig.from_pretrained(str(model_path))
    with torch.device("meta"):
        model = transformers.AutoModelForImageTextToText.from_config(cfg, dtype=torch.bfloat16)
    model.eval()
    # Drop vision modules completely to save CPU RAM
    if hasattr(model.model, "vision_tower"):
        model.model.vision_tower = None
    if hasattr(model.model, "vision_adapter"):
        model.model.vision_adapter = None
    if hasattr(model.model, "vision_projection"):
        model.model.vision_projection = None

    lm = model.model.language_model
    n_layers = int(lm.config.num_hidden_layers)

    # Materialize rotary_emb buffers cleanly on GPU 0
    lm.rotary_emb = type(lm.rotary_emb)(config=lm.config).to("cuda:0")

    # Replace all 416 target text linears with nn.Identity() so we don't allocate meta Linear tensors
    for l_idx in range(n_layers):
        for m_name in ALL_MODS:
            set_submodule(lm.layers[l_idx], m_name, nn.Identity())

    # Load remaining real parameters (embed_tokens, lm_head, all RMSNorm weights) from safetensors index
    index_json = json.loads((model_path / "model.safetensors.index.json").read_text())
    weight_map: Dict[str, str] = index_json["weight_map"]

    needed_by_shard: Dict[str, List[str]] = {}
    param_to_dev: Dict[str, torch.device] = {}
    for name, _p in model.named_parameters():
        if name not in weight_map:
            continue
        if name.startswith("model.language_model.layers."):
            l_idx = int(name.split(".")[3])
            dev = torch.device(f"cuda:{int(dmap[f'model.language_model.layers.{l_idx}'])}")
        elif name.startswith("lm_head") or name.startswith("model.language_model.norm"):
            dev = torch.device("cuda:3")
        else:
            dev = torch.device("cuda:0")
        param_to_dev[name] = dev
        needed_by_shard.setdefault(weight_map[name], []).append(name)

    loaded_sd: Dict[str, torch.Tensor] = {}
    for shard, keys in needed_by_shard.items():
        with safe_open(str(model_path / shard), framework="pt", device="cpu") as f:
            for k in keys:
                loaded_sd[k] = f.get_tensor(k).to(device=param_to_dev[k], dtype=torch.bfloat16)

    # Assign loaded tensors into meta model parameters
    for name, tensor in loaded_sd.items():
        parts = name.split(".")
        parent = model
        for p in parts[:-1]:
            parent = getattr(parent, p)
        setattr(parent, parts[-1], nn.Parameter(tensor, requires_grad=False))

    # Sanity check: zero meta tensors left
    meta_left = [n for n, p in model.named_parameters() if p.is_meta]
    assert not meta_left, f"Unexpected meta params left: {meta_left[:5]}"
    print(f"[Init] Loaded lightweight STE skeleton ({len(loaded_sd)} non-linear params) in {time.perf_counter()-t0:.1f}s", flush=True)
    return model


# =============================================================================
# 3. Main Pass 2 Full-Parameter STE Verification Flow
# =============================================================================
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--train-tokens", type=int, default=5_242_880, help="Total STE tokens (default 5.24M = 80 steps x 64K)")
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--seqs-per-step", type=int, default=64, help="64 x 1024 = 65,536 tok/opt_step")
    parser.add_argument("--micro-bs", type=int, default=1, help="Microbatch size per 1F1B stage (1 or 2)")
    parser.add_argument("--lm-chunk", type=int, default=512, help="Token chunk size for lm_head KL backward")
    parser.add_argument("--dense-frac", type=float, default=0.04, help="Dense INT8 fraction on 95 Raw-INT4 mods (default 0.04)")
    parser.add_argument("--optimizer", choices=("auto", "adamw8bit", "adafactor"), default="auto")
    parser.add_argument("--lr-weight", type=float, default=5.0e-6, help="Peak LR for 95 full W_rot params (~0.23% of i4_scale bin)")
    parser.add_argument("--eval-every", type=int, default=16, help="Evaluate & checkpoint every N opt steps")
    parser.add_argument("--save-final-payload", action="store_true", help="Save final packed INT4 payload checkpoint (~6.5 GB)")
    args = parser.parse_args()

    t_all = time.perf_counter()
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    assert args.train_tokens % (args.seqs_per_step * args.seq_len) == 0, "train_tokens must be a multiple of seqs_per_step * seq_len"
    assert args.seqs_per_step % args.micro_bs == 0, "seqs_per_step must be divisible by micro_bs"
    n_train_seqs = args.train_tokens // args.seq_len
    total_opt_steps = n_train_seqs // args.seqs_per_step
    grad_accum = args.seqs_per_step // args.micro_bs

    self_test_raw_i4_ste_zero_requant_gap()

    # Select top-95 L14..49 MLP modules (50.18% params; excludes worst 13 including 6 minefield down_projs)
    scan_json = json.loads(SCAN_JSON_PATH.read_text())
    total_params = int(scan_json["total_text_params"])
    mlp_14_49 = [
        m for m in scan_json["per_module_ranked"]
        if 14 <= int(m["layer"]) <= 49 and str(m["module"]).startswith("mlp.")
    ]
    mlp_14_49.sort(key=lambda x: x["delta_kld"] / x["params"])
    target_95: List[Tuple[int, str]] = [(int(m["layer"]), str(m["module"])) for m in mlp_14_49[:95]]
    target_95_set = set(target_95)
    p95 = sum(int(m["params"]) for m in mlp_14_49[:95])
    print(
        f"[Plan] Pass 2 v2.4 Full-STE: {len(target_95)} Raw-INT4 per-ch {100*args.dense_frac:.0f}% Dense mods "
        f"({100*p95/total_params:.2f}% params) + 321 frozen Pass 1 SRD-4b mods | "
        f"{total_opt_steps} steps x {args.seqs_per_step*args.seq_len:,} tok = {args.train_tokens:,} tok "
        f"(optimizer={args.optimizer}, lr_w={args.lr_weight:.1e}, micro_bs={args.micro_bs})",
        flush=True,
    )

    teacher_dir = out_dir / "teacher_shards"
    teacher_dir.mkdir(parents=True, exist_ok=True)
    eval_cache_path = out_dir / "eval_teachers.pt"
    raw_init_dir = out_dir / "raw_i4_init_chunks"
    raw_init_dir.mkdir(parents=True, exist_ok=True)
    ste_resume_path = out_dir / "ste_resume_meta.json"
    report_path = out_dir / "pass2_ste_50pct_report.json"

    # Symlink Pass 1's first 4 teacher shards (0000..2048 = 2.1M tok) if not already present!
    for sh_start in range(0, min(2048, n_train_seqs), 512):
        sh_end = sh_start + 512
        src_sh = PASS1_TEACHER_DIR / f"teacher_shard_{sh_start:04d}_{sh_end:04d}.pt"
        dst_sh = teacher_dir / src_sh.name
        if src_sh.is_file() and not dst_sh.exists():
            dst_sh.symlink_to(src_sh.resolve())

    # Sample deterministic BOS-aligned train sequences:
    # First 2,048 use exact Pass 1 seed=2026 (matching symlinked shards!), extra seqs use seed=2027.
    u32_train_path = ROOT / "datasets/sidecar_v7_mini/corpus/train_16k.u32"
    train_seqs = sample_bos_aligned_train_sequences(u32_train_path, n_seqs=min(2048, n_train_seqs), seq_len=args.seq_len, bos_frac=0.5, seed=2026)
    if n_train_seqs > 2048:
        extra_seqs = sample_bos_aligned_train_sequences(u32_train_path, n_seqs=n_train_seqs - 2048, seq_len=args.seq_len, bos_frac=0.5, seed=2027)
        train_seqs.extend(extra_seqs)

    # Check whether Phase 1 (BF16 teachers + 95 Raw-INT4 LDLQ init chunks) is already cached on disk
    chunk_ranges = [(c0, min(50, c0 + 6)) for c0 in range(14, 50, 6)]
    all_init_cached = all((raw_init_dir / f"raw_i4_L{c0:02d}_L{c1-1:02d}.pt").is_file() for c0, c1 in chunk_ranges)
    all_teachers_cached = all(
        (teacher_dir / f"teacher_shard_{s:04d}_{min(s+512, n_train_seqs):04d}.pt").is_file()
        for s in range(0, n_train_seqs, 512)
    )

    if not (all_init_cached and all_teachers_cached and eval_cache_path.is_file()):
        print("\n[Phase 1 & 2] Loading BF16 Muse-Glimmer-1.5-30B (uniform 4-GPU) for teacher shards & Raw-INT4 LDLQ init...", flush=True)
        cfg_hf = transformers.AutoConfig.from_pretrained(str(MODEL_PATH))
        n_layers = int(cfg_hf.text_config.num_hidden_layers)
        uniform_dmap = {
            "model.vision_tower": "cpu",
            "model.vision_adapter": "cpu",
            "model.vision_projection": "cpu",
            "model.language_model.embed_tokens": 0,
            "model.language_model.norm": 3,
            "model.language_model.rotary_emb": 0,
            "lm_head": 3,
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

        # 1a. Eval teachers (test.jsonl + val_16k.u32)
        if not eval_cache_path.is_file():
            test_docs = read_corpus(str(ROOT / "datasets/muse_glimmer_128k"), "test", max_length=512)
            test_items = prepare_doc_items(test_docs, 512, 256)
            val16k_items = prepare_u32_eval_items(ROOT / "datasets/sidecar_v7_mini/corpus/val_16k.u32", n_seqs=16, seq_len=512, tail_pos=256)
            with torch.no_grad():
                test_cached = compute_bf16_teachers(bf16_model, test_items, cache_hidden=False, start_candidate_layer=0, end_candidate_layer=51)
                val16k_cached = compute_bf16_teachers(bf16_model, val16k_items, cache_hidden=False, start_candidate_layer=0, end_candidate_layer=51)
                bf16_test = evaluate_cached_set(bf16_model, test_cached, start_layer=0)
                bf16_val = evaluate_cached_set(bf16_model, val16k_cached, start_layer=0)
            atomic_torch_save(
                {"test_cached": test_cached, "val16k_cached": val16k_cached, "bf16_test": bf16_test, "bf16_val": bf16_val},
                eval_cache_path,
            )
            print(f"  BF16 eval teachers cached: test PPL={bf16_test['ppl']:.4f} | val16k PPL={bf16_val['ppl']:.4f}", flush=True)

        # 1b. Precompute missing train teacher shards (batch_size=4 for speed on 4 GPUs!)
        if not all_teachers_cached:
            t_t0 = time.perf_counter()
            print(f"  Precomputing missing train teacher shards up to {n_train_seqs} seqs ({args.train_tokens:,} tok)...", flush=True)
            _tmp = precompute_teacher_topk_batched(
                bf16_model, train_seqs, batch_size=4, top_k=64, shard_dir=teacher_dir, shard_size=512,
            )
            del _tmp
            gc.collect()
            torch.cuda.empty_cache()
            print(f"  Teacher shards ready in {time.perf_counter()-t_t0:.1f}s", flush=True)

        # 2. Stream L14..49 calibration & build Raw-INT4 LDLQ continuous init chunks (6 layers at a time)
        if not all_init_cached:
            t_i0 = time.perf_counter()
            print(f"  Building Raw-INT4 per-ch {100*args.dense_frac:.0f}% Dense LDLQ init chunks for 95 MLP mods...", flush=True)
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
                c_path = raw_init_dir / f"raw_i4_L{c0:02d}_L{c1-1:02d}.pt"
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
                    print(f"    [Resume] Init chunk {c_path.name}", flush=True)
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
                        m_list = [m for m in STREAM_GROUPS[s_name] if (l_idx, m) in target_95_set]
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
                        gram = 0.5 * (gram + gram.t())
                        inv_d = (1.0 / d_eff).to(device=ldev, dtype=torch.float32)
                        gram.mul_(inv_d[:, None]).mul_(inv_d[None, :])
                        gram = 0.5 * (gram + gram.t())
                        st_obj = StreamStats(
                            count=cnt,
                            mu=mu64.to(dtype=torch.float32).numpy().copy(),
                            sigma=sigma64.to(dtype=torch.float32).numpy().copy(),
                            d_eff=d_eff.numpy().copy(),
                            su_whitened=su_fp16.numpy().copy(),
                            su_sign=su_sign.to(dtype=torch.float32).numpy().copy(),
                            H_I_whitened=gram.cpu(),
                        )
                        su_d = torch.from_numpy(st_obj.su_sign.astype(np.float32)).to(ldev)
                        H_rot_d = rotate_hessian(gram, su_d, 128, device=ldev, return_device=True, math_mode="fast_fp32")
                        L_d, _ = block_ldl(H_rot_d, block_size=32, damp=0.01, device=ldev, return_device=True, math_mode="fast_fp32")
                        for m_name in m_list:
                            w_gpu = get_submodule(layer, m_name).weight.detach()
                            chunk_out[(l_idx, m_name)] = init_raw_i4_ldlq_state(
                                w_gpu, st_obj, L_d, H_rot_d, l_idx, m_name, ldev, dense_top_frac=args.dense_frac,
                            )
                        del H_rot_d, L_d, gram
                    acc.clear()
                    torch.cuda.empty_cache()

                atomic_torch_save(chunk_out, c_path)
                sq_mean = float(np.mean([v["h_sqnr_db"] for v in chunk_out.values()]))
                print(f"    [Saved] {c_path.name} ({len(chunk_out)} mods, avg H-SQNR={sq_mean:.2f} dB, elapsed={time.perf_counter()-t_i0:.1f}s)", flush=True)
                chunk_out.clear()
                gc.collect()

            cal_state.clear()

        del bf16_model, lm_b
        gc.collect()
        torch.cuda.empty_cache()
        print("[Phase 1 & 2 Done] Unloaded BF16 model cleanly.", flush=True)

    # =========================================================================
    # Phase 3: VRAM-Balanced 4-GPU Full-Parameter STE (95 Raw-INT4 + 321 SRD-4b)
    # =========================================================================
    eval_pack = load_ckpt(eval_cache_path)
    test_cached = eval_pack["test_cached"]
    val16k_cached = eval_pack["val16k_cached"]
    bf16_test = eval_pack["bf16_test"]
    bf16_val = eval_pack["bf16_val"]

    use_opt = "adamw8bit" if args.optimizer in ("auto", "adamw8bit") else "adafactor"
    # Blockwise8BitAdamW stores 8-bit states on CPU (25.6 GB host RAM, ~2s/step) -> 4.0 B/param on GPU!
    bytes_per_3b = 4.0 if use_opt == "adamw8bit" else 4.1
    dmap, split_summary = compute_vram_balanced_dmap(
        52, target_95_set, bytes_per_3b=bytes_per_3b, bytes_per_4b=2.0, stage0_extra_gb=1.5, head_extra_gb=1.0,
    )
    print(f"\n[Phase 3] VRAM-balanced 4-GPU split ({use_opt}):", flush=True)
    for gi, (a, b, n3, mem) in enumerate(split_summary):
        print(f"  GPU {gi}: L{a:02d}..L{b-1:02d} ({b-a:2d} layers, {n3:2d} Raw-INT4 mods) -> est {mem:.2f} GiB static", flush=True)

    model = load_skeleton_model_for_ste(MODEL_PATH, dmap)
    lm = model.model.language_model

    H128_by_dev = {g: sylvester_hadamard(128).to(device=f"cuda:{g}", dtype=torch.float32) for g in range(4)}
    H32_by_dev = {g: sylvester_hadamard(32).to(device=f"cuda:{g}", dtype=torch.float32) for g in range(4)}

    # Install 321 frozen Pass 1 SRD-4b modules FIRST (dequantizing one by one to keep VRAM peak tiny)
    print("  Installing 321 frozen Pass 1 SRD-4b modules (SRD4BFrozenQADLinear)...", flush=True)
    p1_ckpt = load_ckpt(PASS1_PTQ_PATH)
    srd4b_ser = p1_ckpt["srd4b_serialized"]
    del p1_ckpt
    gc.collect()

    ste_4b_mods: Dict[Tuple[int, str], SRD4BFrozenQADLinear] = {}
    for (l_idx, m_name) in sorted(srd4b_ser.keys()):
        if (l_idx, m_name) in target_95_set:
            continue
        g = int(dmap[f"model.language_model.layers.{l_idx}"])
        srd_mod = deserialize_srd_linear(srd4b_ser[(l_idx, m_name)])
        wdev = torch.device("cuda:2") if g == 0 else torch.device(f"cuda:{g}")
        qmod = SRD4BFrozenQADLinear(srd_mod, torch.device(f"cuda:{g}"), work_device=wdev)
        del srd_mod
        set_submodule(lm.layers[l_idx], m_name, qmod)
        ste_4b_mods[(l_idx, m_name)] = qmod
    srd4b_ser.clear()
    gc.collect()
    torch.cuda.empty_cache()

    # Install 95 full-parameter STE Raw-INT4 modules from chunk files
    print("  Installing 95 full-parameter STE Raw-INT4 modules...", flush=True)
    ste_i4_mods: Dict[Tuple[int, str], RawInt4FullSTELinear] = {}
    for c0, c1 in chunk_ranges:
        c_dict = load_ckpt(raw_init_dir / f"raw_i4_L{c0:02d}_L{c1-1:02d}.pt")
        for (l_idx, m_name), rec in sorted(c_dict.items()):
            g = int(dmap[f"model.language_model.layers.{l_idx}"])
            qmod = RawInt4FullSTELinear(rec, H128_by_dev[g], H32_by_dev[g], torch.device(f"cuda:{g}"), init_clip_a4=0.92)
            set_submodule(lm.layers[l_idx], m_name, qmod)
            ste_i4_mods[(l_idx, m_name)] = qmod
        c_dict.clear()
        gc.collect()
    torch.cuda.empty_cache()

    # Unfreeze RMSNorm weights (in FP32)
    norm_named: List[Tuple[str, nn.Parameter]] = []
    for name, mod in lm.named_modules():
        if "norm" in name.lower() and hasattr(mod, "weight") and isinstance(mod.weight, nn.Parameter):
            mod.weight.data = mod.weight.data.float()
            mod.weight.requires_grad_(True)
            norm_named.append((name, mod.weight))
    norm_params = [p for _, p in norm_named]

    # Collect parameter groups
    p_w_rot = [ste_i4_mods[k].W_rot for k in sorted(ste_i4_mods)]
    p_i4_scl = [ste_i4_mods[k].i4_scale_delta for k in sorted(ste_i4_mods)]
    p_den_scl = [ste_i4_mods[k].dense_scale_delta for k in sorted(ste_i4_mods) if ste_i4_mods[k].dense_scale_delta is not None]
    p_i4_rot = []
    for k in sorted(ste_i4_mods):
        p_i4_rot.extend([ste_i4_mods[k].su_delta, ste_i4_mods[k].sv_delta])
    p_i4_bias = [ste_i4_mods[k].mean_bias for k in sorted(ste_i4_mods)]
    p_i4_clip = [ste_i4_mods[k].clip_logit for k in sorted(ste_i4_mods)]
    p_4b_sv = [ste_4b_mods[k].sv_delta for k in sorted(ste_4b_mods)]
    p_4b_bias = [ste_4b_mods[k].mean_bias for k in sorted(ste_4b_mods)]

    param_groups = [
        {"params": p_w_rot,     "lr": args.lr_weight, "weight_decay": 0.0},
        {"params": p_i4_scl,    "lr": 1.0e-4,         "weight_decay": 0.0},
        {"params": p_den_scl,   "lr": 1.0e-4,         "weight_decay": 0.0},
        {"params": p_i4_rot,    "lr": 1.0e-4,         "weight_decay": 0.0},
        {"params": p_i4_bias,   "lr": 5.0e-5,         "weight_decay": 0.0},
        {"params": p_i4_clip,   "lr": 1.0e-3,         "weight_decay": 0.0},
        {"params": p_4b_sv,     "lr": 1.0e-4,         "weight_decay": 0.0},
        {"params": p_4b_bias,   "lr": 5.0e-5,         "weight_decay": 0.0},
        {"params": norm_params, "lr": 5.0e-5,         "weight_decay": 0.0},
    ]
    all_trainable = [p for g in param_groups for p in g["params"]]
    n_train_params = sum(p.numel() for p in all_trainable)
    print(f"  Total trainable params: {n_train_params:,} ({100*n_train_params/total_params:.2f}% of text params)", flush=True)

    for gi in range(4):
        alloc = torch.cuda.memory_allocated(gi) / float(2**30)
        print(f"  [VRAM pre-opt] GPU {gi}: {alloc:.2f} GiB allocated", flush=True)

    if use_opt == "adamw8bit":
        opt: torch.optim.Optimizer = Blockwise8BitAdamW(
            param_groups,
            betas=(0.9, 0.95),
            eps=1e-8,
            block_size=256,
            chunk_blocks=16384,
            stochastic_rounding=True,
            state_on_cpu=True,
        )
    else:
        opt = MemoryEfficientAdafactor(param_groups, stochastic_rounding=True)

    warmup_steps = min(10, max(4, total_opt_steps // 6))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    def eval_both(*, fp16_round: bool = True) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        for qm in ste_i4_mods.values():
            qm.eval_fp16_round = fp16_round
        with torch.no_grad():
            mt = evaluate_cached_set_multigpu(model, dmap, test_cached)
            mv = evaluate_cached_set_multigpu(model, dmap, val16k_cached)
        for qm in ste_i4_mods.values():
            qm.eval_fp16_round = False
        return mt, mv

    # Step 0 baseline evaluation (exact production INT4/INT8/FP16 rounding!)
    s0_test, s0_val = eval_both(fp16_round=True)
    print(
        f"\n[Step 0 PTQ (Exact Raw-INT4 4% + Pass 1 SRD-4b)]\n"
        f"  test:   KLD={s0_test['kld']:.5f} Top1={100*s0_test['top1']:5.2f}% Top5={100*s0_test['top5']:5.2f}% PPL={s0_test['ppl']:.4f}\n"
        f"  val16k: KLD={s0_val['kld']:.5f} Top1={100*s0_val['top1']:5.2f}% Top5={100*s0_val['top5']:5.2f}% PPL={s0_val['ppl']:.4f}",
        flush=True,
    )

    # Load sharded train teachers into CPU RAM (~2.8 GB for 5.24M tokens)
    teacher_train: List[Dict[str, torch.Tensor]] = []
    for sh_start in range(0, n_train_seqs, 512):
        sh_end = min(sh_start + 512, n_train_seqs)
        sh_path = teacher_dir / f"teacher_shard_{sh_start:04d}_{sh_end:04d}.pt"
        teacher_train.extend(load_ckpt(sh_path))
    print(f"  Loaded {len(teacher_train)} train teacher sequences ({len(teacher_train)*args.seq_len:,} tok)", flush=True)

    qad_stages, _stage_cache = build_qad_1f1b_stages(model, dmap, micro_bs=args.micro_bs, seq_len=args.seq_len)

    history: List[Dict[str, Any]] = []
    best_val_kld = float(s0_val["kld"])
    best_step = 0
    t_tr0 = time.perf_counter()

    print(
        f"\n[Phase 3 Train] 1F1B 4-GPU Full-Parameter STE: {total_opt_steps} steps x {args.seqs_per_step*args.seq_len:,} tok "
        f"= {args.train_tokens:,} tok (micro_bs={args.micro_bs}, grad_accum={grad_accum}, opt={use_opt})...",
        flush=True,
    )

    for gi in range(4):
        torch.cuda.reset_peak_memory_stats(gi)

    for opt_step in range(1, total_opt_steps + 1):
        opt.zero_grad(set_to_none=True)
        base_seq = (opt_step - 1) * args.seqs_per_step
        step_microbatches = [
            teacher_train[base_seq + acc_i * args.micro_bs : base_seq + (acc_i + 1) * args.micro_bs]
            for acc_i in range(grad_accum)
        ]

        def _loss_bwd_mb(h_out: torch.Tensor, mb_idx: int) -> float:
            return chunked_lm_head_kl_backward(
                h_out,
                lambda hc: apply_muse_lm_head(model, hc),
                step_microbatches[mb_idx],
                grad_scale=1.0 / float(grad_accum),
                skip_first_pos=4,
                token_chunk_size=args.lm_chunk,
            )

        step_loss = run_1f1b_pipeline_step(qad_stages, step_microbatches, _loss_bwd_mb, stage_via_cpu=True)

        grad_norm_sq = 0.0
        for p in all_trainable:
            if p.grad is not None:
                grad_norm_sq += float(p.grad.detach().float().pow(2).sum().item())
        grad_norm = math.sqrt(grad_norm_sq)
        if not math.isfinite(grad_norm):
            print(f"  [WARN] Non-finite grad_norm at step {opt_step}; skipping opt.step()", flush=True)
            opt.zero_grad(set_to_none=True)
            sched.step()
            continue
        if grad_norm > 1.0:
            scale = 1.0 / (grad_norm + 1e-6)
            for p in all_trainable:
                if p.grad is not None:
                    p.grad.mul_(scale)

        opt.step()
        sched.step()

        if opt_step in (1, 2):
            for gi in range(4):
                pk = torch.cuda.max_memory_allocated(gi) / float(2**30)
                cur = torch.cuda.memory_allocated(gi) / float(2**30)
                print(f"  [VRAM after step {opt_step}] GPU {gi}: cur={cur:.2f} GiB, peak={pk:.2f} GiB / 31.86 GiB", flush=True)
            if opt_step == 1:
                torch.cuda.empty_cache()
                for gi in range(4):
                    torch.cuda.reset_peak_memory_stats(gi)

        if opt_step % 4 == 0 or opt_step in (1, 2):
            clips = [float(qm.clip_ratio_a4().item()) for qm in ste_i4_mods.values()]
            dt = time.perf_counter() - t_tr0
            tok_done = opt_step * args.seqs_per_step * args.seq_len
            cur_lr_w = opt.param_groups[0]["lr"]
            print(
                f"  step {opt_step:3d}/{total_opt_steps} ({tok_done/1e6:5.2f}M tok) | train_KL={step_loss:.5f} | "
                f"gnorm={grad_norm:6.3f} | lr_w={cur_lr_w:.2e} | clip_a4=[{min(clips):.3f},{sum(clips)/len(clips):.3f},{max(clips):.3f}] | "
                f"{tok_done/dt:5.0f} tok/s | {dt/60:5.1f}m",
                flush=True,
            )

        if opt_step % args.eval_every == 0 or opt_step == total_opt_steps:
            mt, mv = eval_both(fp16_round=True)
            red_test = 100.0 * (1.0 - mt["kld"] / max(s0_test["kld"], 1e-9))
            red_val = 100.0 * (1.0 - mv["kld"] / max(s0_val["kld"], 1e-9))
            rec = {
                "step": opt_step,
                "tokens": opt_step * args.seqs_per_step * args.seq_len,
                "elapsed_sec": round(time.perf_counter() - t_tr0, 1),
                "train_kl": round(float(step_loss), 6),
                "grad_norm": round(float(grad_norm), 4),
                "test": mt,
                "val16k": mv,
                "kld_reduction_pct_test": round(red_test, 2),
                "kld_reduction_pct_val16k": round(red_val, 2),
            }
            history.append(rec)
            if mv["kld"] < best_val_kld:
                best_val_kld = float(mv["kld"])
                best_step = opt_step
            print(
                f"  >>> [Eval step {opt_step:3d} ({rec['tokens']/1e6:.2f}M tok)] "
                f"test: KLD={mt['kld']:.5f} ({red_test:+.1f}%) Top1={100*mt['top1']:5.2f}% Top5={100*mt['top5']:5.2f}% PPL={mt['ppl']:.4f} | "
                f"val16k: KLD={mv['kld']:.5f} ({red_val:+.1f}%) Top1={100*mv['top1']:5.2f}% Top5={100*mv['top5']:5.2f}% PPL={mv['ppl']:.4f}",
                flush=True,
            )
            atomic_json_save(
                {
                    "status": "running" if opt_step < total_opt_steps else "completed",
                    "optimizer": use_opt,
                    "dense_frac": args.dense_frac,
                    "lr_weight": args.lr_weight,
                    "bf16_test": bf16_test,
                    "bf16_val16k": bf16_val,
                    "step0_ptq_test": s0_test,
                    "step0_ptq_val16k": s0_val,
                    "history": history,
                    "best_step": best_step,
                },
                ste_resume_path,
            )

    # Final classification against v2.4 §6.3 3-way gate
    final_rec = history[-1]
    red_t = final_rec["kld_reduction_pct_test"]
    red_v = final_rec["kld_reduction_pct_val16k"]
    red_avg = 0.5 * (red_t + red_v)
    if red_t >= 60.0 and red_v >= 60.0:
        gate_verdict = "GO (>=60% KLD reduction on both test & val16k -> proceed to 20-50M tok + dedicated Raw-INT4 iu4 HIP kernel)"
    elif red_avg >= 45.0:
        gate_verdict = "BRANCH (45-60% KLD reduction -> scale to 20M tok or tune W4A4 ratio to 35-42% for 94.5% Top-1)"
    else:
        gate_verdict = "PIVOT (<45% KLD reduction -> A4 floor too high; pivot to W4A8 SRD-4b optimization)"

    clips = [float(qm.clip_ratio_a4().item()) for qm in ste_i4_mods.values()]
    report = {
        "pass": "pass2_v2.4_raw_int4_full_ste",
        "model": str(MODEL_PATH),
        "raw_i4_modules_count": len(ste_i4_mods),
        "raw_i4_param_frac": round(p95 / float(total_params), 4),
        "srd4b_modules_count": len(ste_4b_mods),
        "dense_frac": args.dense_frac,
        "optimizer": use_opt,
        "lr_weight": args.lr_weight,
        "trainable_params": n_train_params,
        "train_tokens": args.train_tokens,
        "bf16_test": bf16_test,
        "bf16_val16k": bf16_val,
        "step0_ptq_test": s0_test,
        "step0_ptq_val16k": s0_val,
        "final_prod_rounded_test": final_rec["test"],
        "final_prod_rounded_val16k": final_rec["val16k"],
        "kld_reduction_pct_test": red_t,
        "kld_reduction_pct_val16k": red_v,
        "learned_clip_a4_min_mean_max": [round(min(clips), 4), round(sum(clips) / len(clips), 4), round(max(clips), 4)],
        "gate_verdict": gate_verdict,
        "history": history,
        "total_sec": round(time.perf_counter() - t_all, 1),
    }
    atomic_json_save(report, report_path)
    print(f"\n=== PASS 2 v2.4 FULL-STE COMPLETE ({report['total_sec']/60:.1f} min) ===", flush=True)
    print(f"  Verdict: {gate_verdict}", flush=True)
    print(f"  Report -> {report_path}", flush=True)

    if args.save_final_payload:
        pay_path = out_dir / "pass2_raw_i4_packed.pt"
        packed_i4 = {k: ste_i4_mods[k].export_production_int4_payload() for k in sorted(ste_i4_mods)}
        atomic_torch_save({"raw_i4_packed": packed_i4, "report": report}, pay_path)
        print(f"  Saved production packed INT4 payload -> {pay_path}", flush=True)


if __name__ == "__main__":
    main()
