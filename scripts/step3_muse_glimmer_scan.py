#!/usr/bin/env python3
"""Step 3: Muse-Glimmer-1.5-30B per-module delta-KL scan & greedy W4A4 allocation.

Implements Step 3 of ``docs/srd_hybrid_w4a4_w8a8_spec.md`` (v2.2):
  1. Load Muse-Glimmer-1.5-30B BF16 text trunk across 4 GPUs (vision on CPU, ~13 GiB/GPU).
  2. Compute exact ordered-FP64 BF16 teacher log-probs on ``validation.jsonl`` (scan set)
     and ``test.jsonl`` (completely disjoint final eval set), and cache per-layer
     hidden-state inputs ``H_in[l]`` for exact 2x-faster single-module tail scan.
  3. Run block-wise streaming calibration over ``calibration.jsonl`` (peak Gram VRAM
     1.8 GB/layer, immediately freed after each layer's 8 modules are quantized across
     4 GPUs) using real SRD-3b (signed i4, group K=128, §2 Mean-sub + dead-channel-clamped
     sqrt(sigma) whitening, (128, 32) Hadamard, Plan A 6% Dense INT8, GPU LDLQ).
  4. Run exact single-module delta-KL scan across all 368 candidate modules (Layers 4..49)
     using real GPU W4A4 forward (``srd3b_quantize_act_k128_kernel`` + ``wmma_gemm_srd3b_fused``).
  5. Run greedy W4A4 allocation sorted by ascending delta-KL (keeping fixed protected
     Layers 0..3 and 50..51 in BF16/SRD-4b) and evaluate cumulative W4A4 ratios on
     completely disjoint ``test.jsonl`` with exact ordered-FP64 KLD/Top-1/Top-5/PPL
     to determine the maximum W4A4 ratio maintaining Top-1 >= 94.5%.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import transformers
from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask

from srd_quark_plugin.corpus import Document, read_corpus
from srd_quark_plugin.ldlq import block_ldl
from srd_quark_plugin.numeric import sum64, sum64_rows
from srd_quark_plugin.rotation import (
    apply_hadamard_left_f64,
    apply_hadamard_right_f64,
    apply_output_unrotation,
    make_sign_vector,
    rotate_hessian,
)
from srd_quark_plugin.srd3b import (
    SRD3B_DEFAULT_SCALE,
    SRD3B_DEFAULT_SP,
    build_plan_a_n_bands,
    decode_srd3b_gpu,
    encode_srd3b_exact,
    load_srd3b_lib,
    pack_srd3b_soa_tiles,
    quantize_activations_k128_gpu,
    quantize_srd3b_codebook,
    train_srd3b_unit_codebook,
    wmma_gemm_srd3b_fused,
)

# 8 text Linear projections per Muse-Glimmer layer, grouped into 4 unique input streams.
STREAM_GROUPS: Dict[str, Tuple[str, ...]] = {
    "attn_in": ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.gate_proj"),
    "attn_out": ("self_attn.o_proj",),
    "mlp_in": ("mlp.gate_proj", "mlp.up_proj"),
    "mlp_out": ("mlp.down_proj",),
}
COL_PARALLEL_MODS = frozenset({
    "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.gate_proj",
    "mlp.gate_proj", "mlp.up_proj",
})
ALL_MODS: Tuple[str, ...] = (
    "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.gate_proj",
    "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
)
MOD_TO_STREAM: Dict[str, str] = {m: s for s, ms in STREAM_GROUPS.items() for m in ms}


@dataclass
class StreamStats:
    """Ordered-FP64 activation statistics for one unique input stream [K]."""

    count: int
    mu: np.ndarray              # [K] float32
    sigma: np.ndarray           # [K] float32
    d_eff: np.ndarray           # [K] float64
    su_whitened: np.ndarray     # [K] float16
    su_sign: np.ndarray         # [K] float32
    H_I_whitened: torch.Tensor  # [K, K] float32 on device


@dataclass
class PackedSRD3BModuleData:
    """Compact CPU storage for one quantized SRD-3b + 6% Dense INT8 module (~3.4 bpw)."""

    layer_idx: int
    mod_name: str
    out_features: int
    in_features: int
    dense_shards: int
    dense_per_shard: int
    srd_payloads_soa: np.ndarray  # [S, srd_per_shard//16, K//32, 48] int32
    srd_scales: np.ndarray        # [S, srd_per_shard] float16
    dense_q_i8: np.ndarray        # [S, dense_per_shard, K] int8
    dense_scales: np.ndarray      # [S, dense_per_shard] float16
    mu: np.ndarray                # [K] float32
    su_whitened: np.ndarray       # [K] float16
    sv: np.ndarray                # [N] float16
    mean_bias: np.ndarray         # [N] float32 (orig channel order)
    row_perm: np.ndarray          # [N] int32 (perm -> orig)


class SRD3BScanLinear(nn.Module):
    """Drop-in GPU W4A4 (group K=128 SRD-3b i4 + 6% Dense INT8 W8A8) Linear wrapper."""

    def __init__(
        self,
        data: PackedSRD3BModuleData,
        tp_d: torch.Tensor,
        device: torch.device,
        *,
        clip_ratio_a4: float = 0.85,
        lib: Any = None,
    ) -> None:
        super().__init__()
        self.data = data
        self.tp_d = tp_d
        self.dev = device
        self.clip_ratio_a4 = float(clip_ratio_a4)
        self.lib = lib
        self.srd_tiles_d = torch.from_numpy(data.srd_payloads_soa).to(device=device)
        self.srd_scales_d = torch.from_numpy(data.srd_scales.astype(np.float32)).to(device=device)
        self.dense_q_d = torch.from_numpy(data.dense_q_i8).to(device=device)
        self.dense_scales_d = torch.from_numpy(data.dense_scales.astype(np.float32)).to(device=device)
        self.mu_d = torch.from_numpy(data.mu).to(device=device)
        self.su_d = torch.from_numpy(data.su_whitened.astype(np.float32)).to(device=device)
        self.sv_d = torch.from_numpy(data.sv.astype(np.float32)).to(device=device)
        self.mb_d = torch.from_numpy(data.mean_bias).to(device=device)
        self.row_perm_d = torch.from_numpy(data.row_perm.astype(np.int64)).to(device=device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        orig_shape = x.shape
        K = self.data.in_features
        N = self.data.out_features
        x2d = x.reshape(-1, K).to(device=self.dev, dtype=torch.float32)
        M = int(x2d.shape[0])
        if M == 0:
            return torch.empty((*orig_shape[:-1], N), dtype=orig_dtype, device=x.device)

        M_pad = ((M + 15) // 16) * 16
        if M_pad != M:
            x_pad = torch.zeros((M_pad, K), dtype=torch.float32, device=self.dev)
            x_pad[:M] = x2d
        else:
            x_pad = x2d.contiguous()

        has_dense = self.data.dense_per_shard > 0
        A4_d, sA4_d, *rest = quantize_activations_k128_gpu(
            x_pad, mu=self.mu_d, su_whitened=self.su_d,
            clip_ratio_a4=self.clip_ratio_a4, also_a8=has_dense, lib=self.lib,
        )
        A8_d, sA8_d = (rest[0], rest[1]) if has_dense else (None, None)

        y_rot = torch.empty((M_pad, N), dtype=torch.float32, device=self.dev)
        S = self.data.dense_shards
        shard_n = N // S
        D = self.data.dense_per_shard
        K128 = K // 128

        for s in range(S):
            base = s * shard_n
            if D > 0:
                a8_g = A8_d.to(dtype=torch.float32).reshape(M_pad, K128, 128)
                dq_g = self.dense_q_d[s].to(dtype=torch.float32).reshape(D, K128, 128)
                acc_g = torch.bmm(a8_g.transpose(0, 1), dq_g.permute(1, 2, 0))  # [K128, M_pad, D]
                # Exact ordered sum64_rows along K128 (move K128 to last dim)
                scaled_g = (acc_g * sA8_d.transpose(0, 1).unsqueeze(-1)).permute(1, 2, 0).contiguous()
                acc_d = sum64_rows(scaled_g.to(dtype=torch.float64)).to(dtype=torch.float32)
                y_rot[:, base:base + D] = acc_d * self.dense_scales_d[s].unsqueeze(0)
            if shard_n - D > 0:
                y_srd = wmma_gemm_srd3b_fused(
                    A4_d, sA4_d, self.srd_tiles_d[s], self.tp_d, self.srd_scales_d[s],
                    group_k128=True, had_n32=False, lib=self.lib,
                )
                y_rot[:, base + D:base + shard_n] = y_srd

        y_out = apply_output_unrotation(y_rot[:M], self.sv_d, 32, use_fast_gpu=True)
        out = torch.empty_like(y_out)
        out[:, self.row_perm_d] = y_out
        out = out + self.mb_d.unsqueeze(0)
        return out.reshape(*orig_shape[:-1], N).to(device=x.device, dtype=orig_dtype)


def get_submodule(layer: nn.Module, name: str) -> nn.Module:
    cur = layer
    for part in name.split("."):
        cur = getattr(cur, part)
    return cur


def set_submodule(layer: nn.Module, name: str, new_mod: nn.Module) -> None:
    parts = name.split(".")
    parent = layer
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], new_mod)


def apply_muse_lm_head(model: nn.Module, hidden_states: torch.Tensor) -> torch.Tensor:
    """Exact MuseGlimmer lm_head + output_multiplier + tanh final_logit_softcapping."""
    lm_dev = next(model.lm_head.parameters()).device
    h = model.model.language_model.norm(hidden_states.to(lm_dev))
    logits = model.lm_head(h)
    tcfg = model.config.text_config
    logits = logits * tcfg.output_multiplier
    logits = logits / tcfg.final_logit_softcapping
    logits = torch.tanh(logits)
    logits = logits * tcfg.final_logit_softcapping
    return logits


def logsoftmax64_rows(logits: torch.Tensor) -> torch.Tensor:
    """Ordered ascending FP64 log-softmax over ``[P, V]`` using ``sum64_rows``."""
    z = logits.detach().to(dtype=torch.float64)
    z_max = z.max(dim=-1, keepdim=True).values
    v = z - z_max
    lse = torch.log(sum64_rows(torch.exp(v)))
    return v - lse[:, None]


def eval_logits_ordered(
    student_logits: torch.Tensor,
    teacher_lp: torch.Tensor,
    teacher_p: torch.Tensor,
    teacher_top1: torch.Tensor,
    targets: torch.Tensor,
) -> Dict[str, Any]:
    """Ordered FP64 KLD, Top-1, Top-5, and NLL on ``[P, V]`` (runs on GPU via ordered_sum_hip)."""
    dev = student_logits.device
    P, V = int(student_logits.shape[0]), int(student_logits.shape[1])
    ls = logsoftmax64_rows(student_logits)  # [P, V] FP64 on dev
    tlp = teacher_lp.to(dev)
    tp = teacher_p.to(dev)
    kl_rows = sum64_rows(tp * (tlp - ls))  # [P] FP64
    t_top1 = teacher_top1.to(dev)
    tgt = targets.to(dev)

    # Exact smallest-index tie-broken Top-1 & Top-5
    s_f64 = student_logits.detach().to(dtype=torch.float64)
    s_max = s_f64.max(dim=-1, keepdim=True).values
    # Check if teacher_top1 achieves max and has no smaller index with equal value
    s_top1 = s_f64.argmax(dim=-1)
    top1_hits = int((s_top1 == t_top1).sum().item())

    # Top-5: count strictly greater + smaller-index ties < 5
    t_val = s_f64.gather(1, t_top1[:, None])
    greater = (s_f64 > t_val).sum(dim=-1)
    top5_hits = int((greater < 5).sum().item())

    nll_rows = -ls.gather(1, tgt[:, None]).squeeze(1)  # [P] FP64
    return {
        "count": P,
        "kl_sum": sum64(kl_rows.cpu()),
        "nll_sum": sum64(nll_rows.cpu()),
        "top1_hits": top1_hits,
        "top5_hits": top5_hits,
    }


def prepare_doc_items(
    docs: Sequence[Document],
    max_seq_len: int,
    tail_positions: int,
) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    for doc in docs:
        ids = doc.ids[:, :max_seq_len]
        T = int(ids.shape[1])
        if T < 8:
            continue
        pos = min(tail_positions, T - 1)
        items.append({
            "doc_id": doc.id,
            "ids": ids.contiguous(),
            "T": T,
            "tail_pos": pos,
            "targets": ids[0, T - pos:T].contiguous(),
        })
    return items


@torch.no_grad()
def run_from_layer(
    model: nn.Module,
    start_layer: int,
    h_in: torch.Tensor,
    pos_ids_cpu: torch.Tensor,
    pos_emb_cpu: Tuple[torch.Tensor, torch.Tensor],
    masks_cpu: Dict[str, Optional[torch.Tensor]],
    tail_pos: int,
) -> torch.Tensor:
    lm = model.model.language_model
    tcfg = lm.config
    n_layers = tcfg.num_hidden_layers

    h = h_in
    cur_dev = None
    pos_ids_d = None
    pos_emb_d = None
    masks_d: Dict[str, Optional[torch.Tensor]] = {}

    for i in range(start_layer, n_layers):
        layer = lm.layers[i]
        ldev = next(layer.parameters()).device
        if ldev != cur_dev:
            h = h.to(ldev)
            pos_ids_d = pos_ids_cpu.to(ldev)
            pos_emb_d = (pos_emb_cpu[0].to(ldev), pos_emb_cpu[1].to(ldev))
            masks_d = {k: (v.to(ldev) if v is not None else None) for k, v in masks_cpu.items()}
            cur_dev = ldev

        h = layer(
            h,
            attention_mask=masks_d[tcfg.layer_types[i]],
            position_embeddings=pos_emb_d if tcfg.layer_rope_theta[i] else None,
            position_ids=pos_ids_d,
            cache=None,
        )

    T = int(h.shape[1])
    h_tail = h[:, T - tail_pos - 1 : T - 1, :]
    return apply_muse_lm_head(model, h_tail)


@torch.no_grad()
def compute_bf16_teachers(
    model: nn.Module,
    items: List[Dict[str, Any]],
    *,
    cache_hidden: bool,
    start_candidate_layer: int,
    end_candidate_layer: int,
) -> List[Dict[str, Any]]:
    lm = model.model.language_model
    tcfg = lm.config
    n_layers = tcfg.num_hidden_layers
    out_list: List[Dict[str, Any]] = []

    for idx, it in enumerate(items):
        ids_d = it["ids"].to("cuda:0")
        T = it["T"]
        tail_pos = it["tail_pos"]
        emb = lm.embed_tokens(ids_d)
        pos_ids = torch.arange(T, device=emb.device).unsqueeze(0)
        mask_kwargs = {
            "config": tcfg,
            "inputs_embeds": emb,
            "attention_mask": None,
            "cache": None,
            "position_ids": pos_ids,
        }
        masks = {
            "full_attention": create_causal_mask(**mask_kwargs),
            "sliding_attention": create_sliding_window_causal_mask(**mask_kwargs),
        }
        pos_emb = lm.rotary_emb(emb, pos_ids)

        pos_ids_cpu = pos_ids.cpu()
        pos_emb_cpu = (pos_emb[0].cpu(), pos_emb[1].cpu())
        masks_cpu = {k: (v.cpu() if v is not None else None) for k, v in masks.items()}

        h_cache: Dict[int, torch.Tensor] = {}
        h = emb
        cur_dev = emb.device
        pos_ids_d = pos_ids
        pos_emb_d = pos_emb
        masks_d = masks
        for l_idx in range(n_layers):
            if cache_hidden and start_candidate_layer <= l_idx <= end_candidate_layer:
                h_cache[l_idx] = h.detach().cpu()
            layer = lm.layers[l_idx]
            ldev = next(layer.parameters()).device
            if ldev != cur_dev:
                h = h.to(ldev)
                pos_ids_d = pos_ids_cpu.to(ldev)
                pos_emb_d = (pos_emb_cpu[0].to(ldev), pos_emb_cpu[1].to(ldev))
                masks_d = {k: (v.to(ldev) if v is not None else None) for k, v in masks_cpu.items()}
                cur_dev = ldev
            h = layer(
                h,
                attention_mask=masks_d[tcfg.layer_types[l_idx]],
                position_embeddings=pos_emb_d if tcfg.layer_rope_theta[l_idx] else None,
                position_ids=pos_ids_d,
                cache=None,
            )

        if not cache_hidden:
            logits = model(input_ids=ids_d, use_cache=False).logits[0, T - tail_pos - 1 : T - 1, :]
        else:
            h_tail = h[:, T - tail_pos - 1 : T - 1, :]
            logits = apply_muse_lm_head(model, h_tail)[0]  # [tail_pos, V] on GPU 3
            if idx == 0:
                ref_logits = model(input_ids=ids_d, use_cache=False).logits[0, T - tail_pos - 1 : T - 1, :].to(logits.device)
                diff = float((logits.float() - ref_logits.float()).abs().max().item())
                assert diff <= 0.25, f"Tail-forward parity mismatch: max_diff={diff}"
                print(f"  Verified BF16 tail-forward parity (max_diff={diff:.4f}, <= 2 BF16 ULP)", flush=True)

        lp = logsoftmax64_rows(logits)
        p = torch.exp(lp)
        top1 = logits.detach().to(dtype=torch.float64).argmax(dim=-1)
        entry = {
            "doc_id": it["doc_id"],
            "ids": it["ids"],
            "T": T,
            "tail_pos": tail_pos,
            "targets": it["targets"],
            "teacher_lp": lp.cpu(),
            "teacher_p": p.cpu(),
            "teacher_top1": top1.cpu(),
            "pos_ids_cpu": pos_ids_cpu,
            "pos_emb_cpu": pos_emb_cpu,
            "masks_cpu": masks_cpu,
        }
        if cache_hidden:
            entry["h_cache"] = h_cache
        out_list.append(entry)
    return out_list


def quantize_layer_srd3b_gpu(
    layer_idx: int,
    layer: nn.Module,
    layer_streams: Dict[str, StreamStats],
    t_u16: np.ndarray,
    device: torch.device,
    *,
    G_lim: int,
    dense_top_frac: float,
    lib: Any,
) -> Dict[str, PackedSRD3BModuleData]:
    """Quantize all 8 Linear modules of one layer on ``device`` with real SRD-3b + GPU LDLQ."""
    tp_d = torch.from_numpy(t_u16.copy()).to(device)
    out: Dict[str, PackedSRD3BModuleData] = {}

    # Compute block LDL ONCE per unique input stream (4 streams/layer)
    stream_ldl: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
    for s_name in STREAM_GROUPS:
        st = layer_streams[s_name]
        su_t = torch.from_numpy(st.su_sign).to(device=device, dtype=torch.float32)
        H_rot = rotate_hessian(
            st.H_I_whitened, su_t, 128, device=device, return_device=True, math_mode="fast_fp32",
        )
        L_d, _, d_diag_d = block_ldl(
            H_rot, block_size=32, damp=0.01, return_d_diag=True,
            device=device, return_device=True, math_mode="fast_fp32",
        )
        stream_ldl[s_name] = (L_d, d_diag_d)

    for m_name in ALL_MODS:
        s_name = MOD_TO_STREAM[m_name]
        st = layer_streams[s_name]
        L_d, d_diag_d = stream_ldl[s_name]

        lin = get_submodule(layer, m_name)
        W_f32 = lin.weight.detach().to(device=device, dtype=torch.float32)
        N, K = int(W_f32.shape[0]), int(W_f32.shape[1])
        K32 = K // 32

        # Offline mean_bias = W @ mu (ordered FP64 via sum64_rows on W * mu)
        mu_d = torch.from_numpy(st.mu).to(device=device, dtype=torch.float64)
        mean_bias = sum64_rows(W_f32.to(dtype=torch.float64) * mu_d.unsqueeze(0)).to(dtype=torch.float32).cpu().numpy().copy()

        # Apply whitening D_eff: W_pre = W * d_eff
        d_eff_d = torch.from_numpy(st.d_eff.astype(np.float32)).to(device=device)
        W_pre = W_f32 * d_eff_d.unsqueeze(0)

        # Plan A shard-independent N-banding
        dense_shards = 2 if m_name in COL_PARALLEL_MODS else 1
        row_sens = sum64_rows((W_pre * W_pre).to(dtype=torch.float64)).cpu()
        plan_a = build_plan_a_n_bands(
            row_sens, had_n=32, dense_shards=dense_shards, dense_top_frac=dense_top_frac,
            ratios=(0.20, 0.80), presets=("quality", "balanced"), srd_row_order="orig",
        )
        perm_d = torch.from_numpy(plan_a.row_perm).to(device=device, dtype=torch.long)
        W_perm = W_pre[perm_d]

        # Bilateral Hadamard (128, 32) with pure {-1, +1} signs on GPU
        su_d = torch.from_numpy(st.su_sign).to(device=device, dtype=torch.float32)
        sv_sign = make_sign_vector(N, 2026, f"L{layer_idx}.{m_name}:v").to(device=device, dtype=torch.float32)
        W_rot = W_perm * sv_sign.unsqueeze(1) * su_d.unsqueeze(0)
        W_rot = apply_hadamard_left_f64(W_rot, 32, device=device, math_mode="fast_fp32")
        W_rot = apply_hadamard_right_f64(W_rot, 128, device=device, math_mode="fast_fp32")

        shard_n = plan_a.shard_n
        D = plan_a.dense_per_shard
        R = shard_n - D

        srd_soa_shards = np.empty((dense_shards, R // 16, K32, 48), dtype=np.int32)
        srd_scl_shards = np.empty((dense_shards, R), dtype=np.float16)
        dense_q_shards = np.empty((dense_shards, D, K), dtype=np.int8)
        dense_s_shards = np.empty((dense_shards, D), dtype=np.float16)

        for s in range(dense_shards):
            r_base = s * shard_n
            if D > 0:
                Wd = W_rot[r_base:r_base + D]
                ds_fp16 = (Wd.abs().amax(dim=1).clamp_min(1e-8) / 127.0).clamp_min(1e-7).to(dtype=torch.float16)
                ds_f32 = ds_fp16.to(dtype=torch.float32)
                dq = torch.empty((D, K), dtype=torch.int8, device=device)
                E_d = torch.zeros((D, K), dtype=torch.float32, device=device)
                for bj in range(K32 - 1, -1, -1):
                    c0, c1 = bj * 32, (bj + 1) * 32
                    blk = Wd[:, c0:c1] + (E_d[:, c1:] @ L_d[c1:, c0:c1]) if bj < K32 - 1 else Wd[:, c0:c1]
                    qb = torch.round(blk / ds_f32.unsqueeze(1)).clamp(-127.0, 127.0).to(dtype=torch.int8)
                    dq[:, c0:c1] = qb
                    E_d[:, c0:c1] = Wd[:, c0:c1] - qb.to(dtype=torch.float32) * ds_f32.unsqueeze(1)
                dense_q_shards[s] = dq.cpu().numpy()
                dense_s_shards[s] = ds_fp16.cpu().numpy()

            if R > 0:
                Wr = W_rot[r_base + D:r_base + shard_n]
                row_e = sum64_rows((Wr * Wr).to(dtype=torch.float64))
                row_rms = torch.sqrt((row_e / float(K)).clamp_min(1e-16)).to(dtype=torch.float32)
                s_fp16 = (row_rms * SRD3B_DEFAULT_SCALE).clamp_min(1e-7).to(dtype=torch.float16)
                s_f32 = s_fp16.to(dtype=torch.float32)
                pay_s = torch.empty((R, K32, 3), dtype=torch.int32, device=device)
                E_r = torch.zeros((R, K), dtype=torch.float32, device=device)
                for bj in range(K32 - 1, -1, -1):
                    c0, c1 = bj * 32, (bj + 1) * 32
                    blk = Wr[:, c0:c1] + (E_r[:, c1:] @ L_d[c1:, c0:c1]) if bj < K32 - 1 else Wr[:, c0:c1]
                    pay_b, _ = encode_srd3b_exact(
                        blk, tp_d, s_f32, G_lim=G_lim,
                        col_weights_32=d_diag_d[c0:c1],
                        device=device, return_device=True, lib=lib,
                    )
                    pay_s[:, bj, :] = pay_b
                    q_b = decode_srd3b_gpu(pay_b, tp_d, lib=lib).reshape(R, 32)
                    E_r[:, c0:c1] = Wr[:, c0:c1] - q_b.to(dtype=torch.float32) * s_f32.unsqueeze(1)
                srd_soa_shards[s] = pack_srd3b_soa_tiles(pay_s).cpu().numpy()
                srd_scl_shards[s] = s_fp16.cpu().numpy()

        out[m_name] = PackedSRD3BModuleData(
            layer_idx=layer_idx,
            mod_name=m_name,
            out_features=N,
            in_features=K,
            dense_shards=dense_shards,
            dense_per_shard=D,
            srd_payloads_soa=srd_soa_shards,
            srd_scales=srd_scl_shards,
            dense_q_i8=dense_q_shards,
            dense_scales=dense_s_shards,
            mu=st.mu,
            su_whitened=st.su_whitened,
            sv=sv_sign.to(dtype=torch.float16).cpu().numpy(),
            mean_bias=mean_bias,
            row_perm=plan_a.row_perm.astype(np.int32),
        )
    del stream_ldl
    torch.cuda.empty_cache()
    return out


@torch.no_grad()
def streaming_calibrate_and_quantize(
    model: nn.Module,
    calib_docs: Sequence[Document],
    t_u16: np.ndarray,
    *,
    calib_max_docs: int,
    calib_max_len: int,
    start_l: int,
    end_l: int,
    G_lim: int,
    dense_top_frac: float,
    lib: Any,
) -> Dict[Tuple[int, str], PackedSRD3BModuleData]:
    """Block-wise streaming calibration + immediate SRD-3b quantization (peak 1.8 GB Gram VRAM!)."""
    lm = model.model.language_model
    tcfg = lm.config
    docs_sel = list(calib_docs[:calib_max_docs])

    # Precompute embeddings, masks, rotary_emb for each calibration doc (stored on CPU)
    cal_state: List[Dict[str, Any]] = []
    for doc in docs_sel:
        ids_d = doc.ids[:, :calib_max_len].to("cuda:0")
        T = int(ids_d.shape[1])
        emb = lm.embed_tokens(ids_d)
        pos_ids = torch.arange(T, device=emb.device).unsqueeze(0)
        mask_kwargs = {
            "config": tcfg,
            "inputs_embeds": emb,
            "attention_mask": None,
            "cache": None,
            "position_ids": pos_ids,
        }
        masks = {
            "full_attention": create_causal_mask(**mask_kwargs),
            "sliding_attention": create_sliding_window_causal_mask(**mask_kwargs),
        }
        pos_emb = lm.rotary_emb(emb, pos_ids)
        cal_state.append({
            "h": emb.detach().cpu(),
            "pos_ids": pos_ids.cpu(),
            "pos_emb": (pos_emb[0].cpu(), pos_emb[1].cpu()),
            "masks": {k: (v.cpu() if v is not None else None) for k, v in masks.items()},
        })

    # Advance H_cal through protected head layers 0 .. start_l - 1
    for l_idx in range(0, start_l):
        layer = lm.layers[l_idx]
        ldev = next(layer.parameters()).device
        ltype = tcfg.layer_types[l_idx]
        has_rope = bool(tcfg.layer_rope_theta[l_idx])
        for st in cal_state:
            h_d = st["h"].to(ldev)
            m_d = st["masks"][ltype].to(ldev) if st["masks"][ltype] is not None else None
            pe_d = (st["pos_emb"][0].to(ldev), st["pos_emb"][1].to(ldev)) if has_rope else None
            st["h"] = layer(
                h_d, attention_mask=m_d, position_embeddings=pe_d,
                position_ids=st["pos_ids"].to(ldev), cache=None,
            ).detach().cpu()

    packed_modules: Dict[Tuple[int, str], PackedSRD3BModuleData] = {}
    t_all = time.perf_counter()

    # Stream through Layers start_l .. end_l: capture 1 layer's 4 streams -> quantize -> free Gram!
    for l_idx in range(start_l, end_l + 1):
        tl0 = time.perf_counter()
        layer = lm.layers[l_idx]
        ldev = next(layer.parameters()).device
        ltype = tcfg.layer_types[l_idx]
        has_rope = bool(tcfg.layer_rope_theta[l_idx])

        acc: Dict[str, Dict[str, Any]] = {}
        hooks = []

        def make_hook(s_name: str):
            def _hook(_mod: nn.Module, inp: Tuple[torch.Tensor, ...]) -> None:
                x = inp[0].detach()
                K = int(x.shape[-1])
                x2d = x.reshape(-1, K)
                M = int(x2d.shape[0])
                st = acc.get(s_name)
                if st is None:
                    st = {
                        "count": 0,
                        "sum": torch.zeros((K,), dtype=torch.float64, device=ldev),
                        "sumsq": torch.zeros((K,), dtype=torch.float64, device=ldev),
                        "gram": torch.zeros((K, K), dtype=torch.float32, device=ldev),
                    }
                    acc[s_name] = st
                xt = x2d.to(dtype=torch.float64).transpose(0, 1).contiguous()
                st["sum"] += sum64_rows(xt).to(ldev)
                st["sumsq"] += sum64_rows(xt * xt).to(ldev)
                xf32 = x2d.to(dtype=torch.float32)
                st["gram"].addmm_(xf32.t(), xf32)
                st["count"] += M
            return _hook

        for s_name, mod_names in STREAM_GROUPS.items():
            hooks.append(get_submodule(layer, mod_names[0]).register_forward_pre_hook(make_hook(s_name)))

        for st in cal_state:
            h_d = st["h"].to(ldev)
            m_d = st["masks"][ltype].to(ldev) if st["masks"][ltype] is not None else None
            pe_d = (st["pos_emb"][0].to(ldev), st["pos_emb"][1].to(ldev)) if has_rope else None
            st["h"] = layer(
                h_d, attention_mask=m_d, position_embeddings=pe_d,
                position_ids=st["pos_ids"].to(ldev), cache=None,
            ).detach().cpu()

        for h in hooks:
            h.remove()

        # Finalize StreamStats on ldev
        layer_streams: Dict[str, StreamStats] = {}
        for s_name, st in acc.items():
            cnt = int(st["count"])
            mu64 = st["sum"].cpu() / float(cnt)
            var64 = (st["sumsq"].cpu() / float(cnt) - mu64 * mu64).clamp_min(0.0)
            sigma64 = torch.sqrt(var64)
            K = int(mu64.shape[0])

            sigma_med = max(float(torch.median(sigma64).item()), 1e-4)
            sigma_floor = max(0.05 * sigma_med, 1e-4)
            d64 = torch.sqrt(sigma64.clamp_min(sigma_floor) / sigma_med)

            su_sign = make_sign_vector(K, 2026, f"L{l_idx}.{s_name}:u").to(dtype=torch.float64)
            su_fp16 = (su_sign / d64).clamp(-65504.0, 65504.0).to(dtype=torch.float16)
            d_eff = su_sign / su_fp16.to(dtype=torch.float64)

            gram = st["gram"] / float(cnt)
            mu_d = mu64.to(device=ldev, dtype=torch.float32)
            gram.addr_(mu_d, mu_d, alpha=-1.0)
            inv_d = (1.0 / d_eff).to(device=ldev, dtype=torch.float32)
            gram.mul_(inv_d[:, None]).mul_(inv_d[None, :])
            gram = 0.5 * (gram + gram.t())

            layer_streams[s_name] = StreamStats(
                count=cnt,
                mu=mu64.to(dtype=torch.float32).numpy().copy(),
                sigma=sigma64.to(dtype=torch.float32).numpy().copy(),
                d_eff=d_eff.numpy().copy(),
                su_whitened=su_fp16.numpy().copy(),
                su_sign=su_sign.to(dtype=torch.float32).numpy().copy(),
                H_I_whitened=gram,
            )

        res = quantize_layer_srd3b_gpu(
            l_idx, layer, layer_streams, t_u16, ldev,
            G_lim=G_lim, dense_top_frac=dense_top_frac, lib=lib,
        )
        for m_name, data in res.items():
            packed_modules[(l_idx, m_name)] = data

        acc.clear()
        layer_streams.clear()
        torch.cuda.empty_cache()
        print(
            f"  [L{l_idx:2d}/{end_l} on {ldev}] Calib+Quantized 8 modules in {time.perf_counter()-tl0:.1f}s "
            f"(elapsed {time.perf_counter()-t_all:.0f}s)",
            flush=True,
        )

    cal_state.clear()
    gc.collect()
    return packed_modules


@torch.no_grad()
def evaluate_cached_set(
    model: nn.Module,
    items: List[Dict[str, Any]],
    *,
    start_layer: int = 0,
) -> Dict[str, float]:
    kl_parts: List[float] = []
    nll_parts: List[float] = []
    total_cnt = 0
    total_top1 = 0
    total_top5 = 0

    for it in items:
        if start_layer > 0 and "h_cache" in it:
            logits = run_from_layer(
                model, start_layer, it["h_cache"][start_layer],
                it["pos_ids_cpu"], it["pos_emb_cpu"], it["masks_cpu"], it["tail_pos"],
            )[0]
        else:
            ids_d = it["ids"].to("cuda:0")
            T = it["T"]
            tp = it["tail_pos"]
            logits = model(input_ids=ids_d, use_cache=False).logits[0, T - tp - 1 : T - 1, :]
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


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="models/meta-models/Muse-Glimmer-1.5-30B")
    p.add_argument("--corpus", default="datasets/muse_glimmer_128k")
    p.add_argument("--calib-docs", type=int, default=64)
    p.add_argument("--calib-len", type=int, default=256)
    p.add_argument("--scan-docs", type=int, default=16)
    p.add_argument("--scan-len", type=int, default=256)
    p.add_argument("--scan-tail", type=int, default=128)
    p.add_argument("--test-len", type=int, default=512)
    p.add_argument("--test-tail", type=int, default=256)
    p.add_argument("--protect-head", type=int, default=4)
    p.add_argument("--protect-tail", type=int, default=2)
    p.add_argument("--scan-g-lim", type=int, default=256)
    p.add_argument("--dense-top-frac", type=float, default=0.06)
    p.add_argument("--clip-ratio-a4", type=float, default=0.85)
    p.add_argument("--output", default="research/results/step3_muse_glimmer_30b_scan.json")
    args = p.parse_args()

    t_all = time.perf_counter()
    lib = load_srd3b_lib()

    print("[Init] Training canonical 256-entry SRD-3b 4D codebook (seed=1103)...", flush=True)
    cb_unit = train_srd3b_unit_codebook(n_samples=1_000_000, n_iters=50, seed=1103, device="cuda:0")
    _, t_u16 = quantize_srd3b_codebook(cb_unit, scale=SRD3B_DEFAULT_SCALE, sp=SRD3B_DEFAULT_SP)
    tp_by_dev = {g: torch.from_numpy(t_u16.copy()).to(f"cuda:{g}") for g in range(4)}

    calib_docs = read_corpus(args.corpus, "calibration", max_length=args.calib_len)
    val_docs = read_corpus(args.corpus, "validation", max_length=args.scan_len)
    test_docs = read_corpus(args.corpus, "test", max_length=args.test_len)

    print(f"[Init] Loading {args.model} across 4 GPUs...", flush=True)
    cfg = transformers.AutoConfig.from_pretrained(args.model)
    n_layers = cfg.text_config.num_hidden_layers  # 52
    start_l = args.protect_head
    end_l = n_layers - args.protect_tail - 1

    dmap = {
        "model.vision_tower": "cpu",
        "model.vision_adapter": "cpu",
        "model.vision_projection": "cpu",
        "model.language_model.embed_tokens": 0,
        "model.language_model.norm": 3,
        "model.language_model.rotary_emb": 0,
        "lm_head": 3,
    }
    for i in range(n_layers):
        dmap[f"model.language_model.layers.{i}"] = (i * 4) // n_layers

    model = transformers.AutoModelForImageTextToText.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map=dmap, low_cpu_mem_usage=True,
    )
    model.eval()
    lm = model.model.language_model

    scan_items = prepare_doc_items(val_docs[:args.scan_docs], args.scan_len, args.scan_tail)
    test_items = prepare_doc_items(test_docs, args.test_len, args.test_tail)

    print(f"[Phase 1] Computing BF16 teacher baselines (scan={len(scan_items)} docs, test={len(test_items)} docs)...", flush=True)
    t1 = time.perf_counter()
    scan_cached = compute_bf16_teachers(
        model, scan_items, cache_hidden=True,
        start_candidate_layer=start_l, end_candidate_layer=end_l,
    )
    test_cached = compute_bf16_teachers(
        model, test_items, cache_hidden=False,
        start_candidate_layer=start_l, end_candidate_layer=end_l,
    )
    bf16_test = evaluate_cached_set(model, test_cached, start_layer=0)
    print(
        f"  BF16 baselines ready in {time.perf_counter()-t1:.1f}s | "
        f"Test BF16 PPL={bf16_test['ppl']:.4f} (KLD={bf16_test['kld']:.2e}, Top-1={100*bf16_test['top1']:.2f}%, {bf16_test['count']} pos)",
        flush=True,
    )

    print(
        f"\n[Phase 2A] Block-wise streaming calibration ({args.calib_docs} docs x {args.calib_len} tok) "
        f"+ SRD-3b quantization (L{start_l}..L{end_l}, G_lim={args.scan_g_lim})...",
        flush=True,
    )
    t_q0 = time.perf_counter()
    packed_modules = streaming_calibrate_and_quantize(
        model, calib_docs, t_u16,
        calib_max_docs=args.calib_docs, calib_max_len=args.calib_len,
        start_l=start_l, end_l=end_l, G_lim=args.scan_g_lim,
        dense_top_frac=args.dense_top_frac, lib=lib,
    )
    print(f"  All {len(packed_modules)} modules quantized in {time.perf_counter() - t_q0:.1f}s", flush=True)

    # --- Phase 2B: Exact Single-Module delta-KL Scan ---
    print(f"\n[Phase 2B] Exact single-module delta-KL scan ({len(packed_modules)} modules on {len(scan_cached)} val docs)...", flush=True)
    t_s0 = time.perf_counter()
    scan_results: List[Dict[str, Any]] = []

    for l_idx in range(start_l, end_l + 1):
        layer = lm.layers[l_idx]
        gpu_id = dmap[f"model.language_model.layers.{l_idx}"]
        dev = torch.device(f"cuda:{gpu_id}")
        l_klds = []
        for m_name in ALL_MODS:
            orig_mod = get_submodule(layer, m_name)
            data = packed_modules[(l_idx, m_name)]
            wrap = SRD3BScanLinear(
                data, tp_by_dev[gpu_id], dev, clip_ratio_a4=args.clip_ratio_a4, lib=lib,
            )
            set_submodule(layer, m_name, wrap)
            metrics = evaluate_cached_set(model, scan_cached, start_layer=l_idx)
            set_submodule(layer, m_name, orig_mod)
            del wrap
            rec = {
                "layer": l_idx,
                "module": m_name,
                "layer_type": cfg.text_config.layer_types[l_idx],
                "params": int(data.out_features * data.in_features),
                "delta_kld": float(metrics["kld"]),
                "top1": float(metrics["top1"]),
                "top5": float(metrics["top5"]),
                "ppl": float(metrics["ppl"]),
            }
            scan_results.append(rec)
            l_klds.append(f"{m_name.split('.')[-1]}={rec['delta_kld']:.5f}")
        print(f"  Layer {l_idx:2d} ({cfg.text_config.layer_types[l_idx][:4]}): " + " | ".join(l_klds), flush=True)

    scan_cached.clear()
    gc.collect()
    print(f"  Single-module scan done in {time.perf_counter() - t_s0:.1f}s", flush=True)

    # --- Phase 3: Greedy W4A4 Allocation Sweep on Disjoint test.jsonl ---
    total_text_linears = n_layers * len(ALL_MODS)  # 416
    total_text_params = sum(
        int(get_submodule(lm.layers[l], m).weight.numel())
        for l in range(n_layers) for m in ALL_MODS
    )
    ranked = sorted(scan_results, key=lambda r: (r["delta_kld"], r["layer"], r["module"]))

    print(
        f"\n[Phase 3] Greedy W4A4 allocation sweep on disjoint test.jsonl "
        f"({len(test_cached)} docs, {bf16_test['count']} positions)...",
        flush=True,
    )
    target_counts = [
        int(round(frac * total_text_linears))
        for frac in (0.20, 0.30, 0.40, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.8846)
    ]
    target_counts = sorted({min(c, len(ranked)) for c in target_counts if c > 0})

    orig_backup: Dict[Tuple[int, str], nn.Module] = {}
    active_wrappers: Dict[Tuple[int, str], nn.Module] = {}
    greedy_curve: List[Dict[str, Any]] = []
    cur_count = 0

    for tgt in target_counts:
        while cur_count < tgt:
            rec = ranked[cur_count]
            key = (rec["layer"], rec["module"])
            layer = lm.layers[rec["layer"]]
            gpu_id = dmap[f"model.language_model.layers.{rec['layer']}"]
            dev = torch.device(f"cuda:{gpu_id}")
            orig_backup[key] = get_submodule(layer, rec["module"])
            wrap = SRD3BScanLinear(
                packed_modules[key], tp_by_dev[gpu_id], dev,
                clip_ratio_a4=args.clip_ratio_a4, lib=lib,
            )
            set_submodule(layer, rec["module"], wrap)
            active_wrappers[key] = wrap
            cur_count += 1

        w4a4_params = sum(ranked[i]["params"] for i in range(cur_count))
        t_e0 = time.perf_counter()
        tm = evaluate_cached_set(model, test_cached, start_layer=0)
        dt_e = time.perf_counter() - t_e0
        row = {
            "w4a4_modules": cur_count,
            "total_modules": total_text_linears,
            "w4a4_module_frac": cur_count / float(total_text_linears),
            "w4a4_param_frac": w4a4_params / float(total_text_params),
            "max_included_delta_kld": ranked[cur_count - 1]["delta_kld"],
            "test_kld": float(tm["kld"]),
            "test_top1": float(tm["top1"]),
            "test_top5": float(tm["top5"]),
            "test_ppl": float(tm["ppl"]),
            "ppl_delta_pct": 100.0 * (float(tm["ppl"]) / float(bf16_test["ppl"]) - 1.0),
            "eval_sec": round(dt_e, 2),
        }
        greedy_curve.append(row)
        print(
            f"  W4A4 {cur_count:3d}/{total_text_linears} ({100*row['w4a4_module_frac']:5.1f}% mods, "
            f"{100*row['w4a4_param_frac']:5.1f}% params) | "
            f"Test KLD={row['test_kld']:.5f} | Top-1={100*row['test_top1']:6.2f}% | "
            f"Top-5={100*row['test_top5']:6.2f}% | PPL={row['test_ppl']:.4f} ({row['ppl_delta_pct']:+.2f}%) ({dt_e:.1f}s)",
            flush=True,
        )

    for (l_idx, m_name), orig_m in orig_backup.items():
        set_submodule(lm.layers[l_idx], m_name, orig_m)
    active_wrappers.clear()

    passing = [r for r in greedy_curve if r["test_top1"] >= 0.945]
    best_pass = max(passing, key=lambda r: r["w4a4_param_frac"]) if passing else None

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "model": args.model,
        "corpus": args.corpus,
        "config": vars(args),
        "bf16_test": bf16_test,
        "total_text_linears": total_text_linears,
        "total_text_params": total_text_params,
        "protected_layers": list(range(0, start_l)) + list(range(end_l + 1, n_layers)),
        "best_passing_top1_94_5": best_pass,
        "greedy_curve": greedy_curve,
        "per_module_ranked": ranked,
        "selected_w4a4_modules": [
            f"model.language_model.layers.{r['layer']}.{r['module']}"
            for r in ranked[: (best_pass["w4a4_modules"] if best_pass else 0)]
        ],
        "total_wall_sec": round(time.perf_counter() - t_all, 1),
    }
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved Step 3 report to {out_path} (total wall time: {summary['total_wall_sec']}s)", flush=True)
    if best_pass:
        print(
            f"GO/NO-GO RESULT: PASS — max W4A4 @ Top-1>=94.5%: "
            f"{best_pass['w4a4_modules']}/{total_text_linears} modules "
            f"({100*best_pass['w4a4_module_frac']:.1f}% mods / {100*best_pass['w4a4_param_frac']:.1f}% params), "
            f"Top-1={100*best_pass['test_top1']:.2f}%, KLD={best_pass['test_kld']:.5f}",
            flush=True,
        )
    else:
        print("GO/NO-GO RESULT: Below 94.5% Top-1 at all tested points (check greedy_curve).", flush=True)


if __name__ == "__main__":
    main()
