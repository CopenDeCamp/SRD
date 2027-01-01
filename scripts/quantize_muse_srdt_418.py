#!/usr/bin/env python3
"""Full 52-Layer Muse-Glimmer-1.5-30B SRD-Trellis (4.18 bpw Dynamic Allocation)
PTQ + Resumable Packed Checkpoint + Real A8 Full-Vocab E2E Eval + Lightweight 4-GPU 1F1B QAD.

Pipeline:
  Phase 1 (Resumable per layer, 4-GPU parallel):
    - Collect real 16x1024 multi-domain Hessians + whitening (mu, sqrt(sigma)) + H128/H32 rotation
    - Single-pass 3-Band 32-col Block-LDLQ quantization using exact plan from srdt_plan_4.18bpw.json
      (only quantizes each row under its assigned band: Dense INT8 / srdt5b-A / srdt4b / srdt3b!)
    - Persists real hardware-ready Word-Major packed payloads + scales + metadata per layer atomically
  Phase 2:
    - Real A8 (FWHT128 -> pure peak/127.0f) Full-Vocab E2E Eval on test & val16k (exact FP64 sum64)
  Phase 3 (Lightweight 4-GPU 1F1B QAD, payloads 100% FROZEN, resumable every 8 steps):
    - Fine-tunes zero-overhead params (su_delta, sv_delta, mean_bias, Norms) on cached 2.1M-tok BF16 teachers
    - Eval every 16 steps + saves best QAD state + final Real A8 Full-Vocab E2E metrics
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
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
from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask

ROOT = Path("/home/zen/work/SRD")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from srdt.codec import DITHER_BIAS
from srdt.ldlq import block_ldl
from srdt.numeric import sum64, sum64_rows
from srdt.pipeline_qad import chunked_lm_head_kl_backward, run_1f1b_pipeline_step
from srdt.rotation import (
    apply_hadamard_2pass_right_f64,
    apply_hadamard_left_f64,
    apply_hadamard_right_f64,
    make_sign_vector,
    rotate_hessian,
    rotate_hessian_2pass,
    sylvester_hadamard,
)
from srdt.trellis import (
    SRDTCodecContext,
    build_srdt_context,
    load_srdt_lib,
    pack_dense_int8_wm,
)
from step3_muse_glimmer_scan import STREAM_GROUPS, get_submodule, logsoftmax64_rows, set_submodule
from pass1_muse_glimmer_hybrid import build_qad_1f1b_stages
from pass2_ste_50pct_raw_i4 import (
    DEFAULT_OUT_DIR as PASS2_BASE_DIR,
    MODEL_PATH,
    apply_muse_lm_head,
    evaluate_cached_set_multigpu,
)

DEFAULT_PLAN_PATH = ROOT / "research/results/srdt_muse_30b_scan/srdt_plan_4.18bpw.json"
DEFAULT_OUT_DIR = ROOT / "research/results/srdt_muse_30b_418bpw"
DEFAULT_TEACHER_SHARDS = ROOT / "research/results/pass1_muse_glimmer_30b/teacher_shards"
CB4_UNIT_PATH = ROOT / "research/results/pass1_muse_glimmer_30b/srd4b_unit_cb_seed1103.npy"

ALL_STREAM_MODS: List[Tuple[str, str]] = [
    ("attn_in", "self_attn.q_proj"),
    ("attn_in", "self_attn.k_proj"),
    ("attn_in", "self_attn.v_proj"),
    ("attn_in", "self_attn.gate_proj"),
    ("attn_out", "self_attn.o_proj"),
    ("mlp_in", "mlp.gate_proj"),
    ("mlp_in", "mlp.up_proj"),
    ("mlp_out", "mlp.down_proj"),
]


def atomic_torch_save(obj: Any, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def align_3band_counts(shard_n: int, dense_frac: float, mid_frac: float, align: int = 32) -> Tuple[int, int, int]:
    """Compute exact align-rounded (n_dense, n_mid, n_base) per shard summing to shard_n."""
    def _al(cnt_f: float, cap: int) -> int:
        if cnt_f <= 0.0:
            return 0
        v = int(round(cnt_f / float(align))) * align
        if v == 0:
            v = align
        return min(cap, v)

    nd = _al(shard_n * dense_frac, shard_n)
    rem = shard_n - nd
    nm = min(rem, _al(shard_n * mid_frac, rem))
    nb = shard_n - nd - nm
    return nd, nm, nb


@torch.no_grad()
def quantize_3band_module_ldlq(
    W_rot: torch.Tensor,          # [N, K] FP32 (already row-permuted per shard, descending sensitivity)
    L_d: torch.Tensor,            # [K, K] FP32 lower-tri 32-col LDL factor
    family: str,                  # "dense", "4b", or "3b"
    dense_frac: float,
    mid_frac: float,
    dense_shards: int,
    ctx_map: Dict[int, SRDTCodecContext],  # {3: ctx3, 4: ctx4, 5: ctx5} on target worker GPU
    lib: Any,
    stream: torch.cuda.Stream,
) -> Dict[str, Any]:
    """Single-pass 3-Band 32-col Block-LDLQ quantization on worker GPU.

    Only quantizes each row under its assigned band (zero wasted work!) and returns:
      - ``w_hat_i8`` [N, K] INT8 (exact reconstructed rotated integer weights; zero BF16 mantissa loss & 2x less VRAM!)
      - ``row_scales`` [N] FP16
      - ``payload_wm`` packed Word-Major bitstreams per band (CPU tensors)
      - ``band_counts_per_shard`` (nd_s, nm_s, nb_s)
      - ``eff_bpw`` exact aligned bitrate
    """
    dev = ctx_map[4].device
    N, K = int(W_rot.shape[0]), int(W_rot.shape[1])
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

    bpw_mid = float(mid_mode)
    bpw_base = float(base_mode)
    eff_bpw = (8.0 * nd_s + bpw_mid * nm_s + bpw_base * nb_s) / float(shard_n)

    # Build contiguous band row indices across shards (each a multiple of 32!)
    den_rows, mid_rows, base_rows = [], [], []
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

    with torch.cuda.device(dev):
        with torch.cuda.stream(stream):
            W_loc = W_rot.to(dev, dtype=torch.float32)
            L_loc = L_d.to(dev, dtype=torch.float32)
            w_rms = torch.sqrt(sum64_rows(W_loc.to(torch.float64) ** 2) / float(K)).to(dev, torch.float32).clamp_min(1e-8)

            row_scales = torch.empty((N,), dtype=torch.float32, device=dev)
            if n_den_tot > 0:
                den_idx = torch.tensor(den_rows, dtype=torch.long, device=dev)
                s_den = (W_loc.index_select(0, den_idx).abs().amax(dim=1) / 127.0).clamp_min(1e-7).to(torch.float16).to(torch.float32)
                row_scales.index_copy_(0, den_idx, s_den)
            else:
                den_idx = None
                s_den = None

            if n_mid_tot > 0:
                mid_idx = torch.tensor(mid_rows, dtype=torch.long, device=dev)
                s_mid = (w_rms.index_select(0, mid_idx) * ctx_map[mid_mode].base_scale).clamp_min(1e-7).to(torch.float16).to(torch.float32)
                row_scales.index_copy_(0, mid_idx, s_mid)
            else:
                mid_idx = None
                s_mid = None

            if n_base_tot > 0:
                base_idx = torch.tensor(base_rows, dtype=torch.long, device=dev)
                s_base = (w_rms.index_select(0, base_idx) * ctx_map[base_mode].base_scale).clamp_min(1e-7).to(torch.float16).to(torch.float32)
                row_scales.index_copy_(0, base_idx, s_base)
            else:
                base_idx = None
                s_base = None

            W_hat_i8 = torch.empty((N, K), dtype=torch.int8, device=dev)
            E_raw = torch.zeros_like(W_loc)

            # Asymmetric DP buffers: 3b/4b keep 16b-Moore (B_cap=128, bp=4096); 5b uses 24b-Mealy (B_cap=32, bp=65536)
            B_cap_4b = 128
            B_cap_5b = 32
            need_4b = (n_mid_tot > 0 and mid_mode in (3, 4)) or (n_base_tot > 0 and base_mode in (3, 4))
            need_5b = (n_mid_tot > 0 and mid_mode == 5) or (n_base_tot > 0 and base_mode == 5)
            max_b_cap = B_cap_4b if need_4b else (B_cap_5b if need_5b else 1)
            cost0 = torch.empty((max_b_cap, 65536), dtype=torch.int32, device=dev)
            cost1 = torch.empty((max_b_cap, 65536), dtype=torch.int32, device=dev)
            bp_all_4b = torch.empty((256, B_cap_4b, 4096), dtype=torch.uint8, device=dev) if need_4b else None
            bp_all_5b = torch.empty((256, B_cap_5b, 65536), dtype=torch.uint8, device=dev) if need_5b else None

            den_i8_all = torch.empty((n_den_tot, K), dtype=torch.int8, device=dev) if n_den_tot > 0 else None

            def _alloc_pack(mode: int, n_rows: int):
                if n_rows == 0:
                    return None, None, None
                n_rg = n_rows // 32
                out_i8 = torch.empty((n_rg, 256), dtype=torch.int32, device=dev)
                if mode == 3:
                    p0 = torch.empty((n_rg, 32), dtype=torch.int32, device=dev)
                    p1 = torch.empty((n_rg, 32, 2), dtype=torch.int32, device=dev)
                    chunks = {"s3_st": [None] * K32, "s3_pv": [None] * K32}
                elif mode == 4:
                    p0 = torch.empty((n_rg, 32, 4), dtype=torch.int32, device=dev)
                    p1 = None
                    chunks = {"s4_u4": [None] * K32}
                else:
                    p0 = torch.empty((n_rg, 32, 2), dtype=torch.int32, device=dev)
                    p1 = torch.empty((n_rg, 32, 3), dtype=torch.int32, device=dev)
                    chunks = {"s5_st2": [None] * K32, "s5_m0": [None] * K32, "s5_m12": [None] * K32}
                return out_i8, (p0, p1), chunks

            mid_out_i8, mid_pt, mid_chunks = _alloc_pack(mid_mode, n_mid_tot)
            base_out_i8, base_pt, base_chunks = _alloc_pack(base_mode, n_base_tot)
            st_ptr = int(stream.cuda_stream)

            def _encode_band(blk_sub: torch.Tensor, sc_sub: torch.Tensor, mode: int, out_i8, pt, chunks, bj: int) -> torch.Tensor:
                ctx = ctx_map[mode]
                n_r = int(blk_sub.shape[0])
                n_rg = n_r // 32
                x_q1 = (torch.round(2.0 * (blk_sub / sc_sub.unsqueeze(1))).to(torch.int32) + 2 * DITHER_BIAS).view(n_rg, 256, 4).contiguous()
                p0, p1 = pt
                b_cap = B_cap_5b if mode == 5 else B_cap_4b
                bp_buf = bp_all_5b if mode == 5 else bp_all_4b
                assert bp_buf is not None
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
                return out_i8.view(torch.int8).view(n_r, 32)

            for bj in range(K32 - 1, -1, -1):
                c0, c1 = bj * 32, (bj + 1) * 32
                blk = W_loc[:, c0:c1] + E_raw[:, c1:] @ L_loc[c1:, c0:c1] if bj < K32 - 1 else W_loc[:, c0:c1]
                q_blk = torch.empty_like(blk)
                q_i8_blk = torch.empty((N, 32), dtype=torch.int8, device=dev)

                if den_idx is not None:
                    q_i8_d = torch.round(blk.index_select(0, den_idx) / s_den.unsqueeze(1)).clamp(-127.0, 127.0)
                    q_i8_d_i8 = q_i8_d.to(torch.int8)
                    den_i8_all[:, c0:c1] = q_i8_d_i8
                    q_i8_blk.index_copy_(0, den_idx, q_i8_d_i8)
                    q_blk.index_copy_(0, den_idx, q_i8_d * s_den.unsqueeze(1))

                if mid_idx is not None:
                    q_m_i8 = _encode_band(blk.index_select(0, mid_idx), s_mid, mid_mode, mid_out_i8, mid_pt, mid_chunks, bj)
                    q_i8_blk.index_copy_(0, mid_idx, q_m_i8)
                    q_blk.index_copy_(0, mid_idx, q_m_i8.float() * s_mid.unsqueeze(1))

                if base_idx is not None:
                    q_b_i8 = _encode_band(blk.index_select(0, base_idx), s_base, base_mode, base_out_i8, base_pt, base_chunks, bj)
                    q_i8_blk.index_copy_(0, base_idx, q_b_i8)
                    q_blk.index_copy_(0, base_idx, q_b_i8.float() * s_base.unsqueeze(1))

                W_hat_i8[:, c0:c1] = q_i8_blk
                E_raw[:, c0:c1] = W_loc[:, c0:c1] - q_blk

            payload_wm: Dict[str, torch.Tensor] = {}
            if den_i8_all is not None:
                d_pack = pack_dense_int8_wm(den_i8_all)
                payload_wm["den_lo"] = d_pack["den_lo"].cpu()
                payload_wm["den_hi"] = d_pack["den_hi"].cpu()
            if mid_chunks is not None:
                for k, v in mid_chunks.items():
                    payload_wm[k] = torch.stack(v, dim=0).contiguous()
            if base_chunks is not None:
                for k, v in base_chunks.items():
                    payload_wm[k] = torch.stack(v, dim=0).contiguous()

            w_hat_i8_cpu = W_hat_i8.cpu()
            row_scales_fp16 = row_scales.to(torch.float16).cpu()

        stream.synchronize()
        del W_loc, L_loc, W_hat_i8, E_raw, cost0, cost1, bp_all_4b, bp_all_5b, den_i8_all
        torch.cuda.empty_cache()

    return {
        "w_hat_i8": w_hat_i8_cpu,
        "row_scales": row_scales_fp16,
        "payload_wm": payload_wm,
        "band_counts_per_shard": (nd_s, nm_s, nb_s),
        "band_sizes": (n_den_tot, n_mid_tot, n_base_tot),
        "family": family,
        "eff_bpw": eff_bpw,
    }


class SRDTFrozenQADLinear(nn.Module):
    """Exact rotated-A8 SRD-Trellis Linear with zero-overhead learnable QAD parameters.

    Frozen:
      - ``W_rot_i8`` [N, K] INT8 (exact integer reconstructed SRD-Trellis weights; 1 byte/weight,
        lossless when cast to BF16 since [-127, 127] is bit-exact in BF16!)
    Learnable (zero inference overhead: fold into row_scales / su_fp16 / sv / mean_bias at export):
      - ``row_scale_delta`` [N] (pre-H32 per-row weight scale micro-adjustment)
      - ``su_delta`` [K] (input whitening micro-adjustment)
      - ``sv_delta`` [N] (post-H32 output per-row scale micro-adjustment)
      - ``mean_bias`` [N] (output bias compensation)
    At Step 0 (all deltas = 0), forward is bit-for-bit identical to hardware INT8xINT8 PTQ Real A8!
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        w_rot_i8: torch.Tensor,
        row_scales: torch.Tensor,
        mu: torch.Tensor,
        su_whitened: torch.Tensor,
        sv: torch.Tensor,
        mean_bias: torch.Tensor,
        inv_row_perm: torch.Tensor,
        H128: torch.Tensor,
        H32: torch.Tensor,
        device: torch.device,
        use_whitening: bool = True,
        two_pass_h128: bool = False,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.dev = device
        self.H128 = H128
        self.H32 = H32
        self.use_whitening = bool(use_whitening)
        self.two_pass_h128 = bool(two_pass_h128)

        self.register_buffer("W_rot_i8", w_rot_i8.to(device=device, dtype=torch.int8).contiguous())
        self.register_buffer("row_scales_base", row_scales.to(device=device, dtype=torch.float32))
        self.register_buffer("mu", mu.to(device=device, dtype=torch.float32))
        self.register_buffer("su_base", su_whitened.to(device=device, dtype=torch.float32))
        self.register_buffer("sv_base", sv.to(device=device, dtype=torch.float32))
        self.register_buffer("inv_row_perm", inv_row_perm.to(device=device, dtype=torch.long))

        self.row_scale_delta = nn.Parameter(torch.zeros((out_features,), dtype=torch.float32, device=device))
        self.su_delta = nn.Parameter(torch.zeros((in_features,), dtype=torch.float32, device=device))
        self.sv_delta = nn.Parameter(torch.zeros((out_features,), dtype=torch.float32, device=device))
        self.mean_bias = nn.Parameter(mean_bias.to(device=device, dtype=torch.float32).clone())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        orig_shape = x.shape
        K, N = self.in_features, self.out_features
        x2d = x.reshape(-1, K).to(device=self.dev, dtype=torch.float32)
        M = int(x2d.shape[0])
        if M == 0:
            return torch.empty((*orig_shape[:-1], N), dtype=orig_dtype, device=x.device)

        if self.use_whitening:
            su = self.su_base * (1.0 + self.su_delta)
            x_w = (x2d - self.mu.unsqueeze(0)) * su.unsqueeze(0)
        else:
            x_w = x2d * self.su_base.unsqueeze(0)
        x_rot = F.linear(x_w.reshape(M, K // 128, 128), self.H128).reshape(M, K)
        if self.two_pass_h128:
            B = K // 128
            x_t = x_rot.reshape(M, B, 128).transpose(1, 2).contiguous().reshape(M, B, 128)
            x_t_fp16 = x_t.clamp(-65504.0, 65504.0).to(dtype=torch.float16).to(dtype=torch.float32)
            if torch.is_grad_enabled():
                x_t = x_t + (x_t_fp16 - x_t).detach()
            else:
                x_t = x_t_fp16
            x_rot = F.linear(x_t, self.H128).reshape(M, K)

        # Hardware-exact PerToken A8 (single FP32 peak/127.0f scale per token across full K).
        # Uses R9700 INT8xINT8 -> INT32 WMMA (torch._int_mm) so forward is 0-ULP identical to srd_trellis.hip & shelf!
        s8 = x_rot.detach().abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 127.0
        u = x_rot / s8
        q_a = torch.round(torch.clamp(u, -127.0, 127.0))
        if M > 16:
            y_exact = torch._int_mm(q_a.to(torch.int8), self.W_rot_i8.t()).to(dtype=torch.float32)
        else:
            y_exact = F.linear(q_a, self.W_rot_i8.to(dtype=torch.float32))
        if torch.is_grad_enabled():
            y_ste = F.linear(u.to(dtype=torch.bfloat16), self.W_rot_i8.to(dtype=torch.bfloat16)).to(dtype=torch.float32)
            y_int = (y_ste + (y_exact - y_ste).detach()) * s8
        else:
            y_int = y_exact * s8
        rscale = self.row_scales_base * (1.0 + self.row_scale_delta)
        y_rot = y_int * rscale.unsqueeze(0)

        sv = self.sv_base * (1.0 + self.sv_delta)
        y_unrot = F.linear(y_rot.reshape(M, N // 32, 32), self.H32).reshape(M, N) * sv.unsqueeze(0)
        out = y_unrot.index_select(1, self.inv_row_perm)
        if self.use_whitening:
            out = out + self.mean_bias.unsqueeze(0)
        return out.reshape(*orig_shape[:-1], N).to(device=x.device, dtype=orig_dtype)


@torch.no_grad()
def evaluate_ood_teachers_multigpu(
    model: nn.Module,
    dmap: Dict[str, int],
    ood_doc: Dict[str, Any],
    *,
    compute_full_ppl: bool = True,
) -> Dict[str, Dict[str, float]]:
    """Exact ordered FP64 (sum64 / sum64_rows) Full-Vocab OOD evaluation on cached teachers."""
    lm = model.model.language_model
    tcfg = lm.config
    n_layers = int(tcfg.num_hidden_layers)
    n_gpus = min(4, torch.cuda.device_count())
    seq_len = int(ood_doc["seq_len"])
    tail_toks = int(ood_doc["tail_toks"])
    domains: Dict[str, List[Dict[str, Any]]] = ood_doc["domains"]

    dummy_ids = torch.zeros((1, seq_len), dtype=torch.long, device="cuda:0")
    dummy_emb = lm.embed_tokens(dummy_ids)
    pids = torch.arange(seq_len, device="cuda:0").unsqueeze(0)
    mkw = {"config": tcfg, "inputs_embeds": dummy_emb, "attention_mask": None, "cache": None, "position_ids": pids}
    masks_cpu = {
        "full_attention": create_causal_mask(**mkw),
        "sliding_attention": create_sliding_window_causal_mask(**mkw),
    }
    masks_cpu = {k: (v.detach().cpu() if v is not None else None) for k, v in masks_cpu.items()}
    pe = lm.rotary_emb(dummy_emb, pids)
    pe_cpu = (pe[0].detach().cpu(), pe[1].detach().cpu())
    pids_cpu = pids.detach().cpu()
    del dummy_ids, dummy_emb, pids, pe

    meta_by_dev = {}
    for g in range(n_gpus):
        dev = torch.device(f"cuda:{g}")
        meta_by_dev[g] = {
            "pos_ids": pids_cpu.to(dev),
            "pos_emb": (pe_cpu[0].to(dev), pe_cpu[1].to(dev)),
            "masks": {k: (v.to(dev) if v is not None else None) for k, v in masks_cpu.items()},
        }

    results: Dict[str, Dict[str, float]] = {}
    all_kl: List[float] = []
    all_nll_tail: List[float] = []
    all_nll_full: List[float] = []
    tot_tail = 0
    tot_full = 0
    tot_top1 = 0
    tot_top5 = 0
    tp0 = seq_len - 1 - tail_toks
    tp1 = seq_len - 1

    for dname, t_list in domains.items():
        kl_parts: List[float] = []
        nll_tail_parts: List[float] = []
        nll_full_parts: List[float] = []
        cnt_tail = 0
        cnt_full = 0
        hit1 = 0
        hit5 = 0

        for it in t_list:
            ids_cpu = it["ids"]
            seq = ids_cpu[0]
            h = lm.embed_tokens(ids_cpu.to("cuda:0"))
            cur_g = 0
            for li in range(n_layers):
                lg = int(dmap[f"model.language_model.layers.{li}"])
                if lg != cur_g:
                    h = h.to(f"cuda:{lg}")
                    cur_g = lg
                mg = meta_by_dev[lg]
                m_in = mg["masks"][tcfg.layer_types[li]]
                pe_in = mg["pos_emb"] if tcfg.layer_rope_theta[li] else None
                h = lm.layers[li](h, attention_mask=m_in, position_embeddings=pe_in, position_ids=mg["pos_ids"], cache=None)

            if compute_full_ppl:
                for p0 in range(4, seq_len - 1, 256):
                    p1 = min(seq_len - 1, p0 + 256)
                    logits_c = apply_muse_lm_head(model, h[:, p0:p1, :])[0]
                    lp_c = logsoftmax64_rows(logits_c)
                    tgts_c = seq[p0 + 1:p1 + 1].to(lp_c.device)
                    nll_c = -lp_c.gather(1, tgts_c[:, None]).squeeze(1)
                    nll_full_parts.append(sum64(nll_c))
                    cnt_full += int(tgts_c.numel())
                    del logits_c, lp_c, nll_c

            s_logits = apply_muse_lm_head(model, h[:, tp0:tp1, :])[0]
            s_lp = logsoftmax64_rows(s_logits)
            t_lp = logsoftmax64_rows(it["teacher_logits_f32"].to(s_lp.device))
            t_p = torch.exp(t_lp)

            kl_row = sum64_rows(t_p * (t_lp - s_lp))
            kl_parts.append(sum64(kl_row))

            tgts_t = it["targets_tail"].to(s_lp.device)
            nll_t = -s_lp.gather(1, tgts_t[:, None]).squeeze(1)
            nll_tail_parts.append(sum64(nll_t))

            t_top1 = it["teacher_top1"].to(s_lp.device)
            s_top5 = s_lp.topk(5, dim=-1).indices
            hit1 += int((s_top5[:, 0] == t_top1).sum().item())
            hit5 += int((s_top5 == t_top1[:, None]).any(dim=-1).sum().item())
            cnt_tail += int(tgts_t.numel())

            del h, s_logits, s_lp, t_lp, t_p, kl_row, nll_t, s_top5

        kld_d = sum64(torch.tensor(kl_parts, dtype=torch.float64)) / float(cnt_tail)
        nll_td = sum64(torch.tensor(nll_tail_parts, dtype=torch.float64)) / float(cnt_tail)
        rec_d: Dict[str, float] = {
            "count_tail": cnt_tail,
            "kld": kld_d,
            "top1": float(hit1) / float(cnt_tail),
            "top5": float(hit5) / float(cnt_tail),
            "ppl_tail": math.exp(nll_td),
        }
        if compute_full_ppl and cnt_full > 0:
            nll_fd = sum64(torch.tensor(nll_full_parts, dtype=torch.float64)) / float(cnt_full)
            rec_d["count_full"] = cnt_full
            rec_d["ppl_full"] = math.exp(nll_fd)
        results[dname] = rec_d
        all_kl.extend(kl_parts)
        all_nll_tail.extend(nll_tail_parts)
        all_nll_full.extend(nll_full_parts)
        tot_tail += cnt_tail
        tot_full += cnt_full
        tot_top1 += hit1
        tot_top5 += hit5

    ov_kld = sum64(torch.tensor(all_kl, dtype=torch.float64)) / float(tot_tail)
    ov_nll_t = sum64(torch.tensor(all_nll_tail, dtype=torch.float64)) / float(tot_tail)
    ov_rec: Dict[str, float] = {
        "count_tail": tot_tail,
        "kld": ov_kld,
        "top1": float(tot_top1) / float(tot_tail),
        "top5": float(tot_top5) / float(tot_tail),
        "ppl_tail": math.exp(ov_nll_t),
    }
    if compute_full_ppl and tot_full > 0:
        ov_nll_f = sum64(torch.tensor(all_nll_full, dtype=torch.float64)) / float(tot_full)
        ov_rec["count_full"] = tot_full
        ov_rec["ppl_full"] = math.exp(ov_nll_f)
    results["overall_4domain"] = ov_rec
    del meta_by_dev
    torch.cuda.empty_cache()
    return results


def run_self_test() -> None:
    """Fast 3-second sanity check: v3.1 3-band LDLQ quantization + PerToken A8 SRDTFrozenQADLinear parity & STE."""
    dev = torch.device("cuda:0")
    lib = load_srdt_lib()
    cb4_unit = np.load(CB4_UNIT_PATH)
    ctx_map = {
        3: build_srdt_context(3, dev, cb4_unit=cb4_unit, k_grid=2, kb=1),
        4: build_srdt_context(4, dev, cb4_unit=cb4_unit, k_grid=2, kb=1),
        5: build_srdt_context(5, dev, cb4_unit=cb4_unit, k_grid=2, kb=4),
    }
    N, K = 256, 256
    g = torch.Generator(device="cpu").manual_seed(42)
    W = torch.randn((N, K), generator=g, dtype=torch.float32).to(dev)
    H = torch.eye(K, device=dev, dtype=torch.float32)
    L_d, _ = block_ldl(H, block_size=32, damp=0.01, math_mode="fast_fp32")
    st = torch.cuda.Stream(device=dev)

    res_4b = None
    for fam, df, mf, ds in [("4b", 0.01, 0.20, 2), ("3b", 0.01, 0.15, 1), ("dense", 1.0, 0.0, 1)]:
        res = quantize_3band_module_ldlq(W, L_d, fam, df, mf, ds, ctx_map, lib, st)
        if fam == "4b":
            res_4b = res
        assert res["w_hat_i8"].shape == (N, K) and res["w_hat_i8"].dtype == torch.int8
        print(f"  [self-test] family={fam:<5s} shards={ds} bands={res['band_sizes']} eff_bpw={res['eff_bpw']:.3f} keys={list(res['payload_wm'].keys())}")

    assert res_4b is not None
    H128 = sylvester_hadamard(128).to(dev, torch.float32)
    H32 = sylvester_hadamard(32).to(dev, torch.float32)
    for use_w in (True, False):
        for tp2 in (False, True):
            mod = SRDTFrozenQADLinear(
                K, N, res_4b["w_hat_i8"], res_4b["row_scales"],
                mu=torch.zeros(K), su_whitened=torch.ones(K), sv=torch.ones(N),
                mean_bias=torch.zeros(N), inv_row_perm=torch.arange(N),
                H128=H128, H32=H32, device=dev, use_whitening=use_w, two_pass_h128=tp2,
            )
            x = torch.randn((2, 16, K), device=dev, dtype=torch.bfloat16, requires_grad=True)
            with torch.no_grad():
                y_eval_f32 = mod(x.detach().float())
                x2d = x.detach().reshape(-1, K).float()
                x_rot = F.linear(x2d.reshape(-1, K // 128, 128), H128).reshape(-1, K)
                if tp2:
                    x_t = x_rot.reshape(-1, K // 128, 128).transpose(1, 2).contiguous().reshape(-1, K // 128, 128)
                    x_t = x_t.clamp(-65504.0, 65504.0).to(torch.float16).to(torch.float32)
                    x_rot = F.linear(x_t, H128).reshape(-1, K)
                s8 = x_rot.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 127.0
                qa_i32 = torch.round(torch.clamp(x_rot / s8, -127.0, 127.0)).to(torch.int32)
                wi_i32 = res_4b["w_hat_i8"].to(dev, torch.int32)
                y_i32 = (qa_i32.double() @ wi_i32.double().t()).float() * s8 * res_4b["row_scales"].to(dev, torch.float32).unsqueeze(0)
                y_ref = F.linear(y_i32.reshape(-1, N // 32, 32), H32).reshape(2, 16, N)
                max_diff = (y_eval_f32 - y_ref).abs().max().item()
                assert max_diff < 1e-4, f"PerToken A8 hardware ref mismatch (tp2={tp2}): max_diff={max_diff}"
            y = mod(x)
            y.float().pow(2).mean().backward()
            assert mod.row_scale_delta.grad is not None and mod.sv_delta.grad is not None
            if use_w:
                assert mod.su_delta.grad is not None and mod.mean_bias.grad is not None
            else:
                assert mod.su_delta.grad is None and mod.mean_bias.grad is None
            assert x.grad is not None and torch.isfinite(x.grad).all()
    print("  [self-test] SRDTFrozenQADLinear PerToken A8 (1-pass & 2-pass H128) exact parity + STE backward PASSED!", flush=True)


def _stream_uses_2pass(stream_name: str, mode: str) -> bool:
    if mode == "all":
        return True
    if mode == "od":
        return stream_name in ("attn_out", "mlp_out")
    return False


def _mod_uses_2pass(mod_name: str, mode: str) -> bool:
    if mode == "all":
        return True
    if mode == "od":
        return ("o_proj" in mod_name) or ("down_proj" in mod_name)
    return False


def main() -> None:
    ap = argparse.ArgumentParser(description="Muse-Glimmer-1.5-30B Full 52L SRD-Trellis 4.18 bpw PTQ + Lightweight QAD")
    ap.add_argument("--plan-json", type=str, default=str(DEFAULT_PLAN_PATH))
    ap.add_argument("--out-dir", type=str, default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--reuse-layers-dir", type=str, default="", help="Optional previous layers/ dir for module-level incremental reuse")
    ap.add_argument("--corpus-path", type=str, default=str(ROOT / "datasets/pass2_mixed_1024/train_mixed_1024.u32"))
    ap.add_argument("--cal-offset", type=int, default=0, help="Starting sequence offset in calibration corpus")
    ap.add_argument("--cal-seqs", type=int, default=16, help="Number of 1024-tok calibration sequences (e.g. 512 = 524k tokens)")
    ap.add_argument("--cal-batch-size", type=int, default=4, help="Calibration forward mini-batch size (4 x 1024 = 4096 tok/batch)")
    ap.add_argument("--propagate-quant", action="store_true", help="Propagate quantized (Real A8) layer outputs to next layer (EXL3-style)")
    ap.add_argument("--no-whitening", action="store_true", help="Abolish A-side mean subtraction (mu/mean_bias) and sqrt(sigma) whitening (d_eff)")
    ap.add_argument(
        "--balance-mode",
        type=str,
        default="none",
        choices=("none", "weight_only", "floor_macaq", "selective_macaq", "legacy_whiten"),
        help="v3.1 OOD-safe channel balancing mode fused into su_fp16 (selective_macaq excludes o_proj & uses gentle [0.7,1.4] on attn_in)",
    )
    ap.add_argument("--sv-row-balance", action="store_true", help="Normalize intra-H32 32-row block RMS into sv (clip [0.25, 4.0])")
    ap.add_argument(
        "--two-pass-h128",
        type=str,
        default="none",
        choices=("none", "od", "all"),
        help="v3.2 orthogonal 2-pass H128 input transform scope (none, od=o_proj+down_proj, all)",
    )
    ap.add_argument("--kb-5b", type=int, default=16, choices=(4, 8, 16), help="Stratified Bucket DP width KB for 24b-Mealy srdt5b (4 for fast sweeps, 16 for final)")
    ap.add_argument("--eval-ood-teachers", type=str, default="", help="Optional cached OOD selection teachers .pt for Phase 2 & Phase 3 eval")
    ap.add_argument("--skip-legacy-eval", action="store_true", help="Skip legacy test/val16k eval (use --eval-ood-teachers only)")
    ap.add_argument("--teacher-shards", type=str, default=str(DEFAULT_TEACHER_SHARDS))
    ap.add_argument("--qad-steps", type=int, default=64, help="QAD optimizer steps (32 seqs x 1024 tok = 32K tok/step; 32 steps = 1M tok)")
    ap.add_argument("--qad-lr-scale", type=float, default=1.0, help="Multiplier on default QAD learning rates (e.g. 0.35 for low-KLD v3.2 PTQ)")
    ap.add_argument("--eval-every", type=int, default=16, help="Eval interval in QAD steps (4 steps = 128K tok)")
    ap.add_argument("--qad-early-stop", action="store_true", help="Stop QAD immediately if OOD selection KLD degrades (overfitting guard)")
    ap.add_argument("--early-stop-tol", type=float, default=5e-5, help="KLD degradation tolerance before triggering early stop")
    ap.add_argument("--skip-qad", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    t_global = time.perf_counter()
    n_gpus = min(4, torch.cuda.device_count())
    assert n_gpus == 4, f"Expected 4 discrete R9700 GPUs, got {n_gpus}"
    for g in range(n_gpus):
        torch.cuda.set_per_process_memory_fraction(0.88, device=g)

    out_dir = Path(args.out_dir)
    layers_dir = out_dir / "layers"
    layers_dir.mkdir(parents=True, exist_ok=True)
    reuse_layers_dir = Path(args.reuse_layers_dir) if args.reuse_layers_dir else None

    plan = json.loads(Path(args.plan_json).read_text(encoding="utf-8"))
    assignments: Dict[str, Dict[str, Any]] = plan["assignments"]
    balance_mode = "none" if (args.no_whitening and args.balance_mode == "legacy_whiten") else str(args.balance_mode)
    use_legacy_whiten = (balance_mode == "legacy_whiten")
    no_whiten_flag = not use_legacy_whiten
    kb_5b = int(args.kb_5b)
    two_pass_mode = str(args.two_pass_h128)
    print(
        f"=== SRD-Trellis v3.1/v3.2 Full 52L Quantization: plan={Path(args.plan_json).name} "
        f"(target={plan['actual_bpw']:.4f} bpw, balance={balance_mode}, sv_row_bal={bool(args.sv_row_balance)}, "
        f"two_pass_h128={two_pass_mode}, kb_5b={kb_5b}) ===",
        flush=True,
    )

    lib = load_srdt_lib()
    cb4_unit = np.load(CB4_UNIT_PATH)
    ctx_by_gpu: Dict[int, Dict[int, SRDTCodecContext]] = {}
    streams_by_gpu: Dict[int, torch.cuda.Stream] = {}
    for g in range(n_gpus):
        dev = torch.device(f"cuda:{g}")
        ctx_by_gpu[g] = {
            3: build_srdt_context(3, dev, cb4_unit=cb4_unit, k_grid=2, kb=1),
            4: build_srdt_context(4, dev, cb4_unit=cb4_unit, k_grid=2, kb=1),
            5: build_srdt_context(5, dev, cb4_unit=cb4_unit, k_grid=2, kb=kb_5b),
        }
        streams_by_gpu[g] = torch.cuda.Stream(device=dev)

    # Load BF16 Muse-Glimmer-1.5-30B balanced across 4 GPUs (12/14/14/12 so GPU0+embed & GPU3+lm_head have extra headroom)
    cfg_hf = transformers.AutoConfig.from_pretrained(str(MODEL_PATH))
    n_layers = int(cfg_hf.text_config.num_hidden_layers)
    dmap: Dict[str, int] = {
        "model.language_model.embed_tokens": 0,
        "model.language_model.rotary_emb": 0,
        "model.language_model.norm": 3,
        "lm_head": 3,
        "model.vision_tower": 0,
        "model.vision_adapter": 0,
        "model.vision_projection": 0,
    }
    _gpu_splits = [12, 26, 40, n_layers]  # L00..11 -> GPU0, L12..25 -> GPU1, L26..39 -> GPU2, L40..51 -> GPU3
    for i in range(n_layers):
        g_idx = 0
        while i >= _gpu_splits[g_idx]:
            g_idx += 1
        dmap[f"model.language_model.layers.{i}"] = g_idx

    print("\n[Phase 1] Loading Muse-Glimmer-1.5-30B BF16 on 4x R9700...", flush=True)
    model = transformers.AutoModelForImageTextToText.from_pretrained(
        str(MODEL_PATH), dtype=torch.bfloat16, device_map=dmap, low_cpu_mem_usage=True,
    )
    model.eval()
    # Drop vision tower immediately (saves VRAM on GPU 0!)
    if hasattr(model.model, "vision_tower"):
        model.model.vision_tower = None
        model.model.vision_adapter = None
        model.model.vision_projection = None
        gc.collect()
        torch.cuda.empty_cache()

    lm = model.model.language_model
    tcfg = lm.config
    H128_by_dev = {g: sylvester_hadamard(128).to(device=f"cuda:{g}", dtype=torch.float32) for g in range(n_gpus)}
    H32_by_dev = {g: sylvester_hadamard(32).to(device=f"cuda:{g}", dtype=torch.float32) for g in range(n_gpus)}

    # Check if all 52 layers are already quantized on disk (instant resume!)
    missing_layers = [l for l in range(n_layers) if not (layers_dir / f"layer_{l:02d}.pt").is_file()]
    print(f"[Phase 1] Cached layers: {n_layers - len(missing_layers)}/{n_layers} | To quantize: {len(missing_layers)}", flush=True)

    cal_h: Optional[torch.Tensor] = None
    cal_bs = max(1, int(args.cal_batch_size))
    cal_n_seqs = int(args.cal_seqs)
    cal_seq_len = 1024
    cal_total_tokens = cal_n_seqs * cal_seq_len
    cal_meta_by_dev: Dict[int, Dict[str, Any]] = {}

    if missing_layers:
        corpus_path = Path(args.corpus_path)
        manifest = json.loads((corpus_path.parent / "manifest.json").read_text())
        cal_seq_len = int(manifest["seq_len"])
        cal_offset = int(args.cal_offset)
        assert cal_offset >= 0 and cal_offset + cal_n_seqs <= int(manifest["total_seqs"]), (
            f"Requested [{cal_offset}:{cal_offset + cal_n_seqs}] > total={manifest['total_seqs']}"
        )
        cal_total_tokens = cal_n_seqs * cal_seq_len
        arr_u32 = np.memmap(corpus_path, dtype=np.uint32, mode="r").reshape(int(manifest["total_seqs"]), cal_seq_len)
        hidden_size = int(tcfg.hidden_size)
        print(
            f"[Phase 1] Preparing {cal_n_seqs} x {cal_seq_len} = {cal_total_tokens:,} calibration tokens "
            f"(corpus={corpus_path.name}, offset={cal_offset}, bs={cal_bs}, "
            f"propagate_quant={bool(args.propagate_quant)}, balance={balance_mode}, sv_row_bal={bool(args.sv_row_balance)}, "
            f"CPU buf={cal_n_seqs*cal_seq_len*hidden_size*2/1e9:.2f} GB)...",
            flush=True,
        )
        cal_h = torch.empty((cal_n_seqs, cal_seq_len, hidden_size), dtype=torch.bfloat16, device="cpu")
        with torch.no_grad():
            for b0 in range(0, cal_n_seqs, cal_bs):
                b1 = min(cal_n_seqs, b0 + cal_bs)
                ids_b = torch.from_numpy(np.array(arr_u32[cal_offset + b0 : cal_offset + b1], dtype=np.int64, copy=True)).to("cuda:0")
                cal_h[b0:b1].copy_(lm.embed_tokens(ids_b).cpu())
                del ids_b
            # Precompute ONE shared (pos_ids, pos_emb, masks) for shape (cal_bs, cal_seq_len) on CPU
            dummy_emb = cal_h[:cal_bs].to("cuda:0")
            pos_ids_base = torch.arange(cal_seq_len, device="cuda:0").unsqueeze(0).expand(cal_bs, cal_seq_len).contiguous()
            mkw = {"config": tcfg, "inputs_embeds": dummy_emb, "attention_mask": None, "cache": None, "position_ids": pos_ids_base}
            masks_cpu = {
                "full_attention": create_causal_mask(**mkw),
                "sliding_attention": create_sliding_window_causal_mask(**mkw),
            }
            masks_cpu = {k: (v.detach().cpu() if v is not None else None) for k, v in masks_cpu.items()}
            pe_base = lm.rotary_emb(dummy_emb, pos_ids_base)
            pe_cpu = (pe_base[0].detach().cpu(), pe_base[1].detach().cpu())
            pos_ids_cpu = pos_ids_base.detach().cpu()
            del dummy_emb, pos_ids_base, pe_base
            torch.cuda.empty_cache()

            for g in range(n_gpus):
                dev_g = torch.device(f"cuda:{g}")
                cal_meta_by_dev[g] = {
                    "pos_ids": pos_ids_cpu.to(dev_g),
                    "pos_emb": (pe_cpu[0].to(dev_g), pe_cpu[1].to(dev_g)),
                    "masks": {k: (v.to(dev_g) if v is not None else None) for k, v in masks_cpu.items()},
                }

    def _run_layer_on_cal_h(layer_mod: nn.Module, gpu_id: int, ltype_s: str, has_rope_b: bool, update_in_place: bool) -> None:
        assert cal_h is not None
        dev_g = torch.device(f"cuda:{gpu_id}")
        meta_g = cal_meta_by_dev[gpu_id]
        m_full = meta_g["masks"][ltype_s]
        pe_full = meta_g["pos_emb"] if has_rope_b else None
        pids_full = meta_g["pos_ids"]
        with torch.no_grad():
            for b0 in range(0, cal_n_seqs, cal_bs):
                b1 = min(cal_n_seqs, b0 + cal_bs)
                cur_b = b1 - b0
                h_d = cal_h[b0:b1].to(dev_g)
                if cur_b == cal_bs:
                    m_d = m_full
                    pe_d = pe_full
                    pids_d = pids_full
                else:
                    m_d = m_full[:cur_b] if m_full is not None else None
                    pe_d = (pe_full[0][:cur_b], pe_full[1][:cur_b]) if pe_full is not None else None
                    pids_d = pids_full[:cur_b]
                out_d = layer_mod(h_d, attention_mask=m_d, position_embeddings=pe_d, position_ids=pids_d, cache=None)
                if update_in_place:
                    cal_h[b0:b1].copy_(out_d.detach().cpu())
                del h_d, out_d

    ptq_meta: Dict[str, Dict[str, Any]] = {}
    qad_mods: Dict[Tuple[int, str], SRDTFrozenQADLinear] = {}

    for l_idx in range(n_layers):
        layer = lm.layers[l_idx]
        lg = int(dmap[f"model.language_model.layers.{l_idx}"])
        ldev = torch.device(f"cuda:{lg}")
        ltype = tcfg.layer_types[l_idx]
        has_rope = bool(tcfg.layer_rope_theta[l_idx])
        layer_ckpt_path = layers_dir / f"layer_{l_idx:02d}.pt"

        if layer_ckpt_path.is_file():
            # Legacy BF16 mode advances cal_h BEFORE swapping; propagate-quant mode advances AFTER swapping!
            if cal_h is not None and l_idx < max(missing_layers) and not args.propagate_quant:
                _run_layer_on_cal_h(layer, lg, ltype, has_rope, update_in_place=True)

            lrec = torch.load(layer_ckpt_path, map_location="cpu", weights_only=False)
            for _, m_name in ALL_STREAM_MODS:
                md = lrec["modules"][m_name]
                full_name = f"model.language_model.layers.{l_idx}.{m_name}"
                ptq_meta[full_name] = md["meta"]
                qmod = SRDTFrozenQADLinear(
                    md["K"], md["N"], md["w_hat_i8"], md["row_scales"],
                    md["mu"], md["su_fp16"], md["sv"], md["mean_bias"], md["inv_perm"],
                    H128_by_dev[lg], H32_by_dev[lg], ldev,
                    use_whitening=not bool(md.get("no_whitening", no_whiten_flag)),
                    two_pass_h128=bool(md.get("two_pass_h128", False)),
                )
                set_submodule(layer, m_name, qmod)
                qad_mods[(l_idx, m_name)] = qmod
            del lrec
            torch.cuda.empty_cache()

            if cal_h is not None and l_idx < max(missing_layers) and args.propagate_quant:
                _run_layer_on_cal_h(layer, lg, ltype, has_rope, update_in_place=True)
                torch.cuda.empty_cache()

            print(f"  [L{l_idx:02d}/51] Loaded cached quantized layer ({layer_ckpt_path.name})", flush=True)
            continue

        # Check optional module-level incremental reuse from a previous layers/ dir
        reused_mods: Dict[str, Dict[str, Any]] = {}
        changed_stream_mods: List[Tuple[str, str]] = list(ALL_STREAM_MODS)
        if reuse_layers_dir is not None and (reuse_layers_dir / f"layer_{l_idx:02d}.pt").is_file():
            reuse_path = reuse_layers_dir / f"layer_{l_idx:02d}.pt"
            rrec = torch.load(reuse_path, map_location="cpu", weights_only=False)
            changed_stream_mods = []
            for s_name, m_name in ALL_STREAM_MODS:
                full_name = f"model.language_model.layers.{l_idx}.{m_name}"
                target_tier = str(assignments[full_name]["tier"])
                target_2pass = _mod_uses_2pass(m_name, two_pass_mode)
                rmd = rrec["modules"].get(m_name)
                if (
                    rmd is not None
                    and str(rmd.get("codec_version", "")) == "srdt_v3.1"
                    and str(rmd["meta"]["tier"]) == target_tier
                    and str(rmd.get("balance_mode", "")) == balance_mode
                    and bool(rmd.get("sv_row_balance", False)) == bool(args.sv_row_balance)
                    and bool(rmd.get("two_pass_h128", False)) == target_2pass
                ):
                    reused_mods[m_name] = rmd
                else:
                    changed_stream_mods.append((s_name, m_name))
            del rrec
            if not changed_stream_mods:
                if cal_h is not None and l_idx < max(missing_layers) and not args.propagate_quant:
                    _run_layer_on_cal_h(layer, lg, ltype, has_rope, update_in_place=True)
                if not layer_ckpt_path.exists():
                    os.symlink(reuse_path.resolve(), layer_ckpt_path)
                for _, m_name in ALL_STREAM_MODS:
                    md = reused_mods[m_name]
                    full_name = f"model.language_model.layers.{l_idx}.{m_name}"
                    ptq_meta[full_name] = md["meta"]
                    qmod = SRDTFrozenQADLinear(
                        md["K"], md["N"], md["w_hat_i8"], md["row_scales"],
                        md["mu"], md["su_fp16"], md["sv"], md["mean_bias"], md["inv_perm"],
                        H128_by_dev[lg], H32_by_dev[lg], ldev,
                        use_whitening=not bool(md.get("no_whitening", no_whiten_flag)),
                        two_pass_h128=bool(md.get("two_pass_h128", False)),
                    )
                    set_submodule(layer, m_name, qmod)
                    qad_mods[(l_idx, m_name)] = qmod
                reused_mods.clear()
                torch.cuda.empty_cache()
                if cal_h is not None and l_idx < max(missing_layers) and args.propagate_quant:
                    _run_layer_on_cal_h(layer, lg, ltype, has_rope, update_in_place=True)
                    torch.cuda.empty_cache()
                print(f"  [L{l_idx:02d}/51] Reused 8/8 identical modules via symlink ({reuse_path.name})", flush=True)
                continue

        # Capture real activations ONLY for streams that have changed modules in layer l_idx
        t_l0 = time.perf_counter()
        needed_streams = [sn for sn in ("attn_in", "attn_out", "mlp_in", "mlp_out") if any(s == sn for s, _ in changed_stream_mods)]
        acc: Dict[str, Dict[str, Any]] = {}
        hooks = []
        gram_alpha = 1.0 / float(cal_total_tokens)
        use_whiten = use_legacy_whiten
        need_sumsq = use_whiten or (balance_mode in ("floor_macaq", "selective_macaq"))
        for s_name in needed_streams:
            def make_hook(sn: str):
                def _hook(_mod: nn.Module, inp: Tuple[torch.Tensor, ...]) -> None:
                    x = inp[0].detach()
                    K = int(x.shape[-1])
                    x2d = x.reshape(-1, K)
                    n_tok = int(x2d.shape[0])
                    st = acc.get(sn)
                    if st is None:
                        st = {
                            "count": 0,
                            "K": K,
                            "gram": torch.zeros((K, K), dtype=torch.float32, device=ldev),
                        }
                        if use_whiten:
                            st["sum"] = torch.zeros((K,), dtype=torch.float64, device=ldev)
                        if need_sumsq:
                            st["sumsq"] = torch.zeros((K,), dtype=torch.float64, device=ldev)
                        acc[sn] = st
                    if need_sumsq:
                        # Chunk sum64_rows in 1024-token slices so FP64 transient stays <= 125 MB even for K=19968
                        for c0 in range(0, n_tok, 1024):
                            xt = x2d[c0:c0 + 1024].to(dtype=torch.float64).transpose(0, 1).contiguous()
                            if use_whiten:
                                st["sum"] += sum64_rows(xt).to(ldev)
                            st["sumsq"] += sum64_rows(xt * xt).to(ldev)
                            del xt
                    xf32 = x2d.to(dtype=torch.float32)
                    st["gram"].addmm_(xf32.t(), xf32, beta=1.0, alpha=gram_alpha)
                    del xf32
                    st["count"] += n_tok
                return _hook
            hooks.append(get_submodule(layer, STREAM_GROUPS[s_name][0]).register_forward_pre_hook(make_hook(s_name)))

        _run_layer_on_cal_h(layer, lg, ltype, has_rope, update_in_place=(not args.propagate_quant))
        for h in hooks:
            h.remove()
        t_cap = time.perf_counter() - t_l0

        # Precompute per-stream Hessian & exact FP16 channel balance factors + 32-col LDL factors
        stream_prep: Dict[str, Dict[str, Any]] = {}
        for s_name in needed_streams:
            st = acc.pop(s_name)
            cnt = int(st["count"])
            K = int(st["K"])
            su_sign = make_sign_vector(K, 2026, f"L{l_idx}.{s_name}:u").to(dtype=torch.float64)
            gram = st["gram"] * (float(cal_total_tokens) / float(cnt))

            sigma_w = None
            w_med = 1.0
            if balance_mode in ("weight_only", "floor_macaq") or (
                balance_mode == "selective_macaq" and s_name != "attn_out"
            ):
                w_sq_acc = torch.zeros((K,), dtype=torch.float64)
                w_rows_tot = 0
                for m_stream in STREAM_GROUPS[s_name]:
                    wm_t = get_submodule(layer, m_stream).weight.detach().to(device=ldev, dtype=torch.float64).t().contiguous()
                    w_sq_acc += sum64_rows(wm_t * wm_t).cpu()
                    w_rows_tot += int(wm_t.shape[1])
                    del wm_t
                sigma_w = torch.sqrt((w_sq_acc / float(max(w_rows_tot, 1))).clamp_min(1e-24))
                w_med = max(float(torch.median(sigma_w).item()), 1e-8)

            if use_whiten:
                mu64 = st["sum"].cpu() / float(cnt)
                var64 = (st["sumsq"].cpu() / float(cnt) - mu64 * mu64).clamp_min(0.0)
                sigma64 = torch.sqrt(var64)
                sigma_med = max(float(torch.median(sigma64).item()), 1e-4)
                sigma_floor = max(0.05 * sigma_med, 1e-4)
                d64 = torch.sqrt(sigma64.clamp_min(sigma_floor) / sigma_med)
                su_fp16 = (su_sign / d64).clamp(-65504.0, 65504.0).to(dtype=torch.float16)
                d_eff = su_sign / su_fp16.to(dtype=torch.float64)
                t_eff = 1.0 / d_eff
                del st
                mu_d = mu64.to(device=ldev, dtype=torch.float32)
                gram.addr_(mu_d, mu_d, alpha=-1.0)
                inv_d = (1.0 / d_eff).to(device=ldev, dtype=torch.float32)
                gram.mul_(inv_d[:, None]).mul_(inv_d[None, :])
                del mu_d, inv_d
            elif balance_mode == "weight_only":
                del st
                assert sigma_w is not None
                mu64 = torch.zeros((K,), dtype=torch.float64)
                t64 = torch.clamp(torch.pow(sigma_w / w_med, 0.5), 0.5, 2.5)
                su_fp16 = (su_sign * t64).clamp(-65504.0, 65504.0).to(dtype=torch.float16)
                t_eff = (su_fp16.to(torch.float64) * su_sign).clamp_min(1e-6)
                d_eff = 1.0 / t_eff
                t_d = t_eff.to(device=ldev, dtype=torch.float32)
                gram.mul_(t_d[:, None]).mul_(t_d[None, :])
                del t_d
            elif balance_mode in ("floor_macaq", "selective_macaq"):
                if balance_mode == "selective_macaq" and s_name == "attn_out":
                    # o_proj has 1 head (128 dims) == 1 H128 block, so H128 cannot diffuse head outliers across heads!
                    del st
                    mu64 = torch.zeros((K,), dtype=torch.float64)
                    t_eff = torch.ones((K,), dtype=torch.float64)
                    d_eff = torch.ones((K,), dtype=torch.float64)
                    su_fp16 = su_sign.to(dtype=torch.float16)
                else:
                    assert sigma_w is not None
                    rms_x = torch.sqrt((st["sumsq"].cpu() / float(cnt)).clamp_min(1e-24))
                    del st
                    mu64 = torch.zeros((K,), dtype=torch.float64)
                    x_med = max(float(torch.median(rms_x).item()), 1e-8)
                    rms_x_fl = torch.clamp(rms_x, min=x_med)
                    t_unnorm = torch.pow(sigma_w, 0.65) / torch.pow(rms_x_fl, 0.35)
                    log_gm = sum64(torch.log(t_unnorm.clamp_min(1e-30))) / float(K)
                    if balance_mode == "selective_macaq" and s_name == "attn_in":
                        c_lo, c_hi = 0.70, 1.40  # Gentle clip on attn_in protects dense_i8 k_proj/v_proj row amax!
                    else:
                        c_lo, c_hi = 0.33, 2.50  # Full SwiGLU outlier suppression on mlp_in & mlp_out (down_proj)!
                    t64 = torch.clamp(t_unnorm / math.exp(log_gm), c_lo, c_hi)
                    su_fp16 = (su_sign * t64).clamp(-65504.0, 65504.0).to(dtype=torch.float16)
                    t_eff = (su_fp16.to(torch.float64) * su_sign).clamp_min(1e-6)
                    d_eff = 1.0 / t_eff
                    t_d = t_eff.to(device=ldev, dtype=torch.float32)
                    gram.mul_(t_d[:, None]).mul_(t_d[None, :])
                    del t_d
            else:
                del st
                mu64 = torch.zeros((K,), dtype=torch.float64)
                t_eff = torch.ones((K,), dtype=torch.float64)
                d_eff = torch.ones((K,), dtype=torch.float64)
                su_fp16 = su_sign.to(dtype=torch.float16)  # exact +/-1.0

            gram = 0.5 * (gram + gram.t())
            H_w_cpu = gram.cpu()
            del gram
            torch.cuda.empty_cache()

            # Pick GPU with maximum free VRAM for rotate_hessian + block_ldl (handles 19968^2 FP64 fallback safely)
            use_2pass = _stream_uses_2pass(s_name, two_pass_mode)
            for g_c in range(n_gpus):
                with torch.cuda.device(g_c):
                    torch.cuda.empty_cache()
            ldl_gpu = max(range(n_gpus), key=lambda g: torch.cuda.mem_get_info(g)[0])
            ldl_dev = torch.device(f"cuda:{ldl_gpu}")
            with torch.cuda.device(ldl_dev):
                if use_2pass:
                    H_rot = rotate_hessian_2pass(
                        H_w_cpu.to(ldl_dev), su_sign.to(device=ldl_dev, dtype=torch.float32),
                        128, device=ldl_dev, return_device=True, math_mode="fast_fp32",
                    ).to(ldl_dev, torch.float32)
                else:
                    H_rot = rotate_hessian(
                        H_w_cpu.to(ldl_dev), su_sign.to(device=ldl_dev, dtype=torch.float32),
                        128, device=ldl_dev, return_device=True, math_mode="fast_fp32",
                    ).to(ldl_dev, torch.float32)
                H_rot_cpu = H_rot.cpu()
                L0, _ = block_ldl(H_rot, block_size=32, damp=0.01, math_mode="fast_fp32")
                L0_cpu = L0.cpu()
                del H_rot, L0
                torch.cuda.empty_cache()

            stream_prep[s_name] = {
                "mu64": mu64,
                "su_sign": su_sign,
                "su_fp16": su_fp16.to(torch.float32),
                "d_eff": d_eff,
                "t_eff": t_eff,
                "two_pass_h128": use_2pass,
                "H_w": H_w_cpu,
                "H_rot": H_rot_cpu,
                "L0": L0_cpu,
            }
        acc.clear()
        for g in range(n_gpus):
            with torch.cuda.device(g):
                torch.cuda.empty_cache()

        # Dynamically balance the 8 modules across 4 GPUs by estimated Viterbi DP cost (LPT makespan scheduling!)
        def _est_mod_cost(m_name: str) -> float:
            asgn = assignments[f"model.language_model.layers.{l_idx}.{m_name}"]
            p = float(asgn["params"])
            fam = str(asgn["family"])
            if fam == "dense":
                return p * 0.05
            df = float(asgn["dense_frac"])
            mf = float(asgn["mid_frac"])
            bf = max(0.0, 1.0 - df - mf)
            mid_mult = (3.38 * (kb_5b / 4.0)) if fam == "4b" else 1.0
            return p * (0.05 * df + mid_mult * mf + 1.0 * bf)

        gpu_loads = [0.0] * n_gpus
        jobs_by_gpu: Dict[int, List[Tuple[str, str]]] = {g: [] for g in range(n_gpus)}
        for s_name, m_name in sorted(changed_stream_mods, key=lambda sm: -_est_mod_cost(sm[1])):
            best_g = min(range(n_gpus), key=lambda g: gpu_loads[g])
            jobs_by_gpu[best_g].append((s_name, m_name))
            gpu_loads[best_g] += _est_mod_cost(m_name)

        # Snapshot original weights ONLY for changed modules so workers have clean access
        orig_weights_cpu = {m_name: get_submodule(layer, m_name).weight.detach().to(torch.float32).cpu() for _, m_name in changed_stream_mods}

        def _quant_worker(worker_gpu: int, jobs: List[Tuple[str, str]]) -> Dict[str, Dict[str, Any]]:
            out_dict: Dict[str, Dict[str, Any]] = {}
            wdev = torch.device(f"cuda:{worker_gpu}")
            wstream = streams_by_gpu[worker_gpu]
            with torch.cuda.device(wdev):
                for s_name, m_name in jobs:
                    full_name = f"model.language_model.layers.{l_idx}.{m_name}"
                    asgn = assignments[full_name]
                    sp = stream_prep[s_name]
                    W_orig = orig_weights_cpu[m_name].to(wdev)
                    N, K = int(W_orig.shape[0]), int(W_orig.shape[1])
                    dense_shards = 2 if ("mlp.gate_proj" in m_name or "mlp.up_proj" in m_name) else 1
                    shard_n = N // dense_shards

                    if use_whiten:
                        mean_bias = sum64_rows(W_orig.to(torch.float64) * sp["mu64"].to(wdev).unsqueeze(0)).to(torch.float32).cpu()
                        W_pre = W_orig * sp["d_eff"].to(wdev, torch.float32).unsqueeze(0)
                    elif balance_mode in ("weight_only", "floor_macaq", "selective_macaq"):
                        mean_bias = torch.zeros((N,), dtype=torch.float32)
                        W_pre = W_orig / sp["t_eff"].to(wdev, torch.float32).unsqueeze(0)
                    else:
                        mean_bias = torch.zeros((N,), dtype=torch.float32)
                        W_pre = W_orig
                    H_w_d = sp["H_w"].to(wdev)
                    row_sens = sum64_rows(((W_pre @ H_w_d) * W_pre).to(torch.float64)).clamp_min(0.0).cpu().numpy()
                    del H_w_d

                    row_perm = np.empty(N, dtype=np.int64)
                    for s in range(dense_shards):
                        r0, r1 = s * shard_n, (s + 1) * shard_n
                        order = np.argsort(-row_sens[r0:r1], kind="stable")
                        row_perm[r0:r1] = r0 + order
                    inv_perm = np.empty(N, dtype=np.int64)
                    inv_perm[row_perm] = np.arange(N, dtype=np.int64)

                    W_perm = W_pre.index_select(0, torch.from_numpy(row_perm).to(wdev))
                    sv_sign = make_sign_vector(N, 2026, f"L{l_idx}.{m_name}:v").to(wdev, torch.float32)
                    if args.sv_row_balance:
                        r_rms = torch.sqrt(sum64_rows(W_perm.to(torch.float64).pow(2)) / float(K)).to(wdev, torch.float32).clamp_min(1e-8)
                        r_blk = r_rms.view(N // 32, 32)
                        r_med = r_blk.median(dim=1, keepdim=True).values.clamp_min(1e-8)
                        sv_mag = torch.clamp(r_blk / r_med, 0.25, 4.0).reshape(N)
                        sv_fp16 = (sv_sign * sv_mag).to(torch.float16)
                    else:
                        sv_fp16 = sv_sign.to(torch.float16)
                    sv_f32 = sv_fp16.to(torch.float32)

                    W_rot = (W_perm / sv_f32.unsqueeze(1)) * sp["su_sign"].to(wdev, torch.float32).unsqueeze(0)
                    W_rot = apply_hadamard_left_f64(W_rot, 32, device=wdev, math_mode="fast_fp32")
                    if sp["two_pass_h128"]:
                        W_rot = apply_hadamard_2pass_right_f64(W_rot, 128, device=wdev, math_mode="fast_fp32").contiguous()
                    else:
                        W_rot = apply_hadamard_right_f64(W_rot, 128, device=wdev, math_mode="fast_fp32").contiguous()

                    qres = quantize_3band_module_ldlq(
                        W_rot, sp["L0"],
                        family=str(asgn["family"]),
                        dense_frac=float(asgn["dense_frac"]),
                        mid_frac=float(asgn["mid_frac"]),
                        dense_shards=dense_shards,
                        ctx_map=ctx_by_gpu[worker_gpu],
                        lib=lib,
                        stream=wstream,
                    )

                    # Exact FP64 sum64 W-SQNR & H-OutSQNR (from exact INT8 * FP16 row_scales)
                    w_hat_f32 = qres["w_hat_i8"].to(wdev, torch.float32) * qres["row_scales"].to(wdev, torch.float32).unsqueeze(1)
                    df = W_rot - w_hat_f32
                    if args.sv_row_balance:
                        W_eval = apply_hadamard_left_f64(W_rot, 32, device=wdev, math_mode="fast_fp32") * sv_f32.unsqueeze(1)
                        df_eval = apply_hadamard_left_f64(df, 32, device=wdev, math_mode="fast_fp32") * sv_f32.unsqueeze(1)
                    else:
                        W_eval = W_rot
                        df_eval = df
                    H_rot_d = sp["H_rot"].to(wdev)
                    lsig = sum64(sum64_rows(((W_eval @ H_rot_d) * W_eval).to(torch.float64)))
                    lerr = sum64(sum64_rows(((df_eval @ H_rot_d) * df_eval).to(torch.float64)))
                    lwsig = sum64(sum64_rows(W_eval.to(torch.float64) ** 2))
                    lwerr = sum64(sum64_rows(df_eval.to(torch.float64) ** 2))
                    h_sqnr = 10.0 * math.log10(max(lsig, 1e-30) / max(lerr, 1e-30))
                    w_sqnr = 10.0 * math.log10(max(lwsig, 1e-30) / max(lwerr, 1e-30))

                    out_dict[m_name] = {
                        "N": N, "K": K,
                        "codec_version": "srdt_v3.1",
                        "no_whitening": not use_whiten,
                        "balance_mode": balance_mode,
                        "sv_row_balance": bool(args.sv_row_balance),
                        "two_pass_h128": bool(sp["two_pass_h128"]),
                        "kb_5b": kb_5b,
                        "w_hat_i8": qres["w_hat_i8"],
                        "row_scales": qres["row_scales"],
                        "payload_wm": qres["payload_wm"],
                        "mu": sp["mu64"].to(torch.float32),
                        "su_fp16": sp["su_fp16"],
                        "sv": sv_f32.cpu(),
                        "mean_bias": mean_bias,
                        "inv_perm": torch.from_numpy(inv_perm),
                        "meta": {
                            "layer": l_idx, "module": m_name, "params": N * K,
                            "tier": str(asgn["tier"]), "family": qres["family"],
                            "codec_version": "srdt_v3.1",
                            "no_whitening": not use_whiten,
                            "balance_mode": balance_mode,
                            "sv_row_balance": bool(args.sv_row_balance),
                            "two_pass_h128": bool(sp["two_pass_h128"]),
                            "kb_5b": kb_5b,
                            "band_sizes": qres["band_sizes"],
                            "eff_bpw": round(qres["eff_bpw"], 4),
                            "w_sqnr_db": round(w_sqnr, 3),
                            "h_sqnr_db": round(h_sqnr, 3),
                        },
                    }
                    del W_orig, W_pre, W_perm, W_rot, w_hat_f32, df, W_eval, df_eval, H_rot_d, sv_sign, sv_fp16, sv_f32
                    torch.cuda.empty_cache()
            return out_dict

        layer_mods: Dict[str, Dict[str, Any]] = dict(reused_mods)
        reused_mods.clear()
        active_gpus = [g for g in range(n_gpus) if jobs_by_gpu[g]]
        with ThreadPoolExecutor(max_workers=max(1, len(active_gpus))) as pool:
            futs = [pool.submit(_quant_worker, g, jobs_by_gpu[g]) for g in active_gpus]
            for fut in futs:
                layer_mods.update(fut.result())

        # Save layer checkpoint atomically and install SRDTFrozenQADLinear in-place
        atomic_torch_save({"layer": l_idx, "modules": layer_mods}, layer_ckpt_path)

        h_list = []
        for _, m_name in ALL_STREAM_MODS:
            md = layer_mods[m_name]
            full_name = f"model.language_model.layers.{l_idx}.{m_name}"
            ptq_meta[full_name] = md["meta"]
            h_list.append(md["meta"]["h_sqnr_db"])
            qmod = SRDTFrozenQADLinear(
                md["K"], md["N"], md["w_hat_i8"], md["row_scales"],
                md["mu"], md["su_fp16"], md["sv"], md["mean_bias"], md["inv_perm"],
                H128_by_dev[lg], H32_by_dev[lg], ldev,
                use_whitening=not bool(md.get("no_whitening", no_whiten_flag)),
                two_pass_h128=bool(md.get("two_pass_h128", False)),
            )
            set_submodule(layer, m_name, qmod)
            qad_mods[(l_idx, m_name)] = qmod

        del layer_mods, stream_prep, orig_weights_cpu
        torch.cuda.empty_cache()

        # Propagate quantized (Real A8) layer outputs into cal_h for next layer (EXL3-style error compensation!)
        t_prop = 0.0
        if args.propagate_quant and cal_h is not None and l_idx < max(missing_layers):
            t_p0 = time.perf_counter()
            _run_layer_on_cal_h(layer, lg, ltype, has_rope, update_in_place=True)
            torch.cuda.empty_cache()
            t_prop = time.perf_counter() - t_p0

        mean_h = sum(h_list) / len(h_list)
        print(
            f"  [L{l_idx:02d}/51 {ltype:<17s}] {time.perf_counter()-t_l0:5.1f}s (cap={t_cap:.1f}s prop={t_prop:.1f}s) | "
            f"mean H-OutSQNR={mean_h:5.2f} dB | "
            f"o_proj={ptq_meta[f'model.language_model.layers.{l_idx}.self_attn.o_proj']['h_sqnr_db']:.2f} "
            f"down={ptq_meta[f'model.language_model.layers.{l_idx}.mlp.down_proj']['h_sqnr_db']:.2f} "
            f"gate={ptq_meta[f'model.language_model.layers.{l_idx}.mlp.gate_proj']['h_sqnr_db']:.2f}",
            flush=True,
        )

    del cal_h, cal_meta_by_dev, ctx_by_gpu, streams_by_gpu
    gc.collect()
    for g in range(n_gpus):
        with torch.cuda.device(g):
            torch.cuda.empty_cache()

    # Summarize PTQ average bpw & SQNR across all 416 modules
    tot_params = sum(m["params"] for m in ptq_meta.values())
    tot_bits = sum64(torch.tensor([m["params"] * m["eff_bpw"] for m in ptq_meta.values()], dtype=torch.float64))
    actual_bpw = tot_bits / float(tot_params)
    mean_h_all = sum64(torch.tensor([m["h_sqnr_db"] for m in ptq_meta.values()], dtype=torch.float64)) / float(len(ptq_meta))
    mean_w_all = sum64(torch.tensor([m["w_sqnr_db"] for m in ptq_meta.values()], dtype=torch.float64)) / float(len(ptq_meta))
    print(
        f"\n[Phase 1 Done] 416 modules quantized in {(time.perf_counter()-t_global)/60:.1f} min | "
        f"actual_bpw={actual_bpw:.4f} | mean W-SQNR={mean_w_all:.2f} dB | mean H-OutSQNR={mean_h_all:.2f} dB",
        flush=True,
    )

    # =========================================================================
    # Phase 2: Real A8 Full-Vocab E2E Eval (PTQ)
    # =========================================================================
    ptq_test: Optional[Dict[str, Any]] = None
    ptq_val: Optional[Dict[str, Any]] = None
    test_cached = None
    val16k_cached = None
    if not args.skip_legacy_eval:
        eval_cache = torch.load(PASS2_BASE_DIR / "eval_teachers.pt", map_location="cpu", weights_only=False, mmap=True)
        test_cached = eval_cache["test_cached"]
        val16k_cached = eval_cache["val16k_cached"]
        print("\n[Phase 2] Running PTQ Real A8 Full-Vocab E2E Evaluation (test + val16k)...", flush=True)
        with torch.no_grad():
            ptq_test = evaluate_cached_set_multigpu(model, dmap, test_cached)
            ptq_val = evaluate_cached_set_multigpu(model, dmap, val16k_cached)
        print(
            f"  [PTQ Real A8] test:   KLD={ptq_test['kld']:.5f} Top1={100*ptq_test['top1']:5.2f}% Top5={100*ptq_test['top5']:5.2f}% PPL={ptq_test['ppl']:.3f}\n"
            f"  [PTQ Real A8] val16k: KLD={ptq_val['kld']:.5f} Top1={100*ptq_val['top1']:5.2f}% Top5={100*ptq_val['top5']:5.2f}% PPL={ptq_val['ppl']:.3f}",
            flush=True,
        )

    ood_doc: Optional[Dict[str, Any]] = None
    ptq_ood: Optional[Dict[str, Dict[str, float]]] = None
    if args.eval_ood_teachers:
        ood_doc = torch.load(args.eval_ood_teachers, map_location="cpu", weights_only=False)
        print(f"\n[Phase 2] Running PTQ Real A8 Full-Vocab OOD Evaluation ({Path(args.eval_ood_teachers).name})...", flush=True)
        ptq_ood = evaluate_ood_teachers_multigpu(model, dmap, ood_doc, compute_full_ppl=True)
        for dn, dv in ptq_ood.items():
            print(
                f"  [PTQ OOD] {dn:<16s}: KLD={dv['kld']:.5f} Top1={100*dv['top1']:5.2f}% "
                f"Top5={100*dv['top5']:5.2f}% tailPPL={dv['ppl_tail']:.3f} fullPPL={dv.get('ppl_full', 0.0):.3f}",
                flush=True,
            )

    report: Dict[str, Any] = {
        "codec_version": "srdt_v3.1",
        "a8_mode": "per_token",
        "model": str(MODEL_PATH),
        "plan": str(args.plan_json),
        "corpus_path": str(args.corpus_path),
        "cal_offset": int(args.cal_offset),
        "cal_tokens": cal_total_tokens,
        "propagate_quant": bool(args.propagate_quant),
        "no_whitening": no_whiten_flag,
        "two_pass_h128": two_pass_mode,
        "balance_mode": balance_mode,
        "sv_row_balance": bool(args.sv_row_balance),
        "kb_5b": kb_5b,
        "actual_bpw": round(actual_bpw, 4),
        "mean_w_sqnr_db": round(mean_w_all, 3),
        "mean_h_sqnr_db": round(mean_h_all, 3),
        "ptq_elapsed_min": round((time.perf_counter() - t_global) / 60.0, 2),
        "modules": ptq_meta,
    }
    if ptq_test is not None:
        report["ptq_test"] = ptq_test
    if ptq_val is not None:
        report["ptq_val16k"] = ptq_val
    if ptq_ood is not None:
        report["ptq_ood_select"] = ptq_ood
    (out_dir / "srdt_418_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    if args.skip_qad or args.qad_steps <= 0:
        print(f"Done (PTQ only) -> {out_dir / 'srdt_418_report.json'}", flush=True)
        return

    # =========================================================================
    # Phase 3: Lightweight 4-GPU 1F1B QAD (Payloads 100% FROZEN!)
    # =========================================================================
    print(
        f"\n[Phase 3] Starting Lightweight 4-GPU 1F1B QAD ({args.qad_steps} steps, eval_every={args.eval_every}, "
        f"no_whitening={no_whiten_flag}, balance={balance_mode}, early_stop={bool(args.qad_early_stop)}, payloads 100% FROZEN)...",
        flush=True,
    )
    for p in model.parameters():
        p.requires_grad_(False)

    p_rs, p_su, p_sv, p_bias = [], [], [], []
    for key in sorted(qad_mods.keys()):
        qm = qad_mods[key]
        qm.row_scale_delta.requires_grad_(True)
        qm.sv_delta.requires_grad_(True)
        p_rs.append(qm.row_scale_delta)
        p_sv.append(qm.sv_delta)
        if qm.use_whitening:
            qm.su_delta.requires_grad_(True)
            qm.mean_bias.requires_grad_(True)
            p_su.append(qm.su_delta)
            p_bias.append(qm.mean_bias)

    norm_named: List[Tuple[str, nn.Parameter]] = []
    for name, mod in lm.named_modules():
        if "norm" in name.lower() and hasattr(mod, "weight") and isinstance(mod.weight, nn.Parameter):
            mod.weight.data = mod.weight.data.float()
            mod.weight.requires_grad_(True)
            norm_named.append((name, mod.weight))
    p_norms = [p for _, p in norm_named]

    lr_s = float(args.qad_lr_scale)
    param_groups = [
        {"params": p_rs,    "lr": 3.0e-4 * lr_s, "weight_decay": 0.0},
        {"params": p_sv,    "lr": 3.0e-4 * lr_s, "weight_decay": 0.0},
        {"params": p_norms, "lr": 1.5e-4 * lr_s, "weight_decay": 0.0},
    ]
    if p_su:
        param_groups.append({"params": p_su, "lr": 3.0e-4 * lr_s, "weight_decay": 0.0})
    if p_bias:
        param_groups.append({"params": p_bias, "lr": 1.0e-4 * lr_s, "weight_decay": 0.0})
    n_train = sum(p.numel() for g in param_groups for p in g["params"])
    print(f"  Trainable zero-overhead params: {n_train:,} ({100*n_train/tot_params:.3f}% of text params, lr_scale={lr_s:.3f})", flush=True)

    opt = torch.optim.AdamW(param_groups, betas=(0.9, 0.95), eps=1e-8)
    total_steps = int(args.qad_steps)
    warmup = min(4, max(2, total_steps // 8))

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = float(step - warmup) / float(max(1, total_steps - warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    all_trainable = [p for g in param_groups for p in g["params"]]

    # Load cached teacher sequences
    shard_dir = Path(args.teacher_shards)
    shard_files = sorted(shard_dir.glob("teacher_shard_*.pt"))
    assert shard_files, f"No teacher shards found in {shard_dir}"
    teacher_train: List[Dict[str, Any]] = []
    for sf in shard_files:
        teacher_train.extend(torch.load(sf, map_location="cpu", weights_only=False))
    print(f"  Loaded {len(teacher_train)} cached teacher sequences ({len(shard_files)} shards from {shard_dir.name})", flush=True)

    micro_bs = 2
    seqs_per_step = 32
    grad_accum = seqs_per_step // micro_bs  # 16 microbatches x 2 seqs = 32K tokens/step (4 steps = 128K tok)
    train_seq_len = int(teacher_train[0]["ids"].shape[0])
    lm_token_chunk = 256

    qad_resume_path = out_dir / "qad_ckpt_latest.pt"
    qad_best_path = out_dir / "qad_best_params.pt"
    start_step = 1
    history: List[Dict[str, Any]] = []
    use_ood_selection = ptq_ood is not None
    if use_ood_selection:
        best_primary_kld = float(ptq_ood["overall_4domain"]["kld"])
        best_secondary_top1 = float(ptq_ood["overall_4domain"]["top1"])
    else:
        assert ptq_test is not None and ptq_val is not None
        best_primary_kld = 0.5 * (ptq_test["kld"] + ptq_val["kld"])
        best_secondary_top1 = 0.5 * (ptq_test["top1"] + ptq_val["top1"])
    best_step = 0
    early_stopped = False

    if qad_resume_path.is_file():
        qres = torch.load(qad_resume_path, map_location="cpu", weights_only=False)
        start_step = int(qres["opt_step"]) + 1
        history = list(qres["history"])
        best_primary_kld = float(qres.get("best_primary_kld", qres.get("best_avg_kld", best_primary_kld)))
        best_secondary_top1 = float(qres.get("best_secondary_top1", best_secondary_top1))
        best_step = int(qres.get("best_step", 0))
        early_stopped = bool(qres.get("early_stopped", False))
        with torch.no_grad():
            for key, st_m in qres["qad_params"].items():
                qm = qad_mods[key]
                qm.row_scale_delta.copy_(st_m["row_scale_delta"].to(qm.dev))
                qm.su_delta.copy_(st_m["su_delta"].to(qm.dev))
                qm.sv_delta.copy_(st_m["sv_delta"].to(qm.dev))
                qm.mean_bias.copy_(st_m["mean_bias"].to(qm.dev))
            for name, p in norm_named:
                p.copy_(qres["norm_weights"][name].to(device=p.device, dtype=p.dtype))
        opt.load_state_dict(qres["opt_state_dict"])
        sched.load_state_dict(qres["sched_state_dict"])
        print(
            f"  [Resume] Restored QAD at step {start_step-1}/{total_steps} "
            f"(best_step={best_step}, best_kld={best_primary_kld:.5f}, early_stopped={early_stopped})",
            flush=True,
        )

    qad_stages, _ = build_qad_1f1b_stages(model, dmap, micro_bs=micro_bs, seq_len=train_seq_len)
    t_qad0 = time.perf_counter()

    def _snapshot_qad() -> Dict[str, Any]:
        return {
            "qad_params": {
                key: {
                    "row_scale_delta": qm.row_scale_delta.detach().cpu(),
                    "su_delta": qm.su_delta.detach().cpu(),
                    "sv_delta": qm.sv_delta.detach().cpu(),
                    "mean_bias": qm.mean_bias.detach().cpu(),
                }
                for key, qm in qad_mods.items()
            },
            "norm_weights": {name: p.detach().cpu() for name, p in norm_named},
        }

    for opt_step in range(start_step, total_steps + 1):
        if early_stopped:
            break
        t_st = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        base_seq = ((opt_step - 1) * seqs_per_step) % len(teacher_train)
        step_mbs = [
            [teacher_train[(base_seq + acc_i * micro_bs + j) % len(teacher_train)] for j in range(micro_bs)]
            for acc_i in range(grad_accum)
        ]

        def _loss_bwd_mb(h_out: torch.Tensor, mb_idx: int) -> float:
            return chunked_lm_head_kl_backward(
                h_out,
                lambda hc: apply_muse_lm_head(model, hc),
                step_mbs[mb_idx],
                grad_scale=1.0 / float(grad_accum),
                skip_first_pos=4,
                token_chunk_size=lm_token_chunk,
            )

        step_loss = run_1f1b_pipeline_step(qad_stages, step_mbs, _loss_bwd_mb, stage_via_cpu=True)

        grad_norm_sq = 0.0
        for p in all_trainable:
            if p.grad is not None:
                grad_norm_sq += sum64(p.grad.detach().to(torch.float64).pow(2))
        grad_norm = math.sqrt(grad_norm_sq)
        if grad_norm > 1.0:
            scale = 1.0 / (grad_norm + 1e-6)
            for p in all_trainable:
                if p.grad is not None:
                    p.grad.mul_(scale)

        opt.step()
        sched.step()

        for g in range(n_gpus):
            with torch.cuda.device(g):
                torch.cuda.empty_cache()

        print(
            f"  [QAD step {opt_step:02d}/{total_steps} ({opt_step*seqs_per_step*train_seq_len/1024:.0f}K tok)] "
            f"{time.perf_counter()-t_st:5.1f}s | train_kl={step_loss:.5f} | gnorm={grad_norm:.3f} | lr={sched.get_last_lr()[0]:.2e}",
            flush=True,
        )

        if opt_step % args.eval_every == 0 or opt_step == total_steps:
            rec_h: Dict[str, Any] = {
                "step": opt_step,
                "tokens": opt_step * seqs_per_step * train_seq_len,
                "train_kl": round(step_loss, 6),
            }
            mt = mv = mo = None
            with torch.no_grad():
                if not args.skip_legacy_eval and test_cached is not None and val16k_cached is not None:
                    mt = evaluate_cached_set_multigpu(model, dmap, test_cached)
                    mv = evaluate_cached_set_multigpu(model, dmap, val16k_cached)
                    rec_h["test"] = mt
                    rec_h["val16k"] = mv
                if ood_doc is not None:
                    mo = evaluate_ood_teachers_multigpu(model, dmap, ood_doc, compute_full_ppl=True)
                    rec_h["ood_select"] = mo

            if use_ood_selection and mo is not None:
                cur_kld = float(mo["overall_4domain"]["kld"])
                cur_top1 = float(mo["overall_4domain"]["top1"])
            else:
                assert mt is not None and mv is not None
                cur_kld = 0.5 * (mt["kld"] + mv["kld"])
                cur_top1 = 0.5 * (mt["top1"] + mv["top1"])

            history.append(rec_h)
            tag = ""
            improved = (cur_kld < best_primary_kld - 1e-6) or (
                abs(cur_kld - best_primary_kld) <= 5e-5 and cur_top1 > best_secondary_top1
            )
            if improved:
                best_primary_kld = cur_kld
                best_secondary_top1 = cur_top1
                best_step = opt_step
                best_payload: Dict[str, Any] = {"step": opt_step, **_snapshot_qad()}
                if mt is not None:
                    best_payload["test"] = mt
                if mv is not None:
                    best_payload["val16k"] = mv
                if mo is not None:
                    best_payload["ood_select"] = mo
                atomic_torch_save(best_payload, qad_best_path)
                tag = " *BEST*"
            elif args.qad_early_stop and (cur_kld > best_primary_kld + float(args.early_stop_tol)):
                early_stopped = True
                tag = f" [EARLY-STOP: overfitting! cur_kld={cur_kld:.5f} > best={best_primary_kld:.5f} @ step {best_step}]"

            if mo is not None:
                ov = mo["overall_4domain"]
                print(
                    f"    [Eval step {opt_step:02d} ({opt_step*seqs_per_step*train_seq_len//1024}K)] "
                    f"OOD_select: KLD={ov['kld']:.5f} Top1={100*ov['top1']:5.2f}% Top5={100*ov['top5']:5.2f}% "
                    f"fullPPL={ov.get('ppl_full', 0.0):.3f}{tag}",
                    flush=True,
                )
            if mt is not None and mv is not None:
                print(
                    f"    [Eval step {opt_step:02d}] test: KLD={mt['kld']:.5f} Top1={100*mt['top1']:5.2f}% PPL={mt['ppl']:.3f} | "
                    f"val16k: KLD={mv['kld']:.5f} Top1={100*mv['top1']:5.2f}% PPL={mv['ppl']:.3f}{'' if mo is not None else tag}",
                    flush=True,
                )

            if early_stopped:
                atomic_torch_save(
                    {
                        "opt_step": opt_step,
                        "history": history,
                        "best_primary_kld": best_primary_kld,
                        "best_secondary_top1": best_secondary_top1,
                        "best_step": best_step,
                        "early_stopped": True,
                        "opt_state_dict": opt.state_dict(),
                        "sched_state_dict": sched.state_dict(),
                        **_snapshot_qad(),
                    },
                    qad_resume_path,
                )
                break

        if opt_step % 4 == 0 or opt_step == total_steps:
            atomic_torch_save(
                {
                    "opt_step": opt_step,
                    "history": history,
                    "best_primary_kld": best_primary_kld,
                    "best_secondary_top1": best_secondary_top1,
                    "best_step": best_step,
                    "early_stopped": early_stopped,
                    "opt_state_dict": opt.state_dict(),
                    "sched_state_dict": sched.state_dict(),
                    **_snapshot_qad(),
                },
                qad_resume_path,
            )

    # Summarize best QAD weights (or Step 0 PTQ if QAD never improved OOD selection)
    if qad_best_path.is_file():
        best_doc = torch.load(qad_best_path, map_location="cpu", weights_only=False)
        final_test = best_doc.get("test", ptq_test)
        final_val = best_doc.get("val16k", ptq_val)
        final_ood = best_doc.get("ood_select", ptq_ood)
        best_step = int(best_doc["step"])
    else:
        final_test, final_val, final_ood, best_step = ptq_test, ptq_val, ptq_ood, 0

    report["qad_history"] = history
    report["best_qad_step"] = best_step
    report["qad_early_stopped"] = early_stopped
    if final_test is not None:
        report["final_test"] = final_test
    if final_val is not None:
        report["final_val16k"] = final_val
    if final_ood is not None:
        report["final_ood_select"] = final_ood
    report["qad_elapsed_min"] = round((time.perf_counter() - t_qad0) / 60.0, 2)
    report["total_elapsed_min"] = round((time.perf_counter() - t_global) / 60.0, 2)
    (out_dir / "srdt_418_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== FINAL SUMMARY: Muse-Glimmer-1.5-30B SRD-Trellis 4.18 bpw (Real A8) ===", flush=True)
    if ptq_ood is not None and final_ood is not None:
        p0, f0 = ptq_ood["overall_4domain"], final_ood["overall_4domain"]
        print(f"  PTQ OOD_select   : KLD={p0['kld']:.5f} Top1={100*p0['top1']:5.2f}% fullPPL={p0.get('ppl_full', 0.0):.3f}", flush=True)
        print(f"  QAD@{best_step:02d} OOD_select: KLD={f0['kld']:.5f} Top1={100*f0['top1']:5.2f}% fullPPL={f0.get('ppl_full', 0.0):.3f} (early_stopped={early_stopped})", flush=True)
    if ptq_test is not None and final_test is not None and ptq_val is not None and final_val is not None:
        print(f"  PTQ   : test KLD={ptq_test['kld']:.5f} Top1={100*ptq_test['top1']:5.2f}% | val16k KLD={ptq_val['kld']:.5f} Top1={100*ptq_val['top1']:5.2f}%", flush=True)
        print(f"  QAD@{best_step:02d}: test KLD={final_test['kld']:.5f} Top1={100*final_test['top1']:5.2f}% | val16k KLD={final_val['kld']:.5f} Top1={100*final_val['top1']:5.2f}%", flush=True)
    print(f"  Total time: {report['total_elapsed_min']:.1f} min -> {out_dir / 'srdt_418_report.json'}", flush=True)


if __name__ == "__main__":
    main()
