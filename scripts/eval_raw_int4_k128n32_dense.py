#!/usr/bin/env python3
"""Gap-only Full-Model Hybrid evaluation (95 W4A4 mods = 50.2% + 321 Pass 1 SRD-4b).

Avoids recomputing points already measured in ``bench_raw_int4_vs_srd3b.py`` and
``bench_srd3b_vs_raw_part2.py`` (SRD-3b 8%, Raw i4 per-ch 8%, Raw i4 per-128 0%),
and measures ONLY the 3 missing points under 100% identical model/seed/eval setup:
  1. Full: Raw INT4 K128xN32  0% Dense (4.004 bpw) + 321 Pass 1 SRD-4b
  2. Full: Raw INT4 K128xN32  4% Dense (~4.17 bpw) + 321 Pass 1 SRD-4b
  3. Full: Raw INT4 per-ch    4% Dense (~4.17 bpw) + 321 Pass 1 SRD-4b
"""
from __future__ import annotations

import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers
from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask

from srd_quark_plugin.corpus import read_corpus
from srd_quark_plugin.ldlq import block_ldl
from srd_quark_plugin.numeric import sum64_rows
from srd_quark_plugin.rotation import (
    apply_hadamard_left_f64,
    apply_hadamard_right_f64,
    make_sign_vector,
    rotate_hessian,
    sylvester_hadamard,
)
from srd_quark_plugin.srd3b import build_plan_a_n_bands

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pass1_muse_glimmer_hybrid import (
    MODEL_PATH,
    OUT_DIR as PASS1_DIR,
    deserialize_srd_linear,
    prepare_u32_eval_items,
)
from step3_muse_glimmer_scan import (
    COL_PARALLEL_MODS,
    MOD_TO_STREAM,
    STREAM_GROUPS,
    StreamStats,
    compute_bf16_teachers,
    evaluate_cached_set,
    get_submodule,
    prepare_doc_items,
    set_submodule,
)

INT4_OPT_DELTA = 0.339
OUT_JSON = Path("research/results/raw_int4_k128n32_d4_full_hybrid.json")


class RawInt4HybridLinear(nn.Module):
    """Exact match to ``bench_raw_int4_vs_srd3b.RawInt4HybridLinear`` for 100% apples-to-apples eval."""

    def __init__(
        self,
        W_hat_rot: torch.Tensor,         # [N, K] bf16 dequantized rotated weight (permuted)
        mu: np.ndarray,
        su_whitened: np.ndarray,
        sv: np.ndarray,
        mean_bias: np.ndarray,
        row_perm: np.ndarray,
        dense_shards: int,
        dense_per_shard: int,
        H128_d: torch.Tensor,
        H32_d: torch.Tensor,
        device: torch.device,
        *,
        clip_a4: float = 0.92,
    ) -> None:
        super().__init__()
        self.dev = device
        self.out_features, self.in_features = int(W_hat_rot.shape[0]), int(W_hat_rot.shape[1])
        self.dense_shards = int(dense_shards)
        self.dense_per_shard = int(dense_per_shard)
        self.shard_n = self.out_features // self.dense_shards
        self.clip_a4 = float(clip_a4)
        self.H128 = H128_d
        self.H32 = H32_d

        self.register_buffer("W_hat_rot", W_hat_rot.to(device=device, dtype=torch.bfloat16).contiguous())
        self.register_buffer("mu", torch.from_numpy(mu.astype(np.float32)).to(device=device))
        self.register_buffer("su", torch.from_numpy(su_whitened.astype(np.float32)).to(device=device))
        self.register_buffer("sv", torch.from_numpy(sv.astype(np.float32)).to(device=device))
        self.register_buffer("mean_bias", torch.from_numpy(mean_bias.astype(np.float32)).to(device=device))
        inv_perm = np.empty(self.out_features, dtype=np.int64)
        inv_perm[row_perm] = np.arange(self.out_features, dtype=np.int64)
        self.register_buffer("inv_row_perm", torch.from_numpy(inv_perm).to(device=device))

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        orig_shape = x.shape
        K = self.in_features
        N = self.out_features
        x2d = x.reshape(-1, K).to(device=self.dev, dtype=torch.float32)
        M = int(x2d.shape[0])
        if M == 0:
            return torch.empty((*orig_shape[:-1], N), dtype=orig_dtype, device=x.device)

        x_w = (x2d - self.mu.unsqueeze(0)) * self.su.unsqueeze(0)
        x_rot = F.linear(x_w.reshape(M, K // 128, 128), self.H128)
        amax = x_rot.abs().amax(dim=-1, keepdim=True)
        s4 = (amax * self.clip_a4).clamp_min(1e-8) / 7.0
        a4 = (torch.round(torch.clamp(x_rot / s4, -7.0, 7.0)) * s4).reshape(M, K).to(dtype=torch.bfloat16)

        D = self.dense_per_shard
        S = self.dense_shards
        if D > 0:
            s8 = amax.clamp_min(1e-8) / 127.0
            a8 = (torch.round(torch.clamp(x_rot / s8, -127.0, 127.0)) * s8).reshape(M, K).to(dtype=torch.bfloat16)
            parts = []
            for s in range(S):
                r0 = s * self.shard_n
                parts.append(F.linear(a8, self.W_hat_rot[r0 : r0 + D]).to(dtype=torch.float32))
                parts.append(F.linear(a4, self.W_hat_rot[r0 + D : r0 + self.shard_n]).to(dtype=torch.float32))
            y_rot = torch.cat(parts, dim=1)
        else:
            y_rot = F.linear(a4, self.W_hat_rot).to(dtype=torch.float32)

        y_unrot = F.linear(y_rot.reshape(M, N // 32, 32), self.H32).reshape(M, N) * self.sv.unsqueeze(0)
        out = y_unrot.index_select(1, self.inv_row_perm) + self.mean_bias.unsqueeze(0)
        return out.reshape(*orig_shape[:-1], N).to(device=x.device, dtype=orig_dtype)


@torch.no_grad()
def quantize_raw_i4_variant(
    W_orig: torch.Tensor,
    stats: StreamStats,
    L_d: torch.Tensor,
    H_rot_d: torch.Tensor,
    layer_idx: int,
    mod_name: str,
    dev: torch.device,
    *,
    mode: str,                 # "k128n32" or "perch"
    dense_top_frac: float,
) -> Dict[str, Any]:
    """Quantize one module with exact same §2 whitening + Plan A + seed=2026 + 32-col LDLQ."""
    N, K = int(W_orig.shape[0]), int(W_orig.shape[1])
    K32 = K // 32
    K128 = K // 128
    dense_shards = 2 if mod_name in COL_PARALLEL_MODS else 1

    W_f32 = W_orig.detach().to(device=dev, dtype=torch.float32)
    mu_d = torch.from_numpy(stats.mu.astype(np.float32)).to(device=dev, dtype=torch.float64)
    mean_bias = sum64_rows(W_f32.to(dtype=torch.float64) * mu_d.unsqueeze(0)).to(dtype=torch.float32).cpu().numpy().copy()

    d_eff_d = torch.from_numpy(stats.d_eff.astype(np.float32)).to(device=dev)
    W_pre = W_f32 * d_eff_d.unsqueeze(0)

    H_w = stats.H_I_whitened.to(device=dev, dtype=torch.float32)
    WH = W_pre @ H_w
    row_sens = (WH * W_pre).sum(dim=1).clamp_min(0.0).cpu().to(dtype=torch.float64)
    del WH, H_w

    plan_a = build_plan_a_n_bands(
        row_sens,
        had_n=32,
        dense_shards=dense_shards,
        dense_top_frac=float(dense_top_frac),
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
    D = plan_a.dense_per_shard
    is_dense = torch.zeros((N,), dtype=torch.bool, device=dev)
    for s in range(dense_shards):
        if D > 0:
            is_dense[s * shard_n : s * shard_n + D] = True

    dense_scales = (W_rot.abs().amax(dim=1) / 127.0).clamp_min(1e-7).to(dtype=torch.float16).to(dtype=torch.float32)
    W_hat_rot = torch.empty_like(W_rot)
    E_raw = torch.zeros_like(W_rot)

    if mode == "perch":
        row_amax = W_rot.abs().amax(dim=1, keepdim=True).clamp_min(1e-7)
        best_err = torch.full((N,), float("inf"), dtype=torch.float32, device=dev)
        best_s = (row_amax.squeeze(1) / 7.5).to(dtype=torch.float16).to(dtype=torch.float32)
        for ratio in (0.65, 0.72, 0.78, 0.84, 0.90, 0.96, 1.00):
            s_cand = (row_amax.squeeze(1) * ratio / 7.5).clamp_min(1e-7).to(dtype=torch.float16).to(dtype=torch.float32)
            q_cand = torch.round(W_rot / s_cand.unsqueeze(1)).clamp(-8.0, 7.0)
            err = ((W_rot - q_cand * s_cand.unsqueeze(1)) ** 2).sum(dim=1)
            better = err < best_err
            best_err = torch.where(better, err, best_err)
            best_s = torch.where(better, s_cand, best_s)
        sc_i4 = best_s.unsqueeze(1)
        sc_d = dense_scales.unsqueeze(1)
        for bj in range(K32 - 1, -1, -1):
            c0, c1 = bj * 32, (bj + 1) * 32
            blk = W_rot[:, c0:c1] + E_raw[:, c1:] @ L_d[c1:, c0:c1] if bj < K32 - 1 else W_rot[:, c0:c1]
            q_i4 = torch.round(blk / sc_i4).clamp(-8.0, 7.0) * sc_i4
            if D > 0:
                q_d = torch.round(blk / sc_d).clamp(-127.0, 127.0) * sc_d
                q_blk = torch.where(is_dense.unsqueeze(1), q_d, q_i4)
            else:
                q_blk = q_i4
            W_hat_rot[:, c0:c1] = q_blk
            E_raw[:, c0:c1] = W_rot[:, c0:c1] - q_blk
    elif mode == "k128n32":
        # Traverse K128 groups right-to-left: determine optimal FP16 scale per 32x128 tile
        # AFTER LDLQ error propagation from higher K blocks!
        N32 = N // 32
        sc_d = dense_scales.unsqueeze(1)
        for kg in range(K128 - 1, -1, -1):
            g0, g1 = kg * 128, (kg + 1) * 128
            blk128 = W_rot[:, g0:g1] + E_raw[:, g1:] @ L_d[g1:, g0:g1] if g1 < K else W_rot[:, g0:g1]
            t32 = blk128.view(N32, 32, 128)
            tile_rms = torch.sqrt((t32 * t32).mean(dim=(1, 2)).clamp_min(1e-16))
            best_err = torch.full((N32,), float("inf"), dtype=torch.float32, device=dev)
            best_s = (tile_rms * INT4_OPT_DELTA).clamp_min(1e-7).to(dtype=torch.float16).to(dtype=torch.float32)
            for mult in (0.88, 0.94, 1.00, 1.06, 1.14):
                s_cand = (tile_rms * (INT4_OPT_DELTA * mult)).clamp_min(1e-7).to(dtype=torch.float16).to(dtype=torch.float32)
                q_cand = torch.round(t32 / s_cand.view(N32, 1, 1)).clamp(-8.0, 7.0)
                err = ((t32 - q_cand * s_cand.view(N32, 1, 1)) ** 2).sum(dim=(1, 2))
                better = err < best_err
                best_err = torch.where(better, err, best_err)
                best_s = torch.where(better, s_cand, best_s)
            sc_i4 = best_s.repeat_interleave(32).unsqueeze(1)
            for sub in (3, 2, 1, 0):
                bj = kg * 4 + sub
                c0, c1 = bj * 32, (bj + 1) * 32
                blk = W_rot[:, c0:c1] + E_raw[:, c1:] @ L_d[c1:, c0:c1] if bj < K32 - 1 else W_rot[:, c0:c1]
                q_i4 = torch.round(blk / sc_i4).clamp(-8.0, 7.0) * sc_i4
                if D > 0:
                    q_d = torch.round(blk / sc_d).clamp(-127.0, 127.0) * sc_d
                    q_blk = torch.where(is_dense.unsqueeze(1), q_d, q_i4)
                else:
                    q_blk = q_i4
                W_hat_rot[:, c0:c1] = q_blk
                E_raw[:, c0:c1] = W_rot[:, c0:c1] - q_blk
    else:
        raise ValueError(mode)

    # Compute H-weighted SQNR (same metric as bench_raw_int4_vs_srd3b)
    dW = W_rot - W_hat_rot
    sig_h = float(((W_rot @ H_rot_d) * W_rot).sum(dtype=torch.float64).item())
    err_h = float(((dW @ H_rot_d) * dW).sum(dtype=torch.float64).item())
    h_sqnr = 10.0 * math.log10(max(sig_h, 1e-30) / max(err_h, 1e-30))

    dense_frac_actual = float(dense_shards * D) / float(N)
    payload_bpw = 4.0 * (1.0 - dense_frac_actual) + 8.0 * dense_frac_actual
    if mode == "k128n32":
        scale_bpw = (1.0 - dense_frac_actual) * (16.0 / (32.0 * 128.0)) + dense_frac_actual * (16.0 / float(K))
    else:
        scale_bpw = 16.0 / float(K)

    return {
        "W_hat_rot": W_hat_rot.to(dtype=torch.bfloat16).cpu(),
        "mu": stats.mu.copy(),
        "su_whitened": stats.su_whitened.copy(),
        "sv": sv_f32.to(dtype=torch.float16).cpu().numpy().copy(),
        "mean_bias": mean_bias,
        "row_perm": row_perm.astype(np.int64),
        "dense_shards": dense_shards,
        "dense_per_shard": D,
        "h_sqnr_db": h_sqnr,
        "payload_bpw": payload_bpw,
        "payload_plus_scale_bpw": payload_bpw + scale_bpw,
        "params": N * K,
    }


def main() -> None:
    t0 = time.perf_counter()

    # Exact same 95 target MLP modules (50.2% params) as bench_srd3b_vs_raw_part2.py
    scan_json = json.loads(Path("research/results/step3_muse_glimmer_30b_scan.json").read_text())
    mlp_14_49 = [
        m for m in scan_json["per_module_ranked"]
        if 14 <= int(m["layer"]) <= 49 and str(m["module"]).startswith("mlp.")
    ]
    mlp_14_49.sort(key=lambda x: x["delta_kld"] / x["params"])
    target_95: List[Tuple[int, str]] = [(int(m["layer"]), str(m["module"])) for m in mlp_14_49[:95]]
    target_95_set = set(target_95)

    # 1. Load ONLY the 321 SRD-4b modules from Pass 1 PTQ state while host RAM is free
    print("[Init] Loading 321 Pass 1 SRD-4b modules...", flush=True)
    p1_ckpt = torch.load(PASS1_DIR / "pass1_ptq_state.pt", map_location="cpu", weights_only=False)
    srd4b_321_ser = {k: v for k, v in p1_ckpt["srd4b_serialized"].items() if k not in target_95_set}
    pass1_meta = p1_ckpt["module_quant_meta"]
    del p1_ckpt
    gc.collect()
    print(f"  Loaded {len(srd4b_321_ser)} SRD-4b modules; target W4A4 = {len(target_95)} MLP mods (50.2%)", flush=True)

    # 2. Load BF16 model across 4 GPUs (free vision tower immediately)
    cfg_hf = transformers.AutoConfig.from_pretrained(str(MODEL_PATH))
    n_layers = int(cfg_hf.text_config.num_hidden_layers)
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

    print("[Init] Loading Muse-Glimmer-1.5-30B across 4 GPUs...", flush=True)
    model = transformers.AutoModelForImageTextToText.from_pretrained(
        str(MODEL_PATH), dtype=torch.bfloat16, device_map=dmap, low_cpu_mem_usage=True,
    )
    model.eval()
    lm = model.model.language_model
    tcfg = lm.config
    for attr in ("vision_tower", "vision_adapter", "vision_projection"):
        if hasattr(model.model, attr):
            setattr(model.model, attr, None)
    gc.collect()

    calib_docs = read_corpus("datasets/muse_glimmer_128k", "calibration", max_length=256)
    test_docs = read_corpus("datasets/muse_glimmer_128k", "test", max_length=512)
    test_items = prepare_doc_items(test_docs, 512, 256)
    val16k_items = prepare_u32_eval_items(Path("datasets/sidecar_v7_mini/corpus/val_16k.u32"), n_seqs=16, seq_len=512, tail_pos=256)

    print("[Phase 1] Computing BF16 eval teachers...", flush=True)
    with torch.no_grad():
        test_cached = compute_bf16_teachers(model, test_items, cache_hidden=False, start_candidate_layer=0, end_candidate_layer=51)
        val16k_cached = compute_bf16_teachers(model, val16k_items, cache_hidden=False, start_candidate_layer=0, end_candidate_layer=51)

    H128_by_dev = {g: sylvester_hadamard(128).to(device=f"cuda:{g}", dtype=torch.float32) for g in range(4)}
    H32_by_dev = {g: sylvester_hadamard(32).to(device=f"cuda:{g}", dtype=torch.float32) for g in range(4)}

    # 3. Stream L0..49 calibration stats and immediately quantize our 3 missing configs per chunk!
    configs = [
        ("raw_i4_k128n32_0pct", "k128n32", 0.00),
        ("raw_i4_k128n32_4pct", "k128n32", 0.04),
        ("raw_i4_perch_4pct", "perch", 0.04),
    ]
    quant_by_cfg: Dict[str, Dict[Tuple[int, str], Dict[str, Any]]] = {c[0]: {} for c in configs}

    cal_state: List[Dict[str, Any]] = []
    with torch.no_grad():
        for doc in list(calib_docs[:64]):
            ids_d = doc.ids[:, :256].to("cuda:0")
            T = int(ids_d.shape[1])
            emb = lm.embed_tokens(ids_d)
            pos_ids = torch.arange(T, device=emb.device).unsqueeze(0)
            mask_kwargs = {"config": tcfg, "inputs_embeds": emb, "attention_mask": None, "cache": None, "position_ids": pos_ids}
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

    print("[Phase 2] Streaming calibration L0..13 (pass-through) + L14..49 (quantize 3 gap configs)...", flush=True)
    with torch.no_grad():
        for l_idx in range(14):
            layer = lm.layers[l_idx]
            ldev = next(layer.parameters()).device
            ltype = tcfg.layer_types[l_idx]
            has_rope = bool(tcfg.layer_rope_theta[l_idx])
            for st in cal_state:
                h_d = st["h"].to(ldev)
                m_d = st["masks"][ltype].to(ldev) if st["masks"][ltype] is not None else None
                pe_d = (st["pos_emb"][0].to(ldev), st["pos_emb"][1].to(ldev)) if has_rope else None
                st["h"] = layer(h_d, attention_mask=m_d, position_embeddings=pe_d, position_ids=st["pos_ids"].to(ldev), cache=None).detach().cpu()

    for l_idx in range(14, 50):
        layer = lm.layers[l_idx]
        ldev = next(layer.parameters()).device
        ltype = tcfg.layer_types[l_idx]
        has_rope = bool(tcfg.layer_rope_theta[l_idx])
        layer_mods = [m for (ll, m) in target_95 if ll == l_idx]
        need_streams = sorted({MOD_TO_STREAM[m] for m in layer_mods})

        acc: Dict[str, Dict[str, Any]] = {}
        hooks = []
        for s_name in need_streams:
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

        # Build stream stats, compute block LDL once per stream, quantize 3 configs, then drop H immediately
        for s_name in need_streams:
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

            stream_st = StreamStats(
                count=cnt,
                mu=mu64.to(dtype=torch.float32).numpy().copy(),
                sigma=sigma64.to(dtype=torch.float32).numpy().copy(),
                d_eff=d_eff.numpy().copy(),
                su_whitened=su_fp16.numpy().copy(),
                su_sign=su_sign.to(dtype=torch.float32).numpy().copy(),
                H_I_whitened=gram.cpu(),
            )
            su_t = torch.from_numpy(stream_st.su_sign).to(device=ldev, dtype=torch.float32)
            H_rot_d = rotate_hessian(gram, su_t, 128, device=ldev, return_device=True, math_mode="fast_fp32")
            L_d, _ = block_ldl(H_rot_d, block_size=32, damp=0.01, device=ldev, return_device=True, math_mode="fast_fp32")

            s_mods = [m for m in layer_mods if MOD_TO_STREAM[m] == s_name]
            for m_name in s_mods:
                W_orig = get_submodule(layer, m_name).weight
                for cfg_name, mode, dfrac in configs:
                    quant_by_cfg[cfg_name][(l_idx, m_name)] = quantize_raw_i4_variant(
                        W_orig, stream_st, L_d, H_rot_d, l_idx, m_name, ldev,
                        mode=mode, dense_top_frac=dfrac,
                    )
            del gram, H_rot_d, L_d, stream_st
        acc.clear()
        if (l_idx - 13) % 6 == 0 or l_idx == 49:
            print(f"  [Layer L{l_idx:02d}] quantized ({time.perf_counter()-t0:.1f}s)", flush=True)
    del cal_state
    gc.collect()
    torch.cuda.empty_cache()

    # 4. Install 321 Pass 1 SRD-4b modules ONCE, then evaluate the 3 missing Full-Model Hybrid configs
    print("\n[Phase 3] Installing 321 Pass 1 SRD-4b modules & evaluating 3 gap Full-Model Hybrid configs...", flush=True)
    for (l_idx, m_name), rec4b in srd4b_321_ser.items():
        g = int(dmap[f"model.language_model.layers.{l_idx}"])
        set_submodule(lm.layers[l_idx], m_name, deserialize_srd_linear(rec4b).to(f"cuda:{g}"))
    del srd4b_321_ser
    gc.collect()
    torch.cuda.empty_cache()

    srd4b_bits = 0.0
    srd4b_params = 0
    for key_str, rec in pass1_meta.items():
        lk = (int(rec["layer"]), str(rec["module"]))
        if lk not in target_95_set:
            srd4b_bits += float(rec["params"]) * float(rec["payload_bpw"])
            srd4b_params += int(rec["params"])

    results: Dict[str, Any] = {
        "setup": "Full-Model Hybrid: 95 W4A4 MLP mods (50.2%) + 321 Pass 1 REAL SRD-4b mods",
        "previous_task886_ref": {
            "Full: SRD-3b 8% + 4b": {
                "w4a4_payload_bpw": 3.402,
                "test": {"kld": 0.11999, "top1": 0.8833, "ppl": 8.2411},
                "val16k": {"kld": 0.08551, "top1": 0.8904, "ppl": 7.4322},
            },
            "Full: Raw i4 perch 8% + 4b": {
                "w4a4_payload_bpw": 4.32,
                "test": {"kld": 0.09075, "top1": 0.8959, "ppl": 8.2464},
                "val16k": {"kld": 0.06186, "top1": 0.9116, "ppl": 7.2513},
            },
            "Full: Raw i4 per128 0% + 4b": {
                "w4a4_payload_bpw": 4.125,
                "test": {"kld": 0.09526, "top1": 0.9042, "ppl": 8.1802},
                "val16k": {"kld": 0.07377, "top1": 0.9058, "ppl": 7.1867},
            },
        },
        "new_results": {},
    }

    for cfg_name, _, _ in configs:
        qmap = quant_by_cfg[cfg_name]
        for (l_idx, m_name), qd in qmap.items():
            g = int(dmap[f"model.language_model.layers.{l_idx}"])
            dev = torch.device(f"cuda:{g}")
            set_submodule(
                lm.layers[l_idx], m_name,
                RawInt4HybridLinear(
                    qd["W_hat_rot"], qd["mu"], qd["su_whitened"], qd["sv"],
                    qd["mean_bias"], qd["row_perm"], qd["dense_shards"], qd["dense_per_shard"],
                    H128_by_dev[g], H32_by_dev[g], dev, clip_a4=0.92,
                ),
            )
        torch.cuda.empty_cache()
        r_test = evaluate_cached_set(model, test_cached, start_layer=0)
        r_val = evaluate_cached_set(model, val16k_cached, start_layer=0)
        h_sqnr = float(np.mean([qd["h_sqnr_db"] for qd in qmap.values()]))
        p95_tot = sum(qd["params"] for qd in qmap.values())
        p95_pay_bpw = sum(qd["params"] * qd["payload_bpw"] for qd in qmap.values()) / p95_tot
        p95_ps_bpw = sum(qd["params"] * qd["payload_plus_scale_bpw"] for qd in qmap.values()) / p95_tot
        trunk_bpw = (srd4b_bits + sum(qd["params"] * qd["payload_plus_scale_bpw"] for qd in qmap.values())) / (srd4b_params + p95_tot)

        print(
            f"  [Full: {cfg_name:20s}] (95m={p95_ps_bpw:.3f}b, trunk={trunk_bpw:.3f}b, H-SQNR={h_sqnr:.2f}dB) | "
            f"test: KLD={r_test['kld']:.5f} Top1={100*r_test['top1']:5.2f}% PPL={r_test['ppl']:.4f} | "
            f"val16k: KLD={r_val['kld']:.5f} Top1={100*r_val['top1']:5.2f}% PPL={r_val['ppl']:.4f}",
            flush=True,
        )
        results["new_results"][cfg_name] = {
            "w4a4_payload_bpw": round(p95_pay_bpw, 4),
            "w4a4_payload_plus_scale_bpw": round(p95_ps_bpw, 4),
            "trunk_avg_bpw": round(trunk_bpw, 4),
            "avg_h_sqnr_db": round(h_sqnr, 3),
            "test": r_test,
            "val16k": r_val,
        }

    results["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\n[Done] Saved to {OUT_JSON} in {results['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
