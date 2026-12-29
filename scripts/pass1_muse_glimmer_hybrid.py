#!/usr/bin/env python3
"""Pass 1: Muse-Glimmer-1.5-30B Hybrid Baseline (30% SRD-3b 8% Dense + 70% SRD-4b 2%/15% Dense)
         + Lightweight QAD (W_dense frozen, BOS-aligned, scale/norm/clip)
         + Full 52-Layer Bottleneck Diagnosis for Pass 2.

Follows docs/srd_hybrid_w4a4_w8a8_spec.md (v2.3) §6.2 strictly.
Saves packed checkpoints and full diagnostic report to:
  research/results/pass1_muse_glimmer_30b/
"""
from __future__ import annotations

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
import torch.utils.checkpoint as ckpt
import transformers
from safetensors import safe_open
from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask

from srd_quark_plugin.codec import load_or_train_codebook, pack_biased_tp_u32
from srd_quark_plugin.config import SRDConfig
from srd_quark_plugin.corpus import read_corpus
from srd_quark_plugin.module import SRDLinear
from srd_quark_plugin.numeric import sum64, sum64_rows
from srd_quark_plugin.pipeline_qad import (
    PipelineStageSpec,
    chunked_lm_head_kl_backward,
    run_1f1b_pipeline_step,
)
from srd_quark_plugin.rotation import make_sign_vector, sylvester_hadamard
from srd_quark_plugin.scaling import QuantizedSRDWeight, build_device_quant_contexts
from srd_quark_plugin.srd3b import (
    SRD3B_DEFAULT_SCALE,
    SRD3B_DEFAULT_SP,
    decode_srd3b_gpu,
    load_srd3b_lib,
    quantize_srd3b_codebook,
    train_srd3b_unit_codebook,
)
from srd_quark_plugin.srd3b_worker import (
    PackedSRD3BModule,
    SRD3BQuantSpec,
    parallel_quantize_srd3b_modules,
)
from srd_quark_plugin.srd4b_worker import parallel_quantize_srd4b_modules

sys.path.insert(0, str(Path(__file__).resolve().parent))
from step3_muse_glimmer_scan import (
    ALL_MODS,
    MOD_TO_STREAM,
    STREAM_GROUPS,
    SRD3BScanLinear,
    StreamStats,
    apply_muse_lm_head,
    compute_bf16_teachers,
    evaluate_cached_set,
    get_submodule,
    prepare_doc_items,
    set_submodule,
)

MODEL_PATH = Path("models/meta-models/Muse-Glimmer-1.5-30B")
OUT_DIR = Path("research/results/pass1_muse_glimmer_30b")
SRD4B_CB_CACHE = OUT_DIR / "srd4b_unit_cb_seed1103.npy"
BOS_TOKEN_ID = 200000


def prepare_u32_eval_items(
    u32_path: Path, n_seqs: int = 16, seq_len: int = 512, tail_pos: int = 256
) -> List[Dict[str, Any]]:
    arr = np.memmap(u32_path, dtype=np.uint32, mode="r")
    stride = 16384
    items: List[Dict[str, Any]] = []
    for i in range(n_seqs):
        off = i * stride
        if off + seq_len > len(arr):
            break
        ids = torch.from_numpy(arr[off:off + seq_len].astype(np.int64).copy()).unsqueeze(0)
        items.append({
            "doc_id": f"val16k_{i}",
            "ids": ids,
            "T": seq_len,
            "tail_pos": tail_pos,
            "targets": ids[0, seq_len - tail_pos:seq_len].contiguous(),
        })
    return items


# =============================================================================
# 0. Atomic Checkpoint & Serialization Helpers (Power-Loss Safe Resume)
# =============================================================================
def _fsync_dir(dir_path: Path) -> None:
    try:
        fd = os.open(str(dir_path), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass


def atomic_torch_save(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    with open(tmp_path, "wb") as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, path)
    _fsync_dir(path.parent)


def atomic_json_save(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    data = (json.dumps(obj, indent=2) + "\n").encode("utf-8")
    with open(tmp_path, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, path)
    _fsync_dir(path.parent)


def load_ckpt(path: Path) -> Any:
    return torch.load(path, map_location="cpu", weights_only=False)


def serialize_srd_linear(mod: SRDLinear) -> Dict[str, Any]:
    if mod.heterogeneous_bands and mod._srd_band_count > 0:
        b0 = getattr(mod, "band_scales_0")
        scale_dtype = "fp16" if b0.dtype == torch.float16 else "fp32"
    elif mod.dense_scales is not None and mod.srd_rows == 0:
        scale_dtype = "fp16" if mod.dense_scales.dtype == torch.float16 else "fp32"
    else:
        scale_dtype = "fp16" if mod.scales.dtype == torch.float16 else "fp32"

    rot_scale_dtype = scale_dtype
    if mod.su is not None:
        rot_scale_dtype = "fp16" if mod.su.dtype == torch.float16 else "fp32"
    elif mod.sv is not None:
        rot_scale_dtype = "fp16" if mod.sv.dtype == torch.float16 else "fp32"

    kwargs = {
        "in_features": mod.in_features,
        "out_features": mod.out_features,
        "dmode": mod.dmode,
        "scale_mode": mod.scale_mode,
        "scale_dtype": scale_dtype,
        "rot_scale_dtype": rot_scale_dtype,
        "group_size": mod.group_size,
        "use_s_in": (mod.s_in is not None),
        "bias": (mod.bias is not None),
        "use_wmma": mod.use_wmma,
        "had_k": mod.had_k,
        "had_n": mod.had_n,
        "has_su": (mod.su is not None),
        "has_sv": (mod.sv is not None),
        "dense_rows": mod.dense_rows,
        "has_inv_row_perm": (mod.inv_row_perm is not None),
        "band_meta": mod.band_meta,
        "band_align": mod.band_align,
        "heterogeneous_bands": mod.heterogeneous_bands,
        "has_act_mu": (mod.act_mu is not None),
        "has_mean_bias": (mod.mean_bias is not None),
    }
    sd = {k: v.detach().cpu() for k, v in mod.state_dict().items()}
    return {"kwargs": kwargs, "state_dict": sd}


def deserialize_srd_linear(rec: Dict[str, Any]) -> SRDLinear:
    mod = SRDLinear(**rec["kwargs"])
    mod.load_state_dict(rec["state_dict"], strict=True)
    return mod


# =============================================================================
# 1. Differentiable Zero-Overhead QAD Wrappers (W_dense & Payloads 100% FROZEN)
# =============================================================================
class SRD3BFrozenDenseQADLinear(nn.Module):
    """Differentiable SRD-3b W4A4 wrapper with BOTH 3-bit payloads AND Dense INT8 weights FROZEN.

    Trainable zero-overhead parameters:
      - srd_scale_delta [S, R] (log-multiplier)
      - dense_scale_delta [S, D] (log-multiplier)
      - su_delta [K], sv_delta [N] (log-multipliers)
      - mean_bias [N]
      - clip_logit (scalar -> clip_a4 in [0.55, 1.05])
    """

    def __init__(
        self,
        data: PackedSRD3BModule,
        tp_d: torch.Tensor,
        H128_d: torch.Tensor,
        H32_d: torch.Tensor,
        device: torch.device,
        *,
        init_clip_a4: float = 0.92,
        lib: Any = None,
    ) -> None:
        super().__init__()
        self.data = data
        self.dev = device
        self.in_features = data.in_features
        self.out_features = data.out_features
        self.dense_shards = data.dense_shards
        self.dense_per_shard = data.dense_per_shard
        self.shard_n = data.out_features // data.dense_shards
        self.srd_per_shard = self.shard_n - data.dense_per_shard
        self.H128 = H128_d
        self.H32 = H32_d

        N, K = data.out_features, data.in_features
        S, D, R = data.dense_shards, data.dense_per_shard, self.srd_per_shard
        K32 = K // 32

        W_srd_list = []
        for s in range(S):
            if R > 0:
                soa = torch.from_numpy(data.srd_payloads_soa[s]).to(device=device)
                pay = soa.reshape(R // 16, K32, 3, 16).permute(0, 3, 1, 2).contiguous().reshape(R, K32, 3)
                q_i8 = decode_srd3b_gpu(pay, tp_d, lib=lib).reshape(R, K).contiguous()
                W_srd_list.append(q_i8)
        self.register_buffer(
            "W_srd_i8",
            torch.stack(W_srd_list, dim=0) if W_srd_list else torch.empty((0,), dtype=torch.int8, device=device),
        )
        if D > 0:
            self.register_buffer("W_dense_i8", torch.from_numpy(data.dense_q_i8.copy()).to(device=device, dtype=torch.int8))
            dense_scl_init = torch.from_numpy(data.dense_scales.astype(np.float32)).to(device=device)
            self.register_buffer("orig_dense_scales", dense_scl_init)
            self.dense_scale_delta = nn.Parameter(torch.zeros_like(dense_scl_init))
        else:
            self.register_buffer("W_dense_i8", None)
            self.register_buffer("orig_dense_scales", None)
            self.dense_scale_delta = None

        self.register_buffer("mu", torch.from_numpy(data.mu).to(device=device, dtype=torch.float32))
        inv_perm = np.empty(N, dtype=np.int64)
        inv_perm[data.row_perm] = np.arange(N, dtype=np.int64)
        self.register_buffer("inv_row_perm", torch.from_numpy(inv_perm).to(device=device))

        srd_scl_init = torch.from_numpy(data.srd_scales.astype(np.float32)).to(device=device)
        self.register_buffer("orig_srd_scales", srd_scl_init)
        self.srd_scale_delta = nn.Parameter(torch.zeros_like(srd_scl_init))

        su_init = torch.from_numpy(data.su_whitened.astype(np.float32)).to(device=device)
        sv_init = torch.from_numpy(data.sv.astype(np.float32)).to(device=device)
        self.register_buffer("orig_su", su_init)
        self.register_buffer("orig_sv", sv_init)
        self.su_delta = nn.Parameter(torch.zeros_like(su_init))
        self.sv_delta = nn.Parameter(torch.zeros_like(sv_init))
        self.mean_bias = nn.Parameter(torch.from_numpy(data.mean_bias.astype(np.float32)).to(device=device))

        p = max(min((init_clip_a4 - 0.55) / 0.50, 0.99), 0.01)
        self.clip_logit = nn.Parameter(torch.tensor(math.log(p / (1.0 - p)), dtype=torch.float32, device=device))

    def clip_ratio_a4(self) -> torch.Tensor:
        return 0.55 + 0.50 * torch.sigmoid(self.clip_logit)

    def effective_srd_scales(self) -> torch.Tensor:
        return self.orig_srd_scales * torch.exp(self.srd_scale_delta.clamp(-1.5, 1.5))

    def effective_dense_scales(self) -> Optional[torch.Tensor]:
        if self.dense_scale_delta is None or self.orig_dense_scales is None:
            return None
        return self.orig_dense_scales * torch.exp(self.dense_scale_delta.clamp(-1.5, 1.5))

    def effective_su(self) -> torch.Tensor:
        return self.orig_su * torch.exp(self.su_delta.clamp(-1.5, 1.5))

    def effective_sv(self) -> torch.Tensor:
        return self.orig_sv * torch.exp(self.sv_delta.clamp(-1.5, 1.5))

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
        scale4 = (amax * clip_a4).clamp_min(1e-8) / 7.0
        u4 = torch.clamp(x_rot / scale4, -7.0, 7.0)
        u4_q = u4 + (torch.round(u4) - u4).detach()
        a4_hat = (u4_q * scale4).reshape(M, K).to(dtype=torch.bfloat16)

        D = self.dense_per_shard
        R = self.srd_per_shard
        S = self.dense_shards
        if D > 0:
            scale8 = amax.clamp_min(1e-8) / 127.0
            u8 = torch.clamp(x_rot / scale8, -127.0, 127.0)
            u8_q = u8 + (torch.round(u8) - u8).detach()
            a8_hat = (u8_q * scale8).reshape(M, K).to(dtype=torch.bfloat16)
            eff_dense_scales = self.effective_dense_scales()
        else:
            a8_hat = None
            eff_dense_scales = None

        eff_srd_scales = self.effective_srd_scales()
        shard_outs: List[torch.Tensor] = []
        for s in range(S):
            if D > 0 and a8_hat is not None and eff_dense_scales is not None:
                raw_d = F.linear(a8_hat, self.W_dense_i8[s].to(dtype=torch.bfloat16)).to(dtype=torch.float32)
                shard_outs.append(raw_d * eff_dense_scales[s].unsqueeze(0))
            if R > 0:
                raw_s = F.linear(a4_hat, self.W_srd_i8[s].to(dtype=torch.bfloat16)).to(dtype=torch.float32)
                shard_outs.append(raw_s * eff_srd_scales[s].unsqueeze(0))

        y_rot = torch.cat(shard_outs, dim=1)
        eff_sv = self.effective_sv()
        y_unrot = F.linear(y_rot.reshape(M, N // 32, 32), self.H32).reshape(M, N) * eff_sv.unsqueeze(0)
        out = y_unrot.index_select(1, self.inv_row_perm) + self.mean_bias.unsqueeze(0)
        return out.reshape(*orig_shape[:-1], N).to(device=x.device, dtype=orig_dtype)

    @torch.no_grad()
    def export_updated_packed(self) -> Tuple[PackedSRD3BModule, float]:
        srd_scl_fp16 = self.effective_srd_scales().detach().to(dtype=torch.float16).cpu().numpy().copy()
        if self.dense_per_shard > 0 and self.dense_scale_delta is not None:
            dense_scl_fp16 = self.effective_dense_scales().detach().to(dtype=torch.float16).cpu().numpy().copy()
        else:
            dense_scl_fp16 = self.data.dense_scales
        updated = PackedSRD3BModule(
            layer_idx=self.data.layer_idx,
            mod_name=self.data.mod_name,
            out_features=self.data.out_features,
            in_features=self.data.in_features,
            dense_shards=self.data.dense_shards,
            dense_per_shard=self.data.dense_per_shard,
            srd_payloads_soa=self.data.srd_payloads_soa,  # 100% FROZEN
            srd_scales=srd_scl_fp16,
            dense_q_i8=self.data.dense_q_i8,              # 100% FROZEN
            dense_scales=dense_scl_fp16,
            mu=self.data.mu,
            su_whitened=self.effective_su().detach().to(dtype=torch.float16).cpu().numpy().copy(),
            sv=self.effective_sv().detach().to(dtype=torch.float16).cpu().numpy().copy(),
            mean_bias=self.mean_bias.detach().to(dtype=torch.float32).cpu().numpy().copy(),
            row_perm=self.data.row_perm,
        )
        return updated, float(self.clip_ratio_a4().item())


class SRD4BFrozenQADLinear(nn.Module):
    """Differentiable zero-overhead QAD wrapper for SRD-4b (frozen weights, trainable sv_delta + mean_bias).

    Folds 100% exactly into SRDLinear.sv and SRDLinear.mean_bias with zero payload changes.
    """

    def __init__(
        self,
        srd_mod: SRDLinear,
        device: torch.device,
        *,
        work_device: Optional[torch.device] = None,
    ) -> None:
        super().__init__()
        self.dev = device
        self.in_features = srd_mod.in_features
        self.out_features = srd_mod.out_features
        wdev = work_device if work_device is not None else device
        # Reconstruct exact unrotated effective weight in BF16 on wdev (avoids FP64 temp peak on GPU 0)
        srd_mod.to(wdev)
        with torch.no_grad():
            w_eff = srd_mod.dequantize_weight(dtype=torch.float32, include_rotation=True).to(device=wdev)
            w_bf16 = w_eff.to(dtype=torch.bfloat16).contiguous().to(device=device)
            if srd_mod.act_mu is not None:
                act_mu_dev = srd_mod.act_mu.detach().to(device=device, dtype=torch.float32).contiguous().clone()
            else:
                act_mu_dev = None
            del w_eff
        self.register_buffer("W_eff_bf16", w_bf16)
        self.register_buffer("act_mu", act_mu_dev)

        self.sv_delta = nn.Parameter(torch.zeros((self.out_features,), dtype=torch.float32, device=device))
        mb_init = (
            srd_mod.mean_bias.detach().to(device=device, dtype=torch.float32).clone()
            if srd_mod.mean_bias is not None
            else torch.zeros((self.out_features,), dtype=torch.float32, device=device)
        )
        self.mean_bias = nn.Parameter(mb_init)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_d = x.to(device=self.dev)
        if self.act_mu is not None:
            # Subtract act_mu in FP32 BEFORE BF16 matmul (matching SRDLinear & avoiding BF16 cancellation/DC bias)
            x_in = (x_d.to(dtype=torch.float32) - self.act_mu).to(dtype=torch.bfloat16)
        else:
            x_in = x_d.to(dtype=torch.bfloat16)
        y = F.linear(x_in, self.W_eff_bf16).to(dtype=torch.float32)
        y = y * torch.exp(self.sv_delta.clamp(-1.5, 1.5)) + self.mean_bias
        return y.to(device=x.device, dtype=orig_dtype)

    @torch.no_grad()
    def fold_into_srd_linear(self, srd_mod: SRDLinear) -> None:
        """Fold trained sv_delta and mean_bias back into SRDLinear buffers (exact)."""
        mult_orig = torch.exp(self.sv_delta.detach().clamp(-1.5, 1.5)).cpu()
        if srd_mod.sv is not None:
            if srd_mod.inv_row_perm is not None:
                inv_p = srd_mod.inv_row_perm.detach().cpu()
                # out[orig] = y_unrot[inv_p[orig]] -> sv[inv_p[orig]] scales out[orig]
                mult_perm = torch.empty_like(mult_orig)
                mult_perm[inv_p] = mult_orig
            else:
                mult_perm = mult_orig
            sv_new = (srd_mod.sv.detach().cpu().float() * mult_perm).to(dtype=srd_mod.sv.dtype)
            srd_mod.sv.copy_(sv_new.to(device=srd_mod.sv.device))
        if srd_mod.mean_bias is not None:
            srd_mod.mean_bias.copy_(self.mean_bias.detach().to(device=srd_mod.mean_bias.device, dtype=srd_mod.mean_bias.dtype))


def self_test_srd4b_fold(tp_i8: np.ndarray, tp_biased_u32: np.ndarray, cfg4b: SRDConfig) -> None:
    """Verify SRD4BFrozenQADLinear fold_into_srd_linear matches SRDLinear.forward."""
    dev = torch.device("cuda:0")
    torch.manual_seed(42)
    lin = nn.Linear(256, 128, bias=False, device=dev, dtype=torch.float32)
    x = torch.randn((16, 256), device=dev, dtype=torch.float32)
    mu = x.mean(dim=0)
    std = x.std(dim=0)
    xc = x - mu
    H = (xc.t() @ xc) / float(x.shape[0])
    test_cfg = SRDConfig(
        dmode=0, preset="fast", scale_mode="per_channel", scale_dtype="fp16",
        use_hadamard=True, hadamard_k=128, hadamard_n=32, hadamard_rms_scale=False,
        use_act_whitening=True, use_ldlq=True, use_n_banding=True,
        n_band_ratios=(0.20, 0.80), n_band_presets=("fast", "fast"),
        n_band_scale_modes=("per_channel", "per_channel"),
        n_band_dense_top_frac=0.25, n_band_srd_row_order="orig",
        math_mode="fast_fp32", use_wmma=False,
    )
    srd_mod, _ = SRDLinear.from_linear(
        lin, tp_i8, test_cfg, act_mean=mu, act_std=std, hessian=H, hessian_is_centered=True,
        layer_name="selftest", tp_biased_u32=tp_biased_u32,
    )
    srd_mod = srd_mod.to(dev)
    qad_mod = SRD4BFrozenQADLinear(srd_mod, dev)
    with torch.no_grad():
        qad_mod.sv_delta.copy_(torch.randn_like(qad_mod.sv_delta) * 0.05)
        qad_mod.mean_bias.add_(torch.randn_like(qad_mod.mean_bias) * 0.02)
        y_qad = qad_mod(x)
        qad_mod.fold_into_srd_linear(srd_mod)
        y_srd = srd_mod(x)
        srd_mod.use_wmma = True
        y_wmma = srd_mod(x)
        # Also verify exact bit-identical serialize/deserialize round-trip for checkpoint resume
        srd_rt = deserialize_srd_linear(serialize_srd_linear(srd_mod)).to(dev)
        y_rt = srd_rt(x)
    rel = float((y_qad - y_srd).norm().item() / y_srd.norm().clamp_min(1e-8).item())
    rel_w = float((y_qad - y_wmma).norm().item() / y_wmma.norm().clamp_min(1e-8).item())
    rt_diff = float((y_wmma - y_rt).abs().max().item())
    assert rel < 5e-3 and rel_w < 2e-2, f"SRD4BFrozenQADLinear fold mismatch: rel={rel}, rel_wmma={rel_w}"
    assert rt_diff == 0.0, f"SRDLinear serialize/deserialize round-trip mismatch: max_diff={rt_diff}"
    print(f"[SelfTest] SRD4BFrozenQADLinear fold & ckpt round-trip verified: rel_l2={rel:.5f}, rel_wmma={rel_w:.5f}, rt_diff={rt_diff:.1e}", flush=True)


# =============================================================================
# 2. BOS-Aligned Training Corpus Sampling & Batched Teacher Precomputation
# =============================================================================
def sample_bos_aligned_train_sequences(
    u32_path: Path,
    n_seqs: int,
    seq_len: int = 1024,
    bos_frac: float = 0.5,
    seed: int = 2026,
) -> List[torch.Tensor]:
    """Sample n_seqs diverse slices from train_16k.u32; prepend BOS to bos_frac of them."""
    arr = np.memmap(u32_path, dtype=np.uint32, mode="r")
    n_total_16k = len(arr) // 16384
    rng = np.random.default_rng(seed)
    seq_indices = np.linspace(0, n_total_16k - 1, n_seqs, dtype=np.int64)
    rng.shuffle(seq_indices)
    seqs: List[torch.Tensor] = []
    for idx, s_idx in enumerate(seq_indices):
        max_off = 16384 - seq_len
        off = int(s_idx) * 16384 + int(rng.integers(0, max_off))
        if idx < int(n_seqs * bos_frac):
            body = arr[off:off + seq_len - 1].astype(np.int64)
            ids_np = np.empty(seq_len, dtype=np.int64)
            ids_np[0] = BOS_TOKEN_ID
            ids_np[1:] = body
        else:
            ids_np = arr[off:off + seq_len].astype(np.int64).copy()
        seqs.append(torch.from_numpy(ids_np))
    rng.shuffle(seqs)
    return seqs


@torch.no_grad()
def precompute_teacher_topk_batched(
    model: nn.Module,
    train_seqs: List[torch.Tensor],
    batch_size: int = 2,
    top_k: int = 64,
    shard_dir: Optional[Path] = None,
    shard_size: int = 512,
) -> List[Dict[str, torch.Tensor]]:
    """Precompute BF16 teacher top-K probabilities + tail mass in mini-batches with sharded resume."""
    out: List[Dict[str, torch.Tensor]] = []
    t0 = time.perf_counter()
    n = len(train_seqs)
    if shard_dir is not None:
        shard_dir.mkdir(parents=True, exist_ok=True)

    for sh_start in range(0, n, shard_size):
        sh_end = min(sh_start + shard_size, n)
        shard_path = shard_dir / f"teacher_shard_{sh_start:04d}_{sh_end:04d}.pt" if shard_dir is not None else None
        if shard_path is not None and shard_path.exists():
            sh_entries = load_ckpt(shard_path)
            out.extend(sh_entries)
            print(f"  [Resume] Loaded teacher shard {sh_start:04d}..{sh_end:04d} ({len(sh_entries)} seqs) from {shard_path.name}", flush=True)
            continue

        sh_out: List[Dict[str, torch.Tensor]] = []
        t_sh = time.perf_counter()
        for start in range(sh_start, sh_end, batch_size):
            batch = train_seqs[start:min(start + batch_size, sh_end)]
            ids_b = torch.stack(batch, dim=0)  # [B, T]
            logits = model(input_ids=ids_b.to("cuda:0"), use_cache=False).logits  # [B, T, V] on GPU 3
            for bi in range(ids_b.shape[0]):
                lp = F.log_softmax(logits[bi].float(), dim=-1)
                top_lp, top_idx = torch.topk(lp, k=top_k, dim=-1)
                top_p = torch.exp(top_lp)
                top_p_sum64 = sum64_rows(torch.exp(top_lp.to(dtype=torch.float64))).to(
                    device=top_lp.device, dtype=torch.float32
                )
                tail_p = (1.0 - top_p_sum64).clamp_min(1e-7)
                tail_lp = torch.log(tail_p)
                sh_out.append({
                    "ids": batch[bi],
                    "top_idx": top_idx.to(dtype=torch.int32).cpu(),
                    "top_p": top_p.to(dtype=torch.float16).cpu(),
                    "top_lp": top_lp.to(dtype=torch.float16).cpu(),
                    "tail_p": tail_p.to(dtype=torch.float32).cpu(),
                    "tail_lp": tail_lp.to(dtype=torch.float32).cpu(),
                })
            del logits
            done_in_sh = len(sh_out)
            done_tot = sh_start + done_in_sh
            if done_tot % 256 == 0 or done_tot == sh_end:
                elapsed = time.perf_counter() - t_sh
                print(
                    f"  Precomputed teacher top-{top_k}: {done_tot}/{n} "
                    f"(shard {done_in_sh}/{sh_end-sh_start} in {elapsed:.1f}s, {done_in_sh*ids_b.shape[1]/elapsed:.0f} tok/s)",
                    flush=True,
                )
        if shard_path is not None:
            atomic_torch_save(sh_out, shard_path)
            print(f"  [Checkpoint] Saved teacher shard -> {shard_path.name}", flush=True)
        out.extend(sh_out)
    torch.cuda.empty_cache()
    print(f"  All {len(out)} teacher sequences ready (elapsed {time.perf_counter()-t0:.1f}s)", flush=True)
    return out


def forward_checkpointed_hidden_batched(model: nn.Module, ids_b_cpu: torch.Tensor) -> torch.Tensor:
    """Gradient-checkpointed forward across 4 GPUs returning final hidden states [B, T, H] on GPU 3."""
    lm = model.model.language_model
    tcfg = lm.config
    n_layers = tcfg.num_hidden_layers

    ids_d = ids_b_cpu.to("cuda:0")
    B, T = int(ids_d.shape[0]), int(ids_d.shape[1])
    with torch.no_grad():
        emb = lm.embed_tokens(ids_d)
        pos_ids = torch.arange(T, device=emb.device).unsqueeze(0).expand(B, T)
        mask_kwargs = {"config": tcfg, "inputs_embeds": emb, "attention_mask": None, "cache": None, "position_ids": pos_ids}
        masks = {
            "full_attention": create_causal_mask(**mask_kwargs),
            "sliding_attention": create_sliding_window_causal_mask(**mask_kwargs),
        }
        pos_emb = lm.rotary_emb(emb, pos_ids)

    pos_ids_cpu = pos_ids.cpu()
    pos_emb_cpu = (pos_emb[0].cpu(), pos_emb[1].cpu())
    masks_cpu = {k: (v.cpu() if v is not None else None) for k, v in masks.items()}

    h = emb.detach().requires_grad_(True)
    cur_dev = emb.device
    pos_ids_d = pos_ids
    pos_emb_d = pos_emb
    masks_d = masks

    for i in range(n_layers):
        layer = lm.layers[i]
        ldev = next(layer.parameters()).device
        if ldev != cur_dev:
            h = h.to(ldev)
            pos_ids_d = pos_ids_cpu.to(ldev)
            pos_emb_d = (pos_emb_cpu[0].to(ldev), pos_emb_cpu[1].to(ldev))
            masks_d = {k: (v.to(ldev) if v is not None else None) for k, v in masks_cpu.items()}
            cur_dev = ldev

        m_in = masks_d[tcfg.layer_types[i]]
        pe_in = pos_emb_d if tcfg.layer_rope_theta[i] else None

        def _make_layer_fn(lay: nn.Module, am: Optional[torch.Tensor], pe: Optional[Tuple[torch.Tensor, torch.Tensor]], pids: torch.Tensor):
            def _fn(x_in: torch.Tensor) -> torch.Tensor:
                return lay(x_in, attention_mask=am, position_embeddings=pe, position_ids=pids, cache=None)
            return _fn

        h = ckpt.checkpoint(_make_layer_fn(layer, m_in, pe_in, pos_ids_d), h, use_reentrant=False)

    return h


def compute_batched_kl_loss(
    model: nn.Module,
    hidden_b: torch.Tensor,  # [B, T, H] on GPU 3
    t_entries: Sequence[Dict[str, torch.Tensor]],
    skip_first_pos: int = 4,
) -> torch.Tensor:
    """Chunked-by-batch lm_head + exact 65-way forward-KL loss (masking first skip_first_pos tokens)."""
    dev = hidden_b.device
    losses: List[torch.Tensor] = []
    for bi, t_entry in enumerate(t_entries):
        logits = apply_muse_lm_head(model, hidden_b[bi:bi + 1])[0]  # [T, V]
        logits_sl = logits[skip_first_pos:]
        lp_s = F.log_softmax(logits_sl.float(), dim=-1)
        t_idx = t_entry["top_idx"][skip_first_pos:].to(device=dev, dtype=torch.long)
        t_lp = t_entry["top_lp"][skip_first_pos:].to(device=dev, dtype=torch.float32)
        t_p = torch.exp(t_lp)
        tail_p = (
            (1.0 - sum64_rows(t_p.to(dtype=torch.float64)))
            .clamp_min(0.0)
            .to(device=dev, dtype=torch.float32)
        )
        pos_tail = tail_p > 1e-7
        tail_lp = torch.log(tail_p.clamp_min(1e-7))

        lp_s_top = lp_s.gather(-1, t_idx)
        p_s_top_sum = torch.exp(lp_s_top).sum(dim=-1).clamp(max=1.0 - 1e-6)
        lp_s_tail = torch.log1p(-p_s_top_sum)
        tail_kl = torch.where(pos_tail, tail_p * (tail_lp - lp_s_tail), torch.zeros_like(tail_p))
        kl_tok = (t_p * (t_lp - lp_s_top)).sum(dim=-1) + tail_kl
        losses.append(kl_tok.mean())
    return torch.stack(losses).mean()


def build_qad_1f1b_stages(
    model: nn.Module,
    dmap: Dict[str, Any],
    micro_bs: int,
    seq_len: int,
) -> Tuple[List[PipelineStageSpec], Dict[int, Dict[str, Any]]]:
    """Build 4-GPU 1F1B ``PipelineStageSpec`` list with pre-cached masks and RoPE per GPU."""
    lm = model.model.language_model
    tcfg = lm.config
    n_layers = int(tcfg.num_hidden_layers)

    # Group contiguous decoder layers by their assigned GPU index (preserving layer order)
    stage_groups: List[Tuple[int, List[int]]] = []
    for i in range(n_layers):
        g = int(dmap[f"model.language_model.layers.{i}"])
        if not stage_groups or stage_groups[-1][0] != g:
            stage_groups.append((g, [i]))
        else:
            stage_groups[-1][1].append(i)

    # Precompute shape-fixed causal/sliding masks and RoPE embeddings ONCE for (micro_bs, seq_len)
    with torch.no_grad():
        dev0 = torch.device(f"cuda:{stage_groups[0][0]}")
        dummy_ids = torch.zeros((micro_bs, seq_len), dtype=torch.long, device=dev0)
        dummy_emb = lm.embed_tokens(dummy_ids)
        pos_ids = torch.arange(seq_len, device=dev0).unsqueeze(0).expand(micro_bs, seq_len).contiguous()
        mask_kwargs = {
            "config": tcfg,
            "inputs_embeds": dummy_emb,
            "attention_mask": None,
            "cache": None,
            "position_ids": pos_ids,
        }
        masks_cpu = {
            "full_attention": create_causal_mask(**mask_kwargs),
            "sliding_attention": create_sliding_window_causal_mask(**mask_kwargs),
        }
        masks_cpu = {k: (v.detach().cpu() if v is not None else None) for k, v in masks_cpu.items()}
        pos_emb = lm.rotary_emb(dummy_emb, pos_ids)
        pos_emb_cpu = (pos_emb[0].detach().cpu(), pos_emb[1].detach().cpu())
        pos_ids_cpu = pos_ids.detach().cpu()
        del dummy_ids, dummy_emb, pos_ids, pos_emb

    stage_cache: Dict[int, Dict[str, Any]] = {}
    stages: List[PipelineStageSpec] = []

    for s_idx, (gpu_id, layer_ids) in enumerate(stage_groups):
        dev = torch.device(f"cuda:{gpu_id}")
        s_pos_ids = pos_ids_cpu.to(dev)
        s_pos_emb = (pos_emb_cpu[0].to(dev), pos_emb_cpu[1].to(dev))
        s_masks = {k: (v.to(dev) if v is not None else None) for k, v in masks_cpu.items()}
        stage_cache[gpu_id] = {
            "pos_ids": s_pos_ids,
            "pos_emb": s_pos_emb,
            "masks": s_masks,
            "layers": layer_ids,
        }

        def _make_stage_fwd(
            stage_i: int,
            s_dev: torch.device,
            l_ids: List[int],
            pids: torch.Tensor,
            pemb: Tuple[torch.Tensor, torch.Tensor],
            smasks: Dict[str, Optional[torch.Tensor]],
        ):
            def _fwd(inp_arg: Any, _mb_idx: int) -> torch.Tensor:
                if stage_i == 0:
                    ids_d = torch.stack([e["ids"] for e in inp_arg], dim=0).to(s_dev, non_blocking=True)
                    with torch.no_grad():
                        emb = lm.embed_tokens(ids_d)
                    h = emb.detach().requires_grad_(True)
                else:
                    h = inp_arg
                for li in l_ids:
                    lay = lm.layers[li]
                    m_in = smasks[tcfg.layer_types[li]]
                    pe_in = pemb if tcfg.layer_rope_theta[li] else None

                    def _make_layer_fn(
                        _lay: nn.Module,
                        _am: Optional[torch.Tensor],
                        _pe: Optional[Tuple[torch.Tensor, torch.Tensor]],
                        _pids: torch.Tensor,
                    ):
                        def _fn(x_in: torch.Tensor) -> torch.Tensor:
                            return _lay(x_in, attention_mask=_am, position_embeddings=_pe, position_ids=_pids, cache=None)
                        return _fn

                    h = ckpt.checkpoint(_make_layer_fn(lay, m_in, pe_in, pids), h, use_reentrant=False)
                return h

            return _fwd

        stages.append(
            PipelineStageSpec(
                device=dev,
                forward_fn=_make_stage_fwd(s_idx, dev, layer_ids, s_pos_ids, s_pos_emb, s_masks),
            )
        )

    return stages, stage_cache


# =============================================================================
# 3. Hidden-State Trajectory Capture & Safetensors Layer Loader (Bottleneck Diag)
# =============================================================================
@torch.no_grad()
def capture_layer_hidden_states(model: nn.Module, eval_items: Sequence[Dict[str, Any]], max_docs: int = 8) -> List[torch.Tensor]:
    """Capture mean-pooled or tail hidden states at every layer 0..51 on eval_items[:max_docs]."""
    lm = model.model.language_model
    tcfg = lm.config
    n_layers = tcfg.num_hidden_layers
    per_layer: List[List[torch.Tensor]] = [[] for _ in range(n_layers)]

    for item in eval_items[:max_docs]:
        ids_d = item["ids"].to("cuda:0")
        T = int(ids_d.shape[1])
        tail = int(item["tail_pos"])
        emb = lm.embed_tokens(ids_d)
        pos_ids = torch.arange(T, device=emb.device).unsqueeze(0)
        mask_kwargs = {"config": tcfg, "inputs_embeds": emb, "attention_mask": None, "cache": None, "position_ids": pos_ids}
        masks = {
            "full_attention": create_causal_mask(**mask_kwargs),
            "sliding_attention": create_sliding_window_causal_mask(**mask_kwargs),
        }
        pos_emb = lm.rotary_emb(emb, pos_ids)
        pos_ids_cpu = pos_ids.cpu()
        pos_emb_cpu = (pos_emb[0].cpu(), pos_emb[1].cpu())
        masks_cpu = {k: (v.cpu() if v is not None else None) for k, v in masks.items()}

        h = emb
        for i in range(n_layers):
            layer = lm.layers[i]
            ldev = next(layer.parameters()).device
            m_d = masks_cpu[tcfg.layer_types[i]].to(ldev) if masks_cpu[tcfg.layer_types[i]] is not None else None
            pe_d = (pos_emb_cpu[0].to(ldev), pos_emb_cpu[1].to(ldev)) if tcfg.layer_rope_theta[i] else None
            h = layer(h.to(ldev), attention_mask=m_d, position_embeddings=pe_d, position_ids=pos_ids_cpu.to(ldev), cache=None)
            # Store last 64 tail positions in FP16 on CPU (~52 * 8 * 64 * 6656 * 2B = 354 MB total)
            per_layer[i].append(h[0, -64:, :].detach().to(dtype=torch.float16).cpu())

    return [torch.cat(chunks, dim=0) for chunks in per_layer]


def load_bf16_layer_weights_from_disk(model_path: Path, weight_map: Dict[str, str], layer_idx: int) -> Dict[str, torch.Tensor]:
    """Load the 8 original BF16 Linear weights for one layer directly from safetensors on NVMe."""
    by_shard: Dict[str, List[Tuple[str, str]]] = {}
    for m_name in ALL_MODS:
        key = f"model.language_model.layers.{layer_idx}.{m_name}.weight"
        shard = weight_map[key]
        by_shard.setdefault(shard, []).append((m_name, key))
    out: Dict[str, torch.Tensor] = {}
    for shard, pairs in by_shard.items():
        with safe_open(str(model_path / shard), framework="pt", device="cpu") as f:
            for m_name, key in pairs:
                out[m_name] = f.get_tensor(key)
    return out


# =============================================================================
# 4. Main Pass 1 Pipeline
# =============================================================================
def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # --- Build Pass 1 layer partition (30% SRD-3b MLP in L14..49, 70% SRD-4b) ---
    scan_json = json.loads(Path("research/results/step3_muse_glimmer_30b_scan.json").read_text())
    total_params = int(scan_json["total_text_params"])
    mlp_14_49 = [
        m for m in scan_json["per_module_ranked"]
        if 14 <= int(m["layer"]) <= 49 and str(m["module"]).startswith("mlp.")
    ]
    mlp_14_49.sort(key=lambda x: x["delta_kld"] / x["params"])

    srd3b_set: set[Tuple[int, str]] = set()
    srd3b_list: List[Tuple[int, str]] = []
    cum_3b = 0
    for m in mlp_14_49:
        key = (int(m["layer"]), str(m["module"]))
        srd3b_set.add(key)
        srd3b_list.append(key)
        cum_3b += int(m["params"])
        if cum_3b / float(total_params) >= 0.30:
            break

    print(
        f"[Plan] Pass 1 Hybrid: {len(srd3b_list)} SRD-3b modules ({100*cum_3b/total_params:.2f}% params, 8% Dense, 4096/2048) "
        f"+ {52*8 - len(srd3b_list)} SRD-4b modules ({100*(1 - cum_3b/total_params):.2f}% params, 2%/15%/8% Dense)",
        flush=True,
    )

    # --- Configure SRD-3b & SRD-4b specs (exact §6.2 Pass 1 table) ---
    srd3b_spec = SRD3BQuantSpec(
        dense_top_frac=0.08,
        use_3band_glim=True,
        quality_g_lim=4096,
        balanced_g_lim=2048,
        ratios=(0.20, 0.80),
        hessian_row_sens=True,
        had_k=128,
        had_n=32,
        math_mode="fast_fp32",
    )
    cfg4b = SRDConfig(
        dmode=0,
        preset="balanced",
        scale_mode="per_channel",
        scale_dtype="fp16",
        use_hadamard=True,
        hadamard_k=128,
        hadamard_n=32,
        hadamard_seed=2026,
        hadamard_rms_scale=False,
        use_act_whitening=True,
        use_ldlq=True,
        ldlq_damp=0.01,
        ldlq_intra_block_hessian_weight=True,
        ldlq_weighted_refine_m=4,
        use_n_banding=True,
        n_band_ratios=(0.20, 0.80),
        n_band_presets=("quality", "balanced"),
        n_band_scale_modes=("per_channel", "per_channel"),
        n_band_dense_top_frac=0.02,
        n_band_srd_row_order="orig",
        math_mode="fast_fp32",
        use_wmma=True,
        layer_overrides=(
            {"pattern": ["*layers.[0-3].self_attn.o_proj", "*layers.[0-3].mlp.down_proj", "*layers.3.self_attn.*"], "n_band_dense_top_frac": 0.15},
            {"pattern": ["*layers.7.self_attn.*", "*layers.11.self_attn.*", "*layers.5.mlp.*", "*layers.6.mlp.*", "*layers.9.mlp.*", "*layers.13.mlp.*"], "n_band_dense_top_frac": 0.15},
            {"pattern": "*layers.19.self_attn.o_proj", "n_band_dense_top_frac": 0.15},
            {"pattern": ["*layers.50.self_attn.o_proj", "*layers.50.mlp.down_proj", "*layers.51.self_attn.o_proj", "*layers.51.mlp.down_proj"], "n_band_dense_top_frac": 0.08},
        ),
    )

    # --- Prepare codebooks & GPU contexts ---
    print("[Init] Preparing SRD-3b & SRD-4b codebooks and 4-GPU contexts...", flush=True)
    lib3b = load_srd3b_lib()
    cb3b_unit = train_srd3b_unit_codebook(n_samples=1_000_000, n_iters=50, seed=1103, device="cuda:0")
    _, tp3b_u16 = quantize_srd3b_codebook(cb3b_unit, scale=SRD3B_DEFAULT_SCALE, sp=SRD3B_DEFAULT_SP)
    tp3b_by_dev = {g: torch.from_numpy(tp3b_u16.copy()).to(f"cuda:{g}") for g in range(4)}

    _, tp4b_i8 = load_or_train_codebook(
        SRD4B_CB_CACHE, cfg4b.resolved_base_scale(), cfg4b.resolved_sp(), device="cuda:0",
    )
    tp4b_biased_u32 = pack_biased_tp_u32(tp4b_i8)
    self_test_srd4b_fold(tp4b_i8, tp4b_biased_u32, cfg4b)

    devices = [torch.device(f"cuda:{g}") for g in range(4)]

    H128_by_dev = {g: sylvester_hadamard(128).to(device=f"cuda:{g}", dtype=torch.float32) for g in range(4)}
    H32_by_dev = {g: sylvester_hadamard(32).to(device=f"cuda:{g}", dtype=torch.float32) for g in range(4)}

    # Checkpoint paths
    teacher_shard_dir = OUT_DIR / "teacher_shards"
    chunk_dir = OUT_DIR / "chunks"
    ptq_ckpt_path = OUT_DIR / "pass1_ptq_state.pt"
    ptq_eval_path = OUT_DIR / "phase3_ptq_eval.json"
    qad_resume_path = OUT_DIR / "phase4_qad_resume.pt"
    qad_ckpt_path = OUT_DIR / "pass1_qad_state.pt"
    diag_progress_path = OUT_DIR / "phase6_diag_progress.json"

    # --- Load Muse-Glimmer-1.5-30B across 4 GPUs ---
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

    # --- Phase 1: Eval Teachers + Hidden Trajectory + Sharded BOS-Aligned 2.1M-token Train Teachers ---
    calib_docs = read_corpus("datasets/muse_glimmer_128k", "calibration", max_length=256)
    test_docs = read_corpus("datasets/muse_glimmer_128k", "test", max_length=512)
    test_items = prepare_doc_items(test_docs, 512, 256)
    val16k_items = prepare_u32_eval_items(Path("datasets/sidecar_v7_mini/corpus/val_16k.u32"), n_seqs=16, seq_len=512, tail_pos=256)

    n_train_seqs = 2048  # 2048 x 1024 = 2,097,152 tokens (2.1M tok)
    train_seq_len = 1024
    train_seqs = sample_bos_aligned_train_sequences(
        Path("datasets/sidecar_v7_mini/corpus/train_16k.u32"),
        n_seqs=n_train_seqs, seq_len=train_seq_len, bos_frac=0.5, seed=2026,
    )

    print(f"\n[Phase 1] Computing BF16 eval teachers (~40s) + sharded train teachers ({n_train_seqs}x{train_seq_len} = {n_train_seqs*train_seq_len:,} tok)...", flush=True)
    t_p1 = time.perf_counter()
    test_cached = compute_bf16_teachers(model, test_items, cache_hidden=False, start_candidate_layer=0, end_candidate_layer=51)
    val16k_cached = compute_bf16_teachers(model, val16k_items, cache_hidden=False, start_candidate_layer=0, end_candidate_layer=51)
    bf16_test = evaluate_cached_set(model, test_cached, start_layer=0)
    bf16_val16k = evaluate_cached_set(model, val16k_cached, start_layer=0)
    print(f"  BF16 test.jsonl: PPL={bf16_test['ppl']:.4f} | val_16k: PPL={bf16_val16k['ppl']:.4f}", flush=True)

    bf16_hidden_traj = capture_layer_hidden_states(model, test_items, max_docs=8)
    if qad_ckpt_path.exists():
        print("  [Resume] Post-QAD checkpoint exists -> skipping Phase 1 train teachers", flush=True)
    else:
        # Compute & persist train teachers in 512-seq shards, then drop from RAM until Phase 4
        _tmp_teachers = precompute_teacher_topk_batched(
            model, train_seqs, batch_size=2, top_k=64, shard_dir=teacher_shard_dir, shard_size=512,
        )
        del _tmp_teachers
        gc.collect()
    print(f"  Phase 1 finished in {time.perf_counter()-t_p1:.1f}s", flush=True)

    # --- Fast-path Resume directly to Phase 6 if Post-QAD checkpoint already exists ---
    seqs_per_step = 32  # 32 x 1024 = 32,768 tok/opt_step (invariant across micro_bs for ckpt compat)
    micro_bs = int(os.environ.get("PASS1_MICRO_BS", "4"))
    if micro_bs < 1 or seqs_per_step % micro_bs != 0:
        raise ValueError(f"PASS1_MICRO_BS must divide {seqs_per_step}, got {micro_bs}")
    grad_accum = seqs_per_step // micro_bs
    use_1f1b = os.environ.get("PASS1_USE_1F1B", "1").strip().lower() not in ("0", "false", "no", "off")
    lm_token_chunk = int(os.environ.get("PASS1_LM_CHUNK", "512"))
    total_opt_steps = n_train_seqs // seqs_per_step  # 64 steps = 2,097,152 tok

    if qad_ckpt_path.exists():
        print(f"\n[Resume] Found post-QAD checkpoint {qad_ckpt_path} -> skipping Phases 2-5!", flush=True)
        qad_ckpt = load_ckpt(qad_ckpt_path)
        updated_3b: Dict[Tuple[int, str], PackedSRD3BModule] = qad_ckpt["srd3b_packed"]
        learned_clips: Dict[str, float] = qad_ckpt["learned_clips"]
        packed_4b: Dict[Tuple[int, str], SRDLinear] = {
            k: deserialize_srd_linear(rec) for k, rec in qad_ckpt["srd4b_serialized"].items()
        }
        module_quant_meta: Dict[str, Dict[str, Any]] = qad_ckpt["module_quant_meta"]
        avg_payload_bpw: float = float(qad_ckpt["avg_payload_bpw"])
        ptq_hip_test = qad_ckpt["ptq_hip_test"]
        ptq_hip_val = qad_ckpt["ptq_hip_val"]
        s0_qad_test = qad_ckpt["s0_qad_test"]
        s0_qad_val = qad_ckpt["s0_qad_val"]
        history: List[Dict[str, Any]] = qad_ckpt["qad_history"]
        n_train_params: int = int(qad_ckpt["n_train_params"])
        final_hip_test = qad_ckpt["final_hip_test"]
        final_hip_val = qad_ckpt["final_hip_val"]

        for (l_idx, m_name), upd_data in updated_3b.items():
            g = int(dmap[f"model.language_model.layers.{l_idx}"])
            clip_val = float(learned_clips[f"L{l_idx}.{m_name}"])
            set_submodule(
                lm.layers[l_idx], m_name,
                SRD3BScanLinear(upd_data, tp3b_by_dev[g], torch.device(f"cuda:{g}"), clip_ratio_a4=clip_val, lib=lib3b),
            )
        for (l_idx, m_name), srd_mod in packed_4b.items():
            g = int(dmap[f"model.language_model.layers.{l_idx}"])
            set_submodule(lm.layers[l_idx], m_name, srd_mod.to(f"cuda:{g}"))
        norm_sd = qad_ckpt["norm_weights"]
        for name, mod in lm.named_modules():
            if name in norm_sd and hasattr(mod, "weight") and isinstance(mod.weight, nn.Parameter):
                mod.weight.data.copy_(norm_sd[name].to(device=mod.weight.device, dtype=mod.weight.dtype))
        torch.cuda.empty_cache()
        print(
            f"  [Restored FINAL REAL HIP] test:   KLD={final_hip_test['kld']:.5f} Top1={100*final_hip_test['top1']:5.2f}%\n"
            f"  [Restored FINAL REAL HIP] val16k: KLD={final_hip_val['kld']:.5f} Top1={100*final_hip_val['top1']:5.2f}%",
            flush=True,
        )
    else:
        # --- Phase 2: Memory-Safe Streaming 4-Layer-Chunk Calibration + 4-GPU LPT Quantization (Resumable per chunk!) ---
        if ptq_ckpt_path.exists():
            print(f"\n[Phase 2] [Resume] Loading completed PTQ checkpoint from {ptq_ckpt_path}...", flush=True)
            ptq_ckpt = load_ckpt(ptq_ckpt_path)
            packed_3b = ptq_ckpt["srd3b_packed"]
            packed_4b = {k: deserialize_srd_linear(rec) for k, rec in ptq_ckpt["srd4b_serialized"].items()}
            module_quant_meta = ptq_ckpt["module_quant_meta"]
            avg_payload_bpw = float(ptq_ckpt["avg_payload_bpw"])
            print(
                f"  Loaded {len(packed_3b)} SRD-3b + {len(packed_4b)} SRD-4b modules | avg_payload_bpw = {avg_payload_bpw:.4f}",
                flush=True,
            )
        else:
            print("\n[Phase 2] Streaming 4-layer chunks: Calib + 4-GPU LPT Quantization (57 SRD-3b + 359 SRD-4b)...", flush=True)
            t_p2 = time.perf_counter()
            chunk_dir.mkdir(parents=True, exist_ok=True)
            chunk_size = 4
            chunk_ranges = [(s, min(s + chunk_size, n_layers)) for s in range(0, n_layers, chunk_size)]
            chunk_paths = {
                (s, e): chunk_dir / f"chunk_L{s:02d}_L{e-1:02d}.pt" for s, e in chunk_ranges
            }
            missing_chunks = [(s, e) for s, e in chunk_ranges if not chunk_paths[(s, e)].exists()]
            last_missing_end = max((e for _, e in missing_chunks), default=0)
            print(
                f"  Chunk resume status: {len(chunk_ranges) - len(missing_chunks)}/{len(chunk_ranges)} chunks already on disk",
                flush=True,
            )

            ctx4b = build_device_quant_contexts(tp4b_i8, cfg4b, devices) if missing_chunks else {}

            # Only build cal_state if at least one chunk still needs calibration/quantization
            cal_state: List[Dict[str, Any]] = []
            if missing_chunks:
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

            packed_3b: Dict[Tuple[int, str], PackedSRD3BModule] = {}
            packed_4b = {}
            module_quant_meta = {}

            for c_start, c_end in chunk_ranges:
                tc0 = time.perf_counter()
                c_path = chunk_paths[(c_start, c_end)]

                if c_path.exists():
                    ck = load_ckpt(c_path)
                    packed_3b.update(ck["srd3b_packed"])
                    for k, rec in ck["srd4b_serialized"].items():
                        packed_4b[k] = deserialize_srd_linear(rec)
                    module_quant_meta.update(ck["module_quant_meta"])
                    # Advance cal_state through BF16 layers if later chunks still need quantization
                    if c_end < last_missing_end:
                        with torch.no_grad():
                            for l_idx in range(c_start, c_end):
                                layer = lm.layers[l_idx]
                                ldev = next(layer.parameters()).device
                                ltype = tcfg.layer_types[l_idx]
                                has_rope = bool(tcfg.layer_rope_theta[l_idx])
                                for st in cal_state:
                                    h_d = st["h"].to(ldev)
                                    m_d = st["masks"][ltype].to(ldev) if st["masks"][ltype] is not None else None
                                    pe_d = (st["pos_emb"][0].to(ldev), st["pos_emb"][1].to(ldev)) if has_rope else None
                                    st["h"] = layer(h_d, attention_mask=m_d, position_embeddings=pe_d, position_ids=st["pos_ids"].to(ldev), cache=None).detach().cpu()
                    print(
                        f"  [Chunk L{c_start:02d}..L{c_end-1:02d}] [Resume] loaded from {c_path.name} in {time.perf_counter()-tc0:.1f}s "
                        f"(3b={len(ck['srd3b_packed'])}, 4b={len(ck['srd4b_serialized'])})",
                        flush=True,
                    )
                    continue

                # 2a. Capture calibration stats for layers [c_start .. c_end)
                chunk_stats_3b: Dict[int, Dict[str, StreamStats]] = {}
                chunk_H_centered: Dict[Tuple[int, str], torch.Tensor] = {}
                chunk_mu: Dict[Tuple[int, str], torch.Tensor] = {}
                chunk_std: Dict[Tuple[int, str], torch.Tensor] = {}

                for l_idx in range(c_start, c_end):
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
                            st_a = acc.get(s_name)
                            if st_a is None:
                                st_a = {
                                    "count": 0,
                                    "sum": torch.zeros((K,), dtype=torch.float64, device=ldev),
                                    "sumsq": torch.zeros((K,), dtype=torch.float64, device=ldev),
                                    "gram": torch.zeros((K, K), dtype=torch.float32, device=ldev),
                                }
                                acc[s_name] = st_a
                            xt = x2d.to(dtype=torch.float64).transpose(0, 1).contiguous()
                            st_a["sum"] += sum64_rows(xt).to(ldev)
                            st_a["sumsq"] += sum64_rows(xt * xt).to(ldev)
                            xf32 = x2d.to(dtype=torch.float32)
                            st_a["gram"].addmm_(xf32.t(), xf32)
                            st_a["count"] += M
                        return _hook

                    for s_name, m_list in STREAM_GROUPS.items():
                        hooks.append(get_submodule(layer, m_list[0]).register_forward_pre_hook(make_hook(s_name)))

                    with torch.no_grad():
                        for st in cal_state:
                            h_d = st["h"].to(ldev)
                            m_d = st["masks"][ltype].to(ldev) if st["masks"][ltype] is not None else None
                            pe_d = (st["pos_emb"][0].to(ldev), st["pos_emb"][1].to(ldev)) if has_rope else None
                            st["h"] = layer(h_d, attention_mask=m_d, position_embeddings=pe_d, position_ids=st["pos_ids"].to(ldev), cache=None).detach().cpu()

                    for h in hooks:
                        h.remove()

                    layer_streams: Dict[str, StreamStats] = {}
                    for s_name, st_a in acc.items():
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

                        # Centered unwhitened covariance (for SRD-4b)
                        gram = st_a["gram"] / float(cnt)
                        mu_d = mu64.to(device=ldev, dtype=torch.float32)
                        gram.addr_(mu_d, mu_d, alpha=-1.0)
                        gram = 0.5 * (gram + gram.t())
                        H_cent_cpu = gram.cpu()

                        # Centered whitened covariance (for SRD-3b)
                        inv_d = (1.0 / d_eff).to(device=ldev, dtype=torch.float32)
                        gram.mul_(inv_d[:, None]).mul_(inv_d[None, :])
                        gram = 0.5 * (gram + gram.t())
                        H_white_cpu = gram.cpu()

                        chunk_H_centered[(l_idx, s_name)] = H_cent_cpu
                        chunk_mu[(l_idx, s_name)] = mu64.to(dtype=torch.float32)
                        chunk_std[(l_idx, s_name)] = sigma64.to(dtype=torch.float32)
                        layer_streams[s_name] = StreamStats(
                            count=cnt,
                            mu=mu64.to(dtype=torch.float32).numpy().copy(),
                            sigma=sigma64.to(dtype=torch.float32).numpy().copy(),
                            d_eff=d_eff.numpy().copy(),
                            su_whitened=su_fp16.numpy().copy(),
                            su_sign=su_sign.to(dtype=torch.float32).numpy().copy(),
                            H_I_whitened=H_white_cpu,
                        )
                    chunk_stats_3b[l_idx] = layer_streams
                    acc.clear()
                    torch.cuda.empty_cache()

                chunk_packed_3b: Dict[Tuple[int, str], PackedSRD3BModule] = {}
                chunk_packed_4b_ser: Dict[Tuple[int, str], Dict[str, Any]] = {}
                chunk_meta: Dict[str, Dict[str, Any]] = {}

                # 2b. Dispatch SRD-3b modules in this 4-layer chunk across all 4 GPUs
                chunk_3b_mods = [(l, m) for l in range(c_start, c_end) for m in ALL_MODS if (l, m) in srd3b_set]
                if chunk_3b_mods:
                    pk3, ws3 = parallel_quantize_srd3b_modules(
                        lm.layers, chunk_stats_3b, chunk_3b_mods, tp3b_u16,
                        spec=srd3b_spec, devices=devices, group_by_stream=True, lib=lib3b,
                    )
                    for (l_idx, m_name), pdata in pk3.items():
                        packed_3b[(l_idx, m_name)] = pdata
                        chunk_packed_3b[(l_idx, m_name)] = pdata
                        full_name = f"model.language_model.layers.{l_idx}.{m_name}"
                        tot_r = pdata.out_features
                        den_r = pdata.dense_shards * pdata.dense_per_shard
                        dfrac = den_r / float(tot_r)
                        meta_entry = {
                            "tier": "srd3b",
                            "layer": l_idx,
                            "module": m_name,
                            "params": int(pdata.out_features * pdata.in_features),
                            "dense_frac": round(dfrac, 4),
                            "payload_bpw": round((1.0 - dfrac) * 3.0 + dfrac * 8.0, 4),
                        }
                        module_quant_meta[full_name] = meta_entry
                        chunk_meta[full_name] = meta_entry

                # 2c. Dispatch SRD-4b modules in this 4-layer chunk across all 4 GPUs
                chunk_4b_targets: List[Tuple[str, nn.Linear]] = []
                act_mean_map: Dict[str, torch.Tensor] = {}
                act_std_map: Dict[str, torch.Tensor] = {}
                hessian_map: Dict[str, torch.Tensor] = {}
                key_lookup: Dict[str, Tuple[int, str]] = {}

                for l_idx in range(c_start, c_end):
                    for m_name in ALL_MODS:
                        if (l_idx, m_name) in srd3b_set:
                            continue
                        full_name = f"model.language_model.layers.{l_idx}.{m_name}"
                        lin = get_submodule(lm.layers[l_idx], m_name)
                        s_name = MOD_TO_STREAM[m_name]
                        chunk_4b_targets.append((full_name, lin))
                        act_mean_map[full_name] = chunk_mu[(l_idx, s_name)]
                        act_std_map[full_name] = chunk_std[(l_idx, s_name)]
                        hessian_map[full_name] = chunk_H_centered[(l_idx, s_name)]
                        key_lookup[full_name] = (l_idx, m_name)

                if chunk_4b_targets:
                    q4_map, ws4 = parallel_quantize_srd4b_modules(
                        chunk_4b_targets, tp4b_i8, cfg4b,
                        act_mean_map=act_mean_map,
                        act_std_map=act_std_map,
                        hessian_map=hessian_map,
                        hessian_is_centered=True,
                        keep_w_hat=False,
                        devices=devices,
                        device_contexts=ctx4b,
                    )
                    for full_name, q4 in q4_map.items():
                        l_idx, m_name = key_lookup[full_name]
                        srd_mod = SRDLinear.from_quantized(q4, tp4b_biased_u32, bias=None, use_wmma=True)
                        packed_4b[(l_idx, m_name)] = srd_mod  # kept on CPU until install
                        chunk_packed_4b_ser[(l_idx, m_name)] = serialize_srd_linear(srd_mod)
                        dfrac = float(srd_mod.dense_rows) / float(srd_mod.out_features)
                        meta_entry = {
                            "tier": "srd4b",
                            "layer": l_idx,
                            "module": m_name,
                            "params": int(srd_mod.out_features * srd_mod.in_features),
                            "dense_frac": round(dfrac, 4),
                            "payload_bpw": round((1.0 - dfrac) * 4.0 + dfrac * 8.0, 4),
                            "effective_bpw": round(srd_mod.effective_bpw(), 4),
                            "sqnr_db": round(float(q4.sqnr_db), 3) if q4.sqnr_db is not None else None,
                        }
                        module_quant_meta[full_name] = meta_entry
                        chunk_meta[full_name] = meta_entry

                # Atomically checkpoint this 4-layer chunk to NVMe before moving on!
                atomic_torch_save(
                    {
                        "layers": list(range(c_start, c_end)),
                        "srd3b_packed": chunk_packed_3b,
                        "srd4b_serialized": chunk_packed_4b_ser,
                        "module_quant_meta": chunk_meta,
                    },
                    c_path,
                )

                # Free chunk Grams immediately!
                chunk_stats_3b.clear()
                chunk_H_centered.clear()
                chunk_mu.clear()
                chunk_std.clear()
                gc.collect()
                torch.cuda.empty_cache()

                print(
                    f"  [Chunk L{c_start:02d}..L{c_end-1:02d}] done & saved -> {c_path.name} in {time.perf_counter()-tc0:.1f}s "
                    f"(3b={len(chunk_3b_mods)}, 4b={len(chunk_4b_targets)}, total_elapsed={time.perf_counter()-t_p2:.1f}s)",
                    flush=True,
                )

            cal_state.clear()
            ctx4b.clear()
            gc.collect()
            torch.cuda.empty_cache()

            # Compute overall Pass 1 effective bpw
            tot_p_meta = sum(v["params"] for v in module_quant_meta.values())
            avg_payload_bpw = sum(v["params"] * v["payload_bpw"] for v in module_quant_meta.values()) / float(tot_p_meta)
            print(f"\n[Phase 2 Done] All 416 modules quantized in {time.perf_counter()-t_p2:.1f}s | avg_payload_bpw = {avg_payload_bpw:.4f}", flush=True)

            # Save combined PTQ state checkpoint atomically before QAD
            atomic_torch_save(
                {
                    "srd3b_packed": packed_3b,
                    "srd4b_serialized": {k: serialize_srd_linear(v) for k, v in packed_4b.items()},
                    "module_quant_meta": module_quant_meta,
                    "avg_payload_bpw": avg_payload_bpw,
                },
                ptq_ckpt_path,
            )
            print(f"  [Checkpoint] Saved PTQ checkpoint -> {ptq_ckpt_path}", flush=True)

        # --- Phase 3: Step 0 REAL HIP Evaluation (SRD3BScanLinear + SRDLinear use_wmma=True) ---
        if ptq_eval_path.exists():
            ptq_eval = json.loads(ptq_eval_path.read_text())
            ptq_hip_test = ptq_eval["ptq_hip_test"]
            ptq_hip_val = ptq_eval["ptq_hip_val"]
            print(
                f"\n[Phase 3] [Resume] Loaded Step 0 REAL HIP eval from {ptq_eval_path.name}: "
                f"test Top1={100*ptq_hip_test['top1']:5.2f}%, val16k Top1={100*ptq_hip_val['top1']:5.2f}%",
                flush=True,
            )
        else:
            print("\n[Phase 3] Installing REAL HIP hybrid modules & evaluating Step 0 PTQ...", flush=True)
            for (l_idx, m_name), pdata in packed_3b.items():
                g = int(dmap[f"model.language_model.layers.{l_idx}"])
                set_submodule(
                    lm.layers[l_idx], m_name,
                    SRD3BScanLinear(pdata, tp3b_by_dev[g], torch.device(f"cuda:{g}"), clip_ratio_a4=0.92, lib=lib3b),
                )
            for (l_idx, m_name), srd_mod in packed_4b.items():
                g = int(dmap[f"model.language_model.layers.{l_idx}"])
                set_submodule(lm.layers[l_idx], m_name, srd_mod.to(f"cuda:{g}"))
            torch.cuda.empty_cache()

            with torch.no_grad():
                ptq_hip_test = evaluate_cached_set(model, test_cached, start_layer=0)
                ptq_hip_val = evaluate_cached_set(model, val16k_cached, start_layer=0)
            atomic_json_save({"ptq_hip_test": ptq_hip_test, "ptq_hip_val": ptq_hip_val}, ptq_eval_path)
            print(
                f"  [Step 0 REAL HIP] test:   KLD={ptq_hip_test['kld']:.5f} Top1={100*ptq_hip_test['top1']:5.2f}% Top5={100*ptq_hip_test['top5']:5.2f}% PPL={ptq_hip_test['ppl']:.4f}\n"
                f"  [Step 0 REAL HIP] val16k: KLD={ptq_hip_val['kld']:.5f} Top1={100*ptq_hip_val['top1']:5.2f}% Top5={100*ptq_hip_val['top5']:5.2f}% PPL={ptq_hip_val['ppl']:.4f}",
                flush=True,
            )

        # --- Phase 4: Pass 1 Lightweight QAD (W_dense FROZEN, BOS-aligned, 2.1M tok, batch=32K tok, Resumable every 8 steps!) ---
        print("\n[Phase 4] Installing differentiable Pass 1 QAD modules (W_dense & payloads 100% FROZEN)...", flush=True)
        for p in model.parameters():
            p.requires_grad_(False)

        # Free ALL old BF16 / REAL HIP modules & WMMA tile caches from GPU VRAM BEFORE allocating QAD buffers!
        for l_idx in range(n_layers):
            for m_name in ALL_MODS:
                set_submodule(lm.layers[l_idx], m_name, nn.Identity())
        for srd_mod in packed_4b.values():
            srd_mod.to("cpu")
            srd_mod._wmma_tiles = None
            srd_mod._wmma_tiles_device = None
        gc.collect()
        torch.cuda.empty_cache()

        qad_3b_mods: Dict[Tuple[int, str], SRD3BFrozenDenseQADLinear] = {}
        qad_4b_mods: Dict[Tuple[int, str], SRD4BFrozenQADLinear] = {}

        for (l_idx, m_name) in sorted(packed_3b.keys()):
            pdata = packed_3b[(l_idx, m_name)]
            g = int(dmap[f"model.language_model.layers.{l_idx}"])
            qmod = SRD3BFrozenDenseQADLinear(
                pdata, tp3b_by_dev[g], H128_by_dev[g], H32_by_dev[g],
                torch.device(f"cuda:{g}"), init_clip_a4=0.92, lib=lib3b,
            )
            set_submodule(lm.layers[l_idx], m_name, qmod)
            qad_3b_mods[(l_idx, m_name)] = qmod

        prev_l = -1
        for (l_idx, m_name) in sorted(packed_4b.keys()):
            srd_mod = packed_4b[(l_idx, m_name)]
            g = int(dmap[f"model.language_model.layers.{l_idx}"])
            # Offload FP64 unrotation temporaries for GPU 0 (which holds embed_tokens + 13 full SRD-4b layers) to GPU 2
            wdev = torch.device("cuda:2") if g == 0 else torch.device(f"cuda:{g}")
            qmod = SRD4BFrozenQADLinear(srd_mod, torch.device(f"cuda:{g}"), work_device=wdev)
            srd_mod.to("cpu")  # free GPU copy of SRDLinear during QAD
            srd_mod._wmma_tiles = None
            srd_mod._wmma_tiles_device = None
            set_submodule(lm.layers[l_idx], m_name, qmod)
            qad_4b_mods[(l_idx, m_name)] = qmod
            if l_idx != prev_l:
                torch.cuda.empty_cache()
                prev_l = l_idx
        torch.cuda.empty_cache()

        norm_named: List[Tuple[str, nn.Parameter]] = []
        for name, mod in lm.named_modules():
            if "norm" in name.lower() and hasattr(mod, "weight") and isinstance(mod.weight, nn.Parameter):
                mod.weight.data = mod.weight.data.float()
                mod.weight.requires_grad_(True)
                norm_named.append((name, mod.weight))
        norm_params: List[nn.Parameter] = [p for _, p in norm_named]

        p_3b_srd_scl, p_3b_den_scl, p_3b_rot, p_3b_bias, p_3b_clip = [], [], [], [], []
        for key in sorted(qad_3b_mods.keys()):
            qm = qad_3b_mods[key]
            p_3b_srd_scl.append(qm.srd_scale_delta)
            if qm.dense_scale_delta is not None:
                p_3b_den_scl.append(qm.dense_scale_delta)
            p_3b_rot.extend([qm.su_delta, qm.sv_delta])
            p_3b_bias.append(qm.mean_bias)
            p_3b_clip.append(qm.clip_logit)

        p_4b_sv, p_4b_bias = [], []
        for key in sorted(qad_4b_mods.keys()):
            qm = qad_4b_mods[key]
            p_4b_sv.append(qm.sv_delta)
            p_4b_bias.append(qm.mean_bias)

        param_groups = [
            {"params": p_3b_srd_scl, "lr": 1.0e-3, "weight_decay": 0.0},
            {"params": p_3b_den_scl, "lr": 5.0e-4, "weight_decay": 0.0},
            {"params": p_3b_rot,     "lr": 5.0e-4, "weight_decay": 0.0},
            {"params": p_3b_bias,    "lr": 1.0e-4, "weight_decay": 0.0},
            {"params": p_3b_clip,    "lr": 3.0e-3, "weight_decay": 0.0},
            {"params": p_4b_sv,      "lr": 3.0e-4, "weight_decay": 0.0},
            {"params": p_4b_bias,    "lr": 1.0e-4, "weight_decay": 0.0},
            {"params": norm_params,  "lr": 2.0e-4, "weight_decay": 0.0},
        ]
        n_train_params = sum(p.numel() for g in param_groups for p in g["params"])
        print(f"  Trainable zero-overhead params: {n_train_params:,} ({100*n_train_params/total_params:.3f}% of text params)", flush=True)

        opt = torch.optim.AdamW(param_groups, betas=(0.9, 0.95), eps=1e-8)
        warmup_steps = 6

        def lr_lambda(step: int) -> float:
            if step < warmup_steps:
                return float(step + 1) / float(warmup_steps)
            prog = float(step - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
            return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
        all_trainable = [p for g in param_groups for p in g["params"]]

        # Load sharded train teachers for QAD
        teacher_train = precompute_teacher_topk_batched(
            model, train_seqs, batch_size=2, top_k=64, shard_dir=teacher_shard_dir, shard_size=512,
        )

        history = []
        start_step = 1
        if qad_resume_path.exists():
            qres = load_ckpt(qad_resume_path)
            start_step = int(qres["opt_step"]) + 1
            history = list(qres["history"])
            s0_qad_test = qres["s0_qad_test"]
            s0_qad_val = qres["s0_qad_val"]
            with torch.no_grad():
                for key, st3 in qres["srd3b_qad_params"].items():
                    qm = qad_3b_mods[key]
                    qm.srd_scale_delta.copy_(st3["srd_scale_delta"].to(qm.dev))
                    if qm.dense_scale_delta is not None and st3["dense_scale_delta"] is not None:
                        qm.dense_scale_delta.copy_(st3["dense_scale_delta"].to(qm.dev))
                    qm.su_delta.copy_(st3["su_delta"].to(qm.dev))
                    qm.sv_delta.copy_(st3["sv_delta"].to(qm.dev))
                    qm.mean_bias.copy_(st3["mean_bias"].to(qm.dev))
                    qm.clip_logit.copy_(st3["clip_logit"].to(qm.dev))
                for key, st4 in qres["srd4b_qad_params"].items():
                    qm = qad_4b_mods[key]
                    qm.sv_delta.copy_(st4["sv_delta"].to(qm.dev))
                    qm.mean_bias.copy_(st4["mean_bias"].to(qm.dev))
                for name, p in norm_named:
                    p.copy_(qres["norm_weights"][name].to(device=p.device, dtype=p.dtype))
            opt.load_state_dict(qres["opt_state_dict"])
            sched.load_state_dict(qres["sched_state_dict"])
            print(
                f"  [Resume] Restored QAD state at step {start_step - 1}/{total_opt_steps} from {qad_resume_path.name} "
                f"(history={len(history)} evals)",
                flush=True,
            )
        else:
            with torch.no_grad():
                s0_qad_test = evaluate_cached_set(model, test_cached, start_layer=0)
                s0_qad_val = evaluate_cached_set(model, val16k_cached, start_layer=0)
            print(
                f"  [Step 0 QAD-sim ] test:   KLD={s0_qad_test['kld']:.5f} Top1={100*s0_qad_test['top1']:5.2f}%\n"
                f"  [Step 0 QAD-sim ] val16k: KLD={s0_qad_val['kld']:.5f} Top1={100*s0_qad_val['top1']:5.2f}%",
                flush=True,
            )

        qad_stages, qad_stage_cache = (
            build_qad_1f1b_stages(model, dmap, micro_bs=micro_bs, seq_len=train_seq_len)
            if use_1f1b
            else ([], {})
        )
        print(
            f"\n[Phase 4 Train] steps {start_step}..{total_opt_steps} x {seqs_per_step*train_seq_len:,} tok/step "
            f"= {total_opt_steps*seqs_per_step*train_seq_len:,} total tokens "
            f"(mode={'1F1B-4GPU' if use_1f1b else 'sequential'}, micro_bs={micro_bs}, grad_accum={grad_accum}, lm_chunk={lm_token_chunk})...",
            flush=True,
        )
        t_tr0 = time.perf_counter()

        for opt_step in range(start_step, total_opt_steps + 1):
            opt.zero_grad(set_to_none=True)
            base_seq = (opt_step - 1) * seqs_per_step
            step_microbatches = [
                teacher_train[base_seq + acc_i * micro_bs : base_seq + (acc_i + 1) * micro_bs]
                for acc_i in range(grad_accum)
            ]
            if use_1f1b:
                def _loss_bwd_mb(h_out: torch.Tensor, mb_idx: int) -> float:
                    return chunked_lm_head_kl_backward(
                        h_out,
                        lambda hc: apply_muse_lm_head(model, hc),
                        step_microbatches[mb_idx],
                        grad_scale=1.0 / float(grad_accum),
                        skip_first_pos=4,
                        token_chunk_size=lm_token_chunk,
                    )

                step_loss = run_1f1b_pipeline_step(
                    qad_stages, step_microbatches, _loss_bwd_mb, stage_via_cpu=True
                )
            else:
                step_loss = 0.0
                for acc_i in range(grad_accum):
                    entries = step_microbatches[acc_i]
                    ids_b = torch.stack([e["ids"] for e in entries], dim=0)
                    hidden_b = forward_checkpointed_hidden_batched(model, ids_b)
                    step_loss += chunked_lm_head_kl_backward(
                        hidden_b,
                        lambda hc: apply_muse_lm_head(model, hc),
                        entries,
                        grad_scale=1.0 / float(grad_accum),
                        skip_first_pos=4,
                        token_chunk_size=lm_token_chunk,
                    )
                    del hidden_b

            grad_norm_sq = 0.0
            for p in all_trainable:
                if p.grad is not None:
                    grad_norm_sq += float(p.grad.detach().float().pow(2).sum().item())
            grad_norm = math.sqrt(grad_norm_sq)
            if grad_norm > 1.0:
                scale = 1.0 / (grad_norm + 1e-6)
                for p in all_trainable:
                    if p.grad is not None:
                        p.grad.mul_(scale)

            opt.step()
            sched.step()

            if opt_step % 4 == 0 or opt_step in (1, 2):
                clips = [float(qm.clip_ratio_a4().item()) for qm in qad_3b_mods.values()]
                dt_tr = time.perf_counter() - t_tr0
                tok_done = opt_step * seqs_per_step * train_seq_len
                tok_since_resume = (opt_step - start_step + 1) * seqs_per_step * train_seq_len
                print(
                    f"  step {opt_step:2d}/{total_opt_steps} ({tok_done/1e6:.2f}M tok) | train_KL={step_loss:.5f} | gnorm={grad_norm:.3f} "
                    f"| clip_a4=[{min(clips):.2f}, {sum(clips)/len(clips):.2f}, {max(clips):.2f}] | {tok_since_resume/dt_tr:.0f} tok/s | {dt_tr:.0f}s",
                    flush=True,
                )

            if opt_step in (8, 16, 32, 48, total_opt_steps):
                with torch.no_grad():
                    mt = evaluate_cached_set(model, test_cached, start_layer=0)
                    mv = evaluate_cached_set(model, val16k_cached, start_layer=0)
                rec = {"step": opt_step, "tokens": opt_step * seqs_per_step * train_seq_len, "train_kl": step_loss, "test": mt, "val16k": mv}
                history.append(rec)
                print(
                    f"  >>> [Eval step {opt_step:2d}] test:   KLD={mt['kld']:.5f} Top1={100*mt['top1']:5.2f}% Top5={100*mt['top5']:5.2f}% PPL={mt['ppl']:.4f}\n"
                    f"  >>> [Eval step {opt_step:2d}] val16k: KLD={mv['kld']:.5f} Top1={100*mv['top1']:5.2f}% Top5={100*mv['top5']:5.2f}% PPL={mv['ppl']:.4f}",
                    flush=True,
                )

            if opt_step % 8 == 0 or opt_step == total_opt_steps:
                atomic_torch_save(
                    {
                        "opt_step": opt_step,
                        "history": history,
                        "s0_qad_test": s0_qad_test,
                        "s0_qad_val": s0_qad_val,
                        "srd3b_qad_params": {
                            key: {
                                "srd_scale_delta": qm.srd_scale_delta.detach().cpu(),
                                "dense_scale_delta": qm.dense_scale_delta.detach().cpu() if qm.dense_scale_delta is not None else None,
                                "su_delta": qm.su_delta.detach().cpu(),
                                "sv_delta": qm.sv_delta.detach().cpu(),
                                "mean_bias": qm.mean_bias.detach().cpu(),
                                "clip_logit": qm.clip_logit.detach().cpu(),
                            }
                            for key, qm in qad_3b_mods.items()
                        },
                        "srd4b_qad_params": {
                            key: {
                                "sv_delta": qm.sv_delta.detach().cpu(),
                                "mean_bias": qm.mean_bias.detach().cpu(),
                            }
                            for key, qm in qad_4b_mods.items()
                        },
                        "norm_weights": {name: p.detach().cpu() for name, p in norm_named},
                        "opt_state_dict": opt.state_dict(),
                        "sched_state_dict": sched.state_dict(),
                    },
                    qad_resume_path,
                )
                print(f"  [Checkpoint] Saved QAD resume state @ step {opt_step}/{total_opt_steps} -> {qad_resume_path.name}", flush=True)

        qad_stage_cache.clear()
        teacher_train.clear()
        opt.state.clear()
        gc.collect()

        # --- Phase 5: Fold Back into REAL HIP (SRD3BScanLinear + SRDLinear use_wmma=True) & Verify ---
        print("\n[Phase 5] Packing trained params into REAL HIP modules & verifying final Pass 1 accuracy...", flush=True)
        for p in norm_params:
            p.data = p.data.to(dtype=torch.bfloat16)

        updated_3b = {}
        learned_clips = {}
        for key in list(qad_3b_mods.keys()):
            l_idx, m_name = key
            qmod = qad_3b_mods.pop(key)
            g = int(dmap[f"model.language_model.layers.{l_idx}"])
            upd_data, clip_val = qmod.export_updated_packed()
            updated_3b[key] = upd_data
            learned_clips[f"L{l_idx}.{m_name}"] = round(clip_val, 4)
            set_submodule(
                lm.layers[l_idx], m_name,
                SRD3BScanLinear(upd_data, tp3b_by_dev[g], torch.device(f"cuda:{g}"), clip_ratio_a4=clip_val, lib=lib3b),
            )
            del qmod
        for key in list(qad_4b_mods.keys()):
            l_idx, m_name = key
            qmod = qad_4b_mods.pop(key)
            g = int(dmap[f"model.language_model.layers.{l_idx}"])
            srd_mod = packed_4b[key]
            qmod.fold_into_srd_linear(srd_mod)
            set_submodule(lm.layers[l_idx], m_name, nn.Identity())
            del qmod
            set_submodule(lm.layers[l_idx], m_name, srd_mod.to(f"cuda:{g}"))

        qad_3b_mods.clear()
        qad_4b_mods.clear()
        gc.collect()
        torch.cuda.empty_cache()

        with torch.no_grad():
            final_hip_test = evaluate_cached_set(model, test_cached, start_layer=0)
            final_hip_val = evaluate_cached_set(model, val16k_cached, start_layer=0)
        print(
            f"  [FINAL REAL HIP] test:   KLD={final_hip_test['kld']:.5f} Top1={100*final_hip_test['top1']:5.2f}% Top5={100*final_hip_test['top5']:5.2f}% PPL={final_hip_test['ppl']:.4f}\n"
            f"  [FINAL REAL HIP] val16k: KLD={final_hip_val['kld']:.5f} Top1={100*final_hip_val['top1']:5.2f}% Top5={100*final_hip_val['top5']:5.2f}% PPL={final_hip_val['ppl']:.4f}",
            flush=True,
        )

        # Save Post-QAD Pass 1 checkpoint atomically
        norm_sd = {name: mod.weight.detach().cpu() for name, mod in lm.named_modules() if "norm" in name.lower() and hasattr(mod, "weight") and isinstance(mod.weight, nn.Parameter)}
        atomic_torch_save(
            {
                "srd3b_packed": updated_3b,
                "learned_clips": learned_clips,
                "srd4b_serialized": {k: serialize_srd_linear(v) for k, v in packed_4b.items()},
                "norm_weights": norm_sd,
                "module_quant_meta": module_quant_meta,
                "avg_payload_bpw": avg_payload_bpw,
                "ptq_hip_test": ptq_hip_test,
                "ptq_hip_val": ptq_hip_val,
                "s0_qad_test": s0_qad_test,
                "s0_qad_val": s0_qad_val,
                "qad_history": history,
                "n_train_params": n_train_params,
                "final_hip_test": final_hip_test,
                "final_hip_val": final_hip_val,
            },
            qad_ckpt_path,
        )
        print(f"  [Checkpoint] Saved Pass 1 post-QAD checkpoint -> {qad_ckpt_path}", flush=True)

    # --- Phase 6: 52-Layer Bottleneck Diagnosis (Hidden SQNR + Leave-One-Out dKLD for Pass 2, Resumable!) ---
    print("\n[Phase 6] Running 52-layer Bottleneck Diagnosis for Pass 2...", flush=True)
    t_p6 = time.perf_counter()

    diag_prog: Dict[str, Any] = {}
    if diag_progress_path.exists():
        diag_prog = json.loads(diag_progress_path.read_text())
        print(
            f"  [Resume] Loaded Phase 6 progress: {len(diag_prog.get('loo_layers', {}))}/52 layers, "
            f"{len(diag_prog.get('loo_modules_done_layers', []))}/12 module-LOO layers",
            flush=True,
        )

    # 6a. Layer-wise hidden-state SQNR trajectory
    if "hidden_sqnr_per_layer" in diag_prog:
        hidden_sqnr_per_layer = diag_prog["hidden_sqnr_per_layer"]
    else:
        pass1_hidden_traj = capture_layer_hidden_states(model, test_items, max_docs=8)
        hidden_sqnr_per_layer = []
        for l_idx in range(n_layers):
            ref = bf16_hidden_traj[l_idx].to(dtype=torch.float64)
            cur = pass1_hidden_traj[l_idx].to(dtype=torch.float64)
            sig_e = float(sum64(ref * ref))
            err_e = float(sum64((ref - cur) * (ref - cur)))
            sqnr = 10.0 * math.log10(sig_e / max(err_e, 1e-30))
            hidden_sqnr_per_layer.append({"layer": l_idx, "sqnr_db": round(sqnr, 3)})
        diag_prog["hidden_sqnr_per_layer"] = hidden_sqnr_per_layer
        atomic_json_save(diag_prog, diag_progress_path)

    # 6b. Exact Leave-One-Out Layer Revert-to-BF16 dKLD on test.jsonl (all 52 layers!)
    wmap = json.loads((MODEL_PATH / "model.safetensors.index.json").read_text())["weight_map"]
    base_kld = float(final_hip_test["kld"])
    base_top1 = float(final_hip_test["top1"])
    loo_layers_map: Dict[str, Dict[str, Any]] = dict(diag_prog.get("loo_layers", {}))

    for l_idx in range(n_layers):
        if str(l_idx) in loo_layers_map:
            continue
        layer = lm.layers[l_idx]
        ldev = torch.device(f"cuda:{int(dmap[f'model.language_model.layers.{l_idx}'])}")
        bf16_w = load_bf16_layer_weights_from_disk(MODEL_PATH, wmap, l_idx)
        saved_q: Dict[str, nn.Module] = {}
        for m_name in ALL_MODS:
            saved_q[m_name] = get_submodule(layer, m_name)
            w = bf16_w[m_name].to(device=ldev, dtype=torch.bfloat16)
            lin = nn.Linear(w.shape[1], w.shape[0], bias=False, device=ldev, dtype=torch.bfloat16)
            lin.weight.data.copy_(w)
            set_submodule(layer, m_name, lin)
        with torch.no_grad():
            mt = evaluate_cached_set(model, test_cached, start_layer=0)
        for m_name, qm in saved_q.items():
            set_submodule(layer, m_name, qm)
        del bf16_w, saved_q
        kld_gain = base_kld - float(mt["kld"])
        top1_gain = float(mt["top1"]) - base_top1
        n_3b = sum(1 for m in ALL_MODS if (l_idx, m) in srd3b_set)
        loo_layers_map[str(l_idx)] = {
            "layer": l_idx,
            "layer_type": tcfg.layer_types[l_idx],
            "num_srd3b_mods": n_3b,
            "kld_if_bf16": round(float(mt["kld"]), 5),
            "kld_recovery": round(kld_gain, 5),
            "top1_if_bf16": round(float(mt["top1"]), 5),
            "top1_gain_pt": round(100.0 * top1_gain, 3),
            "hidden_sqnr_db": hidden_sqnr_per_layer[l_idx]["sqnr_db"],
        }
        if (l_idx + 1) % 4 == 0 or l_idx == n_layers - 1:
            diag_prog["loo_layers"] = loo_layers_map
            atomic_json_save(diag_prog, diag_progress_path)

    loo_layers = [loo_layers_map[str(i)] for i in range(n_layers)]
    loo_layers_sorted = sorted(loo_layers, key=lambda x: x["kld_recovery"], reverse=True)
    print("\n  === Top 15 Bottleneck Layers (Leave-One-Out KLD recovery when reverted to BF16) ===", flush=True)
    for row in loo_layers_sorted[:15]:
        print(
            f"    L{row['layer']:02d} ({row['layer_type']:17s}, 3b={row['num_srd3b_mods']}) | "
            f"dKLD_recov={row['kld_recovery']:+.5f} | Top1_gain={row['top1_gain_pt']:+.2f}pt | hidden_SQNR={row['hidden_sqnr_db']:6.2f} dB",
            flush=True,
        )

    # 6c. Per-module Leave-One-Out (Attn vs MLP, and individual modules) on top 12 bottleneck layers!
    top12_layers = [r["layer"] for r in loo_layers_sorted[:12]]
    loo_modules: List[Dict[str, Any]] = list(diag_prog.get("loo_modules", []))
    done_mod_layers: set[int] = set(diag_prog.get("loo_modules_done_layers", []))
    for l_idx in top12_layers:
        if l_idx in done_mod_layers:
            continue
        layer = lm.layers[l_idx]
        ldev = torch.device(f"cuda:{int(dmap[f'model.language_model.layers.{l_idx}'])}")
        bf16_w = load_bf16_layer_weights_from_disk(MODEL_PATH, wmap, l_idx)
        for m_name in ALL_MODS:
            saved_q = get_submodule(layer, m_name)
            w = bf16_w[m_name].to(device=ldev, dtype=torch.bfloat16)
            lin = nn.Linear(w.shape[1], w.shape[0], bias=False, device=ldev, dtype=torch.bfloat16)
            lin.weight.data.copy_(w)
            set_submodule(layer, m_name, lin)
            with torch.no_grad():
                mt = evaluate_cached_set(model, test_cached, start_layer=0)
            set_submodule(layer, m_name, saved_q)
            full_name = f"model.language_model.layers.{l_idx}.{m_name}"
            meta = module_quant_meta[full_name]
            loo_modules.append({
                "layer": l_idx,
                "module": m_name,
                "tier": meta["tier"],
                "pass1_dense_frac": meta["dense_frac"],
                "kld_recovery": round(base_kld - float(mt["kld"]), 5),
                "top1_gain_pt": round(100.0 * (float(mt["top1"]) - base_top1), 3),
            })
        del bf16_w
        done_mod_layers.add(l_idx)
        diag_prog["loo_modules"] = loo_modules
        diag_prog["loo_modules_done_layers"] = sorted(done_mod_layers)
        atomic_json_save(diag_prog, diag_progress_path)

    loo_modules_sorted = sorted(loo_modules, key=lambda x: x["kld_recovery"], reverse=True)
    print("\n  === Top 20 Bottleneck Modules (among top 12 layers) ===", flush=True)
    for row in loo_modules_sorted[:20]:
        print(
            f"    L{row['layer']:02d}.{row['module']:18s} ({row['tier']:5s}, dense={100*row['pass1_dense_frac']:4.1f}%) | "
            f"dKLD_recov={row['kld_recovery']:+.5f} | Top1_gain={row['top1_gain_pt']:+.2f}pt",
            flush=True,
        )
    print(f"  Phase 6 diagnosis finished in {time.perf_counter()-t_p6:.1f}s", flush=True)

    # --- Save final report ---
    clip_vals = list(learned_clips.values())
    report = {
        "pass": "pass1",
        "model": str(MODEL_PATH),
        "srd3b_modules_count": len(srd3b_list),
        "srd3b_param_frac": round(cum_3b / float(total_params), 4),
        "srd4b_modules_count": len(packed_4b),
        "avg_payload_bpw": round(avg_payload_bpw, 4),
        "trainable_params": n_train_params,
        "train_tokens": total_opt_steps * seqs_per_step * train_seq_len,
        "bf16_test": bf16_test,
        "bf16_val16k": bf16_val16k,
        "ptq_real_hip_test": ptq_hip_test,
        "ptq_real_hip_val16k": ptq_hip_val,
        "qad_sim_step0_test": s0_qad_test,
        "qad_sim_step0_val16k": s0_qad_val,
        "qad_history": history,
        "final_real_hip_test": final_hip_test,
        "final_real_hip_val16k": final_hip_val,
        "learned_clip_a4_summary": [round(min(clip_vals), 4), round(sum(clip_vals) / len(clip_vals), 4), round(max(clip_vals), 4)],
        "hidden_sqnr_per_layer": hidden_sqnr_per_layer,
        "loo_bottleneck_layers_ranked": loo_layers_sorted,
        "loo_bottleneck_modules_ranked": loo_modules_sorted,
        "module_quant_meta": module_quant_meta,
        "total_sec": round(time.perf_counter() - t0, 1),
    }
    report_path = OUT_DIR / "pass1_report.json"
    atomic_json_save(report, report_path)
    print(f"\n[DONE] Pass 1 complete in {report['total_sec']}s ({report['total_sec']/3600:.2f}h) -> {report_path}", flush=True)


if __name__ == "__main__":
    main()
