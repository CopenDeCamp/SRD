"""Regression tests for Phase 1 fixed-code continuous-parameter SRD QAD (T1-T5)."""
from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from srd_quark_plugin import (
    TEACHER_FORMAT_TOPK_V1,
    TEACHER_FORMAT_V1,
    Document,
    QADConfig,
    SRDConfig,
    SRDExperts,
    SRDLinear,
    SRDStackedLinear,
    TunableSRDLinear,
    build_teacher,
    evaluate_model,
    export_srd_safetensors,
    load_srd_safetensors,
    load_teacher,
    pack_biased_tp_u32,
    pack_srd_block,
    quantize_codebook,
    run_qad_distillation,
    save_teacher,
    sequence_chunked_topk_kl_loss,
    sum64_rows,
    unwrap_and_round_qad,
    wrap_model_for_qad,
)
from srd_quark_plugin.codec import BLOCK_WEIGHTS, CODEBOOK_SIZE, PRESETS
from srd_quark_plugin.rotation import make_sign_vector, rotate_weight


def _make_quick_tp_i8(seed: int = 2026) -> np.ndarray:
    rng = np.random.default_rng(seed)
    c = rng.standard_normal((CODEBOOK_SIZE, 4)).astype(np.float32) * 0.5
    return quantize_codebook(c, float(PRESETS["raw0"]["scale_fp16"]), float(PRESETS["raw0"]["sp"]))


def _pack_random_srd_payloads(rows: int, cols: int, seed: int = 123) -> torch.Tensor:
    """Create valid packed SRD payloads ``[rows, cols // 32, 4]`` int32 on CPU."""
    rng = np.random.default_rng(seed)
    n_blocks = cols // BLOCK_WEIGHTS
    out = np.zeros((rows, n_blocks, 4), dtype=np.uint32)
    for r in range(rows):
        for b in range(n_blocks):
            priv8 = rng.integers(0, CODEBOOK_SIZE, size=8, dtype=np.uint32)
            seed_u32 = int(rng.integers(0, 1 << 32, dtype=np.uint64))
            out[r, b] = pack_srd_block(seed_u32, priv8)
    return torch.from_numpy(out.view(np.int32).copy())


def _build_srd_linear_from_linear_cpu(
    linear: nn.Linear,
    tp_i8: np.ndarray,
    tp_biased_u32: np.ndarray,
    *,
    scale_mode: str = "per_channel",
    scale_dtype: str = "fp16",
    group_size: int = 128,
    use_s_in: bool = False,
    had_k: int = 1,
    had_n: int = 1,
    dense_rows: int = 0,
    use_inv_row_perm: bool = False,
    heterogeneous_bands: bool = False,
    seed: int = 7,
) -> SRDLinear:
    """Fast deterministic CPU SRDLinear builder approximating ``linear.weight``."""
    rng = np.random.default_rng(seed)
    N, K = int(linear.out_features), int(linear.in_features)
    srd_rows = N - dense_rows

    band_meta: Optional[List[Dict[str, object]]] = None
    if heterogeneous_bands:
        assert srd_rows >= 32 and srd_rows % 2 == 0
        mid = dense_rows + srd_rows // 2
        band_meta = []
        if dense_rows > 0:
            band_meta.append({"start": 0, "end": dense_rows, "is_dense_int8": True, "scale_mode": "per_channel"})
        band_meta.append({"start": dense_rows, "end": mid, "is_dense_int8": False, "scale_mode": "per_channel"})
        band_meta.append({"start": mid, "end": N, "is_dense_int8": False, "scale_mode": "per_128"})

    mod = SRDLinear(
        in_features=K,
        out_features=N,
        dmode=0,
        scale_mode=scale_mode,
        scale_dtype=scale_dtype,
        rot_scale_dtype=scale_dtype,
        group_size=group_size,
        use_s_in=use_s_in,
        bias=(linear.bias is not None),
        use_wmma=False,
        had_k=had_k,
        had_n=had_n,
        has_su=(had_k > 1),
        has_sv=(had_n > 1),
        dense_rows=dense_rows,
        has_inv_row_perm=use_inv_row_perm,
        band_meta=band_meta,
        heterogeneous_bands=heterogeneous_bands,
    )
    mod.tp_biased.copy_(torch.from_numpy(np.ascontiguousarray(tp_biased_u32).view(np.int32).copy()))

    w_work = linear.weight.detach().to(dtype=torch.float32, device="cpu").clone()

    if use_s_in and mod.s_in is not None:
        s_in_v = torch.from_numpy(rng.uniform(0.6, 1.6, size=(K,)).astype(np.float32))
        mod.s_in.copy_(s_in_v)
        w_work = w_work * s_in_v.reshape(1, K)

    if use_inv_row_perm and mod.inv_row_perm is not None:
        perm = torch.from_numpy(rng.permutation(N).astype(np.int64))
        inv_perm = torch.argsort(perm)
        mod.inv_row_perm.copy_(inv_perm)
        w_work = w_work.index_select(0, perm)

    if had_k > 1 or had_n > 1:
        su = make_sign_vector(K, seed + 10, "su") * torch.from_numpy(rng.uniform(0.7, 1.3, size=(K,)).astype(np.float32))
        sv = make_sign_vector(N, seed + 20, "sv") * torch.from_numpy(rng.uniform(0.7, 1.3, size=(N,)).astype(np.float32))
        if mod.su is not None:
            mod.su.copy_(su.to(dtype=mod.su.dtype))
        if mod.sv is not None:
            mod.sv.copy_(sv.to(dtype=mod.sv.dtype))
        w_work = rotate_weight(
            w_work,
            mod.su if had_k > 1 else None,
            mod.sv if had_n > 1 else None,
            had_k,
            had_n,
            math_mode="fast_fp32",
        ).to(dtype=torch.float32)

    if dense_rows > 0 and mod.dense_q_i8 is not None and mod.dense_scales is not None:
        w_d = w_work[:dense_rows]
        ds = (w_d.abs().amax(dim=1) / 127.0).clamp_min(1e-5)
        dq = torch.round(w_d / ds.reshape(-1, 1)).clamp(-127, 127).to(torch.int8)
        mod.dense_q_i8.copy_(dq)
        mod.dense_scales.copy_(ds.to(dtype=mod.dense_scales.dtype))

    if srd_rows > 0:
        # Pick valid SRD payloads and fit scales via least squares to approximate w_work[dense_rows:].
        pay_i32 = _pack_random_srd_payloads(srd_rows, K, seed=seed + 30)
        mod.weight_payload.copy_(pay_i32)
        q_i8 = mod.dequantize_codes().to(torch.float32)
        w_srd = w_work[dense_rows:]
        # Make codes correlate positively with w_srd by setting scales from target RMS / code RMS.
        if heterogeneous_bands and band_meta is not None:
            rd_idx = 0
            for b in band_meta:
                if b["is_dense_int8"]:
                    continue
                s0 = int(b["start"]) - dense_rows
                s1 = int(b["end"]) - dense_rows
                buf = getattr(mod, f"band_scales_{rd_idx}")
                sub_w = w_srd[s0:s1]
                sub_q = q_i8[s0:s1]
                if b["scale_mode"] == "per_channel":
                    sc = (sub_w.pow(2).mean(dim=1).sqrt() / sub_q.pow(2).mean(dim=1).sqrt().clamp_min(1e-3)).clamp_min(1e-5)
                elif b["scale_mode"] == "per_128":
                    ng = K // group_size
                    sc = (
                        sub_w.reshape(s1 - s0, ng, group_size).pow(2).mean(dim=-1).sqrt()
                        / sub_q.reshape(s1 - s0, ng, group_size).pow(2).mean(dim=-1).sqrt().clamp_min(1e-3)
                    ).clamp_min(1e-5)
                else:
                    sc = (sub_w.pow(2).mean().sqrt() / sub_q.pow(2).mean().sqrt().clamp_min(1e-3)).clamp_min(1e-5).reshape(1)
                buf.copy_(sc.to(dtype=buf.dtype))
                rd_idx += 1
        else:
            if scale_mode == "per_channel":
                sc = (w_srd.pow(2).mean(dim=1).sqrt() / q_i8.pow(2).mean(dim=1).sqrt().clamp_min(1e-3)).clamp_min(1e-5)
            elif scale_mode == "per_128":
                ng = K // group_size
                sc = (
                    w_srd.reshape(srd_rows, ng, group_size).pow(2).mean(dim=-1).sqrt()
                    / q_i8.reshape(srd_rows, ng, group_size).pow(2).mean(dim=-1).sqrt().clamp_min(1e-3)
                ).clamp_min(1e-5)
            else:
                sc = (w_srd.pow(2).mean().sqrt() / q_i8.pow(2).mean().sqrt().clamp_min(1e-3)).clamp_min(1e-5).reshape(1)
            mod.scales.copy_(sc.to(dtype=mod.scales.dtype))

    if linear.bias is not None and mod.bias is not None:
        mod.bias = nn.Parameter(linear.bias.detach().cpu().clone())

    return mod


class _MiniRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.to(torch.float32)
        rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * rms).to(x.dtype) * self.weight


class _MiniBlock(nn.Module):
    def __init__(self, hidden: int = 64, inter: int = 128, n_heads: int = 4) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = hidden // n_heads
        self.input_layernorm = _MiniRMSNorm(hidden)
        self.q_proj = nn.Linear(hidden, hidden, bias=False)
        self.k_proj = nn.Linear(hidden, hidden, bias=False)
        self.v_proj = nn.Linear(hidden, hidden, bias=False)
        self.o_proj = nn.Linear(hidden, hidden, bias=False)
        self.post_attention_layernorm = _MiniRMSNorm(hidden)
        self.gate_proj = nn.Linear(hidden, inter, bias=False)
        self.up_proj = nn.Linear(hidden, inter, bias=False)
        self.down_proj = nn.Linear(inter, hidden, bias=False)

    def forward(self, hidden_states: torch.Tensor, **kwargs) -> torch.Tensor:
        B, S, D = hidden_states.shape
        h = self.input_layernorm(hidden_states)
        q = self.q_proj(h).view(B, S, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(B, S, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(B, S, self.n_heads, self.head_dim).transpose(1, 2)
        attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, S, D)
        hidden_states = hidden_states + self.o_proj(attn_out)

        h2 = self.post_attention_layernorm(hidden_states)
        mlp = F.silu(self.gate_proj(h2)) * self.up_proj(h2)
        hidden_states = hidden_states + self.down_proj(mlp)
        return hidden_states


class _MiniBackbone(nn.Module):
    def __init__(self, vocab: int = 128, hidden: int = 64, inter: int = 128, n_layers: int = 2) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, hidden)
        self.layers = nn.ModuleList([_MiniBlock(hidden, inter) for _ in range(n_layers)])
        self.norm = _MiniRMSNorm(hidden)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        use_cache: bool = False,
    ) -> torch.Tensor:
        h = self.embed_tokens(input_ids)
        for layer in self.layers:
            h = layer(h, use_cache=use_cache)
        return self.norm(h)


class _MiniCausalLM(nn.Module):
    """HF-style CausalLM with ``.model`` backbone + ``.lm_head`` (exercises chunked path)."""

    def __init__(self, vocab: int = 128, hidden: int = 64, inter: int = 128, n_layers: int = 2) -> None:
        super().__init__()
        self.model = _MiniBackbone(vocab=vocab, hidden=hidden, inter=inter, n_layers=n_layers)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)

    def get_input_embeddings(self) -> nn.Module:
        return self.model.embed_tokens

    def get_output_embeddings(self) -> nn.Module:
        return self.lm_head

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        use_cache: bool = False,
    ) -> torch.Tensor:
        h = self.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=use_cache)
        return self.lm_head(h)


class _FlatMiniLM(nn.Module):
    """Flat LM without ``.model`` backbone (exercises full-forward fallback path)."""

    def __init__(self, vocab: int = 64, hidden: int = 64, inter: int = 128) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, hidden)
        self.block = _MiniBlock(hidden, inter)
        self.norm = _MiniRMSNorm(hidden)
        self.head = nn.Linear(hidden, vocab, bias=False)

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False) -> torch.Tensor:
        h = self.block(self.embed_tokens(input_ids), use_cache=use_cache)
        return self.head(self.norm(h))


def _quantize_mini_model_cpu(
    teacher_model: nn.Module,
    tp_i8: np.ndarray,
    *,
    use_hadamard: bool = True,
    perturb_scale: float = 1.0,
) -> nn.Module:
    """Clone ``teacher_model`` and replace block ``nn.Linear``s with ``SRDLinear``."""
    student = copy.deepcopy(teacher_model)
    tp_biased_u32 = pack_biased_tp_u32(tp_i8)
    seed_i = 100
    targets: List[Tuple[str, nn.Linear]] = []
    for name, mod in student.named_modules():
        if isinstance(mod, nn.Linear) and not name.endswith("lm_head") and name != "head":
            targets.append((name, mod))

    for name, lin in targets:
        hk = 64 if (use_hadamard and lin.in_features % 64 == 0) else 1
        hn = 16 if (use_hadamard and lin.out_features % 16 == 0) else 1
        srd = _build_srd_linear_from_linear_cpu(
            lin,
            tp_i8,
            tp_biased_u32,
            scale_mode="per_channel",
            scale_dtype="fp16",
            had_k=hk,
            had_n=hn,
            dense_rows=8 if lin.out_features >= 32 else 0,
            use_inv_row_perm=(lin.out_features >= 32),
            seed=seed_i,
        )
        if perturb_scale != 1.0:
            srd.scales.mul_(perturb_scale)
            if srd.dense_scales is not None:
                srd.dense_scales.mul_(perturb_scale)
        parts = name.split(".")
        parent = student
        for p in parts[:-1]:
            parent = getattr(parent, p)
        setattr(parent, parts[-1], srd)
        seed_i += 1
    return student


def _make_documents(vocab: int, num_docs: int, seq_len: int, seed: int, partition: str) -> List[Document]:
    g = torch.Generator().manual_seed(seed)
    docs: List[Document] = []
    for i in range(num_docs):
        ids = torch.randint(0, vocab, (1, seq_len), generator=g, dtype=torch.int64)
        docs.append(Document(id=f"{partition}_{i:02d}", partition=partition, ids=ids, tokens=seq_len))
    return docs


# ---------------------------------------------------------------------------
# 1. Initial parity & atomic write-back tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "case",
    [
        dict(scale_mode="per_channel", scale_dtype="fp16", use_s_in=False, had_k=1, had_n=1, dense_rows=0, use_inv_row_perm=False, heterogeneous_bands=False, bias=True),
        dict(scale_mode="per_channel", scale_dtype="fp32", use_s_in=True, had_k=1, had_n=1, dense_rows=0, use_inv_row_perm=False, heterogeneous_bands=False, bias=False),
        dict(scale_mode="per_128", scale_dtype="fp16", use_s_in=True, had_k=1, had_n=1, dense_rows=0, use_inv_row_perm=False, heterogeneous_bands=False, bias=True),
        dict(scale_mode="fixed", scale_dtype="fp16", use_s_in=False, had_k=1, had_n=1, dense_rows=0, use_inv_row_perm=False, heterogeneous_bands=False, bias=False),
        dict(scale_mode="per_channel", scale_dtype="fp16", use_s_in=True, had_k=64, had_n=16, dense_rows=16, use_inv_row_perm=True, heterogeneous_bands=False, bias=True),
        dict(scale_mode="per_channel", scale_dtype="fp16", use_s_in=True, had_k=64, had_n=16, dense_rows=16, use_inv_row_perm=True, heterogeneous_bands=True, bias=True),
    ],
)
def test_tunable_srd_linear_initial_parity(case: Dict[str, object]) -> None:
    torch.manual_seed(11)
    tp_i8 = _make_quick_tp_i8(seed=2026)
    tp_biased_u32 = pack_biased_tp_u32(tp_i8)

    lin = nn.Linear(128, 64, bias=bool(case["bias"]))
    srd = _build_srd_linear_from_linear_cpu(
        lin,
        tp_i8,
        tp_biased_u32,
        scale_mode=str(case["scale_mode"]),
        scale_dtype=str(case["scale_dtype"]),
        group_size=128,
        use_s_in=bool(case["use_s_in"]),
        had_k=int(case["had_k"]),
        had_n=int(case["had_n"]),
        dense_rows=int(case["dense_rows"]),
        use_inv_row_perm=bool(case["use_inv_row_perm"]),
        heterogeneous_bands=bool(case["heterogeneous_bands"]),
        seed=42,
    )
    # Inject exact zero into su/sv when present to verify zero-preservation as well.
    if srd.su is not None:
        srd.su[0] = 0.0
    if srd.sv is not None:
        srd.sv[0] = 0.0

    wrapper = TunableSRDLinear.from_srd_linear(srd, tune_rot_scales=True)

    x = torch.randn(2, 7, 128, dtype=torch.float32)
    with torch.no_grad():
        y_ref = srd(x)
        y_wrap = wrapper(x)

    max_diff = float((y_ref - y_wrap).abs().max().item())
    assert max_diff < 1e-4, f"initial parity mismatch: max_diff={max_diff} for case={case}"


def test_apply_to_srd_linear_rounding_zero_sign_and_atomic_nan_guard() -> None:
    torch.manual_seed(19)
    tp_i8 = _make_quick_tp_i8(seed=2026)
    tp_biased_u32 = pack_biased_tp_u32(tp_i8)
    lin = nn.Linear(128, 64, bias=True)
    srd = _build_srd_linear_from_linear_cpu(
        lin,
        tp_i8,
        tp_biased_u32,
        scale_mode="per_channel",
        scale_dtype="fp16",
        had_k=64,
        had_n=16,
        dense_rows=16,
        use_inv_row_perm=True,
        heterogeneous_bands=True,
        seed=99,
    )
    assert srd.su is not None and srd.sv is not None
    srd.su[0] = 0.0
    srd.sv[0] = 0.0
    orig_su_sign = torch.sign(srd.su.clone())
    orig_sv_sign = torch.sign(srd.sv.clone())

    wrapper = TunableSRDLinear.from_srd_linear(srd, tune_rot_scales=True)

    # 1. Atomic NaN guard: corrupt one delta, ensure apply_to_srd_linear returns False without mutating srd.
    orig_band0 = srd.band_scales_0.clone()
    orig_ds = srd.dense_scales.clone()
    assert wrapper.dense_scale_delta is not None and wrapper.band_scale_deltas is not None
    with torch.no_grad():
        wrapper.dense_scale_delta.fill_(0.25)
        wrapper.band_scale_deltas[0][0] = float("nan")
    srd._wmma_tiles = torch.zeros((1,), dtype=torch.int32)
    ok_nan = wrapper.apply_to_srd_linear(srd)
    assert ok_nan is False
    assert torch.equal(srd.band_scales_0, orig_band0)
    assert torch.equal(srd.dense_scales, orig_ds)
    assert srd._wmma_tiles is not None  # untouched on failure

    # 2. Valid update: write back, verify fp16 dtype, sign & zero preservation, and cache invalidation.
    with torch.no_grad():
        wrapper.band_scale_deltas[0].fill_(0.15)
        wrapper.band_scale_deltas[1].fill_(-0.10)
        wrapper.dense_scale_delta.fill_(0.20)
        assert wrapper.su_delta is not None and wrapper.sv_delta is not None
        wrapper.su_delta.fill_(0.12)
        wrapper.sv_delta.fill_(-0.12)

    ok_valid = wrapper.apply_to_srd_linear(srd)
    assert ok_valid is True
    assert srd._wmma_tiles is None
    assert srd.band_scales_0.dtype == torch.float16
    assert srd.dense_scales.dtype == torch.float16
    assert srd.su.dtype == torch.float16
    assert srd.sv.dtype == torch.float16
    assert float(srd.su[0].item()) == 0.0
    assert float(srd.sv[0].item()) == 0.0
    assert torch.equal(torch.sign(srd.su), orig_su_sign)
    assert torch.equal(torch.sign(srd.sv), orig_sv_sign)
    assert not torch.equal(srd.band_scales_0, orig_band0)


# ---------------------------------------------------------------------------
# 2. Sequence-chunked Top-k KL loss & gradient flow tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("include_tail_kl", [True, False])
def test_sequence_chunked_topk_kl_loss_parity_and_gradients(include_tail_kl: bool) -> None:
    torch.manual_seed(77)
    T, H, V, K = 35, 32, 97, 12
    lm_head = nn.Linear(H, V, bias=False)
    h_base = torch.randn(1, T, H, dtype=torch.float32)

    # Build teacher Top-k distribution from random teacher logits; make pos 0 have tail_prob=0.
    t_logits = torch.randn(T, V, dtype=torch.float32)
    t_logp = torch.log_softmax(t_logits, dim=-1)
    top_vals, top_idx = torch.topk(t_logp, k=K, dim=-1)
    tail_prob = (1.0 - sum64_rows(torch.exp(top_vals.to(torch.float64)))).clamp_min(0.0).to(torch.float32)
    tail_prob[0] = 0.0

    # Unchunked reference computation.
    h_ref = h_base.clone().requires_grad_(True)
    lm_head_ref = copy.deepcopy(lm_head)
    logits_ref = lm_head_ref(h_ref.reshape(T, H)).to(torch.float32)
    log_z_ref = torch.logsumexp(logits_ref, dim=-1, keepdim=True)
    s_topk_ref = logits_ref.gather(-1, top_idx.long()) - log_z_ref
    kl_ref = (torch.exp(top_vals) * (top_vals - s_topk_ref)).sum(dim=-1)
    if include_tail_kl:
        s_tail_ref = (1.0 - torch.exp(s_topk_ref).sum(dim=-1)).clamp_min(1e-7)
        t_kl = tail_prob * (torch.log(tail_prob.clamp_min(1e-7)) - torch.log(s_tail_ref))
        kl_ref = kl_ref + torch.where(tail_prob > 0.0, t_kl, torch.zeros_like(t_kl))
    loss_ref = kl_ref.mean()
    loss_ref.backward()

    for chunk_size in (5, 16, T):
        h_chk = h_base.clone().requires_grad_(True)
        lm_head_chk = copy.deepcopy(lm_head)
        loss_chk = sequence_chunked_topk_kl_loss(
            h_chk,
            lm_head_chk,
            top_idx.to(torch.int32),
            top_vals,
            tail_prob,
            chunk_size=chunk_size,
            include_tail_kl=include_tail_kl,
        )
        loss_chk.backward()

        assert torch.allclose(loss_chk, loss_ref, rtol=1e-5, atol=1e-6)
        assert h_chk.grad is not None and h_ref.grad is not None
        assert torch.allclose(h_chk.grad, h_ref.grad, rtol=1e-5, atol=1e-6)
        assert lm_head_chk.weight.grad is not None and lm_head_ref.weight.grad is not None
        assert torch.allclose(lm_head_chk.weight.grad, lm_head_ref.weight.grad, rtol=1e-5, atol=1e-6)


def test_tunable_srd_linear_receives_finite_nonzero_gradients() -> None:
    torch.manual_seed(123)
    tp_i8 = _make_quick_tp_i8(seed=2026)
    tp_biased_u32 = pack_biased_tp_u32(tp_i8)

    # Check both standard homogeneous and heterogeneous-band layers with rotation & dense rows.
    for het in (False, True):
        lin = nn.Linear(128, 64, bias=False)
        srd = _build_srd_linear_from_linear_cpu(
            lin,
            tp_i8,
            tp_biased_u32,
            scale_mode="per_channel",
            scale_dtype="fp16",
            had_k=64,
            had_n=16,
            dense_rows=16,
            use_inv_row_perm=True,
            heterogeneous_bands=het,
            seed=200 + int(het),
        )
        wrapper = TunableSRDLinear.from_srd_linear(srd, tune_rot_scales=True)
        lm_head = nn.Linear(64, 48, bias=False)
        for p in lm_head.parameters():
            p.requires_grad_(False)

        x = torch.randn(1, 20, 128, dtype=torch.float32)
        h = wrapper(x)
        t_logits = torch.randn(20, 48)
        t_lp = torch.log_softmax(t_logits, dim=-1)
        top_v, top_i = torch.topk(t_lp, k=8, dim=-1)
        tail_p = (1.0 - sum64_rows(torch.exp(top_v.to(torch.float64)))).clamp_min(0.0).to(torch.float32)

        loss = sequence_chunked_topk_kl_loss(
            h, lm_head, top_i.to(torch.int32), top_v.to(torch.float16), tail_p, chunk_size=7
        )
        loss.backward()

        expected_params = [wrapper.dense_scale_delta, wrapper.su_delta, wrapper.sv_delta]
        if het:
            assert wrapper.band_scale_deltas is not None
            expected_params.extend(list(wrapper.band_scale_deltas))
        else:
            expected_params.append(wrapper.scale_delta)

        for p in expected_params:
            assert p is not None and p.grad is not None
            assert bool(torch.isfinite(p.grad).all())
            assert float(p.grad.abs().sum().item()) > 0.0


# ---------------------------------------------------------------------------
# 3. Top-k teacher cache roundtrip & tamper detection tests
# ---------------------------------------------------------------------------


def test_topk_teacher_cache_roundtrip_and_tamper_detection(tmp_path: Path) -> None:
    torch.manual_seed(55)
    model = _MiniCausalLM(vocab=64, hidden=64, inter=128, n_layers=1).eval()
    docs = _make_documents(vocab=64, num_docs=3, seq_len=17, seed=303, partition="calibration")

    # Top-k cache (axioq_teacher_topk_v1).
    payload = build_teacher(model, docs, device=torch.device("cpu"), top_k=16)
    assert payload["format"] == TEACHER_FORMAT_TOPK_V1
    assert payload["top_k"] == 16
    assert payload["tokens"] == 3 * 16
    rec0 = payload["documents"][0]
    assert rec0["topk_indices"].dtype == torch.int32
    assert rec0["topk_logprobs"].dtype == torch.float16
    assert rec0["tail_prob"].dtype == torch.float32
    assert tuple(rec0["topk_indices"].shape) == (16, 16)
    assert tuple(rec0["topk_logprobs"].shape) == (16, 16)
    assert tuple(rec0["tail_prob"].shape) == (16,)
    assert bool((rec0["tail_prob"] >= 0.0).all() and (rec0["tail_prob"] <= 1.0).all())

    topk_path = tmp_path / "train_top16.pt"
    save_teacher(payload, topk_path)
    loaded = load_teacher(topk_path)
    assert loaded["format"] == TEACHER_FORMAT_TOPK_V1
    assert loaded["teacher_hash"] == payload["teacher_hash"]

    # Tampering each Top-k tensor must fail SHA-256 verification.
    for field in ("topk_indices", "topk_logprobs", "tail_prob"):
        corrupt = copy.deepcopy(loaded)
        t = corrupt["documents"][0][field].clone()
        if t.is_floating_point():
            t.reshape(-1)[0] = t.reshape(-1)[0] + 0.5
        else:
            t.reshape(-1)[0] = (t.reshape(-1)[0] + 1) % 64
        corrupt["documents"][0][field] = t
        bad_path = tmp_path / f"corrupt_{field}.pt"
        torch.save(corrupt, bad_path)
        with pytest.raises(ValueError, match="teacher hash mismatch"):
            load_teacher(bad_path)

    # Legacy exact cache (axioq_teacher_v1) remains unaffected.
    legacy = build_teacher(model, docs[:2], device=torch.device("cpu"), top_k=0)
    assert legacy["format"] == TEACHER_FORMAT_V1
    legacy_path = tmp_path / "val_exact.pt"
    save_teacher(legacy, legacy_path)
    loaded_legacy = load_teacher(legacy_path)
    assert loaded_legacy["format"] == TEACHER_FORMAT_V1
    assert loaded_legacy["teacher_hash"] == legacy["teacher_hash"]


# ---------------------------------------------------------------------------
# 4. End-to-End QAD, reload parity, WMMA cache invalidation, MoE skip guard
# ---------------------------------------------------------------------------


def test_end_to_end_qad_reduces_kld_and_reloads_identically(tmp_path: Path) -> None:
    torch.manual_seed(2026)
    tp_i8 = _make_quick_tp_i8(seed=2026)
    teacher = _MiniCausalLM(vocab=96, hidden=64, inter=128, n_layers=2).eval()

    train_docs = _make_documents(vocab=96, num_docs=6, seq_len=24, seed=401, partition="calibration")
    val_docs = _make_documents(vocab=96, num_docs=3, seq_len=24, seed=402, partition="validation")
    teacher_train = build_teacher(teacher, train_docs, device=torch.device("cpu"), top_k=16)
    teacher_val = build_teacher(teacher, val_docs, device=torch.device("cpu"), top_k=0)

    # Start from a slightly mis-scaled PTQ checkpoint so QAD has clear continuous headroom.
    student_ptq = _quantize_mini_model_cpu(teacher, tp_i8, use_hadamard=True, perturb_scale=0.6)
    base_dir = tmp_path / "ptq_srd"
    export_srd_safetensors(
        student_ptq,
        base_dir,
        tp_i8=tp_i8,
        cfg=SRDConfig(use_hadamard=True, hadamard_k=64, hadamard_n=16, mode="packed"),
    )

    # Reload into a fresh skeleton with use_wmma=False.
    student_loaded = _MiniCausalLM(vocab=96, hidden=64, inter=128, n_layers=2).eval()
    load_srd_safetensors(base_dir, student_loaded, device="cpu", use_wmma=False)

    # Populate sentinel WMMA caches on all SRDLinear layers to confirm invalidation on commit.
    srd_layers = [m for m in student_loaded.modules() if isinstance(m, SRDLinear)]
    assert len(srd_layers) == 14  # 2 blocks * 7 projections
    for m in srd_layers:
        m._wmma_tiles = torch.zeros((1,), dtype=torch.int32)

    qad_cfg = QADConfig(
        steps=24,
        lr=4e-2,
        min_lr_ratio=0.1,
        warmup_steps=3,
        grad_accum_steps=2,
        chunk_size=8,
        eval_every=8,
        include_tail_kl=True,
        tune_rot_scales=True,
        strict_non_degradation=True,
        seed=2026,
    )
    summary = run_qad_distillation(
        student_loaded,
        teacher_train,
        qad_cfg,
        teacher_val=teacher_val,
        device="cpu",
    )

    assert summary["accepted"] is True
    assert summary["rolled_back"] is False
    assert summary["num_wrapped_layers"] == 14
    assert summary["rounded_kld"] < summary["baseline_kld"]

    # Confirm all wrappers were restored to SRDLinear and WMMA caches were invalidated.
    assert not any(isinstance(m, TunableSRDLinear) for m in student_loaded.modules())
    for m in student_loaded.modules():
        if isinstance(m, SRDLinear):
            assert m._wmma_tiles is None

    # Re-export and reload; reloaded outputs must match the rounded model exactly.
    qad_dir = tmp_path / "qad_srd"
    export_srd_safetensors(student_loaded, qad_dir, tp_i8=tp_i8)

    reloaded = _MiniCausalLM(vocab=96, hidden=64, inter=128, n_layers=2).eval()
    load_srd_safetensors(qad_dir, reloaded, device="cpu", use_wmma=False)

    test_ids = val_docs[0].ids
    with torch.no_grad():
        out_rounded = student_loaded(input_ids=test_ids)
        out_reloaded = reloaded(input_ids=test_ids)
    assert torch.equal(out_rounded, out_reloaded)

    eval_reloaded = evaluate_model(reloaded, teacher_val["documents"], device=torch.device("cpu"))
    assert float(eval_reloaded["all"]["mean_kld_teacher_student"]) == pytest.approx(
        float(summary["rounded_kld"]), rel=0.0, abs=1e-12
    )


def test_qad_flat_model_fallback_and_moe_skip_warning() -> None:
    torch.manual_seed(88)
    tp_i8 = _make_quick_tp_i8(seed=2026)

    # 1. Flat model (no .model backbone) runs QAD via full-forward fallback.
    teacher_flat = _FlatMiniLM(vocab=64, hidden=64, inter=128).eval()
    docs = _make_documents(vocab=64, num_docs=3, seq_len=16, seed=501, partition="calibration")
    t_train = build_teacher(teacher_flat, docs, device=torch.device("cpu"), top_k=8)
    t_val = build_teacher(teacher_flat, docs[:2], device=torch.device("cpu"), top_k=0)
    student_flat = _quantize_mini_model_cpu(teacher_flat, tp_i8, use_hadamard=False, perturb_scale=0.5)

    res = run_qad_distillation(
        student_flat,
        t_train,
        QADConfig(steps=10, lr=5e-2, warmup_steps=2, grad_accum_steps=1, chunk_size=6, eval_every=5),
        teacher_val=t_val,
        device="cpu",
    )
    assert res["accepted"] is True
    assert res["rounded_kld"] < res["baseline_kld"]

    # 2. Model containing SRDExperts / SRDStackedLinear emits warning and skips MoE cleanly.
    class _HybridMoE(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.dense = SRDLinear(64, 32, scale_mode="per_channel", bias=False)
            g = SRDStackedLinear(2, 64, 64, scale_mode="per_channel")
            u = SRDStackedLinear(2, 64, 64, scale_mode="per_channel")
            d = SRDStackedLinear(2, 64, 64, scale_mode="per_channel")
            self.experts = SRDExperts(g, u, d, act_name="silu")

    moe_model = _HybridMoE()
    with pytest.warns(UserWarning, match="skips MoE"):
        wrapped, params, saved_rg = wrap_model_for_qad(moe_model)
    assert len(wrapped) == 1
    assert wrapped[0].name == "dense"
    assert len(params) > 0
    assert isinstance(moe_model.experts, SRDExperts)
    assert unwrap_and_round_qad(moe_model, wrapped, saved_rg, commit=False) is True
    assert isinstance(moe_model.dense, SRDLinear)


# ---------------------------------------------------------------------------
# 5. Strict non-degradation rollback guard tests
# ---------------------------------------------------------------------------


def test_strict_non_degradation_guard_rolls_back_all_parameters() -> None:
    torch.manual_seed(909)
    tp_i8 = _make_quick_tp_i8(seed=2026)
    teacher = _MiniCausalLM(vocab=64, hidden=64, inter=128, n_layers=1).eval()
    docs = _make_documents(vocab=64, num_docs=3, seq_len=16, seed=601, partition="validation")
    t_train = build_teacher(teacher, docs, device=torch.device("cpu"), top_k=8)
    t_val = build_teacher(teacher, docs, device=torch.device("cpu"), top_k=0)

    # Deliberately sabotage training with huge LR + no mid-step best checkpointing
    # (eval_every > steps with high LR pushes scales away from optimum -> degrades KLD).
    student = _quantize_mini_model_cpu(teacher, tp_i8, use_hadamard=True, perturb_scale=1.0)
    before_state = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}

    # Use an inverted teacher target (shifted token IDs) so training moves strictly away from val teacher.
    bad_train = copy.deepcopy(t_train)
    for rec in bad_train["documents"]:
        rec["topk_indices"] = (rec["topk_indices"] + 17) % 64

    res_strict = run_qad_distillation(
        student,
        bad_train,
        QADConfig(
            steps=6,
            lr=1.0,
            warmup_steps=1,
            grad_accum_steps=1,
            chunk_size=8,
            eval_every=100,
            tune_rot_scales=True,
            tune_norms=True,
            tune_lm_head=True,
            strict_non_degradation=True,
            seed=2026,
        ),
        teacher_val=t_val,
        device="cpu",
    )

    assert res_strict["accepted"] is False
    assert res_strict["rolled_back"] is True
    assert res_strict["rounded_kld"] >= res_strict["baseline_kld"]
    assert res_strict["final_kld"] == res_strict["baseline_kld"]

    # Every single buffer & parameter (SRD scales/su/sv + norms + lm_head) must be restored bit-for-bit.
    after_state = student.state_dict()
    for k, v_before in before_state.items():
        assert torch.equal(after_state[k].cpu(), v_before), f"state_dict mismatch after rollback on {k}"


# ---------------------------------------------------------------------------
# 6. Optional GPU WMMA reload test (skipped when CUDA/HIP unavailable)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA/HIP required for WMMA reload test")
def test_qad_export_reloads_with_wmma_gpu(tmp_path: Path) -> None:
    torch.manual_seed(707)
    tp_i8 = _make_quick_tp_i8(seed=2026)
    teacher = _MiniCausalLM(vocab=64, hidden=64, inter=128, n_layers=1).eval()
    docs = _make_documents(vocab=64, num_docs=3, seq_len=16, seed=708, partition="calibration")
    t_train = build_teacher(teacher, docs, device=torch.device("cpu"), top_k=8)
    t_val = build_teacher(teacher, docs[:2], device=torch.device("cpu"), top_k=0)

    student = _quantize_mini_model_cpu(teacher, tp_i8, use_hadamard=True, perturb_scale=0.6).to("cuda:0")
    res = run_qad_distillation(
        student,
        t_train,
        QADConfig(steps=12, lr=4e-2, warmup_steps=2, grad_accum_steps=1, chunk_size=8, eval_every=6),
        teacher_val=t_val,
        device="cuda:0",
    )
    assert res["accepted"] is True
    out_dir = tmp_path / "qad_wmma"
    export_srd_safetensors(student, out_dir, tp_i8=tp_i8)

    reloaded_wmma = _MiniCausalLM(vocab=64, hidden=64, inter=128, n_layers=1).to("cuda:0").eval()
    load_srd_safetensors(out_dir, reloaded_wmma, device="cuda:0", use_wmma=True)
    with torch.no_grad():
        logits = reloaded_wmma(input_ids=docs[0].ids.to("cuda:0"))
    assert bool(torch.isfinite(logits).all())


def test_qad_respects_output_multiplier_and_final_logit_softcapping() -> None:
    """Verify qad.py preserves post-lm_head output_multiplier and final_logit_softcapping."""
    from types import SimpleNamespace
    from srd_quark_plugin.qad import _forward_doc_kl_loss

    class _SoftcappedCausalLM(_MiniCausalLM):
        def __init__(self) -> None:
            super().__init__(vocab=64, hidden=64, inter=128, n_layers=1)
            self.config = SimpleNamespace(
                text_config=SimpleNamespace(
                    output_multiplier=0.19611613513818404,
                    final_logit_softcapping=20.0,
                )
            )

        def forward(self, input_ids, attention_mask=None, use_cache=False):
            h = self.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=use_cache)
            logits = self.lm_head(h) * 25.0  # large scale so mult & softcap strongly alter distribution
            tcfg = self.config.text_config
            logits = logits * tcfg.output_multiplier
            logits = torch.tanh(logits / tcfg.final_logit_softcapping) * tcfg.final_logit_softcapping
            return SimpleNamespace(logits=logits)

    # Fold * 25.0 directly into lm_head.weight so lm_head + mult + softcap == model.forward
    torch.manual_seed(909)
    tp_i8 = _make_quick_tp_i8(seed=2026)
    teacher = _SoftcappedCausalLM().eval()
    with torch.no_grad():
        teacher.lm_head.weight.mul_(25.0)
    # Remove extra * 25.0 now that it's inside lm_head.weight
    def _clean_fwd(input_ids, attention_mask=None, use_cache=False):
        h = teacher.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=use_cache)
        logits = teacher.lm_head(h)
        tcfg = teacher.config.text_config
        logits = logits * tcfg.output_multiplier
        logits = torch.tanh(logits / tcfg.final_logit_softcapping) * tcfg.final_logit_softcapping
        return SimpleNamespace(logits=logits)

    teacher.forward = _clean_fwd  # type: ignore[method-assign]
    docs = _make_documents(vocab=64, num_docs=2, seq_len=16, seed=910, partition="calibration")
    t_train = build_teacher(teacher, docs, device=torch.device("cpu"), top_k=8)
    t_val = build_teacher(teacher, docs, device=torch.device("cpu"), top_k=8)

    # Self-distillation KL on teacher itself must be ~0 (would be >0.3 if mult/softcap were skipped!)
    rec0 = t_train["documents"][0]
    self_kl = float(
        _forward_doc_kl_loss(teacher, rec0, torch.device("cpu"), chunk_size=8, include_tail_kl=True).item()
    )
    assert abs(self_kl) < 5e-4, f"Expected ~0 self-KL with softcapping/multiplier, got {self_kl}"

    # Perturbed quantized student must converge toward softcapped teacher
    student = _quantize_mini_model_cpu(teacher, tp_i8, use_hadamard=True, perturb_scale=0.6)
    student.config = teacher.config
    res = run_qad_distillation(
        student,
        t_train,
        QADConfig(steps=12, lr=4e-2, warmup_steps=2, grad_accum_steps=1, chunk_size=8, eval_every=6),
        teacher_val=t_val,
        device="cpu",
    )
    assert res["accepted"] is True
    assert res["final_kld"] < res["baseline_kld"] * 0.7
