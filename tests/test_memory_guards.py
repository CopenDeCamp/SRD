"""Regression tests for 30B-scale memory / OOM guards across workers, export, evaluate, and QAD."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from srd_quark_plugin import (
    QuantizedSRDWeight,
    SRDConfig,
    SRDLinear,
    StreamLDLCache,
    compare,
    export_srd_safetensors,
    hash_tensor,
    load_srd_safetensors,
    logits_metrics,
    make_sign_vector,
    mm64,
    pack_biased_tp_u32,
    parallel_quantize_srd4b_modules,
    quantize_codebook,
)
from srd_quark_plugin import srd4b_worker as srd4b_worker_mod
from srd_quark_plugin.codec import CODEBOOK_SIZE, PRESETS
from srd_quark_plugin.qad import _evaluate_topk_validation_sum64


@dataclass
class _DummyStats:
    su_sign: np.ndarray
    H_I_whitened: torch.Tensor


def _make_quick_tp_i8(seed: int = 2026) -> np.ndarray:
    rng = np.random.default_rng(seed)
    c = rng.standard_normal((CODEBOOK_SIZE, 4)).astype(np.float32) * 0.5
    return quantize_codebook(c, float(PRESETS["raw0"]["scale_fp16"]), float(PRESETS["raw0"]["sp"]))


def test_stream_ldl_cache_lru_eviction_and_had_k_key() -> None:
    K = 128
    g = torch.Generator().manual_seed(7)
    u = torch.randn((K, K), generator=g, dtype=torch.float64) * 0.1
    H = (mm64(u.T.contiguous(), u) + 0.1 * torch.eye(K, dtype=torch.float64)).to(torch.float32)
    su = make_sign_vector(K, 2026, "L0.mlp_in:u").numpy().astype(np.float32)
    st = _DummyStats(su_sign=su, H_I_whitened=H)

    # Single FP64 entry for K=128 is (128*128 + 128) * 8 = 132,096 bytes.
    # Cap at 200,000 bytes -> holds at most 1 entry, evicting previous on 2nd key.
    cache = StreamLDLCache(max_bytes=200_000)
    l1, _ = cache.get_or_compute(0, "mlp_in", st, torch.device("cpu"), had_k=128, math_mode="exact")
    l2, _ = cache.get_or_compute(1, "mlp_in", st, torch.device("cpu"), had_k=128, math_mode="exact")
    assert cache.evictions >= 1
    assert cache._cur_bytes <= 200_000

    # Different had_k must NOT collide with cached had_k=128 entry.
    l_h64, _ = cache.get_or_compute(1, "mlp_in", st, torch.device("cpu"), had_k=64, math_mode="exact")
    assert not torch.equal(l2, l_h64)
    assert l1.shape == (K, K)


def test_srd_linear_apply_clears_wmma_cache() -> None:
    mod = SRDLinear(64, 32, scale_mode="per_channel", bias=False)
    mod._wmma_tiles = torch.zeros((2, 2, 16, 4), dtype=torch.int32)
    mod._wmma_tiles_device = torch.device("cpu")
    mod.to("cpu")
    assert mod._wmma_tiles is None
    assert mod._wmma_tiles_device is None


def test_quantized_srd_weight_drop_w_hat_and_export_roundtrip(tmp_path: Path, monkeypatch) -> None:
    tp_i8 = _make_quick_tp_i8(seed=5)
    model = nn.Sequential()
    model.add_module("proj", nn.Linear(64, 32, bias=False))

    def _fake_q(weight, _tp, _cfg, **kwargs):
        N, K = int(weight.shape[0]), int(weight.shape[1])
        return QuantizedSRDWeight(
            payloads=np.zeros((N, K // 32, 4), dtype=np.uint32),
            scales=np.ones((N,), dtype=np.float16) * 0.02,
            s_in=None,
            scale_mode="per_channel",
            group_size=128,
            dmode=0,
            w_hat=weight.detach().cpu().to(torch.float32),
            mse=0.0,
            nmse=0.0,
            sqnr_db=30.0,
        )

    monkeypatch.setattr(srd4b_worker_mod, "quantize_linear_weight", _fake_q)
    cfg = SRDConfig(preset="fast", device="cpu")
    res, _ = parallel_quantize_srd4b_modules([("proj", model.proj)], tp_i8, cfg, devices=["cpu"])
    q = res["proj"]
    assert q.w_hat is None  # default keep_w_hat=False frees FP32 w_hat
    assert q.out_features == 32 and q.in_features == 64
    assert 4.0 < q.effective_bpw() < 5.0

    # Exporting QuantizedSRDWeight with w_hat=None must succeed and reload cleanly.
    export_srd_safetensors(model, tmp_path / "exp", tp_i8=tp_i8, cfg=cfg, quantized_layers=res)
    loaded = load_srd_safetensors(tmp_path / "exp", device="cpu")
    assert isinstance(loaded["layers"]["proj"], SRDLinear)
    assert loaded["layers"]["proj"].out_features == 32
    assert loaded["layers"]["proj"].in_features == 64


def test_evaluate_chunked_sums_matches_exact_scalar_reference() -> None:
    g = torch.Generator().manual_seed(42)
    T, V = 310, 40  # > 256 so multi-chunk path runs
    t_logits = torch.randn((T, V), generator=g, dtype=torch.float32)
    s_logits = t_logits + 0.15 * torch.randn((T, V), generator=g, dtype=torch.float32)
    t_lp = torch.log_softmax(t_logits, dim=-1)
    labels = torch.randint(0, V, (T,), generator=g, dtype=torch.long)

    ref = logits_metrics(t_logits, s_logits, labels.tolist(), [True] * T, topk=5, margin_edges=(0.0, float("inf")))
    got = compare(t_lp, s_logits, labels, teacher_logits=t_logits, tail=64)["all"]

    assert got["mean_kld_teacher_student"] == ref["mean_kld_teacher_student"] or abs(
        got["mean_kld_teacher_student"] - ref["mean_kld_teacher_student"]
    ) < 1e-6
    assert got["top1"] == ref["top1"]
    assert got["teacher_top1_in_student_top5"] == ref["teacher_top1_in_student_topk"]
    assert abs(got["ppl_student"] - ref["ppl_student"]) < 1e-4


def test_hash_tensor_memoryview_matches_tobytes_for_fp32_and_bf16() -> None:
    for dt in (torch.float32, torch.float16, torch.bfloat16, torch.int32):
        t = torch.arange(24).reshape(4, 6).to(dtype=dt)
        got = hash_tensor(t)
        raw = t.view(torch.int16) if dt == torch.bfloat16 else t
        expected_sha = hashlib.sha256(raw.numpy().tobytes(order="C")).hexdigest()
        assert got["sha256"] == expected_sha


def test_qad_chunked_topk_validation_sum64_matches_unchunked() -> None:
    torch.manual_seed(99)

    class _Backbone(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(32, 16)

        def forward(self, input_ids: torch.Tensor, attention_mask=None, use_cache: bool = False):
            return self.emb(input_ids)

    class _MiniLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = _Backbone()
            self.lm_head = nn.Linear(16, 32, bias=False)

        def forward(self, input_ids: torch.Tensor, attention_mask=None, use_cache: bool = False):
            return self.lm_head(self.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=use_cache))

    m = _MiniLM().eval()
    ids = torch.randint(0, 32, (1, 25), dtype=torch.long)
    with torch.no_grad():
        logits = m(ids)[:, :-1, :].squeeze(0)
        lp = torch.log_softmax(logits, dim=-1)
        top_v, top_i = torch.topk(lp, k=8, dim=-1)
        tp = (1.0 - torch.exp(top_v.to(torch.float64)).sum(dim=-1)).clamp_min(0.0).to(torch.float32)

    rec = {"id": "d0", "ids": ids, "topk_indices": top_i.to(torch.int32), "topk_logprobs": top_v.to(torch.float16), "tail_prob": tp}
    res_c5 = _evaluate_topk_validation_sum64(m, [rec], device=torch.device("cpu"), chunk_size=5)
    res_full = _evaluate_topk_validation_sum64(m, [rec], device=torch.device("cpu"), chunk_size=100)
    assert res_c5["all"]["mean_kld_teacher_student"] == res_full["all"]["mean_kld_teacher_student"]
    assert res_c5["all"]["top1"] == res_full["all"]["top1"] == 1.0
