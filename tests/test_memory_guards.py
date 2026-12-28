"""Regression tests for 30B-scale memory / OOM guards across workers, export, evaluate, and QAD."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from srd_quark_plugin import (
    ActivationCapture,
    Document,
    QuantizedSRDWeight,
    SRDConfig,
    SRDLinear,
    StreamLDLCache,
    block_ldl,
    build_teacher,
    capture_output_sensitivity,
    capture_streaming_output_sensitivity,
    capture_to_hessians,
    compare,
    compute_rotation_scales,
    export_srd_safetensors,
    find_decoder_blocks,
    hash_tensor,
    load_srd_safetensors,
    load_teacher,
    logits_metrics,
    make_sign_vector,
    mm64,
    pack_biased_tp_u32,
    parallel_quantize_srd4b_modules,
    quantize_codebook,
    refit_scales_hessian,
    rotate_hessian,
    rotate_weight,
    save_teacher,
    unrotate_weight,
)
from srd_quark_plugin import srd4b_worker as srd4b_worker_mod
from srd_quark_plugin.codec import CODEBOOK_SIZE, PRESETS
from srd_quark_plugin.qad import _evaluate_topk_validation_sum64
from srd_quark_plugin.streaming import _call_block, capture_initial_block_inputs
from srd_quark_plugin.teacher import (
    _forward_record,
    assemble_teacher_shards,
    build_teacher_shards,
)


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


def test_capture_sibling_gram_sharing_and_divergence_exact() -> None:
    torch.manual_seed(11)

    class _SiblingNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.q = nn.Linear(32, 32, bias=False)
            self.k = nn.Linear(32, 32, bias=False)
            self.v = nn.Linear(32, 32, bias=False)
            self.o = nn.Linear(32, 32, bias=False)

        def forward(self, x: torch.Tensor, diverge_v: bool = False) -> torch.Tensor:
            q_out = self.q(x)
            k_out = self.k(x)
            v_in = x * 2.0 + 0.1 if diverge_v else x
            v_out = self.v(v_in)
            return self.o(q_out + k_out + v_out)

    net = _SiblingNet().eval()
    names = ["q", "k", "v", "o"]
    xs = [torch.randn(1, 7, 32) for _ in range(3)]

    # 1. Shared siblings across all 3 steps: storage shared & 0-ULP identical to dedup=0.
    cap_shared = ActivationCapture(names, capture_gram=True, gram_dedup_window=4).attach(net)
    cap_ref = ActivationCapture(names, capture_gram=True, gram_dedup_window=0).attach(net)
    with torch.no_grad():
        for x in xs:
            net(x, diverge_v=False)
            cap_shared.clear_step_cache()
            cap_ref.clear_step_cache()
    res_shared = cap_shared.result(documents=["d0", "d1", "d2"], tokens=21)
    res_ref = cap_ref.result(documents=["d0", "d1", "d2"], tokens=21)
    cap_shared.close()
    cap_ref.close()

    assert res_shared.tensors["q"]["gram"].data_ptr() == res_shared.tensors["k"]["gram"].data_ptr()
    assert res_shared.tensors["q"]["gram"].data_ptr() == res_shared.tensors["v"]["gram"].data_ptr()
    assert res_shared.tensors["q"]["gram"].data_ptr() != res_shared.tensors["o"]["gram"].data_ptr()
    assert res_shared.hash() == res_ref.hash()

    # capture_to_hessians deduplicates sibling H storage and pop_gram releases raw grams.
    h_map = capture_to_hessians(res_shared, pop_gram=True)
    h_ref = capture_to_hessians(res_ref, pop_gram=False)
    assert h_map["q"].data_ptr() == h_map["k"].data_ptr() == h_map["v"].data_ptr()
    for n in names:
        assert "gram" not in res_shared.tensors[n]
        assert torch.equal(h_map[n], h_ref[n])

    # 2. Sibling divergence on step 2 triggers CoW fork and stays exact vs dedup=0.
    cap_div = ActivationCapture(names, capture_gram=True, gram_dedup_window=4).attach(net)
    cap_div_ref = ActivationCapture(names, capture_gram=True, gram_dedup_window=0).attach(net)
    with torch.no_grad():
        for step, x in enumerate(xs):
            net(x, diverge_v=(step == 1))
            cap_div.clear_step_cache()
            cap_div_ref.clear_step_cache()
    r_div = cap_div.result(documents=["d0", "d1", "d2"], tokens=21)
    r_div_ref = cap_div_ref.result(documents=["d0", "d1", "d2"], tokens=21)
    cap_div.close()
    cap_div_ref.close()

    assert r_div.tensors["q"]["gram"].data_ptr() == r_div.tensors["k"]["gram"].data_ptr()
    assert r_div.tensors["q"]["gram"].data_ptr() != r_div.tensors["v"]["gram"].data_ptr()
    for n in names:
        torch.testing.assert_close(r_div.tensors[n]["gram"], r_div_ref.tensors[n]["gram"], rtol=1e-12, atol=1e-12)


def test_sensitivity_chunked_tail_matches_unchunked_exact() -> None:
    torch.manual_seed(23)

    class _Block(nn.Module):
        def __init__(self, d: int = 32) -> None:
            super().__init__()
            self.norm = nn.LayerNorm(d)
            self.fc1 = nn.Linear(d, d, bias=False)
            self.fc2 = nn.Linear(d, d, bias=False)

        def forward(self, h: torch.Tensor, **kwargs) -> torch.Tensor:
            return h + self.fc2(torch.nn.functional.silu(self.fc1(self.norm(h))))

    class _LM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_tokens = nn.Embedding(48, 32)
            self.layers = nn.ModuleList([_Block(32), _Block(32)])
            self.norm = nn.LayerNorm(32)
            self.lm_head = nn.Linear(32, 48, bias=False)

        def forward(self, input_ids: torch.Tensor, attention_mask=None, use_cache: bool = False):
            h = self.embed_tokens(input_ids)
            for blk in self.layers:
                h = blk(h)
            return self.lm_head(self.norm(h))

    model = _LM().eval()
    docs = [
        Document(id=f"s{i}", partition="val", ids=torch.randint(0, 48, (1, 14), dtype=torch.long), tokens=14)
        for i in range(2)
    ]
    names = ["layers.0.fc1", "layers.0.fc2", "layers.1.fc1", "layers.1.fc2"]
    b_path, blocks = find_decoder_blocks(model)
    hiddens, kwargs_list = capture_initial_block_inputs(
        model, blocks, [{"input_ids": d.ids} for d in docs], block_list_path=b_path
    )

    def _sel(blk: nn.Module, pfx: str):
        return (
            [(f"{pfx}.{n}", n, m) for n, m in blk.named_modules() if isinstance(m, nn.Linear)],
            [],
        )

    for mode in ("true_fisher", "ce"):
        r_full = capture_output_sensitivity(
            model, docs, names, device=torch.device("cpu"), loss_mode=mode, seed=2026, tail_chunk_size=1024
        )
        r_chk = capture_output_sensitivity(
            model, docs, names, device=torch.device("cpu"), loss_mode=mode, seed=2026, tail_chunk_size=3
        )
        assert r_full.hash() == r_chk.hash()

        s_full = capture_streaming_output_sensitivity(
            model,
            blocks,
            b_path,
            hiddens,
            kwargs_list,
            _call_block,
            _sel,
            device=torch.device("cpu"),
            input_ids_list=[d.ids for d in docs],
            doc_ids=[d.id for d in docs],
            chunk_batches=2,
            tail_chunk_size=1024,
            loss_mode=mode,
            seed=2026,
        )
        s_chk = capture_streaming_output_sensitivity(
            model,
            blocks,
            b_path,
            hiddens,
            kwargs_list,
            _call_block,
            _sel,
            device=torch.device("cpu"),
            input_ids_list=[d.ids for d in docs],
            doc_ids=[d.id for d in docs],
            chunk_batches=2,
            tail_chunk_size=3,
            loss_mode=mode,
            seed=2026,
        )
        assert s_full.hash() == s_chk.hash()
        for n in names:
            torch.testing.assert_close(s_chk.diag_ho[n], r_full.diag_ho[n], rtol=1e-12, atol=1e-12)


def test_teacher_build_shards_and_chunked_topk_bit_exact(tmp_path: Path) -> None:
    torch.manual_seed(31)

    class _SmallLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(40, 16)
            self.head = nn.Linear(16, 40, bias=False)

        def forward(self, input_ids: torch.Tensor, attention_mask=None, use_cache: bool = False):
            return self.head(self.emb(input_ids))

    model = _SmallLM().eval()
    docs = [
        Document(id=f"doc{i}", partition="val", ids=torch.randint(0, 40, (1, 13), dtype=torch.long), tokens=13)
        for i in range(3)
    ]

    # 1. Chunked top-k forward matches unchunked 0-ULP bit-for-bit.
    rec_c3 = _forward_record(model, docs[0], torch.device("cpu"), torch.float16, top_k=8, chunk_rows=3)
    rec_c100 = _forward_record(model, docs[0], torch.device("cpu"), torch.float16, top_k=8, chunk_rows=100)
    assert torch.equal(rec_c3["topk_indices"], rec_c100["topk_indices"])
    assert torch.equal(rec_c3["topk_logprobs"], rec_c100["topk_logprobs"])
    assert torch.equal(rec_c3["tail_prob"], rec_c100["tail_prob"])

    # 2. build_teacher_shards keeps zero documents in RAM, assembles & validates identically to build_teacher.
    for tk in (0, 8):
        ref = build_teacher(model, docs, device=torch.device("cpu"), store_logits=(tk == 0), top_k=tk)
        parts = tmp_path / f"parts_tk{tk}"
        meta = build_teacher_shards(
            model, docs, device=torch.device("cpu"), parts_dir=parts, store_logits=(tk == 0), top_k=tk
        )
        assert "documents" not in meta
        assert len(meta["shard_paths"]) == len(docs)
        assert meta["teacher_hash"] == ref["teacher_hash"]

        assembled = assemble_teacher_shards(meta)
        out_pt = save_teacher(assembled, tmp_path / f"teacher_tk{tk}.pt")
        loaded = load_teacher(out_pt)
        assert loaded["teacher_hash"] == ref["teacher_hash"]
        assert loaded["tokens"] == ref["tokens"]
        assert len(loaded["documents"]) == len(docs)


def test_rotation_and_ldlq_helpers_preserve_inputs() -> None:
    torch.manual_seed(77)
    N, K = 64, 64
    W = torch.randn((N, K), dtype=torch.float32)
    W_orig = W.clone()
    u = torch.randn((K, K), dtype=torch.float64) * 0.1
    H = (mm64(u.T.contiguous(), u) + 0.1 * torch.eye(K, dtype=torch.float64)).contiguous()
    H_orig = H.clone()

    sign_u = make_sign_vector(K, 2026, "u")
    sign_v = make_sign_vector(N, 2026, "v")
    su, sv = compute_rotation_scales(W, sign_u, sign_v, 64, 32)
    W_rot = rotate_weight(W, su, sv, 64, 32)
    W_back = unrotate_weight(W_rot, su, sv, 64, 32)
    H_rot = rotate_hessian(H, su, 64)
    L, H_work = block_ldl(H_rot, block_size=32, damp=0.01)

    q_i8 = torch.clamp(torch.round(W / 0.02), -127, 127).to(torch.int8)
    s_init = torch.full((N,), 0.02, dtype=torch.float32)
    s_new = refit_scales_hessian(W, q_i8, s_init, H, scale_mode="per_channel", group_size=128, scale_dtype="fp32")

    assert torch.equal(W, W_orig)
    assert torch.equal(H, H_orig)
    torch.testing.assert_close(W_back, W_orig, rtol=1e-5, atol=1e-5)
    assert L.shape == (K, K) and H_work.shape == (K, K)
    assert s_new.shape == (N,)
