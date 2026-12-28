"""Tests for multi-GPU row-sharded quantization and sequential block-wise streaming."""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import List

import numpy as np
import pytest
import torch
import torch.nn as nn
from safetensors.torch import load_file, save_file

from srd_quark_plugin import (
    MTP_FILENAME,
    VISION_FILENAME,
    Document,
    SRDConfig,
    SRDProcessor,
    build_device_quant_contexts,
    export_srd_safetensors,
    export_streaming_checkpoints,
    find_decoder_blocks,
    is_mtp_key,
    is_vision_key,
    load_srd_safetensors,
    mm64,
    quantize_codebook,
    quantize_linear_weight,
    quantize_model_streaming,
)
from srd_quark_plugin.codec import CODEBOOK_SIZE, PRESETS
from srd_quark_plugin.streaming import (
    LazyHFModelHandle,
    _read_safetensors_weight_map,
    _reinit_meta_rotary_buffers,
)


def _cuda_available() -> bool:
    return torch.cuda.is_available()


def _worker_devices_for_test() -> List[str]:
    if not torch.cuda.is_available():
        return ["cpu"]
    n = torch.cuda.device_count()
    if n >= 2:
        return ["cuda:0", "cuda:1"]
    return ["cuda:0", "cuda:0"]


def _make_quick_tp_i8(seed: int = 2026) -> np.ndarray:
    rng = np.random.default_rng(seed)
    c = rng.standard_normal((CODEBOOK_SIZE, 4)).astype(np.float32) * 0.5
    return quantize_codebook(c, float(PRESETS["raw0"]["scale_fp16"]), float(PRESETS["raw0"]["sp"]))


def _make_spd_hessian(K: int, *, seed: int = 7) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    u = torch.randn((K // 2, K), generator=g, dtype=torch.float64) * (1.0 / math.sqrt(K))
    return mm64(u.T.contiguous(), u) + 0.05 * torch.eye(K, dtype=torch.float64)


class _ToyDecoderBlock(nn.Module):
    """Minimal Transformer block with sibling q/k/v -> o_proj and gate/up -> down_proj."""

    def __init__(self, hidden: int = 128, inter: int = 192) -> None:
        super().__init__()
        self.input_layernorm = nn.LayerNorm(hidden)
        self.q_proj = nn.Linear(hidden, hidden, bias=False)
        self.k_proj = nn.Linear(hidden, hidden, bias=False)
        self.v_proj = nn.Linear(hidden, hidden, bias=False)
        self.o_proj = nn.Linear(hidden, hidden, bias=False)
        self.post_attention_layernorm = nn.LayerNorm(hidden)
        self.gate_proj = nn.Linear(hidden, inter, bias=False)
        self.up_proj = nn.Linear(hidden, inter, bias=False)
        self.down_proj = nn.Linear(inter, hidden, bias=False)

    def forward(self, hidden_states: torch.Tensor, **kwargs) -> torch.Tensor:
        h = self.input_layernorm(hidden_states)
        attn_in = (self.q_proj(h) + self.k_proj(h) + self.v_proj(h)) * (1.0 / 3.0)
        hidden_states = hidden_states + self.o_proj(torch.nn.functional.silu(attn_in))
        h2 = self.post_attention_layernorm(hidden_states)
        mlp = torch.nn.functional.silu(self.gate_proj(h2)) * self.up_proj(h2)
        hidden_states = hidden_states + self.down_proj(mlp)
        return hidden_states


class _ToyLM(nn.Module):
    def __init__(self, vocab: int = 256, hidden: int = 128, inter: int = 192, n_layers: int = 3) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, hidden)
        self.layers = nn.ModuleList([_ToyDecoderBlock(hidden, inter) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(hidden)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False) -> torch.Tensor:
        h = self.embed_tokens(input_ids)
        for layer in self.layers:
            h = layer(h, use_cache=use_cache)
        return self.lm_head(self.norm(h))


def test_multi_gpu_row_sharding_bit_exact_ldlq_and_rtn() -> None:
    if not _cuda_available():
        pytest.skip("CUDA/HIP required")

    workers = _worker_devices_for_test()
    tp_i8 = _make_quick_tp_i8(seed=42)
    g = torch.Generator().manual_seed(1234)
    N, K = 256, 256
    W = torch.randn((N, K), generator=g, dtype=torch.float32) * (1.0 / math.sqrt(K))
    H = _make_spd_hessian(K, seed=1234)
    sens = torch.linspace(1.0, 10.0, N, dtype=torch.float64)

    # 1. Exact mode: Hadamard 128x16 + LDLQ + NBand (Dense INT8 + heterogeneous bands) + refit.
    cfg_nband = SRDConfig(
        preset="balanced",
        use_hadamard=True,
        hadamard_k=128,
        hadamard_n=16,
        use_ldlq=True,
        scale_refit=True,
        use_n_banding=True,
        n_band_group_mult=2,
        n_band_ratios=(0.25, 0.25, 0.50),
        n_band_presets=("balanced", "fast", "fast"),
        n_band_scale_modes=("per_128", "per_channel", "per_channel"),
        n_band_dense_top_frac=0.125,  # 32 dense rows
        math_mode="exact",
        device="cuda:0",
    )
    ctxs = build_device_quant_contexts(tp_i8, cfg_nband, workers)

    q_1gpu = quantize_linear_weight(
        W, tp_i8, cfg_nband, hessian=H, row_sensitivity=sens, layer_name="nband_test"
    )
    q_mgpu = quantize_linear_weight(
        W,
        tp_i8,
        cfg_nband,
        hessian=H,
        row_sensitivity=sens,
        layer_name="nband_test",
        worker_devices=workers,
        device_contexts=ctxs,
    )
    assert np.array_equal(q_1gpu.payloads, q_mgpu.payloads)
    assert np.array_equal(q_1gpu.scales, q_mgpu.scales)
    assert q_1gpu.dense_q_i8 is not None and q_mgpu.dense_q_i8 is not None
    assert np.array_equal(q_1gpu.dense_q_i8, q_mgpu.dense_q_i8)
    assert q_1gpu.dense_scales is not None and q_mgpu.dense_scales is not None
    assert np.array_equal(q_1gpu.dense_scales, q_mgpu.dense_scales)
    assert q_1gpu.band_scales is not None and q_mgpu.band_scales is not None
    for b1, b2 in zip(q_1gpu.band_scales, q_mgpu.band_scales):
        assert np.array_equal(b1, b2)
    assert torch.equal(q_1gpu.w_hat, q_mgpu.w_hat)

    # 2. Exact mode across all scale modes (per_channel, per_128, fixed) for both LDLQ and RTN.
    for use_ldlq in (True, False):
        for scale_mode in ("per_channel", "per_128", "fixed"):
            cfg_m = SRDConfig(
                preset="fast",
                scale_mode=scale_mode,
                use_hadamard=True,
                hadamard_k=64,
                hadamard_n=32,
                use_ldlq=use_ldlq,
                scale_refit=True,
                math_mode="exact",
                device="cuda:0",
            )
            ctxs_m = build_device_quant_contexts(tp_i8, cfg_m, workers)
            q1 = quantize_linear_weight(W, tp_i8, cfg_m, hessian=H if use_ldlq else None, layer_name=f"m_{scale_mode}")
            qm = quantize_linear_weight(
                W,
                tp_i8,
                cfg_m,
                hessian=H if use_ldlq else None,
                layer_name=f"m_{scale_mode}",
                worker_devices=workers,
                device_contexts=ctxs_m,
            )
            assert np.array_equal(q1.payloads, qm.payloads), f"payload mismatch ({use_ldlq}, {scale_mode})"
            assert np.array_equal(q1.scales, qm.scales), f"scales mismatch ({use_ldlq}, {scale_mode})"
            assert torch.equal(q1.w_hat, qm.w_hat), f"w_hat mismatch ({use_ldlq}, {scale_mode})"

    # 3. Fast math modes (fast_fp64 / fast_fp32) multi-GPU empirical parity.
    for mmode, tol in (("fast_fp64", 1e-6), ("fast_fp32", 1e-2)):
        cfg_f = SRDConfig(
            preset="fast",
            use_hadamard=True,
            hadamard_k=128,
            hadamard_n=16,
            use_ldlq=True,
            scale_refit=True,
            math_mode=mmode,
            device="cuda:0",
        )
        ctxs_f = build_device_quant_contexts(tp_i8, cfg_f, workers)
        q1 = quantize_linear_weight(W, tp_i8, cfg_f, hessian=H, layer_name=f"f_{mmode}")
        qm = quantize_linear_weight(
            W, tp_i8, cfg_f, hessian=H, layer_name=f"f_{mmode}", worker_devices=workers, device_contexts=ctxs_f
        )
        assert abs(q1.sqnr_db - qm.sqnr_db) < tol


def test_streaming_static_matches_processor_bit_exact_and_propagation_active(tmp_path: Path) -> None:
    if not _cuda_available():
        pytest.skip("CUDA/HIP required")

    torch.manual_seed(2026)
    base_model = _ToyLM(vocab=256, hidden=128, inter=192, n_layers=3).eval()
    docs = [
        Document(id=f"d{i}", partition="calib", ids=torch.randint(0, 256, (1, 24)), tokens=24)
        for i in range(4)
    ]

    # Save a tiny deterministic codebook once so all runs share identical tp_i8 quickly.
    cb_path = tmp_path / "tp_i8.npy"
    np.save(cb_path, _make_quick_tp_i8(seed=99))

    cfg = SRDConfig(
        preset="fast",
        use_hadamard=True,
        hadamard_k=64,
        hadamard_n=32,
        use_ldlq=True,
        scale_refit=True,
        math_mode="exact",
        codebook_path=str(cb_path),
        exclude_layers=["lm_head"],
        calib_batches=4,
        max_calib_tokens=1024,
        device="cuda:0",
    )

    # 1. Reference: SRDProcessor (static full-model live calibration).
    m_proc = copy.deepcopy(base_model).to("cuda:0")
    proc = SRDProcessor(m_proc, cfg, calib_data=docs)
    proc.apply()

    # 2. Streaming with block_propagation=False, intra_block_propagation=False -> 0-ULP bit-exact to Processor.
    m_static_stream = copy.deepcopy(base_model).to("cuda:0")
    res_static = quantize_model_streaming(
        m_static_stream,
        cfg,
        docs,
        devices=_worker_devices_for_test(),
        block_propagation=False,
        intra_block_propagation=False,
    )
    assert res_static.block_list_path == "layers"
    assert res_static.num_blocks == 3
    assert len(res_static.layer_stats) == 21  # 7 linears x 3 blocks
    for name in proc.layer_stats:
        assert name in res_static.layer_stats
        p_w = dict(m_proc.named_modules())[name].weight.detach().cpu()
        s_w = dict(m_static_stream.named_modules())[name].weight.detach().cpu()
        assert torch.equal(p_w, s_w), f"Static streaming mismatch on {name}"

    # 3. Full sequential streaming (block_propagation=True, intra_block_propagation=True).
    m_seq = copy.deepcopy(base_model).to("cuda:0")
    res_seq = quantize_model_streaming(
        m_seq,
        cfg,
        docs,
        devices=_worker_devices_for_test(),
        block_propagation=True,
        intra_block_propagation=True,
    )
    # Stage discovery must split each block into 4 stages: [q,k,v], [o], [gate,up], [down].
    assert res_seq.layer_stats["layers.0.q_proj"]["stage_idx"] == 0
    assert res_seq.layer_stats["layers.0.k_proj"]["stage_idx"] == 0
    assert res_seq.layer_stats["layers.0.v_proj"]["stage_idx"] == 0
    assert res_seq.layer_stats["layers.0.o_proj"]["stage_idx"] == 1
    assert res_seq.layer_stats["layers.0.gate_proj"]["stage_idx"] == 2
    assert res_seq.layer_stats["layers.0.up_proj"]["stage_idx"] == 2
    assert res_seq.layer_stats["layers.0.down_proj"]["stage_idx"] == 3

    # Stage 0 of block 0 sees identical unquantized input -> bit-exact to static!
    assert torch.equal(
        m_proc.layers[0].q_proj.weight.detach().cpu(),
        m_seq.layers[0].q_proj.weight.detach().cpu(),
    )
    # Downstream layers (e.g. block 2 down_proj) see error-propagated activations -> distinct from static.
    assert not torch.equal(
        m_proc.layers[2].down_proj.weight.detach().cpu(),
        m_seq.layers[2].down_proj.weight.detach().cpu(),
    )

    # Verify finite logits and high output fidelity on calibration docs.
    with torch.no_grad():
        ref_out = base_model.to("cuda:0")(docs[0].ids.to("cuda:0"))
        seq_out = m_seq(docs[0].ids.to("cuda:0"))
        assert torch.isfinite(seq_out).all()
        rel_err = float((ref_out - seq_out).norm() / ref_out.norm().clamp_min(1e-8))
        assert rel_err < 0.25


def test_streaming_checkpoint_resume_and_export_roundtrip_bit_exact(tmp_path: Path) -> None:
    if not _cuda_available():
        pytest.skip("CUDA/HIP required")

    torch.manual_seed(77)
    base_model = _ToyLM(vocab=256, hidden=128, inter=192, n_layers=3).eval()
    docs = [
        Document(id=f"d{i}", partition="calib", ids=torch.randint(0, 256, (1, 20)), tokens=20)
        for i in range(3)
    ]
    cb_path = tmp_path / "tp_i8.npy"
    np.save(cb_path, _make_quick_tp_i8(seed=77))

    cfg = SRDConfig(
        preset="fast",
        use_hadamard=True,
        hadamard_k=128,
        hadamard_n=16,
        use_ldlq=True,
        scale_refit=True,
        use_n_banding=True,
        n_band_group_mult=2,
        n_band_ratios=(0.25, 0.25, 0.50),
        n_band_presets=("balanced", "fast", "fast"),
        n_band_scale_modes=("per_channel", "per_channel", "per_channel"),
        n_band_dense_top_frac=0.125,
        math_mode="exact",
        codebook_path=str(cb_path),
        exclude_layers=["lm_head"],
        calib_batches=3,
        max_calib_tokens=1024,
        device="cuda:0",
    )
    workers = _worker_devices_for_test()

    # Run A: uninterrupted full run -> export.
    ckpt_full = tmp_path / "ckpt_full"
    exp_full = tmp_path / "exp_full"
    m_full = copy.deepcopy(base_model)
    res_full = quantize_model_streaming(
        m_full, cfg, docs, devices=workers, checkpoint_dir=ckpt_full, export_dir=exp_full
    )
    assert res_full.completed_blocks == [0, 1, 2]
    assert res_full.resumed_blocks == []
    assert res_full.export_path is not None and res_full.export_path.is_file()

    # Run B1: stop after 2 blocks.
    ckpt_res = tmp_path / "ckpt_res"
    exp_res = tmp_path / "exp_res"
    m_part1 = copy.deepcopy(base_model)
    res_part1 = quantize_model_streaming(
        m_part1, cfg, docs, devices=workers, checkpoint_dir=ckpt_res, max_blocks=2
    )
    assert res_part1.completed_blocks == [0, 1]
    assert not (ckpt_res / "state" / "hidden_after_0000.pt").exists()
    assert (ckpt_res / "state" / "hidden_after_0001.pt").is_file()

    # Config mismatch must fail loudly on resume.
    cfg_wrong = SRDConfig(**{**cfg.to_dict(), "ldlq_damp": 0.05})
    with pytest.raises(ValueError, match="config_hash mismatch"):
        quantize_model_streaming(
            copy.deepcopy(base_model), cfg_wrong, docs, devices=workers, checkpoint_dir=ckpt_res, resume=True
        )

    # Run B2: resume from block 2 and export.
    m_part2 = copy.deepcopy(base_model)
    res_part2 = quantize_model_streaming(
        m_part2,
        cfg,
        docs,
        devices=workers,
        checkpoint_dir=ckpt_res,
        resume=True,
        export_dir=exp_res,
    )
    assert res_part2.resumed_blocks == [0, 1]
    assert res_part2.completed_blocks == [0, 1, 2]
    assert not (ckpt_res / "state" / "hidden_after_0001.pt").exists()
    assert res_part2.export_path is not None and res_part2.export_path.is_file()

    # Byte-for-byte / 0-ULP comparison of exported safetensors between uninterrupted and resumed runs.
    t_full = load_file(str(exp_full / "srd_model.safetensors"), device="cpu")
    t_res = load_file(str(exp_res / "srd_model.safetensors"), device="cpu")
    assert set(t_full.keys()) == set(t_res.keys())
    for k in t_full:
        assert torch.equal(t_full[k], t_res[k]), f"Exported tensor mismatch after resume: {k}"

    # Reload via load_srd_safetensors and verify forward parity with in-memory quantized model.
    m_reload = copy.deepcopy(base_model).to("cuda:0")
    load_srd_safetensors(exp_res, m_reload, device="cuda:0")
    m_reload.eval()
    with torch.no_grad():
        x = docs[0].ids.to("cuda:0")
        y_reload = m_reload(x)
        y_full = m_full.to("cuda:0")(x)
        assert torch.isfinite(y_reload).all()
        diff = float((y_reload - y_full).abs().max().item())
        assert diff < 1e-2


def test_streaming_release_block_weights_preserves_non_quantized_export(tmp_path: Path) -> None:
    if not _cuda_available():
        pytest.skip("CUDA/HIP required")

    torch.manual_seed(55)
    base_model = _ToyLM(vocab=128, hidden=128, inter=128, n_layers=2).eval()
    docs = [Document(id="d0", partition="calib", ids=torch.randint(0, 128, (1, 16)), tokens=16)]
    cb_path = tmp_path / "tp_i8.npy"
    np.save(cb_path, _make_quick_tp_i8(seed=55))

    cfg = SRDConfig(
        preset="fast",
        use_hadamard=True,
        hadamard_k=64,
        hadamard_n=32,
        use_ldlq=True,
        math_mode="fast_fp32",
        codebook_path=str(cb_path),
        exclude_layers=["lm_head"],
        calib_batches=1,
        device="cuda:0",
    )

    m_rel = copy.deepcopy(base_model)
    exp_dir = tmp_path / "exp_rel"
    quantize_model_streaming(
        m_rel,
        cfg,
        docs,
        devices=_worker_devices_for_test(),
        checkpoint_dir=tmp_path / "ckpt_rel",
        export_dir=exp_dir,
        release_block_weights=True,
    )
    # Quantized linear weights were released to meta, while non-quantized norms stayed intact.
    assert m_rel.layers[0].q_proj.weight.is_meta
    assert not m_rel.layers[0].input_layernorm.weight.is_meta

    t_exp = load_file(str(exp_dir / "srd_model.safetensors"), device="cpu")
    assert "layers.0.input_layernorm.weight" in t_exp
    assert "embed_tokens.weight" in t_exp
    assert "lm_head.weight" in t_exp
    assert torch.equal(t_exp["layers.0.input_layernorm.weight"], base_model.layers[0].input_layernorm.weight)

    m_reload = copy.deepcopy(base_model).to("cuda:0")
    load_srd_safetensors(exp_dir, m_reload, device="cuda:0")
    with torch.no_grad():
        out = m_reload(docs[0].ids.to("cuda:0"))
        assert torch.isfinite(out).all()


def test_streaming_qwen35_hybrid_and_lazy_safetensors_roundtrip(tmp_path: Path) -> None:
    if not _cuda_available():
        pytest.skip("CUDA/HIP required")

    try:
        from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel
    except Exception:
        pytest.skip("Qwen3_5TextModel not available in installed transformers")

    torch.manual_seed(35)
    tc = Qwen3_5TextConfig(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=192,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        linear_num_key_heads=2,
        linear_num_value_heads=16,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        layer_types=["linear_attention", "full_attention"],
    )
    tc._attn_implementation = "sdpa"
    eager_model = Qwen3_5TextModel(tc).eval()
    for _p in eager_model.parameters():
        _p.data = _p.data.to(dtype=torch.bfloat16)

    # Save eager_model as a 2-shard HF safetensors directory to test real sharded lazy loading.
    src_dir = tmp_path / "mini_qwen35"
    src_dir.mkdir(parents=True, exist_ok=True)
    sd = {k: v.detach().cpu().contiguous() for k, v in eager_model.state_dict().items()}
    keys = sorted(sd.keys())
    mid = len(keys) // 2
    s0 = {k: sd[k] for k in keys[:mid]}
    s1 = {k: sd[k] for k in keys[mid:]}
    save_file(s0, str(src_dir / "model-00001-of-00002.safetensors"))
    save_file(s1, str(src_dir / "model-00002-of-00002.safetensors"))
    weight_map = {k: "model-00001-of-00002.safetensors" for k in s0}
    weight_map.update({k: "model-00002-of-00002.safetensors" for k in s1})
    (src_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map}, indent=2), encoding="utf-8"
    )

    docs = [
        Document(id=f"q{i}", partition="calib", ids=torch.randint(0, 256, (1, 16)), tokens=16)
        for i in range(2)
    ]
    cb_path = tmp_path / "tp_i8.npy"
    np.save(cb_path, _make_quick_tp_i8(seed=35))

    cfg = SRDConfig(
        preset="fast",
        use_hadamard=True,
        hadamard_k=64,
        hadamard_n=32,
        use_ldlq=True,
        scale_refit=True,
        math_mode="exact",
        codebook_path=str(cb_path),
        calib_batches=2,
        max_calib_tokens=512,
        device="cuda:0",
    )
    workers = _worker_devices_for_test()

    # 1. Eager CPU model streaming run.
    exp_eager = tmp_path / "exp_eager"
    res_eager = quantize_model_streaming(
        copy.deepcopy(eager_model),
        cfg,
        docs,
        devices=workers,
        checkpoint_dir=tmp_path / "ckpt_eager",
        export_dir=exp_eager,
    )
    # Note: in_proj_a/in_proj_b have out_features=4 (valid SRD rows, K=128 multiple of 32),
    # linear_attn has 5 linears + 3 mlp = 8; full_attention has 4 self_attn + 3 mlp = 7 -> 15 total.
    assert len(res_eager.layer_stats) == 15
    assert res_eager.layer_stats["layers.0.linear_attn.in_proj_qkv"]["stage_idx"] == 0
    assert res_eager.layer_stats["layers.0.linear_attn.out_proj"]["stage_idx"] == 1
    assert res_eager.layer_stats["layers.0.mlp.gate_proj"]["stage_idx"] == 2
    assert res_eager.layer_stats["layers.0.mlp.down_proj"]["stage_idx"] == 3
    assert res_eager.layer_stats["layers.1.self_attn.q_proj"]["stage_idx"] == 0
    assert res_eager.layer_stats["layers.1.self_attn.o_proj"]["stage_idx"] == 1

    # 2. Lazy meta-skeleton streaming run loading 1 block at a time from the 2 safetensors shards.
    with torch.device("meta"):
        meta_model = Qwen3_5TextModel(tc)
    _reinit_meta_rotary_buffers(meta_model, tc)
    meta_model.eval()
    lazy_handle = LazyHFModelHandle(
        model=meta_model,
        model_dir=src_dir,
        config=tc,
        weight_map=_read_safetensors_weight_map(src_dir),
        dtype=torch.bfloat16,
    )
    exp_lazy = tmp_path / "exp_lazy"
    res_lazy = quantize_model_streaming(
        meta_model,
        cfg,
        docs,
        devices=workers,
        checkpoint_dir=tmp_path / "ckpt_lazy",
        export_dir=exp_lazy,
        lazy_handle=lazy_handle,
    )
    assert res_lazy.completed_blocks == [0, 1]
    # All block parameters must have been released back to meta.
    assert all(p.is_meta for p in meta_model.layers[0].parameters())
    assert all(p.is_meta for p in meta_model.layers[1].parameters())

    # 3. Eager vs lazy exported safetensors must be 0-ULP bit-identical across ALL keys!
    t_eager = load_file(str(exp_eager / "srd_model.safetensors"), device="cpu")
    t_lazy = load_file(str(exp_lazy / "srd_model.safetensors"), device="cpu")
    assert set(t_eager.keys()) == set(t_lazy.keys())
    for k in t_eager:
        assert torch.equal(t_eager[k], t_lazy[k]), f"Lazy vs eager export mismatch on key: {k}"

    # 4. Reload exported Qwen3_5 checkpoint via load_srd_safetensors and run forward.
    reloaded = Qwen3_5TextModel(tc).to(device="cuda:0", dtype=torch.bfloat16).eval()
    load_srd_safetensors(exp_lazy, reloaded, device="cuda:0")
    with torch.no_grad():
        out = reloaded(input_ids=docs[0].ids.to("cuda:0"), use_cache=False)
        assert torch.isfinite(out.last_hidden_state).all()


class _TinyVLMWithMTP(nn.Module):
    """Minimal language + vision + MTP model for separate safetensors export tests."""

    def __init__(self, hidden: int = 32) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.language_model = nn.Module()
        self.model.language_model.embed_tokens = nn.Embedding(16, hidden)
        self.model.language_model.layers = nn.ModuleList([_ToyDecoderBlock(hidden=hidden, inter=hidden * 2)])
        self.model.visual = nn.Module()
        self.model.visual.patch_embed = nn.Linear(hidden, hidden)
        self.model.visual.merger = nn.Linear(hidden, hidden)
        self.mtp = nn.Module()
        self.mtp.fc = nn.Linear(hidden, hidden, bias=False)
        self.lm_head = nn.Linear(hidden, 16, bias=False)


def test_separate_mtp_and_vision_safetensors_export_and_reload(tmp_path: Path) -> None:
    """MTP and VLM vision weights export unquantized to mtp.safetensors & vision.safetensors."""
    from srd_quark_plugin import SRDLinear
    from srd_quark_plugin.codec import pack_biased_tp_u32

    assert is_mtp_key("mtp.fc.weight")
    assert is_mtp_key("mtp.layers.0.mlp.gate_proj.weight")
    assert not is_mtp_key("model.language_model.layers.0.mlp.gate_proj.weight")
    assert is_vision_key("model.visual.blocks.0.attn.qkv.weight")
    assert is_vision_key("model.visual.merger.linear_fc1.bias")
    assert not is_vision_key("model.language_model.layers.0.self_attn.q_proj.weight")

    torch.manual_seed(7)
    model = _TinyVLMWithMTP(hidden=32).eval()
    orig_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    # Build one synthetic SRDLinear module on CPU for layer 0 q_proj.
    rng = np.random.default_rng(7)
    tp_i8 = rng.integers(-64, 65, size=(CODEBOOK_SIZE, 4), dtype=np.int8)
    tp_biased = pack_biased_tp_u32(tp_i8)
    q_mod = SRDLinear(
        in_features=32,
        out_features=32,
        dmode=0,
        scale_mode="per_channel",
        scale_dtype="fp16",
        group_size=32,
        bias=False,
    )
    q_mod.scales.fill_(1.0)
    q_mod.tp_biased.copy_(torch.from_numpy(tp_biased.view(np.int32).copy()))
    model.model.language_model.layers[0].q_proj = q_mod

    cfg = SRDConfig(
        preset="fast",
        use_hadamard=False,
        use_ldlq=False,
        use_n_banding=False,
        scale_refit=False,
        math_mode="fast_fp32",
        exclude_layers=["*embed_tokens*", "*lm_head*", "*visual*", "*mtp*"],
        device="cpu",
    )

    # 1. Direct export_srd_safetensors with separate_mtp=True, separate_vision=True.
    exp_direct = tmp_path / "exp_direct"
    export_srd_safetensors(
        model, exp_direct, tp_i8=tp_i8, cfg=cfg, separate_mtp=True, separate_vision=True
    )

    # 2. Streaming export_streaming_checkpoints from synthetic block checkpoint (both source_model_dir & model).
    src_dir = tmp_path / "src_model"
    src_dir.mkdir()
    save_file(orig_sd, str(src_dir / "model.safetensors"))

    ckpt_dir = tmp_path / "ckpt"
    (ckpt_dir / "blocks").mkdir(parents=True)
    np.save(ckpt_dir / "codebook.npy", tp_i8)
    direct_cfg = json.loads((exp_direct / "srd_config.json").read_text(encoding="utf-8"))
    direct_core_t = load_file(str(exp_direct / "srd_model.safetensors"), device="cpu")
    lname = "model.language_model.layers.0.q_proj"
    blk_tensors = {k: v for k, v in direct_core_t.items() if k.startswith(f"{lname}.")}
    save_file(blk_tensors, str(ckpt_dir / "blocks" / "block_0000.safetensors"))
    (ckpt_dir / "blocks" / "block_0000.json").write_text(
        json.dumps({"quantized_layers": {lname: direct_cfg["quantized_layers"][lname]}}),
        encoding="utf-8",
    )
    (ckpt_dir / "manifest.json").write_text(
        json.dumps(
            {
                "manifest_version": "srd_streaming_v1",
                "num_blocks": 1,
                "completed_blocks": [0],
                "codec": cfg.to_dict(),
            }
        ),
        encoding="utf-8",
    )

    exp_src = tmp_path / "exp_src"
    export_streaming_checkpoints(
        ckpt_dir, exp_src, source_model_dir=src_dir, cfg=cfg, separate_mtp=True, separate_vision=True
    )
    exp_mem = tmp_path / "exp_mem"
    export_streaming_checkpoints(
        ckpt_dir, exp_mem, model=model, cfg=cfg, separate_mtp=True, separate_vision=True
    )

    for exp_dir in (exp_direct, exp_src, exp_mem):
        cfg_json = json.loads((exp_dir / "srd_config.json").read_text(encoding="utf-8"))
        assert cfg_json["mtp_file"] == MTP_FILENAME
        assert cfg_json["vision_file"] == VISION_FILENAME
        assert sorted(cfg_json["mtp_keys"]) == ["mtp.fc.weight"]
        assert sorted(cfg_json["vision_keys"]) == sorted(
            [
                "model.visual.patch_embed.weight",
                "model.visual.patch_embed.bias",
                "model.visual.merger.weight",
                "model.visual.merger.bias",
            ]
        )

        core_t = load_file(str(exp_dir / "srd_model.safetensors"), device="cpu")
        mtp_t = load_file(str(exp_dir / MTP_FILENAME), device="cpu")
        vis_t = load_file(str(exp_dir / VISION_FILENAME), device="cpu")

        assert not any(is_mtp_key(k) for k in core_t), "MTP key leaked into srd_model.safetensors"
        assert not any(is_vision_key(k) for k in core_t), "Vision key leaked into srd_model.safetensors"
        assert not any(is_mtp_key(k) for k in cfg_json["quantized_layers"])
        assert not any(is_vision_key(k) for k in cfg_json["quantized_layers"])

        for k, v in mtp_t.items():
            assert torch.equal(v, orig_sd[k])
        for k, v in vis_t.items():
            assert torch.equal(v, orig_sd[k])

        # Reload raw dict with load_mtp / load_vision toggles.
        raw_all = load_srd_safetensors(exp_dir, model=None, device="cpu")
        assert set(raw_all["mtp_tensors"].keys()) == set(mtp_t.keys())
        assert set(raw_all["vision_tensors"].keys()) == set(vis_t.keys())

        raw_core = load_srd_safetensors(
            exp_dir, model=None, device="cpu", load_mtp=False, load_vision=False
        )
        assert "mtp_tensors" not in raw_core
        assert "vision_tensors" not in raw_core

        # Reload into fresh model and verify MTP + vision weights restored bit-identically.
        reloaded = _TinyVLMWithMTP(hidden=32).eval()
        with torch.no_grad():
            for p_param in reloaded.parameters():
                p_param.zero_()
        load_srd_safetensors(exp_dir, reloaded, device="cpu")
        assert torch.equal(reloaded.mtp.fc.weight, orig_sd["mtp.fc.weight"])
        assert torch.equal(
            reloaded.model.visual.patch_embed.weight, orig_sd["model.visual.patch_embed.weight"]
        )
        assert torch.equal(
            reloaded.model.visual.merger.bias, orig_sd["model.visual.merger.bias"]
        )

    # 3. exclude_mtp=True omits mtp.safetensors completely while still writing vision.safetensors.
    exp_nomtp = tmp_path / "exp_nomtp"
    export_streaming_checkpoints(
        ckpt_dir,
        exp_nomtp,
        source_model_dir=src_dir,
        cfg=cfg,
        separate_mtp=True,
        separate_vision=True,
        exclude_mtp=True,
    )
    assert not (exp_nomtp / MTP_FILENAME).exists()
    assert (exp_nomtp / VISION_FILENAME).is_file()
    nomtp_cfg = json.loads((exp_nomtp / "srd_config.json").read_text(encoding="utf-8"))
    assert "mtp_file" not in nomtp_cfg
    assert nomtp_cfg["vision_file"] == VISION_FILENAME
