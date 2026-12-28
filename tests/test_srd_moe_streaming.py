"""Tests for MoE (Qwen4-MoE) streaming quantization, Method B sensitivity, and Engram export."""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Dict, List

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from srd_quark_plugin import (
    ENGRAM_FILENAME,
    MOE_DEFAULT_EXCLUDE_PATTERNS,
    SRDConfig,
    SRDExperts,
    SRDLinear,
    SRDStackedLinear,
    capture_block_local_sensitivity,
    is_engram_key,
    load_srd_safetensors,
    quantize_codebook,
    quantize_linear_weight,
    quantize_model_streaming,
)
from srd_quark_plugin.codec import CODEBOOK_SIZE, PRESETS, pack_biased_tp_u32
from srd_quark_plugin.streaming import (
    LazyHFModelHandle,
    _call_block,
    _reinit_meta_rotary_buffers,
    _select_block_experts,
    _select_block_linears,
    capture_initial_block_inputs,
    find_decoder_blocks,
)


def _cuda_available() -> bool:
    return torch.cuda.is_available()


def _worker_devices_for_test() -> List[str]:
    if not torch.cuda.is_available():
        return ["cpu"]
    if torch.cuda.device_count() >= 2:
        return ["cuda:0", "cuda:1"]
    return ["cuda:0", "cuda:0"]


def _make_quick_tp_i8(seed: int = 2026) -> np.ndarray:
    rng = np.random.default_rng(seed)
    c = rng.standard_normal((CODEBOOK_SIZE, 4)).astype(np.float32) * 0.5
    return quantize_codebook(c, float(PRESETS["raw0"]["scale_fp16"]), float(PRESETS["raw0"]["sp"]))


def _save_quick_codebook(path: Path, seed: int = 2026) -> str:
    np.save(path, _make_quick_tp_i8(seed=seed))
    return str(path)


def _make_mini_qwen4_moe(
    *,
    num_layers: int = 3,
    with_ple: bool = True,
    seed: int = 123,
):
    """Instantiate a real mini Qwen4MoeForCausalLM (linear_attn + PLE + full_attn + MoE)."""
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeForCausalLM

    if num_layers == 2:
        layer_types = ["linear_attention", "full_attention"]
        ple_ids = [1] if with_ple else []
    else:
        layer_types = ["linear_attention", "linear_attention", "full_attention"][:num_layers]
        ple_ids = [2] if with_ple else []

    cfg = Qwen4MoeTextConfig(
        vocab_size=256,
        eos_token_id=1,
        hidden_size=128,
        intermediate_size=128,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_conv_kernel_dim=4,
        layer_types=layer_types,
        num_experts=8,
        num_experts_per_tok=2,
        moe_intermediate_size=128,
        shared_expert_intermediate_size=128,
        hc_count=2,
        hc_lowrank=32,
        ple_layer_ids=ple_ids,
        ple_embed_dim=128,
        ple_conv_kernel_size=4,
        ngram_size=3,
        heads_per_ngram=2,
        ngram_vocab_size_base=128,
        make_ngram_vocab_size_divisible_by=16,
        split_ngram_parts=4,
        indexer_n_heads=2,
        indexer_head_dim=32,
        indexer_kv_heads=1,
        indexer_budget=32,
        indexer_compress_ratio=2,
        tie_word_embeddings=False,
    )
    torch.manual_seed(seed)
    model = Qwen4MoeForCausalLM(cfg).eval()
    return model, cfg


def _make_calib_batches(n_batches: int = 3, seq_len: int = 32, vocab: int = 256, seed: int = 99) -> List[Dict[str, torch.Tensor]]:
    g = torch.Generator().manual_seed(seed)
    return [
        {"input_ids": torch.randint(2, vocab, (1, seq_len), generator=g, dtype=torch.long)}
        for _ in range(n_batches)
    ]


def test_srd_experts_module_parity_vs_split_linears() -> None:
    """SRDExperts forward & dequantize match individually split SRDLinear modules."""
    device = torch.device("cuda:0") if _cuda_available() else torch.device("cpu")
    tp_i8 = _make_quick_tp_i8(seed=7)
    tp_u32 = pack_biased_tp_u32(tp_i8)

    E, H, I = 4, 128, 128
    g = torch.Generator().manual_seed(11)
    gate_up_w = torch.randn((E, 2 * I, H), generator=g, dtype=torch.float32) * (1.0 / math.sqrt(H))
    down_w = torch.randn((E, H, I), generator=g, dtype=torch.float32) * (1.0 / math.sqrt(I))

    cfg = SRDConfig(
        preset="fast",
        use_hadamard=True,
        hadamard_k=128,
        hadamard_n=16,
        use_n_banding=True,
        n_band_group_mult=2,
        n_band_ratios=(0.25, 0.25, 0.50),
        n_band_presets=("balanced", "fast", "fast"),
        n_band_scale_modes=("per_128", "per_channel", "per_channel"),
        n_band_dense_top_frac=0.125,  # 16 dense rows
        math_mode="exact",
        device=str(device),
    )

    sens_i = torch.linspace(1.0, 5.0, I, dtype=torch.float64)
    sens_h = torch.linspace(1.0, 5.0, H, dtype=torch.float64)

    g_qs, u_qs, d_qs = [], [], []
    g_lins, u_lins, d_lins = [], [], []
    for e in range(E):
        w_g, w_u = gate_up_w[e].chunk(2, dim=0)
        qg = quantize_linear_weight(w_g, tp_i8, cfg, row_sensitivity=sens_i, layer_name=f"g.e{e}")
        qu = quantize_linear_weight(w_u, tp_i8, cfg, row_sensitivity=sens_i, layer_name=f"u.e{e}")
        qd = quantize_linear_weight(down_w[e], tp_i8, cfg, row_sensitivity=sens_h, layer_name=f"d.e{e}")
        g_qs.append(qg)
        u_qs.append(qu)
        d_qs.append(qd)
        g_lins.append(SRDLinear.from_quantized(qg, tp_u32, use_wmma=False).to(device))
        u_lins.append(SRDLinear.from_quantized(qu, tp_u32, use_wmma=False).to(device))
        d_lins.append(SRDLinear.from_quantized(qd, tp_u32, use_wmma=False).to(device))

    exp_mod = SRDExperts.from_quantized_lists(g_qs, u_qs, d_qs, tp_u32, act_name="silu").to(device)
    assert isinstance(exp_mod.gate_proj, SRDStackedLinear)
    assert 4.0 < exp_mod.effective_bpw() < 6.0

    # Bit-exact dequantize parity per expert.
    for e in range(E):
        assert torch.equal(
            exp_mod.gate_proj.dequantize_expert(e),
            g_lins[e].dequantize_weight(include_s_in=True, include_rotation=True),
        )
        assert torch.equal(
            exp_mod.up_proj.dequantize_expert(e),
            u_lins[e].dequantize_weight(include_s_in=True, include_rotation=True),
        )
        assert torch.equal(
            exp_mod.down_proj.dequantize_expert(e),
            d_lins[e].dequantize_weight(include_s_in=True, include_rotation=True),
        )

    # Forward parity against manual routed split SRDLinear execution.
    T = 16
    x = torch.randn((T, H), generator=g, dtype=torch.float32).to(device)
    top_k_index = torch.tensor([[e % E, (e + 1) % E] for e in range(T)], dtype=torch.long, device=device)
    top_k_weights = torch.full((T, 2), 0.5, dtype=torch.float32, device=device)

    with torch.no_grad():
        y_stacked = exp_mod(x, top_k_index, top_k_weights)
        y_ref = torch.zeros_like(x)
        for t in range(T):
            for k in range(2):
                e = int(top_k_index[t, k].item())
                gt = g_lins[e](x[t : t + 1])
                ut = u_lins[e](x[t : t + 1])
                dt = d_lins[e](F.silu(gt) * ut)
                y_ref[t : t + 1] += dt * top_k_weights[t, k]

    assert torch.allclose(y_stacked, y_ref, atol=1e-5, rtol=1e-5)


def test_block_local_sensitivity_method_b_exact_and_fast() -> None:
    """Method B Hutchinson backward captures deterministic FP64 sensitivities for 2D linears + split 3D experts."""
    device = torch.device("cuda:0") if _cuda_available() else torch.device("cpu")
    model, _ = _make_mini_qwen4_moe(num_layers=3, with_ple=True, seed=21)
    model = model.to(device)
    # Keep Engram weight on CPU just like production placement.
    model.model.layers[1].ple.ple_embedding.ngram_embedding.weight.data = (
        model.model.layers[1].ple.ple_embedding.ngram_embedding.weight.data.cpu()
    )

    b_path, blocks = find_decoder_blocks(model)
    batches = _make_calib_batches(n_batches=2, seq_len=16)
    hiddens, kwargs_list = capture_initial_block_inputs(model, blocks, batches, block_list_path=b_path)

    cfg = SRDConfig(
        preset="fast",
        exclude_layers=MOE_DEFAULT_EXCLUDE_PATTERNS,
        math_mode="exact",
        device=str(device),
    )

    blk0 = blocks[0]
    p0 = f"{b_path}.0"
    linears0 = _select_block_linears(blk0, p0, cfg)
    experts0 = _select_block_experts(blk0, p0, cfg)
    assert len(linears0) > 0
    assert len(experts0) == 1

    s1 = capture_block_local_sensitivity(
        blk0,
        linears0,
        experts0,
        hiddens,
        kwargs_list,
        _call_block,
        device=device,
        block_idx=0,
        num_probes=1,
        seed=2026,
        math_mode="exact",
    )
    s2 = capture_block_local_sensitivity(
        blk0,
        linears0,
        experts0,
        hiddens,
        kwargs_list,
        _call_block,
        device=device,
        block_idx=0,
        num_probes=1,
        seed=2026,
        math_mode="exact",
    )

    exp_full = experts0[0][0]
    for k in (f"{exp_full}.gate_proj", f"{exp_full}.up_proj", f"{exp_full}.down_proj"):
        assert k in s1
        assert s1[k].dtype == torch.float64
        assert torch.equal(s1[k], s2[k]), f"Non-deterministic exact Method B sensitivity for {k}"
        assert bool((s1[k] > 0).any()), f"Zero sensitivity for {k}"
        assert torch.isfinite(s1[k]).all()

    for full, _loc, lmod in linears0:
        assert full in s1
        assert s1[full].shape == (lmod.out_features,)
        assert torch.equal(s1[full], s2[full])
        assert bool((s1[full] > 0).any())

    # Verify fast_fp32 path also runs cleanly and matches scale order.
    s_fast = capture_block_local_sensitivity(
        blk0,
        linears0,
        experts0,
        hiddens,
        kwargs_list,
        _call_block,
        device=device,
        block_idx=0,
        num_probes=1,
        seed=2026,
        math_mode="fast_fp32",
    )
    for k in s1:
        assert torch.isfinite(s_fast[k]).all()
        assert torch.allclose(s1[k], s_fast[k], rtol=1e-2, atol=1e-6)


def test_moe_streaming_2gpu_vs_1gpu_bit_exact(tmp_path: Path) -> None:
    """Expert-sharded 2-GPU MoE streaming matches 1-GPU bit-for-bit in math_mode='exact'."""
    if not _cuda_available():
        pytest.skip("CUDA/HIP required")

    workers = _worker_devices_for_test()
    cb_path = _save_quick_codebook(tmp_path / "cb.npy", seed=55)
    base_model, _ = _make_mini_qwen4_moe(num_layers=2, with_ple=False, seed=31)
    batches = _make_calib_batches(n_batches=2, seq_len=32, seed=77)

    cfg = SRDConfig(
        preset="fast",
        codebook_path=cb_path,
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
        exclude_layers=MOE_DEFAULT_EXCLUDE_PATTERNS,
        math_mode="exact",
        device="cuda:0",
        verbose=False,
    )

    m1 = copy.deepcopy(base_model)
    m2 = copy.deepcopy(base_model)
    ckpt1 = tmp_path / "ckpt_1gpu"
    ckpt2 = tmp_path / "ckpt_2gpu"

    res1 = quantize_model_streaming(
        m1,
        cfg,
        batches,
        devices=["cuda:0"],
        checkpoint_dir=ckpt1,
        local_sensitivity=True,
        local_sensitivity_probes=1,
    )
    res2 = quantize_model_streaming(
        m2,
        cfg,
        batches,
        devices=workers,
        checkpoint_dir=ckpt2,
        local_sensitivity=True,
        local_sensitivity_probes=1,
    )

    assert res1.completed_blocks == [0, 1]
    assert res2.completed_blocks == [0, 1]

    for b_idx in (0, 1):
        t1 = load_file(str(ckpt1 / "blocks" / f"block_{b_idx:04d}.safetensors"), device="cpu")
        t2 = load_file(str(ckpt2 / "blocks" / f"block_{b_idx:04d}.safetensors"), device="cpu")
        assert set(t1.keys()) == set(t2.keys())
        # Confirm split experts keys are present.
        assert any(".experts.gate_proj.weight_payload" in k for k in t1)
        assert any(".experts.up_proj.weight_payload" in k for k in t1)
        assert any(".experts.down_proj.weight_payload" in k for k in t1)
        for k in sorted(t1.keys()):
            assert torch.equal(t1[k], t2[k]), f"2-GPU vs 1-GPU mismatch on block {b_idx} key {k}"


def test_qwen4_moe_lazy_load_sharded_engram_resume_export_reload(tmp_path: Path) -> None:
    """Full Qwen4-MoE lifecycle: sharded Engram lazy-load -> partial -> resume -> separate engram.safetensors -> meta reload."""
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeForCausalLM

    device = torch.device("cuda:0") if _cuda_available() else torch.device("cpu")
    workers = _worker_devices_for_test()
    cb_path = _save_quick_codebook(tmp_path / "cb.npy", seed=88)

    orig_model, hf_cfg = _make_mini_qwen4_moe(num_layers=3, with_ple=True, seed=44)
    orig_model = orig_model.to(dtype=torch.float32)

    # Save sharded HF model directory with 4-way split `ngram_embedding.shard_0..3.weight` + dummy `mtp.*` key.
    src_dir = tmp_path / "src_qwen4_moe"
    src_dir.mkdir(parents=True)
    hf_cfg.save_pretrained(src_dir)

    sd = {k: v.detach().cpu().contiguous() for k, v in orig_model.state_dict().items()}
    engram_full_key = "model.layers.1.ple.ple_embedding.ngram_embedding.weight"
    assert engram_full_key in sd
    orig_engram_weight = sd.pop(engram_full_key)
    shards_w = torch.chunk(orig_engram_weight, 4, dim=0)

    shard0: Dict[str, torch.Tensor] = {}
    shard1: Dict[str, torch.Tensor] = {}
    for idx, sw in enumerate(shards_w):
        k_sh = f"model.layers.1.ple.ple_embedding.ngram_embedding.shard_{idx}.weight"
        (shard0 if idx < 2 else shard1)[k_sh] = sw.contiguous()

    # Add dummy MTP weights to verify `exclude_mtp=True` drops them cleanly.
    shard1["mtp.layers.0.dummy.weight"] = torch.zeros((4, 4), dtype=torch.float32)

    for idx, (k, v) in enumerate(sorted(sd.items())):
        (shard0 if idx % 2 == 0 else shard1)[k] = v

    save_file(shard0, str(src_dir / "model-00001-of-00002.safetensors"))
    save_file(shard1, str(src_dir / "model-00002-of-00002.safetensors"))
    weight_map = {
        **{k: "model-00001-of-00002.safetensors" for k in shard0},
        **{k: "model-00002-of-00002.safetensors" for k in shard1},
    }
    (src_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map}, indent=2),
        encoding="utf-8",
    )

    batches = _make_calib_batches(n_batches=3, seq_len=32, seed=101)
    cfg = SRDConfig(
        preset="fast",
        codebook_path=cb_path,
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
        exclude_layers=MOE_DEFAULT_EXCLUDE_PATTERNS,
        math_mode="fast_fp32" if _cuda_available() else "exact",
        device=str(device),
        verbose=False,
    )

    def _make_lazy_handle() -> LazyHFModelHandle:
        with torch.device("meta"):
            skel = Qwen4MoeForCausalLM(hf_cfg)
        _reinit_meta_rotary_buffers(skel, hf_cfg)
        skel.eval()
        return LazyHFModelHandle(
            model=skel,
            model_dir=src_dir,
            config=hf_cfg,
            weight_map=weight_map,
            dtype=torch.float32,
        )

    ckpt_dir = tmp_path / "stream_ckpt"
    export_dir = tmp_path / "exported"

    # Pass 1: quantize only block 0.
    h1 = _make_lazy_handle()
    r1 = quantize_model_streaming(
        h1.model,
        cfg,
        batches,
        devices=workers,
        checkpoint_dir=ckpt_dir,
        export_dir=export_dir,
        lazy_handle=h1,
        max_blocks=1,
        local_sensitivity=True,
        local_sensitivity_probes=1,
        separate_engram=True,
        exclude_mtp=True,
    )
    assert r1.completed_blocks == [0]
    assert r1.export_path is None

    # Pass 2: resume blocks 1..2 and export core + single-file engram.safetensors.
    h2 = _make_lazy_handle()
    r2 = quantize_model_streaming(
        h2.model,
        cfg,
        batches,
        devices=workers,
        checkpoint_dir=ckpt_dir,
        export_dir=export_dir,
        lazy_handle=h2,
        local_sensitivity=True,
        local_sensitivity_probes=1,
        separate_engram=True,
        exclude_mtp=True,
    )
    assert r2.resumed_blocks == [0]
    assert r2.completed_blocks == [0, 1, 2]
    assert r2.export_path == export_dir / "srd_model.safetensors"
    assert r2.engram_export_path == export_dir / ENGRAM_FILENAME
    assert r2.export_path.is_file()
    assert r2.engram_export_path.is_file()

    # Inspect exported files and manifest.
    cfg_json = json.loads((export_dir / "srd_config.json").read_text(encoding="utf-8"))
    assert cfg_json["engram_file"] == ENGRAM_FILENAME
    assert len(cfg_json["quantized_experts"]) == 3
    assert engram_full_key in cfg_json["engram_keys"]

    core_tensors = load_file(str(r2.export_path), device="cpu")
    engram_tensors = load_file(str(r2.engram_export_path), device="cpu")

    assert not any(is_engram_key(k) for k in core_tensors), "Engram key leaked into srd_model.safetensors!"
    assert not any(k.startswith("mtp.") for k in core_tensors), "MTP key leaked into srd_model.safetensors!"
    assert not any(k.endswith(".experts.gate_up_proj") for k in core_tensors)
    assert not any(k.endswith(".experts.down_proj") for k in core_tensors)
    assert engram_full_key in engram_tensors
    assert torch.equal(engram_tensors[engram_full_key], orig_engram_weight)
    assert "model.layers.1.ple.ple_embedding.layer_multipliers" in engram_tensors
    assert "model.layers.1.ple.ple_embedding.ngram_heads_offsets" in engram_tensors
    assert "model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes" in engram_tensors

    # Reload into a fresh meta skeleton (core on device, Engram table on CPU).
    with torch.device("meta"):
        reloaded = Qwen4MoeForCausalLM(hf_cfg)
    _reinit_meta_rotary_buffers(reloaded, hf_cfg)
    reloaded = load_srd_safetensors(
        export_dir,
        reloaded,
        device=device,
        use_wmma=False,
        load_engram=True,
        engram_device="cpu",
    )
    reloaded.eval()

    for b_idx in range(3):
        assert isinstance(reloaded.model.layers[b_idx].mlp.experts, SRDExperts)
    # Engram table must remain on CPU while index buffers live on `device`.
    ple_emb = reloaded.model.layers[1].ple.ple_embedding
    assert ple_emb.ngram_embedding.weight.device == torch.device("cpu")
    assert ple_emb.layer_multipliers.device == device
    # Zero meta tensors left.
    assert not any(p.is_meta for p in reloaded.parameters())
    assert not any(b.is_meta for b in reloaded.buffers())

    # Forward pass on reloaded model produces finite logits close to original FP32 model.
    test_ids = batches[0]["input_ids"]
    with torch.no_grad():
        logits_orig = orig_model.to(device)(input_ids=test_ids.to(device)).logits
        logits_q = reloaded(input_ids=test_ids.to(device)).logits
    assert torch.isfinite(logits_q).all()
    sig = float((logits_orig.float() ** 2).mean().item())
    err = float(((logits_orig.float() - logits_q.float()) ** 2).mean().item())
    sqnr_db = 10.0 * math.log10(max(sig, 1e-12) / max(err, 1e-12))
    assert sqnr_db > 15.0, f"Reloaded MoE logits SQNR unexpectedly low: {sqnr_db:.2f} dB"


def test_moe_cold_expert_shrinkage_and_down_rtn_fallback(tmp_path: Path) -> None:
    """Zero-hit & low-hit experts gracefully use H_shared shrinkage and down_proj RTN fallback."""
    device = torch.device("cuda:0") if _cuda_available() else torch.device("cpu")
    cb_path = _save_quick_codebook(tmp_path / "cb.npy", seed=91)
    model, _ = _make_mini_qwen4_moe(num_layers=2, with_ple=False, seed=62)

    # Bias layer 0 router strongly toward experts 0 and 1 so experts 2..7 receive 0 tokens.
    with torch.no_grad():
        gate_w = model.model.layers[0].mlp.gate.weight
        gate_w.zero_()
        gate_w[0, :] = 10.0
        gate_w[1, :] = 9.0
        gate_w[2:, :] = -20.0

    batches = _make_calib_batches(n_batches=2, seq_len=16, seed=17)
    cfg = SRDConfig(
        preset="fast",
        codebook_path=cb_path,
        use_hadamard=True,
        hadamard_k=128,
        hadamard_n=16,
        use_ldlq=True,
        scale_refit=True,
        exclude_layers=MOE_DEFAULT_EXCLUDE_PATTERNS,
        math_mode="exact",
        device=str(device),
        verbose=False,
    )

    res = quantize_model_streaming(
        model,
        cfg,
        batches,
        devices=[str(device)],
        checkpoint_dir=tmp_path / "cold_ckpt",
        max_blocks=1,
        local_sensitivity=True,
        moe_shrinkage_factor=0.5,
        moe_min_down_tokens=16,
    )
    exp_key = "model.layers.0.mlp.experts"
    assert exp_key in res.layer_stats
    st = res.layer_stats[exp_key]
    assert st["cold_zero"] >= 4, f"Expected >=4 zero-hit experts, got {st}"
    assert st["cold_down_fallback"] >= 4, f"Expected >=4 down RTN fallbacks, got {st}"
    assert math.isfinite(st["gate_sqnr_db"]) and st["gate_sqnr_db"] > 10.0
    assert math.isfinite(st["down_sqnr_db"]) and st["down_sqnr_db"] > 10.0
