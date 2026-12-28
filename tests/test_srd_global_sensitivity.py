"""Tests for streaming Global True-Fisher sensitivity, YAQA loss scoring, and degenerate guards."""
from __future__ import annotations

import copy
import math
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
from safetensors.torch import save_file

from srd_quark_plugin import (
    Document,
    SRDConfig,
    capture_output_sensitivity,
    capture_streaming_output_sensitivity,
    compute_proxy_row_sensitivity,
    compute_yaqa_row_score,
    find_decoder_blocks,
    is_degenerate_sensitivity,
    mm64,
    quantize_codebook,
    quantize_linear_weight,
    quantize_model_streaming,
)
from srd_quark_plugin.codec import CODEBOOK_SIZE, PRESETS
from srd_quark_plugin.streaming import (
    LazyHFModelHandle,
    _call_block,
    _select_block_experts,
    _select_block_linears,
    capture_initial_block_inputs,
)


def _make_quick_tp_i8(seed: int = 2026) -> np.ndarray:
    rng = np.random.default_rng(seed)
    c = rng.standard_normal((CODEBOOK_SIZE, 4)).astype(np.float32) * 0.5
    return quantize_codebook(c, float(PRESETS["raw0"]["scale_fp16"]), float(PRESETS["raw0"]["sp"]))


class _ToyBlock(nn.Module):
    def __init__(self, hidden: int = 64, inter: int = 96) -> None:
        super().__init__()
        self.input_layernorm = nn.LayerNorm(hidden)
        self.q_proj = nn.Linear(hidden, hidden, bias=False)
        self.o_proj = nn.Linear(hidden, hidden, bias=False)
        self.post_attention_layernorm = nn.LayerNorm(hidden)
        self.gate_proj = nn.Linear(hidden, inter, bias=False)
        self.up_proj = nn.Linear(hidden, inter, bias=False)
        self.down_proj = nn.Linear(inter, hidden, bias=False)

    def forward(self, hidden_states: torch.Tensor, **kwargs) -> torch.Tensor:
        h = self.input_layernorm(hidden_states)
        hidden_states = hidden_states + self.o_proj(torch.nn.functional.silu(self.q_proj(h)))
        h2 = self.post_attention_layernorm(hidden_states)
        mlp = torch.nn.functional.silu(self.gate_proj(h2)) * self.up_proj(h2)
        return hidden_states + self.down_proj(mlp)


class _ToyLM(nn.Module):
    def __init__(self, vocab: int = 128, hidden: int = 64, inter: int = 96, n_layers: int = 3) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, hidden)
        self.layers = nn.ModuleList([_ToyBlock(hidden, inter) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(hidden)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False) -> torch.Tensor:
        h = self.embed_tokens(input_ids)
        for layer in self.layers:
            h = layer(h, use_cache=use_cache)
        return self.lm_head(self.norm(h))


def test_is_degenerate_sensitivity_detects_constant_and_invalid() -> None:
    assert is_degenerate_sensitivity(None)
    assert is_degenerate_sensitivity(torch.ones(64, dtype=torch.float64))
    assert is_degenerate_sensitivity(torch.full((64,), 1.0 + 1e-15, dtype=torch.float64))
    assert is_degenerate_sensitivity(torch.zeros(64, dtype=torch.float64))
    assert is_degenerate_sensitivity(torch.tensor([1.0, float("nan"), 2.0]))
    assert is_degenerate_sensitivity(torch.tensor([1.0, float("inf"), 2.0]))
    assert not is_degenerate_sensitivity(torch.linspace(1.0, 2.0, 64, dtype=torch.float64))


def test_streaming_global_sensitivity_matches_full_model_exact() -> None:
    torch.manual_seed(123)
    model = _ToyLM(vocab=128, hidden=64, inter=96, n_layers=3).eval()
    docs = [
        Document(id=f"doc_{i}", partition="test", ids=torch.randint(0, 128, (1, 16), dtype=torch.long), tokens=16)
        for i in range(4)
    ]
    b_path, blocks = find_decoder_blocks(model)
    cfg = SRDConfig(use_n_banding=True, use_hadamard=False, use_ldlq=False, math_mode="exact")

    all_names = []
    for b_idx, blk in enumerate(blocks):
        for full, _loc, _m in _select_block_linears(blk, f"{b_path}.{b_idx}", cfg):
            all_names.append(full)

    for loss_mode in ("true_fisher", "ce"):
        ref = capture_output_sensitivity(
            model,
            docs,
            all_names,
            device=torch.device("cpu"),
            loss_mode=loss_mode,
            seed=2026,
            math_mode="exact",
        )
        calib_batches = [{"input_ids": d.ids} for d in docs]
        hiddens, kwargs_list = capture_initial_block_inputs(
            model, blocks, calib_batches, block_list_path=b_path
        )

        def _sel(blk: nn.Module, pfx: str):
            return _select_block_linears(blk, pfx, cfg), _select_block_experts(blk, pfx, cfg)

        res_c2 = capture_streaming_output_sensitivity(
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
            loss_mode=loss_mode,
            seed=2026,
            math_mode="exact",
        )
        res_c1 = capture_streaming_output_sensitivity(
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
            chunk_batches=1,
            loss_mode=loss_mode,
            seed=2026,
            math_mode="exact",
        )

        assert set(res_c2.diag_ho.keys()) == set(all_names)
        assert res_c2.hash() == res_c1.hash()
        for name in all_names:
            assert not is_degenerate_sensitivity(res_c2.diag_ho[name]), f"{name} unexpectedly degenerate"
            torch.testing.assert_close(res_c2.diag_ho[name], ref.diag_ho[name], rtol=1e-12, atol=1e-12)


def test_yaqa_row_score_and_degenerate_guard_in_quantize() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA/HIP required")

    g = torch.Generator().manual_seed(77)
    N, K = 64, 64
    W = torch.randn((N, K), generator=g, dtype=torch.float32) * 0.05
    # Make rows 48..63 carry 10x larger weight amplitude so proxy row energy clearly prefers them.
    W[48:] *= 10.0
    u = torch.randn((K, K), generator=g, dtype=torch.float64) * (1.0 / math.sqrt(K))
    H = mm64(u.T.contiguous(), u) + 0.1 * torch.eye(K, dtype=torch.float64)
    tp_i8 = _make_quick_tp_i8(seed=77)

    # 1. Constant (degenerate) sensitivity must fall back to proxy row energy rather than picking [0..15].
    cfg_yaqa = SRDConfig(
        use_hadamard=False,
        use_ldlq=False,
        use_n_banding=True,
        n_band_dense_top_frac=0.25,  # 16 dense rows
        n_band_sensitivity_mode="yaqa_loss",
        n_band_presets=("balanced", "balanced", "balanced"),
        device="cuda:0",
    )
    q_deg = quantize_linear_weight(
        W, tp_i8, cfg_yaqa, row_sensitivity=torch.ones(N, dtype=torch.float64), layer_name="layers.0.mlp.down_proj"
    )
    assert q_deg.row_perm is not None
    assert set(q_deg.row_perm[:16].tolist()) == set(range(48, 64))

    # 2. YAQA loss score weights diag(H_O) by row output energy w_n^T H_I w_n.
    diag_ho = torch.ones(N, dtype=torch.float64)
    diag_ho[:16] = 2.0  # Only 2x higher H_O, while rows 48..63 have ~100x higher output energy.
    s_yaqa = compute_yaqa_row_score(diag_ho, W, hessian=H, math_mode="exact")
    assert set(torch.topk(s_yaqa, 16).indices.tolist()) == set(range(48, 64))

    # Pure "ho" mode ignores output energy and picks rows 0..15.
    cfg_ho = SRDConfig(
        use_hadamard=False,
        use_ldlq=False,
        use_n_banding=True,
        n_band_dense_top_frac=0.25,
        n_band_sensitivity_mode="ho",
        n_band_presets=("balanced", "balanced", "balanced"),
        device="cuda:0",
    )
    q_ho = quantize_linear_weight(
        W, tp_i8, cfg_ho, hessian=H, row_sensitivity=diag_ho, layer_name="layers.0.mlp.down_proj"
    )
    q_yaqa = quantize_linear_weight(
        W, tp_i8, cfg_yaqa, hessian=H, row_sensitivity=diag_ho, layer_name="layers.0.mlp.down_proj"
    )
    # Pure "ho" picks rows 0..15 as Dense and leaves 16..63 in original order -> identity perm (row_perm=None)!
    assert q_ho.dense_q_i8 is not None and q_ho.dense_q_i8.shape[0] == 16
    assert q_ho.row_perm is None and q_ho.inv_row_perm is None
    assert q_yaqa.row_perm is not None
    assert set(q_yaqa.row_perm[:16].tolist()) == set(range(48, 64))


def test_streaming_default_uses_global_sensitivity_and_caches(tmp_path: Path) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA/HIP required")

    torch.manual_seed(99)
    model = _ToyLM(vocab=128, hidden=64, inter=96, n_layers=2).eval()
    docs = [
        Document(id=f"d{i}", partition="test", ids=torch.randint(0, 128, (1, 16), dtype=torch.long), tokens=16)
        for i in range(2)
    ]
    cb_path = tmp_path / "cb.npy"
    np.save(cb_path, _make_quick_tp_i8(seed=99))

    cfg = SRDConfig(
        codebook_path=str(cb_path),
        use_hadamard=False,
        use_ldlq=True,
        use_n_banding=True,
        n_band_dense_top_frac=0.25,
        n_band_presets=("balanced", "balanced", "balanced"),
        math_mode="fast_fp32",
        device="cuda:0",
    )
    assert cfg.n_band_sensitivity_mode == "yaqa_loss"

    ckpt_dir = tmp_path / "ckpt"
    res1 = quantize_model_streaming(
        copy.deepcopy(model),
        cfg,
        docs,
        devices=["cuda:0"],
        checkpoint_dir=ckpt_dir,
        max_blocks=1,
    )
    gs_file = ckpt_dir / "global_sensitivity.pt"
    assert gs_file.is_file()
    assert res1.layer_stats["layers.0.down_proj"]["used_global_sensitivity"] is True
    assert res1.layer_stats["layers.0.down_proj"]["used_local_sensitivity"] is False

    # Resume second block using cached global_sensitivity.pt without recomputing.
    res2 = quantize_model_streaming(
        copy.deepcopy(model),
        cfg,
        docs,
        devices=["cuda:0"],
        checkpoint_dir=ckpt_dir,
        resume=True,
    )
    assert res2.resumed_blocks == [0]
    assert res2.completed_blocks == [0, 1]
    assert res2.layer_stats["layers.1.down_proj"]["used_global_sensitivity"] is True


def test_streaming_global_sensitivity_lazy_load_tied_embeddings(tmp_path: Path) -> None:
    torch.manual_seed(2026)
    model_src = _ToyLM(vocab=128, hidden=64, inter=96, n_layers=2).eval()
    # Tie lm_head.weight to embed_tokens.weight and omit lm_head.weight from safetensors.
    model_src.lm_head.weight = model_src.embed_tokens.weight
    sd = {k: v.detach().cpu().contiguous() for k, v in model_src.state_dict().items() if k != "lm_head.weight"}
    model_dir = tmp_path / "toy_tied"
    model_dir.mkdir()
    save_file(sd, str(model_dir / "model.safetensors"))
    weight_map = {k: "model.safetensors" for k in sd}

    with torch.device("meta"):
        meta_model = _ToyLM(vocab=128, hidden=64, inter=96, n_layers=2).eval()

    lazy_handle = LazyHFModelHandle(
        model=meta_model,
        model_dir=model_dir,
        config=None,
        weight_map=weight_map,
        dtype=torch.float32,
    )
    docs = [
        Document(id=f"t{i}", partition="test", ids=torch.randint(0, 128, (1, 12), dtype=torch.long), tokens=12)
        for i in range(2)
    ]
    b_path, blocks = find_decoder_blocks(meta_model)
    cfg = SRDConfig(use_n_banding=True, use_hadamard=False, use_ldlq=False, math_mode="exact")
    calib_batches = [{"input_ids": d.ids} for d in docs]
    hiddens, kwargs_list = capture_initial_block_inputs(
        meta_model, blocks, calib_batches, block_list_path=b_path, lazy_handle=lazy_handle
    )

    from srd_quark_plugin.streaming import _capture_streaming_global_sensitivity_for_model

    res_lazy = _capture_streaming_global_sensitivity_for_model(
        meta_model,
        blocks,
        b_path,
        cfg,
        hiddens,
        kwargs_list,
        compute_device=torch.device("cpu"),
        lazy_handle=lazy_handle,
        input_ids_list=[d.ids for d in docs],
        max_tokens=None,
        chunk_batches=2,
        loss_mode="true_fisher",
        seed=2026,
    )
    assert not is_degenerate_sensitivity(res_lazy.diag_ho["layers.0.down_proj"])
    assert not is_degenerate_sensitivity(res_lazy.diag_ho["layers.1.down_proj"])
    # Ensure all blocks and tail were released back to meta after lazy sensitivity capture.
    assert all(p.is_meta for p in meta_model.parameters())


def test_streaming_global_sensitivity_moe_3d_experts_non_degenerate() -> None:
    try:
        from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
        from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeForCausalLM
    except Exception:
        pytest.skip("Qwen4MoeForCausalLM not installed")

    cfg_hf = Qwen4MoeTextConfig(
        vocab_size=128,
        eos_token_id=1,
        hidden_size=64,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_conv_kernel_dim=4,
        layer_types=["linear_attention", "full_attention"],
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
        hc_count=2,
        hc_lowrank=16,
        ple_layer_ids=[],
        indexer_n_heads=2,
        indexer_head_dim=16,
        indexer_kv_heads=1,
        indexer_budget=16,
        indexer_compress_ratio=2,
        tie_word_embeddings=False,
    )
    torch.manual_seed(55)
    model = Qwen4MoeForCausalLM(cfg_hf).eval()
    docs = [
        Document(id=f"m{i}", partition="test", ids=torch.randint(0, 128, (1, 12), dtype=torch.long), tokens=12)
        for i in range(2)
    ]
    b_path, blocks = find_decoder_blocks(model)
    cfg = SRDConfig(use_n_banding=True, use_hadamard=False, use_ldlq=False, math_mode="exact")
    calib_batches = [{"input_ids": d.ids} for d in docs]
    hiddens, kwargs_list = capture_initial_block_inputs(
        model, blocks, calib_batches, block_list_path=b_path
    )

    from srd_quark_plugin.streaming import _capture_streaming_global_sensitivity_for_model

    res = _capture_streaming_global_sensitivity_for_model(
        model,
        blocks,
        b_path,
        cfg,
        hiddens,
        kwargs_list,
        compute_device=torch.device("cpu"),
        input_ids_list=[d.ids for d in docs],
        max_tokens=None,
        chunk_batches=2,
        loss_mode="true_fisher",
        seed=2026,
    )
    exp_down = res.diag_ho[f"{b_path}.1.mlp.experts.down_proj"]
    assert exp_down.ndim == 2 and exp_down.shape == (4, 64)
    # At least one hit expert must have genuinely non-degenerate (non-constant) down_proj sensitivity!
    non_deg_experts = [e for e in range(4) if not is_degenerate_sensitivity(exp_down[e])]
    assert len(non_deg_experts) >= 1


def test_design_a_non_clustered_srd_order_and_zero_perm_export(tmp_path: Path) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA/HIP required")

    from srd_quark_plugin import SRDLinear, build_n_bands, export_srd_safetensors, load_srd_safetensors
    from srd_quark_plugin.codec import pack_biased_tp_u32

    N, K = 128, 128
    # Scattered high-sensitivity rows across original order.
    sens = torch.ones((N,), dtype=torch.float64)
    sens[10] = 50.0
    sens[45] = 40.0
    sens[90] = 30.0
    sens[120] = 20.0

    # 1. With dense=0% and uniform per_channel, Design A ("orig") yields exact identity perm
    #    while assigning "quality" preset to blocks containing high-sensitivity rows.
    plan0 = build_n_bands(
        sens,
        ratios=(0.25, 0.75),
        align=16,
        presets=("quality", "balanced"),
        scale_modes=("per_channel", "per_channel"),
        dense_top_frac=0.0,
        srd_row_order="orig",
    )
    assert plan0.is_identity_perm
    assert not plan0.needs_runtime_perm
    qual_rows = set()
    for b in plan0.srd_bands:
        if b.preset == "quality":
            qual_rows.update(range(b.start, b.end))
    # Block [0..16) (contains row 10, sens=50) and block [32..48) (contains row 45, sens=40) get quality.
    assert 10 in qual_rows and 45 in qual_rows
    assert len(qual_rows) == 32

    # 2. End-to-end quantize + packed SRDLinear + safetensors roundtrip with dense=0% (zero perm)
    #    and dense=12.5% (16 dense rows + non-clustered SRD rows).
    g = torch.Generator().manual_seed(314)
    W = torch.randn((N, K), generator=g, dtype=torch.float32) * 0.05
    x = torch.randn((4, K), generator=g, dtype=torch.float32)
    tp_i8 = _make_quick_tp_i8(seed=314)
    tp_biased = pack_biased_tp_u32(tp_i8)

    for df, expect_perm in ((0.0, False), (0.125, True)):
        cfg = SRDConfig(
            use_hadamard=True,
            hadamard_k=128,
            hadamard_n=16,
            use_ldlq=False,
            scale_refit=True,
            use_n_banding=True,
            n_band_dense_top_frac=df,
            n_band_ratios=(0.25, 0.75),
            n_band_presets=("quality", "balanced"),
            n_band_scale_modes=("per_channel", "per_channel"),
            n_band_srd_row_order="orig",
            device="cuda:0",
        )
        q = quantize_linear_weight(W, tp_i8, cfg, row_sensitivity=sens, layer_name=f"test_df_{df}")
        if expect_perm:
            assert q.inv_row_perm is not None and q.row_perm is not None
            assert list(q.row_perm[16:]) == sorted(q.row_perm[16:].tolist())
        else:
            assert q.inv_row_perm is None and q.row_perm is None

        packed = SRDLinear.from_quantized(q, tp_biased, bias=None, use_wmma=False)
        y_off = torch.nn.functional.linear(x, q.w_hat)
        y_pck = packed(x)
        assert float((y_pck - y_off).abs().max().item()) < 1e-4

        out_dir = tmp_path / f"exp_{df}"
        export_srd_safetensors(nn.Sequential(packed), out_dir, tp_i8=tp_i8, cfg=cfg)
        reloaded = nn.Sequential(nn.Linear(K, N, bias=False))
        load_srd_safetensors(out_dir, reloaded, device="cpu")
        assert torch.equal(reloaded(x), y_pck)

