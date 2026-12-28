"""Tests for per-layer overrides, data-independent weight outlier mixing, and full-INT8 / had_n=32/64 paths."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from srd_quark_plugin import (
    SRDConfig,
    SRDLinear,
    build_n_bands,
    compute_row_outlier_score,
    export_srd_safetensors,
    load_srd_safetensors,
    match_layer_pattern,
    quantize_codebook,
    quantize_linear_weight,
    quantize_model_streaming,
)
from srd_quark_plugin.codec import CODEBOOK_SIZE, PRESETS

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import quantize_streaming as qs_cli  # noqa: E402


def _make_quick_tp_i8(seed: int = 2026) -> np.ndarray:
    rng = np.random.default_rng(seed)
    c = rng.standard_normal((CODEBOOK_SIZE, 4)).astype(np.float32) * 0.5
    return quantize_codebook(c, float(PRESETS["raw0"]["scale_fp16"]), float(PRESETS["raw0"]["sp"]))


class _ToyDecoderBlock(nn.Module):
    def __init__(self, hidden: int = 128, inter: int = 128) -> None:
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
        hidden_states = hidden_states + self.down_proj(mlp)
        return hidden_states


class _ToyLM(nn.Module):
    def __init__(self, vocab: int = 128, hidden: int = 128, inter: int = 128, n_layers: int = 4) -> None:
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


def test_compute_row_outlier_score_metrics_and_dead_row_suppression() -> None:
    g = torch.Generator().manual_seed(7)
    N, K = 64, 256
    W = torch.randn((N, K), generator=g, dtype=torch.float32) * 0.05
    # Row 5: true heavy-tail spike row (large amplitude + high kurtosis)
    W[5, 0] = 2.5
    # Row 10: near-zero dead row with a tiny spike (high raw kurtosis, negligible magnitude)
    W[10] = 1e-6
    W[10, 0] = 1e-4

    scores_km = compute_row_outlier_score(W, metric="kurtosis_max", math_mode="exact")
    scores_k = compute_row_outlier_score(W, metric="kurtosis", math_mode="exact")
    scores_c = compute_row_outlier_score(W, metric="crest", math_mode="exact")
    scores_m = compute_row_outlier_score(W, metric="max_norm", math_mode="exact")

    assert scores_km.dtype == torch.float64 and scores_km.shape == (N,)
    assert int(torch.argmax(scores_km).item()) == 5
    assert int(torch.argmax(scores_m).item()) == 5
    # Dead row 10 must be strongly suppressed by kurtosis_max (far below normal rows).
    assert float(scores_km[10].item()) < float(torch.median(scores_km).item()) * 0.05
    # Raw kurtosis and crest both highlight heavy-tailed rows 5 and 10.
    assert float(scores_k[5].item()) > 100.0
    assert float(scores_c[5].item()) > 10.0

    # Exact vs fast_fp64 parity
    scores_km_fast = compute_row_outlier_score(W, metric="kurtosis_max", math_mode="fast_fp64")
    assert torch.allclose(scores_km, scores_km_fast, rtol=1e-12, atol=1e-12)


def test_build_n_bands_outlier_mixing_and_zero_compat() -> None:
    N = 128
    # Descending sensitivity: row 0 highest, row 127 lowest.
    sens = torch.linspace(100.0, 1.0, N, dtype=torch.float64)
    # Outlier scores: row 0 (already in sens top) and low-sensitivity rows 120, 121, 122, 123 have huge spikes.
    outliers = torch.ones((N,), dtype=torch.float64)
    outliers[0] = 1000.0
    outliers[120] = 900.0
    outliers[121] = 800.0
    outliers[122] = 700.0
    outliers[123] = 600.0
    outliers[124] = 500.0

    # 1. dense_outlier_frac == 0.0 must be 0-ULP identical to no outlier_score.
    plan_base = build_n_bands(sens, align=16, dense_top_frac=0.125)  # 16 dense rows
    plan_zero = build_n_bands(sens, align=16, dense_top_frac=0.125, outlier_score=outliers, dense_outlier_frac=0.0)
    assert np.array_equal(plan_base.row_perm, plan_zero.row_perm)
    assert np.array_equal(plan_base.inv_row_perm, plan_zero.inv_row_perm)
    assert plan_base.bands == plan_zero.bands

    # 2. dense_outlier_frac == 0.25 -> 4 of 16 dense slots reserved for non-duplicate outlier rows.
    plan_mix = build_n_bands(
        sens,
        align=16,
        dense_top_frac=0.125,
        outlier_score=outliers,
        dense_outlier_frac=0.25,
    )
    assert plan_mix.dense_rows == 16
    # First 12 rows are top sensitivity [0..11]; next 4 are top remaining outliers [120, 121, 122, 123] (row 0 not duplicated!).
    assert list(plan_mix.row_perm[:12]) == list(range(12))
    assert list(plan_mix.row_perm[12:16]) == [120, 121, 122, 123]
    # Remaining SRD rows stay in strict descending sensitivity order (ascending row index here).
    srd_rows = list(plan_mix.row_perm[16:])
    assert srd_rows == sorted(srd_rows)
    assert len(set(plan_mix.row_perm.tolist())) == N
    # inv_row_perm is exact inverse.
    assert np.array_equal(plan_mix.row_perm[plan_mix.inv_row_perm], np.arange(N, dtype=np.int64))

    # 3. Full INT8 (dense_top_frac=1.0) produces single Dense band and zero SRD bands.
    plan_full = build_n_bands(sens, align=32, dense_top_frac=1.0, outlier_score=outliers, dense_outlier_frac=0.25)
    assert plan_full.dense_rows == N
    assert len(plan_full.bands) == 1 and plan_full.bands[0].is_dense_int8
    assert plan_full.srd_bands == ()


def test_config_layer_overrides_resolution_validation_and_roundtrip() -> None:
    cfg = SRDConfig(
        preset="balanced",
        use_hadamard=True,
        hadamard_k=128,
        hadamard_n=32,
        use_n_banding=True,
        n_band_presets=("quality", "balanced", "balanced"),
        n_band_dense_top_frac=0.04,
        n_band_dense_outlier_frac=0.25,
        n_band_outlier_metric="kurtosis_max",
        layer_overrides=(
            {
                "pattern": ("*down_proj", "*out_proj", "*o_proj"),
                "n_band_presets": ("quality", "quality", "balanced"),
            },
            {
                "pattern": "re:layers\\.[0-3]\\..*(down_proj|out_proj|o_proj)$",
                "n_band_dense_top_frac": 0.15,
                "hadamard_n": 64,
            },
            {
                "pattern": "*.layers.0.mlp.down_proj",
                "n_band_dense_top_frac": 1.0,
            },
        ),
    )

    assert match_layer_pattern("model.layers.2.self_attn.o_proj", "re:layers\\.[0-3]\\..*o_proj$")
    assert not match_layer_pattern("model.layers.4.self_attn.o_proj", "re:layers\\.[0-3]\\..*o_proj$")

    # Unmatched layer keeps base config.
    c_q = cfg.resolve_for_layer("model.layers.10.self_attn.q_proj")
    assert c_q is cfg
    assert c_q.hadamard_n == 32 and c_q.n_band_dense_top_frac == 0.04

    # Deep output proj matches rule 1 only.
    c_deep_o = cfg.resolve_for_layer("model.layers.10.self_attn.o_proj")
    assert c_deep_o.n_band_presets == ("quality", "quality", "balanced")
    assert c_deep_o.n_band_dense_top_frac == 0.04
    assert c_deep_o.hadamard_n == 32

    # L2 out_proj matches rule 1 + rule 2 (merged in order).
    c_l2_out = cfg.resolve_for_layer("model.language_model.layers.2.linear_attn.out_proj")
    assert c_l2_out.n_band_presets == ("quality", "quality", "balanced")
    assert c_l2_out.n_band_dense_top_frac == 0.15
    assert c_l2_out.hadamard_n == 64

    # L0 down_proj matches rules 1 + 2 + 3 (last wins on dense_top_frac).
    c_l0_dn = cfg.resolve_for_layer("model.layers.0.mlp.down_proj")
    assert c_l0_dn.n_band_presets == ("quality", "quality", "balanced")
    assert c_l0_dn.hadamard_n == 64
    assert c_l0_dn.n_band_dense_top_frac == 1.0

    # Roundtrip via to_dict / from_dict.
    cfg_rt = SRDConfig.from_dict(cfg.to_dict())
    assert cfg_rt == cfg
    assert "quality" in cfg_rt.all_referenced_presets()
    assert "balanced" in cfg_rt.all_referenced_presets()

    # Eager validation catches invalid keys, regexes, and incompatible field values.
    with pytest.raises(ValueError, match="Unsupported layer_overrides key"):
        SRDConfig(layer_overrides=({"pattern": "*o_proj", "nonexistent_field": 1},))
    with pytest.raises(ValueError, match="Invalid regex"):
        SRDConfig(layer_overrides=({"pattern": "re:[unclosed", "n_band_dense_top_frac": 0.1},))
    with pytest.raises(ValueError, match="n_band_dense_top_frac"):
        SRDConfig(layer_overrides=({"pattern": "*o_proj", "n_band_dense_top_frac": 1.5},))


def test_cli_layer_override_and_outlier_parsing(tmp_path: Path) -> None:
    ov_file = tmp_path / "overrides.json"
    ov_file.write_text(
        json.dumps(
            [
                {
                    "pattern": ["*down_proj", "*out_proj", "*o_proj"],
                    "n_band_presets": ["quality", "quality", "balanced"],
                }
            ]
        ),
        encoding="utf-8",
    )

    argv = [
        "--model", "dummy_model",
        "--corpus", "dummy_corpus",
        "--checkpoint-dir", str(tmp_path / "ckpt"),
        "--use-hadamard", "--hadamard", "128x32",
        "--use-n-banding",
        "--n-band-presets", "quality", "balanced", "balanced",
        "--n-band-dense-top-frac", "0.04",
        "--n-band-dense-outlier-frac", "0.25",
        "--n-band-outlier-metric", "kurtosis_max",
        "--layer-overrides-file", str(ov_file),
        "--layer-override", "*.layers.[0-3].*out_proj|*.layers.[0-3].*o_proj:n_band_dense_top_frac=0.15;hadamard=128x64",
        "--layer-override", r"re:layers\.[0-3]\..*(down_proj|out_proj)$:n_band_dense_top_frac=0.2",
        "--layer-override", r"re:layers\.0\.mlp\.down_proj$:n_band_dense_top_frac=1.0",
        "--layer-override", '{"pattern": "*q_proj", "n_band_dense_outlier_frac": 0.1}',
    ]
    args = qs_cli.build_parser().parse_args(argv)
    cfg = qs_cli.build_config_from_args(args)

    assert (cfg.hadamard_k, cfg.hadamard_n) == (128, 32)
    assert cfg.n_band_presets == ("quality", "balanced", "balanced")
    assert cfg.n_band_dense_top_frac == 0.04
    assert cfg.n_band_dense_outlier_frac == 0.25
    assert cfg.n_band_outlier_metric == "kurtosis_max"
    assert len(cfg.layer_overrides) == 5

    c_l1_o = cfg.resolve_for_layer("model.layers.1.self_attn.o_proj")
    assert c_l1_o.n_band_presets == ("quality", "quality", "balanced")
    assert c_l1_o.n_band_dense_top_frac == 0.15
    assert (c_l1_o.hadamard_k, c_l1_o.hadamard_n) == (128, 64)

    c_l2_out = cfg.resolve_for_layer("model.layers.2.linear_attn.out_proj")
    assert c_l2_out.n_band_dense_top_frac == 0.2

    c_l0_d = cfg.resolve_for_layer("model.layers.0.mlp.down_proj")
    assert c_l0_d.n_band_dense_top_frac == 1.0
    assert c_l0_d.n_band_presets == ("quality", "quality", "balanced")

    c_q = cfg.resolve_for_layer("model.layers.2.self_attn.q_proj")
    assert c_q.n_band_dense_outlier_frac == 0.1


def test_streaming_end_to_end_overrides_full_int8_and_reload(tmp_path: Path) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA/HIP required")

    torch.manual_seed(123)
    model = _ToyLM(vocab=128, hidden=128, inter=128, n_layers=4)
    # Inject a strong spike into a weight row of layers.0.o_proj and layers.2.down_proj.
    with torch.no_grad():
        model.layers[0].o_proj.weight[77, 13] = 2.0
        model.layers[2].down_proj.weight[91, 42] = -2.0

    calib = [
        {"input_ids": torch.randint(0, 128, (1, 32), dtype=torch.long)}
        for _ in range(4)
    ]

    tp_path = tmp_path / "quick_tp.npy"
    np.save(tp_path, _make_quick_tp_i8(seed=2026))

    cfg = SRDConfig(
        preset="balanced",
        codebook_path=str(tp_path),
        use_hadamard=True,
        hadamard_k=128,
        hadamard_n=32,
        use_ldlq=True,
        scale_refit=True,
        use_n_banding=True,
        n_band_ratios=(0.25, 0.25, 0.50),
        n_band_presets=("quality", "balanced", "balanced"),
        n_band_scale_modes=("per_channel", "per_channel", "per_channel"),
        n_band_dense_top_frac=0.04,        # aligns to 32 rows on N=128
        n_band_dense_outlier_frac=0.25,    # 8 outlier slots inside 32 dense rows
        n_band_outlier_metric="kurtosis_max",
        use_block_finetune=True,
        block_finetune_steps=4,
        block_finetune_lr=1e-3,
        math_mode="fast_fp32",
        device="cuda:0",
        layer_overrides=(
            {
                "pattern": ("*o_proj", "*down_proj"),
                "n_band_presets": ("quality", "quality", "balanced"),
            },
            {
                "pattern": "layers.0.o_proj",
                "hadamard_n": 64,
                "n_band_dense_top_frac": 0.5,  # 64 dense rows, 64 SRD rows
            },
            {
                "pattern": "layers.0.down_proj",
                "n_band_dense_top_frac": 1.0,  # Full INT8 (128 dense rows, 0 SRD rows)
            },
        ),
    )

    ckpt_dir = tmp_path / "ckpt"
    exp_dir = tmp_path / "export"
    res = quantize_model_streaming(
        model,
        cfg,
        calib,
        devices=["cuda:0"],
        checkpoint_dir=ckpt_dir,
        export_dir=exp_dir,
        local_sensitivity=True,
        keep_quantized_weights=True,
    )

    assert len(res.completed_blocks) == 4
    assert res.export_path is not None and res.export_path.is_file()

    # Check per-layer overrides took effect as expected.
    assert res.layer_stats["layers.0.o_proj"]["had_n"] == 64
    assert res.layer_stats["layers.0.o_proj"]["dense_rows"] == 64
    assert res.layer_stats["layers.0.down_proj"]["dense_rows"] == 128
    assert res.layer_stats["layers.0.down_proj"]["dense_frac"] == pytest.approx(1.0)
    assert res.layer_stats["layers.0.down_proj"]["effective_bpw"] > 8.0
    assert res.layer_stats["layers.0.down_proj"]["sqnr_db"] > 35.0
    assert res.layer_stats["layers.2.q_proj"]["had_n"] == 32
    assert res.layer_stats["layers.2.q_proj"]["dense_rows"] == 32

    # Verify zero-element tensors (dim == 0) are omitted from safetensors for srd_rows == 0 layers
    # (required by shelf SafetensorsReader::open which rejects dim == 0).
    from safetensors import safe_open

    with safe_open(str(exp_dir / "srd_model.safetensors"), framework="pt", device="cpu") as sf:
        st_keys = set(sf.keys())
        assert "layers.0.down_proj.weight_payload" not in st_keys
        assert "layers.0.down_proj.scales" not in st_keys
        assert "layers.0.down_proj.dense_q_i8" in st_keys
        assert "layers.0.down_proj.dense_scales" in st_keys
        for k in st_keys:
            shape = sf.get_slice(k).get_shape()
            assert all(d > 0 for d in shape), f"Zero-dimension tensor emitted in safetensors: {k} shape={shape}"

    # Verify reload from exported safetensors (including 0-SRD-row full-INT8 layer!)
    loaded = load_srd_safetensors(exp_dir, device="cpu")
    layers = loaded["layers"]
    assert isinstance(layers["layers.0.down_proj"], SRDLinear)
    mod_full = layers["layers.0.down_proj"]
    assert mod_full.dense_rows == 128 and mod_full.srd_rows == 0
    w_rec = mod_full.dequantize_weight(include_rotation=True, include_s_in=True)
    q_ref = res.quantized_weights["layers.0.down_proj"]
    assert torch.allclose(w_rec, q_ref.w_hat, atol=1e-5, rtol=1e-5)

    # Verify forward parity for both full-INT8 layer and had_n=64 layer.
    x = torch.randn((4, 128), dtype=torch.float32)
    for lname in ("layers.0.down_proj", "layers.0.o_proj", "layers.2.down_proj"):
        mod = layers[lname]
        y_mod = mod(x)
        y_ref = torch.nn.functional.linear(x, res.quantized_weights[lname].w_hat)
        assert torch.allclose(y_mod, y_ref, atol=1e-4, rtol=1e-4), f"forward mismatch on {lname}"

    # Verify band_meta recorded overridden presets on layers.2.down_proj vs layers.2.q_proj.
    l2_dn_presets = [b["preset"] for b in layers["layers.2.down_proj"].band_meta if not b["is_dense_int8"]]
    l2_q_presets = [b["preset"] for b in layers["layers.2.q_proj"].band_meta if not b["is_dense_int8"]]
    assert "fast" not in l2_dn_presets and "fast" not in l2_q_presets
    assert l2_dn_presets.count("quality") >= l2_q_presets.count("quality")


def test_outlier_mixing_rescues_unseen_spike_row_and_improves_sqnr() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA/HIP required")

    tp_i8 = _make_quick_tp_i8(seed=99)
    g = torch.Generator().manual_seed(2026)
    N, K = 256, 256
    W = torch.randn((N, K), generator=g, dtype=torch.float32) * (1.0 / math.sqrt(K))
    # Inject extreme spikes into rows 240..243 (lowest calibration sensitivity!).
    for r in range(240, 244):
        W[r, (r - 240) * 17] = 1.5
    sens = torch.linspace(100.0, 1.0, N, dtype=torch.float64)

    cfg_no_mix = SRDConfig(
        preset="balanced",
        use_hadamard=True,
        hadamard_k=128,
        hadamard_n=32,
        use_ldlq=False,
        use_n_banding=True,
        n_band_presets=("quality", "balanced", "balanced"),
        n_band_dense_top_frac=0.125,  # 32 dense rows
        n_band_dense_outlier_frac=0.0,
        math_mode="exact",
        device="cuda:0",
    )
    cfg_mix = SRDConfig(
        preset="balanced",
        use_hadamard=True,
        hadamard_k=128,
        hadamard_n=32,
        use_ldlq=False,
        use_n_banding=True,
        n_band_presets=("quality", "balanced", "balanced"),
        n_band_dense_top_frac=0.125,  # 32 dense rows
        n_band_dense_outlier_frac=0.25,  # 8 outlier slots rescue rows 240..243
        n_band_outlier_metric="kurtosis_max",
        math_mode="exact",
        device="cuda:0",
    )

    q_no = quantize_linear_weight(W, tp_i8, cfg_no_mix, row_sensitivity=sens, layer_name="spike_layer")
    q_mx = quantize_linear_weight(W, tp_i8, cfg_mix, row_sensitivity=sens, layer_name="spike_layer")

    # Rescuing spike rows into Dense INT8 dramatically reduces error on those rows & improves overall SQNR.
    from srd_quark_plugin import layer_mse

    assert q_no.row_perm is not None and q_mx.row_perm is not None
    assert not set(range(240, 244)).intersection(set(q_no.row_perm[:32].tolist()))
    assert set(range(240, 244)).issubset(set(q_mx.row_perm[:32].tolist()))

    err_no = layer_mse(W[240:244], q_no.w_hat[240:244])
    err_mx = layer_mse(W[240:244], q_mx.w_hat[240:244])
    assert err_mx < err_no * 0.1, f"Expected >10x MSE reduction on spike rows, got {err_no:.3e} -> {err_mx:.3e}"
    assert q_mx.sqnr_db > q_no.sqnr_db
