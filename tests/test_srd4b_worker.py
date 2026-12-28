"""Unit tests for SRD-4b multi-GPU work-stealing worker (srd4b_worker.py)."""
from __future__ import annotations

from typing import Dict, List

import numpy as np
import pytest
import torch
import torch.nn as nn

from srd_quark_plugin import (
    QuantizedSRDWeight,
    SRD4BQuantSpec,
    SRDConfig,
    WorkStealingStats,
    parallel_quantize_srd4b_modules,
    quantize_codebook,
    select_srd4b_target_linears,
)
from srd_quark_plugin import srd4b_worker as srd4b_worker_mod
from srd_quark_plugin.codec import CODEBOOK_SIZE, PRESETS


def _make_quick_tp_i8(seed: int = 2026) -> np.ndarray:
    rng = np.random.default_rng(seed)
    c = rng.standard_normal((CODEBOOK_SIZE, 4)).astype(np.float32) * 0.5
    return quantize_codebook(c, float(PRESETS["raw0"]["scale_fp16"]), float(PRESETS["raw0"]["sp"]))


class _TinyModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj_small = nn.Linear(64, 32, bias=False)
        self.proj_large = nn.Linear(128, 64, bias=False)
        self.k_proj = nn.Linear(64, 32, bias=False)
        self.bad_align = nn.Linear(30, 16, bias=False)
        self.lm_head = nn.Linear(64, 64, bias=False)


def test_select_srd4b_target_linears_filters_and_alignment() -> None:
    model = _TinyModel()
    targets, skipped = select_srd4b_target_linears(
        model,
        exclude_layers=["*lm_head*"],
        in_align=32,
        out_align=16,
    )
    names = [name for name, _ in targets]
    assert names == ["proj_small", "proj_large", "k_proj"]
    assert any("bad_align" in s for s in skipped)
    assert "lm_head" in skipped


def test_parallel_quantize_srd4b_modules_lpt_overrides_and_whitening_passthrough(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify LPT ordering, 3-tier per-layer override precedence, and whitening arg passthrough."""
    assert SRD4BQuantSpec is SRDConfig

    model = _TinyModel()
    targets, _ = select_srd4b_target_linears(model, exclude_layers=["*lm_head*"])
    tp_i8 = _make_quick_tp_i8(seed=11)
    cfg = SRD4BQuantSpec(
        preset="fast",
        use_act_whitening=True,
        use_n_banding=True,
        n_band_dense_top_frac=0.02,
        layer_overrides=({"pattern": "*proj_large", "n_band_dense_top_frac": 0.25},),
        device="cpu",
    )

    seen_order: List[str] = []
    seen_cfg: Dict[str, SRDConfig] = {}
    seen_whitening: Dict[str, tuple[bool, bool]] = {}

    def _fake_quantize(
        weight: torch.Tensor,
        _tp_i8: np.ndarray,
        eff_cfg: SRDConfig,
        *,
        act_mean=None,
        act_std=None,
        layer_name: str = "",
        **kwargs,
    ) -> QuantizedSRDWeight:
        seen_order.append(layer_name)
        seen_cfg[layer_name] = eff_cfg
        seen_whitening[layer_name] = (act_mean is not None, act_std is not None)
        N, K = int(weight.shape[0]), int(weight.shape[1])
        return QuantizedSRDWeight(
            payloads=np.zeros((N, K // 32, 4), dtype=np.uint32),
            scales=np.ones((N,), dtype=np.float16),
            s_in=None,
            scale_mode="per_channel",
            group_size=128,
            dmode=0,
            w_hat=weight.detach().cpu().to(torch.float32),
            mse=0.0,
            nmse=0.0,
            sqnr_db=40.0,
        )

    monkeypatch.setattr(srd4b_worker_mod, "quantize_linear_weight", _fake_quantize)

    act_mean_map = {n: torch.zeros(m.in_features) for n, m in targets}
    act_std_map = {n: torch.ones(m.in_features) for n, m in targets}
    cfg_by_key = {
        "proj_small": SRD4BQuantSpec(preset="balanced", use_act_whitening=True, use_n_banding=True, n_band_dense_top_frac=0.5, device="cpu"),
    }
    dense_top_frac_by_key = {"k_proj": 1.0}

    results, stats = parallel_quantize_srd4b_modules(
        targets,
        tp_i8,
        cfg,
        act_mean_map=act_mean_map,
        act_std_map=act_std_map,
        cfg_by_key=cfg_by_key,
        dense_top_frac_by_key=dense_top_frac_by_key,
        devices=["cpu"],
    )

    assert isinstance(stats, WorkStealingStats)
    assert stats.total_tasks == 3
    # LPT dispatches proj_large (8192) before proj_small & k_proj (2048 each).
    assert seen_order[0] == "proj_large"
    # Verify 3-tier per-layer config resolution precedence:
    # 1. layer_overrides matched proj_large -> 0.25
    assert seen_cfg["proj_large"].n_band_dense_top_frac == pytest.approx(0.25)
    # 2. cfg_by_key matched proj_small -> preset=balanced, dense=0.5
    assert seen_cfg["proj_small"].preset == "balanced"
    assert seen_cfg["proj_small"].n_band_dense_top_frac == pytest.approx(0.5)
    # 3. dense_top_frac_by_key matched k_proj -> 1.0 (full Dense INT8)
    assert seen_cfg["k_proj"].n_band_dense_top_frac == pytest.approx(1.0)
    assert seen_cfg["k_proj"].use_n_banding is True
    # Whitening maps passed to every layer.
    assert all(v == (True, True) for v in seen_whitening.values())
    # Output dict strictly preserves original input order.
    assert list(results.keys()) == ["proj_small", "proj_large", "k_proj"]
