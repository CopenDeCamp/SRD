"""Unit and GPU W4A8 regression tests for SRD-4b §2 Mean-sub + sqrt(sigma) whitening."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from srd_quark_plugin import (
    SRDConfig,
    SRDLinear,
    TunableSRDLinear,
    capture_to_act_mean_std,
    export_srd_safetensors,
    load_srd_safetensors,
    pack_biased_tp_u32,
    quantize_codebook,
    quantize_linear_weight,
    sqnr_db,
    sum64_rows,
)
from srd_quark_plugin.codec import CODEBOOK_SIZE, PRESETS


def _make_quick_tp_i8(seed: int = 2026) -> np.ndarray:
    rng = np.random.default_rng(seed)
    c = rng.standard_normal((CODEBOOK_SIZE, 4)).astype(np.float32) * 0.5
    return quantize_codebook(c, float(PRESETS["raw0"]["scale_fp16"]), float(PRESETS["raw0"]["sp"]))


def _make_biased_outlier_problem(
    n: int = 256,
    k: int = 256,
    m_calib: int = 512,
    m_eval: int = 256,
    seed: int = 77,
):
    """Create a realistic W4A8 test with strong channel DC bias + outlier channels."""
    rng = np.random.default_rng(seed)
    W = (rng.standard_normal((n, k)) / math.sqrt(k)).astype(np.float32)

    # Strong non-zero DC mean + heavy outlier variance on first 8 channels + dead channels on last 4.
    mu_true = rng.standard_normal((k,)).astype(np.float32) * 1.5
    mu_true[:8] += 12.0
    sigma_true = np.ones((k,), dtype=np.float32)
    sigma_true[:8] = 10.0
    sigma_true[-4:] = 1e-5

    X_cal = (mu_true[None, :] + rng.standard_normal((m_calib, k)).astype(np.float32) * sigma_true[None, :]).astype(
        np.float32
    )
    X_ev = (mu_true[None, :] + rng.standard_normal((m_eval, k)).astype(np.float32) * sigma_true[None, :]).astype(
        np.float32
    )
    return torch.from_numpy(W), torch.from_numpy(X_cal), torch.from_numpy(X_ev)


def test_capture_to_act_mean_std_matches_ordered_fp64() -> None:
    g = torch.Generator().manual_seed(12)
    X = torch.randn((64, 32), generator=g, dtype=torch.float32) * 3.0 + 5.0
    x64 = X.to(torch.float64)
    c_sum = sum64_rows(x64.transpose(0, 1).contiguous())
    c_sumsq = sum64_rows((x64 * x64).transpose(0, 1).contiguous())
    cap = {"layer0": {"count": 64, "channel_sum": c_sum, "channel_sumsq": c_sumsq}}

    mean_map, std_map = capture_to_act_mean_std(cap)
    ref_mu = (c_sum / 64.0).to(torch.float32)
    ref_std = torch.sqrt((c_sumsq / 64.0 - (c_sum / 64.0) ** 2).clamp_min(0.0)).to(torch.float32)
    assert torch.equal(mean_map["layer0"], ref_mu)
    assert torch.equal(std_map["layer0"], ref_std)


def test_srd_linear_whitening_zero_error_at_mean_tunable_parity_and_export_roundtrip(tmp_path: Path) -> None:
    """CPU-only verification of act_mu/mean_bias forward, TunableSRDLinear parity, and srd_v1 export/reload."""
    torch.manual_seed(33)
    tp_i8 = _make_quick_tp_i8(seed=2026)
    tp_u32 = pack_biased_tp_u32(tp_i8)

    N, K = 64, 128
    lin = nn.Linear(K, N, bias=True)
    mu = torch.randn(K, dtype=torch.float32) * 2.5 + 1.0
    mean_bias = (lin.weight.detach().to(torch.float64) @ mu.to(torch.float64)).to(torch.float32)

    mod = SRDLinear(
        in_features=K,
        out_features=N,
        dmode=0,
        scale_mode="per_channel",
        scale_dtype="fp16",
        bias=True,
        had_k=64,
        had_n=16,
        has_su=True,
        has_sv=True,
        has_act_mu=True,
        has_mean_bias=True,
    )
    mod.tp_biased.copy_(torch.from_numpy(tp_u32.view(np.int32).copy()))
    mod.scales.fill_(0.02)
    mod.su.copy_(torch.where(torch.arange(K) % 2 == 0, 1.0, -1.0).to(torch.float16) * 0.8)
    mod.sv.copy_(torch.where(torch.arange(N) % 2 == 0, 1.0, -1.0).to(torch.float16) * 1.1)
    assert mod.act_mu is not None and mod.mean_bias is not None and mod.bias is not None
    mod.act_mu.copy_(mu)
    mod.mean_bias.copy_(mean_bias)
    mod.bias.data.copy_(lin.bias.detach())

    # 1. At x == act_mu, (x - act_mu) == 0 so output must equal mean_bias + bias exactly.
    with torch.no_grad():
        y_at_mu = mod(mu.unsqueeze(0))
    assert torch.allclose(y_at_mu.squeeze(0), mean_bias + mod.bias, atol=1e-5, rtol=1e-5)

    # 2. TunableSRDLinear wrapper (delta=0) must match SRDLinear.forward.
    wrapper = TunableSRDLinear.from_srd_linear(mod, tune_rot_scales=True)
    x = torch.randn(2, 5, K, dtype=torch.float32) + mu
    with torch.no_grad():
        y_srd = mod(x)
        y_wrap = wrapper(x)
    assert float((y_srd - y_wrap).abs().max().item()) < 1e-4

    # 3. Export -> reload roundtrip preserves act_mu and mean_bias bit-for-bit.
    class _Toy(nn.Module):
        def __init__(self, m: nn.Module) -> None:
            super().__init__()
            self.proj = m

    toy = _Toy(mod)
    out_dir = tmp_path / "whitened_srd"
    export_srd_safetensors(toy, out_dir, tp_i8=tp_i8, cfg=SRDConfig(use_hadamard=True, hadamard_k=64, hadamard_n=16, use_act_whitening=True))

    reloaded = _Toy(nn.Linear(K, N, bias=True))
    load_srd_safetensors(out_dir, reloaded, device="cpu", use_wmma=False)
    assert isinstance(reloaded.proj, SRDLinear)
    assert reloaded.proj.act_mu is not None and reloaded.proj.mean_bias is not None
    assert torch.equal(reloaded.proj.act_mu, mod.act_mu)
    assert torch.equal(reloaded.proj.mean_bias, mod.mean_bias)
    with torch.no_grad():
        assert torch.equal(reloaded.proj(x), y_srd)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA/HIP required for W4A8 WMMA whitening test")
def test_srd4b_w4a8_whitening_improves_wmma_sqnr_and_matches_stats_path(tmp_path: Path) -> None:
    """Verify §2 Mean-sub + sqrt(sigma) whitening dramatically improves W4A8 WMMA SQNR on biased/outlier acts."""
    tp_i8 = _make_quick_tp_i8(seed=2026)
    tp_u32 = pack_biased_tp_u32(tp_i8)
    W, X_cal, X_ev = _make_biased_outlier_problem(n=256, k=256, m_calib=512, m_eval=256, seed=77)
    lin = nn.Linear(256, 256, bias=False)
    lin.weight.data.copy_(W)

    y_ref = (X_ev.to(torch.float64) @ W.to(torch.float64).T).to(torch.float32)

    # Baseline: Hadamard FWHT only (no whitening / no mean-sub).
    cfg_base = SRDConfig(
        preset="fast",
        scale_mode="per_channel",
        scale_dtype="fp16",
        use_hadamard=True,
        hadamard_k=128,
        hadamard_n=32,
        hadamard_rms_scale=False,
        use_ldlq=True,
        use_act_whitening=False,
        math_mode="fast_fp32",
        mode="packed",
        use_wmma=True,
        device="cuda:0",
    )
    mod_base, _ = SRDLinear.from_linear(
        lin, tp_i8, cfg_base, act_sample=X_cal, layer_name="test.proj", tp_biased_u32=tp_u32
    )
    mod_base = mod_base.to("cuda:0").eval()

    # Whitened: §2 Mean-sub (mu/mean_bias) + clamped sqrt(sigma) whitening + FWHT + centered LDLQ.
    cfg_white = SRDConfig(
        preset="fast",
        scale_mode="per_channel",
        scale_dtype="fp16",
        use_hadamard=True,
        hadamard_k=128,
        hadamard_n=32,
        hadamard_rms_scale=False,
        use_ldlq=True,
        use_act_whitening=True,
        math_mode="fast_fp32",
        mode="packed",
        use_wmma=True,
        device="cuda:0",
    )
    mod_white, q_white = SRDLinear.from_linear(
        lin, tp_i8, cfg_white, act_sample=X_cal, layer_name="test.proj", tp_biased_u32=tp_u32
    )
    mod_white = mod_white.to("cuda:0").eval()
    assert mod_white.act_mu is not None and mod_white.mean_bias is not None

    with torch.no_grad():
        y_base = mod_base(X_ev.to("cuda:0")).cpu()
        y_white = mod_white(X_ev.to("cuda:0")).cpu()

    sqnr_base = sqnr_db(y_ref, y_base)
    sqnr_white = sqnr_db(y_ref, y_white)
    assert sqnr_white > sqnr_base + 1.0, (
        f"Expected §2 whitening to clearly improve W4A8 WMMA SQNR: base={sqnr_base:.2f} dB, white={sqnr_white:.2f} dB"
    )

    # Verify (act_mean, act_std) precomputed stats path produces identical act_mu & mean_bias.
    x64 = X_cal.to(torch.float64)
    c_sum = sum64_rows(x64.transpose(0, 1).contiguous())
    c_sumsq = sum64_rows((x64 * x64).transpose(0, 1).contiguous())
    mean_map, std_map = capture_to_act_mean_std(
        {"test.proj": {"count": int(X_cal.shape[0]), "channel_sum": c_sum, "channel_sumsq": c_sumsq}}
    )
    q_from_stats = quantize_linear_weight(
        W,
        tp_i8,
        cfg_white,
        act_mean=mean_map["test.proj"],
        act_std=std_map["test.proj"],
        layer_name="test.proj",
    )
    assert q_from_stats.act_mu is not None and q_white.act_mu is not None
    assert np.array_equal(q_from_stats.act_mu, q_white.act_mu)
    assert q_from_stats.mean_bias is not None and q_white.mean_bias is not None
    assert np.array_equal(q_from_stats.mean_bias, q_white.mean_bias)

    # Verify export -> reload with use_wmma=True reproduces identical GPU output.
    class _Toy(nn.Module):
        def __init__(self, m: nn.Module) -> None:
            super().__init__()
            self.proj = m

    out_dir = tmp_path / "whitened_w4a8_gpu"
    export_srd_safetensors(_Toy(mod_white), out_dir, tp_i8=tp_i8, cfg=cfg_white)
    reloaded = _Toy(nn.Linear(256, 256, bias=False))
    load_srd_safetensors(out_dir, reloaded, device="cuda:0", use_wmma=True)
    with torch.no_grad():
        y_reload = reloaded.proj(X_ev.to("cuda:0")).cpu()
    assert torch.equal(y_white, y_reload)
