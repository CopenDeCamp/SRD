"""Unit and GPU tests for Blockwise8BitAdamW, MemoryEfficientAdafactor, and BF16 stochastic rounding."""
from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from srd_quark_plugin import (
    Blockwise8BitAdamW,
    MemoryEfficientAdafactor,
    stochastic_round_bf16_,
)


def test_stochastic_rounding_bf16_unbiased_pos_and_neg() -> None:
    torch.manual_seed(123)
    # Test sub-ULP values around both +0.02 and -0.02 (where BF16 1 ULP = 1.22e-4)
    for base in (0.02, -0.02, 1.5, -1.5):
        delta = 3.0e-5
        target = base + delta
        src = torch.full((200_000,), target, dtype=torch.float32)
        dst = torch.empty_like(src, dtype=torch.bfloat16)
        stochastic_round_bf16_(dst, src)
        mean_val = float(dst.float().mean().item())
        assert abs(mean_val - target) < 2.0e-6, f"Biased SR for {target}: got {mean_val}"


def test_blockwise_8bit_adamw_matches_fp32_adamw_and_reduces_memory() -> None:
    torch.manual_seed(42)
    # Use a non-multiple of block_size to exercise tail-padding path as well
    N, K = 300, 300  # 90,000 params > min_8bit_numel=65536
    x = torch.randn((32, K), dtype=torch.float32)
    w_true = torch.randn((N, K), dtype=torch.float32) * 0.05
    y_true = x @ w_true.t()

    w_ref = nn.Parameter(torch.zeros((N, K), dtype=torch.float32))
    w_8b = nn.Parameter(torch.zeros((N, K), dtype=torch.float32))
    opt_ref = torch.optim.AdamW([w_ref], lr=5e-3, betas=(0.9, 0.95), weight_decay=1e-2)
    opt_8b = Blockwise8BitAdamW(
        [w_8b], lr=5e-3, betas=(0.9, 0.95), weight_decay=1e-2, block_size=256, chunk_blocks=128
    )

    for _ in range(25):
        opt_ref.zero_grad()
        loss_ref = ((x @ w_ref.t() - y_true) ** 2).mean()
        loss_ref.backward()
        opt_ref.step()

        opt_8b.zero_grad()
        loss_8b = ((x @ w_8b.t() - y_true) ** 2).mean()
        loss_8b.backward()
        opt_8b.step()

    assert float(loss_8b.item()) < 0.1 * float((y_true ** 2).mean().item())
    rel_diff = float((w_8b - w_ref).norm().item() / w_ref.norm().clamp_min(1e-8).item())
    assert rel_diff < 0.05, f"8-bit AdamW diverged from FP32 AdamW: rel_diff={rel_diff}"

    # Verify ~2.03 bytes/param optimizer state footprint (vs 8 bytes/param FP32)
    state_b = sum(opt_8b.state_bytes().values())
    bytes_per_param = state_b / float(N * K)
    assert 2.0 <= bytes_per_param < 2.05, f"Unexpected 8-bit AdamW state bytes/param: {bytes_per_param:.3f}"


def test_blockwise_8bit_adamw_bf16_sub_ulp_lr_does_not_stall() -> None:
    """Verify lr=2e-5 on BF16 weights (where 1 ULP ~ 1.2e-4) converges cleanly via stochastic rounding."""
    torch.manual_seed(7)
    N, K = 256, 256
    w_init = torch.full((N, K), 0.02, dtype=torch.bfloat16)
    w_sr = nn.Parameter(w_init.clone())
    w_no_sr = nn.Parameter(w_init.clone())

    opt_sr = Blockwise8BitAdamW([w_sr], lr=2e-5, stochastic_rounding=True, min_8bit_numel=1024)
    opt_no_sr = Blockwise8BitAdamW([w_no_sr], lr=2e-5, stochastic_rounding=False, min_8bit_numel=1024)

    # Constant positive gradient -> weights should decrease by ~2e-5 per step = ~1e-3 over 50 steps
    for _ in range(50):
        w_sr.grad = torch.ones_like(w_sr)
        opt_sr.step()
        w_no_sr.grad = torch.ones_like(w_no_sr)
        opt_no_sr.step()

    delta_sr = float((w_sr.float() - w_init.float()).mean().item())
    delta_no_sr = float((w_no_sr.float() - w_init.float()).mean().item())
    assert abs(delta_sr - (-1.0e-3)) < 1.5e-4, f"SR update inaccurate: delta={delta_sr}"
    assert abs(delta_no_sr) == 0.0, f"Expected non-SR BF16 to stall at sub-ULP lr, got {delta_no_sr}"


def test_memory_efficient_adafactor_converges_and_tiny_state() -> None:
    torch.manual_seed(19)
    N, K = 256, 256
    x = torch.randn((32, K), dtype=torch.bfloat16)
    w_true = torch.randn((N, K), dtype=torch.bfloat16) * 0.05
    y_true = x @ w_true.t()

    w = nn.Parameter(torch.zeros((N, K), dtype=torch.bfloat16))
    opt = MemoryEfficientAdafactor([w], lr=1e-2, stochastic_rounding=True)
    loss0 = float(((x @ w.t() - y_true) ** 2).float().mean().item())
    for _ in range(40):
        opt.zero_grad()
        loss = ((x @ w.t() - y_true) ** 2).float().mean()
        loss.backward()
        opt.step()
    assert float(loss.item()) < 0.25 * loss0
    bytes_per_param = sum(opt.state_bytes().values()) / float(N * K)
    assert bytes_per_param < 0.05, f"Expected factored Adafactor state < 0.05 B/param, got {bytes_per_param}"


def test_blockwise_8bit_adamw_gpu_smoke() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA/HIP required")
    dev = torch.device("cuda:0")
    torch.manual_seed(99)
    w = nn.Parameter(torch.randn((512, 512), device=dev, dtype=torch.bfloat16) * 0.02)
    b = nn.Parameter(torch.zeros((512,), device=dev, dtype=torch.float32))
    opt = Blockwise8BitAdamW([w, b], lr=5e-5, block_size=2048, chunk_blocks=64)
    for _ in range(5):
        w.grad = torch.randn_like(w) * 0.1
        b.grad = torch.randn_like(b) * 0.1
        opt.step()
    assert torch.isfinite(w).all()
    assert torch.isfinite(b).all()
    assert opt.state[w]["is_8bit"] is True
    assert opt.state[b]["is_8bit"] is False


def test_blockwise_8bit_adamw_state_on_cpu_matches_gpu() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA/HIP required")
    dev = torch.device("cuda:0")
    torch.manual_seed(1234)
    w0 = torch.randn((300, 300), device=dev, dtype=torch.bfloat16) * 0.03
    w_gpu = nn.Parameter(w0.clone())
    w_cpu = nn.Parameter(w0.clone())
    opt_gpu = Blockwise8BitAdamW([w_gpu], lr=3e-4, block_size=256, chunk_blocks=64, stochastic_rounding=False, state_on_cpu=False)
    opt_cpu = Blockwise8BitAdamW([w_cpu], lr=3e-4, block_size=256, chunk_blocks=64, stochastic_rounding=False, state_on_cpu=True)

    for _ in range(5):
        g = torch.randn_like(w0) * 0.05
        w_gpu.grad = g.clone()
        w_cpu.grad = g.clone()
        opt_gpu.step()
        opt_cpu.step()

    assert torch.equal(w_gpu, w_cpu), "state_on_cpu=True diverged from GPU-resident Blockwise8BitAdamW"
    sb = opt_cpu.state_bytes()
    assert "cpu" in sb and sb.get("cuda:0", 0) == 0


def test_blockwise_8bit_adamw_fp32_master_on_cpu_zero_noise_sub_ulp() -> None:
    """Verify fp32_master_on_cpu=True tracks sub-ULP lr=5e-6 on BF16 with ZERO stochastic-rounding noise."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA/HIP required")
    dev = torch.device("cuda:0")
    N, K = 256, 256
    w_init = torch.full((N, K), 0.015, device=dev, dtype=torch.bfloat16)
    w_master = nn.Parameter(w_init.clone())
    w_ref_f32 = nn.Parameter(w_init.float().clone())

    opt_m = Blockwise8BitAdamW(
        [w_master], lr=5e-6, block_size=256, chunk_blocks=64,
        min_8bit_numel=1024, state_on_cpu=True, fp32_master_on_cpu=True,
    )
    opt_ref = torch.optim.AdamW([w_ref_f32], lr=5e-6, betas=(0.9, 0.95), weight_decay=0.0)

    # 30 steps of constant positive grad -> total delta = -1.5e-4 (~1.2 BF16 ULP, zero random spread!)
    for _ in range(30):
        w_master.grad = torch.ones_like(w_master)
        w_ref_f32.grad = torch.ones_like(w_ref_f32)
        opt_m.step()
        opt_ref.step()

    # Every single element must match FP32 AdamW rounded to BF16 with ZERO stochastic variance
    assert torch.equal(w_master.data, w_ref_f32.data.to(dtype=torch.bfloat16))
    assert float(w_master.float().std().item()) == 0.0
    sb = opt_m.state_bytes()
    assert sb.get("cuda:0", 0) == 0

    # Regression: weights crossing 0.0 (positive -> 0 -> negative -> positive) must stay 100% finite & exact!
    torch.manual_seed(55)
    w_zero = torch.randn((256, 256), device=dev, dtype=torch.bfloat16) * 1e-4
    w_zero[0, :] = 0.0
    w_zero[1, :] = -0.0
    p_m = nn.Parameter(w_zero.clone())
    p_r = nn.Parameter(w_zero.float().clone())
    om = Blockwise8BitAdamW([p_m], lr=5e-6, block_size=256, chunk_blocks=64, min_8bit_numel=1024, state_on_cpu=True, fp32_master_on_cpu=True)
    or_ = torch.optim.AdamW([p_r], lr=5e-6, betas=(0.9, 0.95), weight_decay=0.0)
    for step_i in range(20):
        g = torch.randn_like(w_zero) * (1.0 if step_i % 2 == 0 else -1.0)
        p_m.grad = g.clone()
        p_r.grad = g.float().clone()
        om.step()
        or_.step()
    assert torch.isfinite(p_m).all(), "Non-finite weights after zero-crossing!"
    max_err = float((p_m.float() - p_r.float()).abs().max().item())
    assert max_err < 1e-5, f"Zero-crossing master weight error too large: {max_err}"


def test_blockwise_8bit_adamw_on_fp32_chunk_hook_and_group_eps() -> None:
    """Verify _on_fp32_chunk receives exact FP32 master chunks even for sub-BF16-ULP steps."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA/HIP required")
    dev = torch.device("cuda:0")
    N, K = 128, 256
    w0 = torch.full((N, K), 0.01, device=dev, dtype=torch.bfloat16)
    p = nn.Parameter(w0.clone())
    p_ref = nn.Parameter(w0.float().clone())
    captured = torch.empty((N * K,), device=dev, dtype=torch.float32)

    def _hook(e0: int, e1: int, w_c: torch.Tensor) -> None:
        captured[e0:e1].copy_(w_c)

    p._on_fp32_chunk = _hook  # type: ignore[attr-defined]
    opt = Blockwise8BitAdamW(
        [{"params": [p], "lr": 1.0e-6, "eps": 2.0e-5}],
        betas=(0.9, 0.95), block_size=256, chunk_blocks=32,
        min_8bit_numel=1024, state_on_cpu=True, fp32_master_on_cpu=True,
    )
    opt_ref = torch.optim.AdamW([{"params": [p_ref], "lr": 1.0e-6, "eps": 2.0e-5}], betas=(0.9, 0.95), weight_decay=0.0)

    # 1 step with lr=1e-6 is 60x smaller than BF16 ULP at 0.01, yet _on_fp32_chunk must match FP32 AdamW!
    g = torch.full((N, K), 2.0e-5, device=dev, dtype=torch.bfloat16)
    p.grad = g.clone()
    p_ref.grad = g.float().clone()
    opt.step()
    opt_ref.step()
    err = float((captured.view(N, K) - p_ref.data).abs().max().item())
    assert err < 1e-8, f"_on_fp32_chunk mismatch vs FP32 AdamW: err={err}"
    # BF16 param itself did not move, proving hook saw exact sub-ULP FP32 movement
    assert torch.equal(p.data, w0)
    assert float((captured.view(N, K) - w0.float()).abs().mean().item()) > 4e-7
