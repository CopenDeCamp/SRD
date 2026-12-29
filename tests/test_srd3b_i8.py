"""CPU & GPU tests for SRD-3b -> signed INT8 (W3A8) and 1-layer 3-band unified iu8 WMMA."""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from srd_quark_plugin import (
    CODEBOOK_SIZE,
    SRD3BI8_CODEBOOK_SIZE,
    SRD3BI8_PAYLOAD_BYTES,
    SRD3BI8_TP_MAX,
    SRD3BI8_TP_MIN,
    ThreeBandSRDLinear,
    build_srd3b_i8_grid_lut,
    build_srd3b_i8_kernel,
    build_three_band_plan,
    decode_srd3b_i8_gpu,
    decode_srd3b_i8_numpy,
    decode_srd3b_i8_reference,
    decode_srd_numpy,
    encode_srd3b_i8_exact_cpu,
    encode_srd3b_i8_fast,
    inspect_srd3b_i8_kernel_stats,
    mm64,
    pack_biased_tp_3b_u32,
    pack_biased_tp_u32,
    pack_dense_i8_wmma_tiles,
    pack_srd3b_i8_block,
    pack_srd3b_i8_soa_tiles,
    pack_srd_block,
    pack_wmma_tiles,
    quantize_codebook_3b_i8,
    sum64,
    train_4d_unit_codebook_256,
    unpack_srd3b_i8_block,
    wmma_gemm_3band_iu8,
    wmma_gemm_srd3b_i8,
)


def _make_synthetic_tp3b() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(77)
    tp_i8 = rng.integers(SRD3BI8_TP_MIN, SRD3BI8_TP_MAX + 1, size=(SRD3BI8_CODEBOOK_SIZE, 4), dtype=np.int8)
    tp_biased = pack_biased_tp_3b_u32(tp_i8)
    return tp_i8, tp_biased


def _make_synthetic_tp4b() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(88)
    tp_i8 = rng.integers(-95, 96, size=(CODEBOOK_SIZE, 4), dtype=np.int8)
    tp_biased = pack_biased_tp_u32(tp_i8)
    return tp_i8, tp_biased


def test_pack_unpack_and_decode_bit_parity_cpu() -> None:
    rng = np.random.default_rng(2026)
    _, tp_biased = _make_synthetic_tp3b()

    nb = 128
    payloads = np.empty((nb, 3), dtype=np.uint32)
    for b in range(nb):
        u = int(rng.integers(0, 1 << 32, dtype=np.uint64))
        p8 = rng.integers(0, SRD3BI8_CODEBOOK_SIZE, size=(8,), dtype=np.uint8)
        pay = pack_srd3b_i8_block(u, p8)
        assert pay.nbytes == SRD3BI8_PAYLOAD_BYTES
        u2, p2 = unpack_srd3b_i8_block(pay)
        assert u2 == u
        assert np.array_equal(p2, p8)
        payloads[b] = pay

    for dmode in (0, 1):
        ref = decode_srd3b_i8_reference(payloads, tp_biased, dmode=dmode)
        vec = decode_srd3b_i8_numpy(payloads, tp_biased, dmode=dmode)
        assert ref.dtype == np.int8 and ref.shape == (nb, 32)
        assert np.array_equal(ref, vec), f"Reference vs NumPy mismatch for dmode={dmode}"
        assert int(ref.min()) >= -126 and int(ref.max()) <= 127


def test_zero_carry_bounds_enforced() -> None:
    bad = np.zeros((SRD3BI8_CODEBOOK_SIZE, 4), dtype=np.int8)
    bad[0, 0] = 96
    with pytest.raises(ValueError, match="no-carry"):
        pack_biased_tp_3b_u32(bad)


def test_encode_exact_cpu_and_weighted_consistency() -> None:
    rng = np.random.default_rng(1234)
    cb = train_4d_unit_codebook_256(n_samples=8_000, iters=8, seed=1103)
    tp_i8 = quantize_codebook_3b_i8(cb, scale=0.035, sp=0.85)
    tp_biased = pack_biased_tp_3b_u32(tp_i8)

    X = rng.standard_normal((8, 32)).astype(np.float64) / 0.035
    cw = np.linspace(0.5, 2.0, 32, dtype=np.float64)
    pay, err = encode_srd3b_i8_exact_cpu(X, tp_i8, dmode=0, g_lim=8, local_lim=8, col_weights_32=cw)
    dec = decode_srd3b_i8_reference(pay, tp_biased, dmode=0).astype(np.float64)
    # Verify reported weighted squared error matches decoded codes bit-for-bit
    for b in range(8):
        diff = X[b] - dec[b]
        re_err = sum64(torch.from_numpy((diff * diff) * cw))
        assert abs(re_err - float(err[b])) < 1e-9


def test_three_band_plan_alignment_and_plan_a() -> None:
    rng = np.random.default_rng(99)
    N = 2048
    sens = rng.exponential(scale=1.0, size=(N,))

    # 1. Standard 3-band Plan A (TP=2, had_n=32): 2% Dense + 10% 4b + 88% 3b
    plan = build_three_band_plan(sens, had_n=32, dense_shards=2, dense_frac=0.02, srd4b_frac=0.10)
    assert plan.dense_shards == 2
    assert plan.dense_per_shard % 32 == 0 and plan.dense_per_shard > 0
    assert plan.srd4b_per_shard % 32 == 0 and plan.srd4b_per_shard > 0
    assert plan.srd3b_per_shard % 32 == 0 and plan.srd3b_per_shard > 0
    assert plan.dense_per_shard + plan.srd4b_per_shard + plan.srd3b_per_shard == N // 2
    assert np.array_equal(plan.row_perm[plan.inv_row_perm], np.arange(N))
    assert 3.15 <= plan.effective_payload_bpw <= 3.35

    # 2. Pure SRD-4b compatibility mode (srd4b_frac=1.0 -> N_3b == 0)
    plan_4b = build_three_band_plan(sens, had_n=32, dense_shards=1, dense_frac=0.02, srd4b_frac=1.0)
    assert plan_4b.total_srd3b_rows == 0
    assert plan_4b.total_dense_rows + plan_4b.total_srd4b_rows == N


def test_three_band_linear_cpu_forward_and_dequant_parity() -> None:
    rng = np.random.default_rng(555)
    K, N = 128, 128
    _, tp4_biased = _make_synthetic_tp4b()
    _, tp3_biased = _make_synthetic_tp3b()

    mod = ThreeBandSRDLinear(
        in_features=K,
        out_features=N,
        dense_shards=1,
        dense_per_shard=32,
        srd4b_per_shard=32,
        srd3b_per_shard=64,
        dmode=0,
        had_k=64,
        had_n=32,
        has_su=True,
        has_sv=True,
        has_act_mu=True,
        has_mean_bias=True,
    )
    mod.dense_q_i8.copy_(torch.from_numpy(rng.integers(-127, 128, size=(32, K), dtype=np.int8)))
    mod.dense_scales.copy_(torch.full((32,), 0.02, dtype=torch.float16))
    mod.tp4b_biased.copy_(torch.from_numpy(tp4_biased.view(np.int32)))
    mod.tp3b_biased.copy_(torch.from_numpy(tp3_biased.view(np.int32)))
    mod.scales_4b.copy_(torch.full((32,), 0.03, dtype=torch.float16))
    mod.scales_3b.copy_(torch.full((64,), 0.035, dtype=torch.float16))

    p4 = np.empty((32, K // 32, 4), dtype=np.uint32)
    for r in range(32):
        for k32 in range(K // 32):
            p4[r, k32] = pack_srd_block(
                int(rng.integers(0, 1 << 32, dtype=np.uint64)),
                rng.integers(0, CODEBOOK_SIZE, size=(8,), dtype=np.uint16),
            )
    mod.payload_4b.copy_(torch.from_numpy(p4.view(np.int32)))

    p3 = np.empty((64, K // 32, 3), dtype=np.uint32)
    for r in range(64):
        for k32 in range(K // 32):
            p3[r, k32] = pack_srd3b_i8_block(
                int(rng.integers(0, 1 << 32, dtype=np.uint64)),
                rng.integers(0, SRD3BI8_CODEBOOK_SIZE, size=(8,), dtype=np.uint8),
            )
    mod.payload_3b.copy_(torch.from_numpy(p3.view(np.int32)))

    perm = rng.permutation(N)
    inv_perm = np.empty(N, dtype=np.int64)
    inv_perm[perm] = np.arange(N)
    mod.inv_row_perm.copy_(torch.from_numpy(inv_perm))
    mod.act_mu.copy_(torch.from_numpy(rng.standard_normal(K).astype(np.float32) * 0.1))
    mod.mean_bias.copy_(torch.from_numpy(rng.standard_normal(N).astype(np.float32) * 0.05))

    x = torch.from_numpy(rng.standard_normal((4, K)).astype(np.float32))
    y_fwd = mod(x)
    w_eff = mod.dequantize_weight(dtype=torch.float32, include_rotation=True)
    y_ref = mm64(x - mod.act_mu.unsqueeze(0), w_eff.t()).to(dtype=torch.float32) + mod.mean_bias.unsqueeze(0)
    max_diff = float((y_fwd - y_ref).abs().max().item())
    assert max_diff < 1e-4, f"ThreeBandSRDLinear forward vs dequantize mismatch: {max_diff}"

    # Verify effective_bpw exactness: (32*8 + 32*4 + 64*3)/128 + 16/128 = 4.5 + 0.125 = 4.625
    assert abs(mod.effective_bpw() - 4.625) < 1e-9


def test_hipcc_compile_and_zero_spill_cpu() -> None:
    """CPU-only hipcc compilation & gfx1201 assembly audit (no GPU execution needed)."""
    build_info = build_srd3b_i8_kernel(rebuild=False)
    assert build_info["available"] is True
    stats = inspect_srd3b_i8_kernel_stats(rebuild=False)
    assert len(stats) >= 8, f"Expected compiled kernels in srd3b_i8.hip, got {list(stats)}"
    for kname, st in stats.items():
        assert st["scratch"] == 0, f"Register spill detected in {kname}: scratch={st['scratch']} B"
        assert st["lds"] <= 65536, f"LDS overflow in {kname}: lds={st['lds']} B"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
def test_gpu_decode_and_3band_wmma_exact_match() -> None:
    dev = torch.device("cuda:0")
    rng = np.random.default_rng(2026)
    _, tp4_biased = _make_synthetic_tp4b()
    _, tp3_biased = _make_synthetic_tp3b()

    M, K = 32, 128
    N_den, N_4b, N_3b = 32, 48, 64  # Intentionally non-64-aligned (16/32 aligned) to test wave dispatch!
    N = N_den + N_4b + N_3b

    A_np = rng.integers(-64, 65, size=(M, K), dtype=np.int8)
    W_den_np = rng.integers(-127, 128, size=(N_den, K), dtype=np.int8)

    p4_np = np.empty((N_4b, K // 32, 4), dtype=np.uint32)
    for r in range(N_4b):
        for k32 in range(K // 32):
            p4_np[r, k32] = pack_srd_block(
                int(rng.integers(0, 1 << 32, dtype=np.uint64)),
                rng.integers(0, CODEBOOK_SIZE, size=(8,), dtype=np.uint16),
            )
    p3_np = np.empty((N_3b, K // 32, 3), dtype=np.uint32)
    for r in range(N_3b):
        for k32 in range(K // 32):
            p3_np[r, k32] = pack_srd3b_i8_block(
                int(rng.integers(0, 1 << 32, dtype=np.uint64)),
                rng.integers(0, SRD3BI8_CODEBOOK_SIZE, size=(8,), dtype=np.uint8),
            )

    A_d = torch.from_numpy(A_np).to(dev)
    tp4_d = torch.from_numpy(tp4_biased.view(np.int32)).to(dev)
    tp3_d = torch.from_numpy(tp3_biased.view(np.int32)).to(dev)
    p3_d = torch.from_numpy(p3_np.view(np.int32)).to(dev)

    for dmode in (0, 1):
        # 1. Standalone GPU decode == CPU reference
        dec3_gpu = decode_srd3b_i8_gpu(p3_d, tp3_d, dmode=dmode).cpu().numpy().reshape(N_3b, K)
        dec3_cpu = decode_srd3b_i8_reference(p3_np, tp3_biased, dmode=dmode).reshape(N_3b, K)
        assert np.array_equal(dec3_gpu, dec3_cpu), f"GPU decode mismatch dmode={dmode}"

        dec4_cpu = decode_srd_numpy(p4_np, tp4_biased, dmode=dmode).reshape(N_4b, K)

        # 2. Pure SRD-3b->i8 WMMA GEMM == exact int32 matmul
        w3_soa_d = pack_srd3b_i8_soa_tiles(p3_d)
        c3_gpu = wmma_gemm_srd3b_i8(A_d, w3_soa_d, tp3_d, dmode=dmode, mt=2).cpu().numpy()
        c3_ref = A_np.astype(np.int32) @ dec3_cpu.astype(np.int32).T
        assert np.array_equal(c3_gpu, c3_ref), f"Pure SRD-3b->i8 WMMA mismatch dmode={dmode}"

        # 3. 1-Launch 3-Band Unified iu8 WMMA GEMM == exact int32 matmul
        w_den_d = pack_dense_i8_wmma_tiles(torch.from_numpy(W_den_np).to(dev))
        w4_tiles_d = pack_wmma_tiles(torch.from_numpy(p4_np.view(np.int32)).to(dev))
        c_3band = wmma_gemm_3band_iu8(
            A_d,
            W_dense_d=w_den_d,
            W_4b_tiles_d=w4_tiles_d,
            W_3b_soa_d=w3_soa_d,
            tp4b_biased_d=tp4_d,
            tp3b_biased_d=tp3_d,
            dmode=dmode,
            mt=2,
        ).cpu().numpy()
        W_full = np.concatenate([W_den_np, dec4_cpu, dec3_cpu], axis=0).astype(np.int32)
        c_full_ref = A_np.astype(np.int32) @ W_full.T
        assert np.array_equal(c_3band, c_full_ref), f"3-Band WMMA mismatch dmode={dmode}"

        # 4. Degenerate 2-band (N_4b=0) and pure-4b (N_3b=0) cases
        c_no4b = wmma_gemm_3band_iu8(
            A_d, W_dense_d=w_den_d, W_3b_soa_d=w3_soa_d, tp3b_biased_d=tp3_d, dmode=dmode, mt=1
        ).cpu().numpy()
        assert np.array_equal(c_no4b, A_np.astype(np.int32) @ np.concatenate([W_den_np, dec3_cpu], axis=0).astype(np.int32).T)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
def test_gpu_encode_fast_determinism_and_sqnr() -> None:
    dev = torch.device("cuda:0")
    cb = train_4d_unit_codebook_256(n_samples=32_000, iters=15, seed=1103)
    scale = float(np.float16(0.035))
    tp_i8 = quantize_codebook_3b_i8(cb, scale=scale, sp=0.85)
    tp_biased = pack_biased_tp_3b_u32(tp_i8)
    grid_lut, axis_lut = build_srd3b_i8_grid_lut(tp_i8, k_grid=2)

    rng = np.random.default_rng(2026)
    X_unit = rng.standard_normal((128, 32)).astype(np.float32)
    X_d = torch.from_numpy(X_unit / scale).to(dev)
    gl_d = torch.from_numpy(grid_lut.view(np.int32)).to(dev)
    al_d = torch.from_numpy(axis_lut).to(dev)
    tp_i8x4_d = torch.from_numpy(np.ascontiguousarray(tp_i8).view(np.int32).reshape(SRD3BI8_CODEBOOK_SIZE)).to(dev)

    pay1, err1 = encode_srd3b_i8_fast(X_d, gl_d, al_d, tp_i8x4_d, dmode=0, preset="balanced")
    pay2, err2 = encode_srd3b_i8_fast(X_d, gl_d, al_d, tp_i8x4_d, dmode=0, preset="balanced")
    assert torch.equal(pay1, pay2) and torch.equal(err1, err2)

    dec = decode_srd3b_i8_numpy(pay1.cpu().numpy(), tp_biased, dmode=0).astype(np.float64) * scale
    mse = sum64(torch.from_numpy((X_unit.astype(np.float64) - dec) ** 2)) / float(X_unit.size)
    sqnr = -10.0 * math.log10(mse)
    assert sqnr >= 16.8, f"Unexpectedly low SRD-3b->i8 SQNR: {sqnr:.2f} dB (mse={mse:.6f})"
