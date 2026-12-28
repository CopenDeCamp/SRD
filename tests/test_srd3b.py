"""Comprehensive unit and GPU tests for SRD-3b (3.000 bpw signed i4 W4A4)."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from srd_quark_plugin import (
    SRD3B_DEFAULT_SCALE,
    SRD3B_DEFAULT_SP,
    SRD3B_ENCODER_PRESETS,
    build_plan_a_n_bands,
    compute_act_whitening,
    decode_srd3b_gpu,
    decode_srd3b_numpy,
    decode_srd3b_reference,
    encode_srd3b_exact,
    forward_srd3b_w4a4_gpu,
    inspect_srd3b_kernel_stats,
    layer_mse,
    load_srd3b_lib,
    mm64,
    pack_i4_activations,
    pack_srd3b_block,
    pack_srd3b_soa_tiles,
    pack_t_nibble_u16,
    quantize_activations_k128_gpu,
    quantize_linear_weight_srd3b,
    quantize_srd3b_codebook,
    sqnr_db,
    train_srd3b_unit_codebook,
    unpack_srd3b_block,
    unpack_t_nibble_u16,
    wmma_gemm_srd3b_fused,
    wmma_gemm_srd3b_i32,
)
from srd_quark_plugin.rotation import apply_hadamard_right_f64


def _cuda_available() -> bool:
    return torch.cuda.is_available()


def test_srd3b_pack_unpack_and_cpu_decode_parity() -> None:
    assert set(SRD3B_ENCODER_PRESETS.keys()) == {"quality", "balanced"}

    rng = np.random.default_rng(101)
    t_u8 = rng.integers(0, 13, size=(256, 4), dtype=np.int32)
    t_u16 = pack_t_nibble_u16(t_u8)
    assert t_u16.dtype == np.uint16 and t_u16.shape == (256,)
    assert np.array_equal(unpack_t_nibble_u16(t_u16), t_u8.astype(np.int8))

    payloads = np.empty((64, 3), dtype=np.uint32)
    for b in range(64):
        u = int(rng.integers(0, 1 << 32, dtype=np.uint64))
        p8 = rng.integers(0, 256, size=8, dtype=np.uint8)
        payloads[b] = pack_srd3b_block(u, p8)
        u2, p8_2 = unpack_srd3b_block(payloads[b])
        assert u2 == u and np.array_equal(p8_2, p8)

    ref = decode_srd3b_reference(payloads, t_u16)
    vec = decode_srd3b_numpy(payloads, t_u16)
    assert np.array_equal(ref, vec)
    assert int(ref.min()) >= -8 and int(ref.max()) <= 7


def test_srd3b_whitening_dead_channel_clamp_and_plan_a() -> None:
    rng = np.random.default_rng(202)
    M, N, K = 256, 128, 128
    W = rng.standard_normal((N, K)).astype(np.float32) * 0.05
    X = rng.standard_normal((M, K)).astype(np.float32)
    X += rng.normal(0.0, 1.5, size=(1, K)).astype(np.float32)
    # Force dead channels on calibration set
    X[:, :8] = 0.0
    X[:, 8:12] = 1e-7

    wh = compute_act_whitening(X, W, hadamard_seed=2026, layer_name="test_layer")
    assert np.all(np.isfinite(wh.mu))
    assert np.all(np.isfinite(wh.su_whitened))
    assert np.all(np.isfinite(wh.d_eff))
    assert np.all(np.isfinite(wh.mean_bias))
    # Dead channels must be clamped so |su_whitened| <= 1 / sqrt(0.05) + FP16 rounding margin
    max_amp = float(np.abs(wh.su_whitened.astype(np.float32)).max())
    assert max_amp <= 4.6, f"Dead-channel amplification not clamped: max={max_amp}"

    # Verify exact mathematical identity: (X - mu) * su_whitened @ (D_eff * W * su_sign)^T + mean_bias == X @ W^T
    # (Wait: su_whitened * d_eff == su_sign, so ((X - mu) / d_eff) @ (W * d_eff)^T + mu @ W^T == X @ W^T)
    X64 = torch.from_numpy(X.astype(np.float64))
    W64 = torch.from_numpy(W.astype(np.float64))
    d64 = torch.from_numpy(wh.d_eff)
    mu64 = torch.from_numpy(wh.mu.astype(np.float64))
    lhs = mm64((X64 - mu64[None, :]) / d64[None, :], (W64 * d64[None, :]).transpose(0, 1).contiguous())
    lhs = lhs + torch.from_numpy(wh.mean_bias.astype(np.float64))[None, :]
    rhs = mm64(X64, W64.transpose(0, 1).contiguous())
    assert float((lhs - rhs).abs().max().item()) < 1e-4

    # Plan A (dense_shards=2): both shards get identical dense_per_shard aligned to had_n=32
    sens = rng.uniform(0.1, 10.0, size=(256,)).astype(np.float64)
    sens[:16] *= 100.0  # Skew top sensitivity exclusively into shard 0
    plan_a = build_plan_a_n_bands(sens, had_n=32, dense_shards=2, dense_top_frac=0.10)
    assert plan_a.dense_shards == 2
    assert plan_a.dense_per_shard == 32
    assert len(plan_a.shard_plans) == 2
    assert plan_a.shard_plans[0].dense_rows == 32
    assert plan_a.shard_plans[1].dense_rows == 32
    # row_perm and inv_row_perm must be exact inverses over all N=256 rows
    assert np.array_equal(plan_a.row_perm[plan_a.inv_row_perm], np.arange(256))


@pytest.mark.skipif(not _cuda_available(), reason="ROCm/CUDA GPU required")
def test_srd3b_gpu_decode_wmma_and_zero_spill() -> None:
    lib = load_srd3b_lib()
    stats = inspect_srd3b_kernel_stats()
    # Verify spill = 0 B for production kernels (i32, per-token, group K=128 MT<=2, encoder, act quant)
    for name, info in stats.items():
        if "srd3b_" not in name:
            continue
        if "wmma_fused_had32_kernelILi4ELb1" in name:
            # MT=4 with group K=128 is documented to spill; production uses MT<=2 for group K=128.
            continue
        assert info["scratch"] == 0, f"Unexpected spill in {name}: {info}"

    rng = np.random.default_rng(303)
    t_u16 = pack_t_nibble_u16(rng.integers(0, 13, size=(256, 4), dtype=np.int32))
    t_u16_d = torch.from_numpy(t_u16.copy()).cuda()

    M, N, K = 64, 128, 256
    K32 = K // 32
    payloads = np.empty((N, K32, 3), dtype=np.uint32)
    for r in range(N):
        for c in range(K32):
            payloads[r, c] = pack_srd3b_block(
                int(rng.integers(0, 1 << 32, dtype=np.uint64)),
                rng.integers(0, 256, size=8, dtype=np.uint8),
            )

    ref_q = decode_srd3b_reference(payloads, t_u16)
    gpu_q = decode_srd3b_gpu(torch.from_numpy(payloads.view(np.int32).copy()).cuda(), t_u16_d, lib=lib).cpu().numpy()
    assert np.array_equal(ref_q, gpu_q)

    W_i8 = ref_q.reshape(N, K)
    A_i8 = rng.integers(-8, 8, size=(M, K), dtype=np.int8)
    A_pack_d = pack_i4_activations(torch.from_numpy(A_i8).cuda())
    W_tiles_d = pack_srd3b_soa_tiles(torch.from_numpy(payloads.view(np.int32).copy()).cuda())
    C_ref = A_i8.astype(np.int32) @ W_i8.astype(np.int32).T

    for nt in (1, 2):
        for mt in (1, 2, 4):
            C_gpu = wmma_gemm_srd3b_i32(A_pack_d, W_tiles_d, t_u16_d, mt=mt, nt=nt, lib=lib).cpu().numpy()
            assert int(np.abs(C_gpu - C_ref).max()) == 0

    # Production fused group K=128 + had_n=32 + sv + mean_bias + row_perm
    K128 = K // 128
    scale_A = rng.uniform(0.05, 0.5, size=(M, K128)).astype(np.float32)
    scale_W = rng.uniform(0.1, 0.6, size=(N,)).astype(np.float32)
    sv = rng.choice([-1.0, 1.0], size=(N,)).astype(np.float32)
    mean_bias = rng.normal(0.0, 0.5, size=(N,)).astype(np.float32)
    row_perm = rng.permutation(N).astype(np.int32)

    acc_ref = np.zeros((M, N), dtype=np.float64)
    for kg in range(K128):
        sub_c = (A_i8[:, kg * 128:(kg + 1) * 128].astype(np.int32) @ W_i8[:, kg * 128:(kg + 1) * 128].astype(np.int32).T).astype(np.float64)
        acc_ref += sub_c * scale_A[:, kg:kg + 1].astype(np.float64)
    y_ref = apply_hadamard_right_f64(torch.from_numpy(acc_ref * scale_W[None, :]), 32).numpy() * sv[None, :] + mean_bias[None, :]
    out_ref = np.empty_like(y_ref)
    out_ref[:, row_perm] = y_ref

    out_gpu = wmma_gemm_srd3b_fused(
        A_pack_d, torch.from_numpy(scale_A).cuda(), W_tiles_d, t_u16_d,
        torch.from_numpy(scale_W).cuda(),
        group_k128=True, had_n32=True,
        sv=torch.from_numpy(sv).cuda(),
        mean_bias=torch.from_numpy(mean_bias).cuda(),
        row_perm=torch.from_numpy(row_perm).cuda(),
        mt=2, lib=lib,
    ).cpu().numpy()
    assert float(np.abs(out_gpu - out_ref).max()) / float(np.abs(out_ref).max()) < 1e-5


@pytest.mark.skipif(not _cuda_available(), reason="ROCm/CUDA GPU required")
def test_srd3b_quantize_act_k128_parity() -> None:
    lib = load_srd3b_lib()
    rng = np.random.default_rng(404)
    M, K = 32, 256
    X = rng.standard_normal((M, K)).astype(np.float32)
    mu = rng.normal(0.0, 0.5, size=(K,)).astype(np.float32)
    su = (rng.choice([-1.0, 1.0], size=(K,)) * rng.uniform(0.5, 2.0, size=(K,))).astype(np.float32)

    A4_d, s4_d, A8_d, s8_d = quantize_activations_k128_gpu(
        torch.from_numpy(X).cuda(),
        mu=torch.from_numpy(mu).cuda(),
        su_whitened=torch.from_numpy(su).cuda(),
        clip_ratio_a4=0.85,
        also_a8=True,
        lib=lib,
    )
    # Reference FP64: (X - mu) * su -> had_k=128 FWHT -> group K=128 A8/A4
    X_rot = apply_hadamard_right_f64(
        torch.from_numpy(((X - mu[None, :]) * su[None, :]).astype(np.float64)), 128
    ).numpy()
    X_rot_g = X_rot.reshape(M, K // 128, 128)
    amax_ref = np.abs(X_rot_g).max(axis=-1)
    s4_ref = np.maximum(amax_ref * 0.85, 1e-8) / 7.0
    s8_ref = np.maximum(amax_ref, 1e-8) / 127.0
    assert np.allclose(s4_d.cpu().numpy(), s4_ref, rtol=1e-5, atol=1e-6)
    assert np.allclose(s8_d.cpu().numpy(), s8_ref, rtol=1e-5, atol=1e-6)
    A8_ref = np.clip(np.rint(X_rot_g / s8_ref[:, :, None]), -127, 127).astype(np.int8).reshape(M, K)
    assert int(np.abs(A8_d.cpu().numpy().astype(np.int32) - A8_ref.astype(np.int32)).max()) <= 1


@pytest.mark.skipif(not _cuda_available(), reason="ROCm/CUDA GPU required")
def test_srd3b_encoder_determinism_weighted_and_e2e_w4a4() -> None:
    lib = load_srd3b_lib()
    cb_unit = train_srd3b_unit_codebook(n_samples=200_000, n_iters=25, seed=1103, device="cuda:0")
    _, t_u16 = quantize_srd3b_codebook(cb_unit, scale=SRD3B_DEFAULT_SCALE, sp=SRD3B_DEFAULT_SP)

    rng = np.random.default_rng(505)
    X_blk = rng.standard_normal((128, 32)).astype(np.float32)

    # 1. 100% determinism (quality & balanced) + SQNR >= 16.5 dB on N(0, 1)
    p1, e1 = encode_srd3b_exact(X_blk, t_u16, scale=SRD3B_DEFAULT_SCALE, preset="quality", lib=lib)
    p2, e2 = encode_srd3b_exact(X_blk, t_u16, scale=SRD3B_DEFAULT_SCALE, preset="quality", lib=lib)
    assert np.array_equal(p1, p2) and np.array_equal(e1, e2)
    q_hat = decode_srd3b_numpy(p1, t_u16).astype(np.float32) * SRD3B_DEFAULT_SCALE
    assert sqnr_db(X_blk, q_hat) >= 16.5

    # 2. Exact weighted optimality: heavily weighting first 16 cols reduces error on first 16 cols
    cw = np.array([10.0] * 16 + [0.1] * 16, dtype=np.float32)
    pw, _ = encode_srd3b_exact(X_blk, t_u16, scale=SRD3B_DEFAULT_SCALE, preset="balanced", col_weights_32=cw, lib=lib)
    qw = decode_srd3b_numpy(pw, t_u16).astype(np.float32) * SRD3B_DEFAULT_SCALE
    err_unw_first = layer_mse(X_blk[:, :16], q_hat[:, :16])
    err_w_first = layer_mse(X_blk[:, :16], qw[:, :16])
    assert err_w_first < err_unw_first

    # 3. End-to-end W4A4 layer quantization + GPU forward with whitening & Plan A (dense_shards=2)
    M_cal, M_ev, N, K = 256, 128, 256, 256
    W = rng.standard_normal((N, K)).astype(np.float32) * (1.0 / np.sqrt(K))
    X_all = rng.standard_normal((M_cal + M_ev, K)).astype(np.float32)
    X_all[:, :4] *= 15.0
    X_all += rng.normal(0.0, 0.8, size=(1, K)).astype(np.float32)
    X_all[:, 4:8] = 0.0
    X_all[M_cal:, 4:8] = rng.normal(0.0, 0.05, size=(M_ev, 4)).astype(np.float32)

    q = quantize_linear_weight_srd3b(
        W, t_u16, X_calib=X_all[:M_cal],
        had_k=128, had_n=32, layer_name="test_w4a4",
        use_whitening=True, dense_shards=2, dense_top_frac=0.06,
        use_ldlq=True, use_intra_block_weight=True,
        device="cuda:0", lib=lib,
    )
    Y_ref = mm64(
        torch.from_numpy(X_all[M_cal:].astype(np.float64)),
        torch.from_numpy(W.astype(np.float64)).transpose(0, 1).contiguous(),
    ).to(dtype=torch.float32)
    Y_gpu = forward_srd3b_w4a4_gpu(torch.from_numpy(X_all[M_cal:]).cuda(), q, t_u16, lib=lib).cpu()
    out_sqnr = sqnr_db(Y_ref, Y_gpu)
    assert out_sqnr > 18.0, f"Expected W4A4 outlier layer OutSQNR > 18.0 dB, got {out_sqnr:.2f} dB"
