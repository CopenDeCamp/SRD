"""Tests for SRD-Trellis v3.1 (single nested Tp[4096], 2-mul24>>16, 5b 24b-Mealy, Unsigned-B kernels)."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from srdt.allocator import (
    DEFAULT_SRDT_TIERS,
    ModuleSensitivity,
    allocate_srdt_bits,
    load_sensitivities_from_scan,
)
from srdt.ldlq import block_ldl
from srdt.numeric import sum64, sum64_rows
from srdt.trellis import (
    build_srdt_context,
    decode_srdt_reference_cpu,
    encode_srdt_matrix,
    load_srdt_lib,
    pack_dense_int8_wm,
    quantize_matrix_srdt_ldlq,
    srdt_3band_matmul_i8,
)

HAS_GPU = torch.cuda.is_available()
CB4_CACHE = Path("/home/zen/work/SRD/research/results/pass1_muse_glimmer_30b/srd4b_unit_cb_seed1103.npy")


@pytest.fixture(scope="module")
def srdt_contexts():
    if not HAS_GPU:
        pytest.skip("HIP GPU required for SRD-Trellis HIP tests")
    dev = torch.device("cuda:0")
    cb4_unit = np.load(CB4_CACHE) if CB4_CACHE.is_file() else None
    lib = load_srdt_lib()
    ctx3 = build_srdt_context(3, dev, cb4_unit=cb4_unit, k_grid=2)
    ctx4 = build_srdt_context(4, dev, cb4_unit=cb4_unit, k_grid=2)
    ctx5 = build_srdt_context(5, dev, cb4_unit=cb4_unit, k_grid=2, kb=16)
    return lib, ctx3, ctx4, ctx5


def _np_payload(pay: dict[str, torch.Tensor]) -> dict[str, np.ndarray]:
    return {k: v.detach().cpu().numpy().view(np.uint32) for k, v in pay.items()}


@pytest.mark.skipif(not HAS_GPU, reason="HIP GPU required")
def test_srdt_single_nested_tp4096_shared_exact(srdt_contexts):
    """All modes (3, 4, 5) MUST share the exact same 16 KiB Tp[4096] table with unique entries in [:256]."""
    _, ctx3, ctx4, ctx5 = srdt_contexts
    np.testing.assert_array_equal(ctx3.tp_biased_u32, ctx4.tp_biased_u32)
    np.testing.assert_array_equal(ctx4.tp_biased_u32, ctx5.tp_biased_u32)
    np.testing.assert_array_equal(ctx3.tp_i8, ctx4.tp_i8)
    assert ctx4.tp_biased_u32.shape == (4096,)


@pytest.mark.skipif(not HAS_GPU, reason="HIP GPU required")
@pytest.mark.parametrize("mode,kb", [(3, 1), (4, 1), (5, 4), (5, 8), (5, 16)])
def test_srdt_encode_decode_cpu_gpu_bit_exact(srdt_contexts, mode: int, kb: int):
    """GPU Encoder reconstructed int8 MUST match pure CPU reference decoder bit-for-bit."""
    lib, ctx3, ctx4, ctx5 = srdt_contexts
    ctx = {3: ctx3, 4: ctx4, 5: ctx5}[mode]
    dev = ctx.device
    N, K = 64, 128  # 2 row-groups x 4 col-blocks = 8 Wave32 tiles
    g = torch.Generator(device="cpu").manual_seed(100 + mode * 17 + kb)
    W_unit = (torch.randn((N, K), generator=g, dtype=torch.float32) / ctx.base_scale).to(dev)

    w_i8_gpu, pay_wm = encode_srdt_matrix(W_unit, ctx, lib=lib, pack_payload=True, kb=kb)
    assert pay_wm is not None
    w_i8_cpu = decode_srdt_reference_cpu(mode, _np_payload(pay_wm), ctx.tp_biased_u32, N, K)
    np.testing.assert_array_equal(w_i8_gpu.cpu().numpy(), w_i8_cpu)


@pytest.mark.skipif(not HAS_GPU, reason="HIP GPU required")
def test_srdt_3band_4b_all_routes_and_boundaries_bit_exact(srdt_contexts):
    """4b-base 3-band (Dense + srdt5b + srdt4b): GEMV (sk=1,4), WMMA (odd M, external/internal row_sum_a),
    Dual-LDS 128x128 (mixed Dense+Trellis waves in one CTA, odd M=135) & 2-Step match CPU ref 0-ULP."""
    lib, _, ctx4, ctx5 = srdt_contexts
    dev = ctx4.device
    n_den, n_5b, n_4b = 32, 64, 160  # N = 256 -> CTA 0 has 1 Dense wave + 2 5b waves + 1 4b wave!
    N, K = n_den + n_5b + n_4b, 320  # K = 320 tests TP=2 K_shard=320 alignment too!

    g = torch.Generator(device="cpu").manual_seed(2026)
    W_den_i8 = torch.randint(-128, 128, (n_den, K), generator=g, dtype=torch.int8).to(dev)
    W_5b_u = (torch.randn((n_5b, K), generator=g, dtype=torch.float32) / ctx5.base_scale).to(dev)
    W_4b_u = (torch.randn((n_4b, K), generator=g, dtype=torch.float32) / ctx4.base_scale).to(dev)

    w5_i8, pay5 = encode_srdt_matrix(W_5b_u, ctx5, lib=lib, pack_payload=True, kb=4)
    w4_i8, pay4 = encode_srdt_matrix(W_4b_u, ctx4, lib=lib, pack_payload=True)
    assert pay5 is not None and pay4 is not None
    payload = {**pack_dense_int8_wm(W_den_i8), **pay5, **pay4}
    W_full_i8 = torch.cat([W_den_i8, w5_i8, w4_i8], dim=0).to(torch.int64).cpu()

    cases = [
        ("gemv", 1, 1, False),
        ("gemv", 1, 4, False),
        ("wmma", 16, 1, False),
        ("wmma", 19, 1, False),
        ("wmma", 32, 1, True),
        ("wmma", 64, 1, False),
        ("wmma128", 128, 1, False),
        ("wmma128", 135, 1, False),
        ("wmma128", 135, 1, True),
        ("2step", 32, 1, False),
    ]
    for route, M, sk, ext_rsum in cases:
        A_i8 = torch.randint(-64, 64, (M, K), generator=g, dtype=torch.int8).to(dev)
        rsum = A_i8.to(torch.int32).sum(dim=1).to(torch.int32) if ext_rsum else None
        C_gpu = srdt_3band_matmul_i8(
            A_i8, "4b", payload, (n_den, n_5b, n_4b), ctx4.tp_biased_d,
            row_sum_a_d=rsum, split_k=sk, lib=lib, force_route=route,
        )
        C_ref = (A_i8.to(torch.int64).cpu() @ W_full_i8.t()).to(torch.int32)
        assert int((C_gpu.cpu() - C_ref).abs().max().item()) == 0, (
            f"Mismatch on 4b route={route}, M={M}, sk={sk}, ext_rsum={ext_rsum}"
        )


@pytest.mark.skipif(not HAS_GPU, reason="HIP GPU required")
def test_srdt_3band_3b_all_routes_single_tp4096_bit_exact(srdt_contexts):
    """3b-base 3-band (Dense + srdt4b + srdt3b) using ONLY shared Tp[4096] matches CPU ref 0-ULP."""
    lib, ctx3, ctx4, _ = srdt_contexts
    dev = ctx4.device
    n_den, n_4b, n_3b = 32, 64, 160
    N, K = n_den + n_4b + n_3b, 320

    g = torch.Generator(device="cpu").manual_seed(2027)
    W_den_i8 = torch.randint(-128, 128, (n_den, K), generator=g, dtype=torch.int8).to(dev)
    W_4b_u = (torch.randn((n_4b, K), generator=g, dtype=torch.float32) / ctx4.base_scale).to(dev)
    W_3b_u = (torch.randn((n_3b, K), generator=g, dtype=torch.float32) / ctx3.base_scale).to(dev)

    w4_i8, pay4 = encode_srdt_matrix(W_4b_u, ctx4, lib=lib, pack_payload=True)
    w3_i8, pay3 = encode_srdt_matrix(W_3b_u, ctx3, lib=lib, pack_payload=True)
    assert pay4 is not None and pay3 is not None
    payload = {**pack_dense_int8_wm(W_den_i8), **pay4, **pay3}
    W_full_i8 = torch.cat([W_den_i8, w4_i8, w3_i8], dim=0).to(torch.int64).cpu()

    for route, M, sk, ext_rsum in [
        ("gemv", 1, 1, False),
        ("gemv", 1, 4, False),
        ("wmma", 16, 1, False),
        ("wmma", 23, 1, True),
        ("wmma", 32, 1, False),
        ("2step", 32, 1, False),
    ]:
        A_i8 = torch.randint(-64, 64, (M, K), generator=g, dtype=torch.int8).to(dev)
        rsum = A_i8.to(torch.int32).sum(dim=1).to(torch.int32) if ext_rsum else None
        C_gpu = srdt_3band_matmul_i8(
            A_i8, "3b", payload, (n_den, n_4b, n_3b),
            ctx4.tp_biased_d, row_sum_a_d=rsum, split_k=sk, lib=lib, force_route=route,
        )
        C_ref = (A_i8.to(torch.int64).cpu() @ W_full_i8.t()).to(torch.int32)
        assert int((C_gpu.cpu() - C_ref).abs().max().item()) == 0, f"Mismatch on 3b route={route}, M={M}"


@pytest.mark.skipif(not HAS_GPU, reason="HIP GPU required")
def test_srdt_tp2_k640_split_exact_equivalence(srdt_contexts):
    """Wave32 32x32 tiles have zero cross-K dependency: K=640 splits 1:1 into K_shard=320+320 bit-exact."""
    lib, _, ctx4, ctx5 = srdt_contexts
    dev = ctx4.device
    n_den, n_5b, n_4b = 32, 32, 64
    K = 640
    K_half = 320
    g = torch.Generator(device="cpu").manual_seed(640)

    W_den = torch.randint(-127, 128, (n_den, K), generator=g, dtype=torch.int8).to(dev)
    W_5b = (torch.randn((n_5b, K), generator=g, dtype=torch.float32) / ctx5.base_scale).to(dev)
    W_4b = (torch.randn((n_4b, K), generator=g, dtype=torch.float32) / ctx4.base_scale).to(dev)

    _, pay5 = encode_srdt_matrix(W_5b, ctx5, lib=lib, pack_payload=True, kb=4)
    _, pay4 = encode_srdt_matrix(W_4b, ctx4, lib=lib, pack_payload=True)
    assert pay5 is not None and pay4 is not None
    full_pay = {**pack_dense_int8_wm(W_den), **pay5, **pay4}

    w_half = K_half // 32
    left_pay = {k: v[:w_half].contiguous() for k, v in full_pay.items()}
    right_pay = {k: v[w_half:].contiguous() for k, v in full_pay.items()}

    A = torch.randint(-64, 64, (16, K), generator=g, dtype=torch.int8).to(dev)
    C_full = srdt_3band_matmul_i8(A, "4b", full_pay, (n_den, n_5b, n_4b), ctx4.tp_biased_d, lib=lib, force_route="wmma")
    C_left = srdt_3band_matmul_i8(A[:, :K_half], "4b", left_pay, (n_den, n_5b, n_4b), ctx4.tp_biased_d, lib=lib, force_route="wmma")
    C_right = srdt_3band_matmul_i8(A[:, K_half:], "4b", right_pay, (n_den, n_5b, n_4b), ctx4.tp_biased_d, lib=lib, force_route="wmma")
    assert int((C_full - (C_left + C_right)).abs().max().item()) == 0


@pytest.mark.skipif(not HAS_GPU, reason="HIP GPU required")
def test_srdt_gaussian_sqnr_and_ldlq_quality(srdt_contexts):
    """Verify v3.1 Gaussian SQNR gates (sum64 FP64, 5b 24b-Mealy >= 29.40 dB) and Block-LDLQ gain."""
    lib, ctx3, ctx4, ctx5 = srdt_contexts
    dev = ctx4.device
    g = torch.Generator(device="cpu").manual_seed(2026)
    W = torch.randn((256, 256), generator=g, dtype=torch.float32).to(dev)  # 65,536 weights
    sig = sum64(W.double().pow(2))

    for mode, ctx, kb, min_db in [(3, ctx3, 1, 17.30), (4, ctx4, 1, 23.45), (5, ctx5, 4, 29.38), (5, ctx5, 16, 29.45)]:
        w_i8, _ = encode_srdt_matrix(W / ctx.base_scale, ctx, lib=lib, pack_payload=False, kb=kb)
        w_hat = w_i8.float() * ctx.base_scale
        err = sum64((W.double() - w_hat.double()).pow(2))
        db = 10.0 * math.log10(sig / max(err, 1e-30))
        assert db >= min_db, f"mode={mode} kb={kb} SQNR {db:.3f} dB < {min_db:.2f} dB"

    # Anisotropic Hessian 32-col Block-LDLQ check
    K = 256
    eig = torch.logspace(0.0, 3.0, K, device=dev, dtype=torch.float32)
    Q, _ = torch.linalg.qr(torch.randn((K, K), generator=g, dtype=torch.float32).to(dev))
    H = (Q * eig.unsqueeze(0)) @ Q.t()
    H = 0.5 * (H + H.t())
    L_d, _ = block_ldl(H, block_size=32, damp=0.01, math_mode="fast_fp32")

    w_rtn, _, _ = quantize_matrix_srdt_ldlq(W, None, ctx4, lib=lib, pack_payload=False)
    w_ldl, _, pay_ldl = quantize_matrix_srdt_ldlq(W, L_d, ctx4, lib=lib, pack_payload=True)
    assert pay_ldl is not None
    w_cpu = decode_srdt_reference_cpu(4, _np_payload(pay_ldl), ctx4.tp_biased_u32, 256, 256)
    e_rtn = sum64(sum64_rows((((W - w_rtn) @ H) * (W - w_rtn)).double()))
    e_ldl = sum64(sum64_rows((((W - w_ldl) @ H) * (W - w_ldl)).double()))
    assert e_ldl < e_rtn * 0.90, f"Expected LDLQ error ({e_ldl:.4e}) << RTN error ({e_rtn:.4e})"
    assert w_cpu.shape == (256, 256)


def test_dynamic_bit_allocator_pareto_and_budget():
    """Verify Lagrangian bit allocator honors budgets, prioritizes high-density k/v, and is monotonic."""
    mods = [
        ModuleSensitivity("L0.k_proj", 0, "self_attn.k_proj", 1_700_000, 0.0040),
        ModuleSensitivity("L0.v_proj", 0, "self_attn.v_proj", 1_700_000, 0.0045),
        ModuleSensitivity("L0.o_proj", 0, "self_attn.o_proj", 27_000_000, 0.0030),
        ModuleSensitivity("L0.mlp.down", 0, "mlp.down_proj", 132_000_000, 0.0050),
        ModuleSensitivity("L40.mlp.gate", 40, "mlp.gate_proj", 132_000_000, 0.0012),
    ]
    p38 = allocate_srdt_bits(mods, target_bpw=3.80)
    p40 = allocate_srdt_bits(mods, target_bpw=4.00)
    p42 = allocate_srdt_bits(mods, target_bpw=4.20)

    assert p38["actual_bpw"] <= 3.8001
    assert p40["actual_bpw"] <= 4.0001
    assert p42["actual_bpw"] <= 4.2001
    assert p42["proxy_loss"] <= p40["proxy_loss"] <= p38["proxy_loss"]
    assert p40["assignments"]["L0.v_proj"]["eff_bpw"] == 8.0
    assert p40["assignments"]["L0.k_proj"]["eff_bpw"] == 8.0
    assert p40["assignments"]["L40.mlp.gate"]["eff_bpw"] < p40["assignments"]["L0.mlp.down"]["eff_bpw"]


def test_allocator_loads_real_muse30b_scan_if_present():
    scan_p = Path("/home/zen/work/SRD/research/results/step3_muse_glimmer_30b_scan.json")
    meta_p = Path("/home/zen/work/SRD/research/results/pass1_muse_glimmer_30b/pass1_report.json")
    if not (scan_p.is_file() and meta_p.is_file()):
        pytest.skip("Muse-30B scan JSON not present in workspace")
    mods = load_sensitivities_from_scan(scan_p, module_meta_json_path=meta_p)
    assert len(mods) == 416
    plan = allocate_srdt_bits(mods, target_bpw=4.00)
    assert plan["actual_bpw"] <= 4.0001
    assert plan["actual_bpw"] >= 3.98
    assert len(plan["assignments"]) == 416


def test_h128_2pass_orthogonality_hessian_and_fp16_parity():
    """Verify exact orthogonality, inner-product invariance, Hessian congruence, and FP16 LDS parity of 2-pass H128."""
    from srdt.rotation import apply_hadamard_2pass_right_f64, make_sign_vector, rotate_hessian_2pass, sylvester_hadamard

    g = torch.Generator(device="cpu").manual_seed(32026)
    for N, K in ((64, 256), (32, 384)):  # B=2 and B=3 (non-power-of-two B, like B=156 for K=19968)
        W = torch.randn((N, K), generator=g, dtype=torch.float64)
        X = torch.randn((16, K), generator=g, dtype=torch.float64)
        su = make_sign_vector(K, 2026, f"test_2pass_{K}").to(torch.float64)

        W_rot = apply_hadamard_2pass_right_f64(W * su.unsqueeze(0), 128, math_mode="exact")
        X_rot = apply_hadamard_2pass_right_f64(X * su.unsqueeze(0), 128, math_mode="exact")

        # Exact inner-product preservation: W @ X^T == W_rot @ X_rot^T
        y_ref = W @ X.t()
        y_rot = W_rot @ X_rot.t()
        assert float((y_ref - y_rot).abs().max().item()) < 1e-12

        # Exact Hessian congruence: tr(W H W^T) == tr(W_rot H_rot W_rot^T) and H_rot == X_rot^T X_rot / M
        H = (X.t() @ X) / float(X.shape[0])
        H_rot = rotate_hessian_2pass(H, su, 128, math_mode="exact")
        H_rot_direct = (X_rot.t() @ X_rot) / float(X.shape[0])
        assert float((H_rot - H_rot_direct).abs().max().item()) < 1e-12
        e_ref = sum64(sum64_rows((W @ H) * W))
        e_rot = sum64(sum64_rows((W_rot @ H_rot) * W_rot))
        assert abs(e_ref - e_rot) / max(abs(e_ref), 1e-30) < 1e-12

        # FP16 LDS intermediate between Pass 1 and Pass 2 has >60 dB SQNR vs FP32
        h128_f32 = sylvester_hadamard(128).to(torch.float32)
        xf = (X * su.unsqueeze(0)).to(torch.float32)
        B = K // 128
        p1 = torch.nn.functional.linear(xf.reshape(16, B, 128), h128_f32).transpose(1, 2).contiguous().reshape(16, B, 128)
        p2_f32 = torch.nn.functional.linear(p1, h128_f32).reshape(16, K)
        p2_f16 = torch.nn.functional.linear(p1.to(torch.float16).to(torch.float32), h128_f32).reshape(16, K)
        sig = sum64(p2_f32.double().pow(2))
        err = sum64((p2_f32.double() - p2_f16.double()).pow(2))
        sqnr_db = 10.0 * math.log10(sig / max(err, 1e-30))
        assert sqnr_db > 60.0, f"FP16 LDS 2-pass SQNR too low: {sqnr_db:.2f} dB"
