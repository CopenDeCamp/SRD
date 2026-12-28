"""Tests for GPU-accelerated ordered FP64 GEMM, LDLQ, Hessian refit, and shared-input caching."""
from __future__ import annotations

import math
from unittest import mock

import numpy as np
import torch
import torch.nn as nn

from srd_quark_plugin import (
    ActivationCapture,
    BandSpec,
    SRDConfig,
    SRDProcessor,
    block_ldl,
    build_input_hessian,
    compute_rotation_scales,
    hessian_weighted_error,
    make_sign_vector,
    mm64,
    ordered_gemm_cpu,
    ordered_gemm_hip,
    ordered_sum_hip,
    pack_biased_tp_u32,
    quantize_blocks_ldlq,
    quantize_codebook,
    quantize_linear_weight,
    refit_scales_hessian,
    rotate_hessian,
    rotate_weight,
    sum64_rows,
    unrotate_weight,
)
from srd_quark_plugin.codec import CODEBOOK_SIZE, PRESETS, load_srd_lib
from srd_quark_plugin.scaling import expand_scales_to_blocks


def _cuda_available() -> bool:
    return torch.cuda.is_available()


def _make_quick_tp_i8(seed: int = 2026) -> np.ndarray:
    rng = np.random.default_rng(seed)
    c = rng.standard_normal((CODEBOOK_SIZE, 4)).astype(np.float32) * 0.5
    return quantize_codebook(c, float(PRESETS["raw0"]["scale_fp16"]), float(PRESETS["raw0"]["sp"]))


def _make_spd_hessian(K: int, *, seed: int = 7) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    u = torch.randn((K // 2, K), generator=g, dtype=torch.float64) * (1.0 / math.sqrt(K))
    return mm64(u.T.contiguous(), u) + 0.05 * torch.eye(K, dtype=torch.float64)


def test_ordered_gemm_hip_bit_exact_and_strided() -> None:
    if not _cuda_available():
        return
    dev = torch.device("cuda:0")
    assert ordered_gemm_hip.is_available(dev), f"ordered_gemm_hip unavailable: {ordered_gemm_hip.status()}"
    assert ordered_sum_hip.is_available(dev), f"ordered_sum_hip unavailable: {ordered_sum_hip.status()}"

    g = torch.Generator().manual_seed(123)
    # Cover general (64x64), skinny-N (64x32), skinny-M (32x64), and non-multiple edge shapes.
    shapes = [
        (1, 1, 1),
        (7, 13, 5),
        (17, 65, 31),
        (32, 97, 32),
        (33, 64, 33),
        (65, 19, 65),
        (129, 257, 32),
        (19, 131, 129),
        (160, 256, 160),
    ]
    for M, K, N in shapes:
        A = torch.randn((M, K), generator=g, dtype=torch.float64) * 5.0
        B = torch.randn((K, N), generator=g, dtype=torch.float64) * 5.0
        # Inject adversarial cancellation values to prove strict ascending k order (no reassociation, no FMA).
        if K >= 6:
            A[0, :6] = torch.tensor([1e16, 1.0, -1e16, 0.5, 1e-8, 0.25], dtype=torch.float64)
            B[:6, 0] = torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=torch.float64)
        c_cpu = ordered_gemm_cpu.mm64_ordered(A, B)
        c_hip = ordered_gemm_hip.mm64_ordered(A.to(dev), B.to(dev), sync=True).cpu()
        assert torch.equal(c_cpu, c_hip), f"0-ULP mismatch at {(M, K, N)}"
        # Also verify numeric.mm64 dispatches cleanly to GPU ordered GEMM and stays on GPU.
        c_num = mm64(A.to(dev), B.to(dev))
        assert c_num.device == dev
        assert torch.equal(c_cpu, c_num.cpu()), f"numeric.mm64 GPU mismatch at {(M, K, N)}"

    # Zero-copy strided row-major views and strided out= slice.
    A_big = torch.randn((140, 260), generator=g, dtype=torch.float64)
    B_big = torch.randn((260, 110), generator=g, dtype=torch.float64)
    A_sub = A_big[9:136, 17:241]
    B_sub = B_big[17:241, 13:45]
    c_ref = ordered_gemm_cpu.mm64_ordered(A_sub, B_sub)
    out_big = torch.full((180, 90), -999.0, dtype=torch.float64, device=dev)
    out_sub = out_big[11:138, 7:39]
    ordered_gemm_hip.mm64_ordered(
        A_big.to(dev)[9:136, 17:241], B_big.to(dev)[17:241, 13:45], out=out_sub, sync=True
    )
    assert torch.equal(c_ref, out_sub.cpu())
    # Verify elements outside out_sub were untouched.
    assert float(out_big[0, 0].item()) == -999.0
    assert float(out_big[11, 6].item()) == -999.0

    # Verify numeric.sum64_rows dispatches to GPU ordered_sum_hip with 0-ULP match.
    X = torch.randn((256, 137), generator=g, dtype=torch.float64)
    X[0, :4] = torch.tensor([1e16, 1.0, -1e16, 1.0], dtype=torch.float64)
    r_cpu = sum64_rows(X)
    r_gpu = sum64_rows(X.to(dev))
    assert r_gpu.device == dev
    assert torch.equal(r_cpu, r_gpu.cpu())


def test_gpu_hessian_rotation_block_ldl_refit_bit_exact() -> None:
    if not _cuda_available():
        return
    dev = torch.device("cuda:0")
    g = torch.Generator().manual_seed(404)
    N, K, T = 128, 256, 300
    X = torch.randn((T, K), generator=g, dtype=torch.float32)
    W = torch.randn((N, K), generator=g, dtype=torch.float32) * (1.0 / math.sqrt(K))

    # 1. build_input_hessian: 0-ULP bit-exact CPU vs GPU.
    H_cpu = build_input_hessian(X, chunk_size=128, damp=0.01, device="cpu")
    H_gpu = build_input_hessian(X, chunk_size=128, damp=0.01, device=dev)
    assert H_gpu.device.type == "cpu"
    assert torch.equal(H_cpu, H_gpu)

    # 2. rotate_weight / unrotate_weight / rotate_hessian: 0-ULP bit-exact CPU vs GPU.
    sign_u = make_sign_vector(K, 2026, "gpu_test:su")
    sign_v = make_sign_vector(N, 2026, "gpu_test:sv")
    su_cpu, sv_cpu = compute_rotation_scales(W, sign_u, sign_v, 128, 64, device="cpu")
    su_gpu, sv_gpu = compute_rotation_scales(W, sign_u, sign_v, 128, 64, device=dev)
    assert su_cpu is not None and su_gpu is not None and torch.equal(su_cpu, su_gpu)
    assert sv_cpu is not None and sv_gpu is not None and torch.equal(sv_cpu, sv_gpu)

    W_rot_cpu = rotate_weight(W, su_cpu, sv_cpu, 128, 64, device="cpu")
    W_rot_gpu = rotate_weight(W, su_gpu, sv_gpu, 128, 64, device=dev)
    assert torch.equal(W_rot_cpu, W_rot_gpu)

    W_unrot_cpu = unrotate_weight(W_rot_cpu, su_cpu, sv_cpu, 128, 64, device="cpu")
    W_unrot_gpu = unrotate_weight(W_rot_gpu, su_gpu, sv_gpu, 128, 64, device=dev)
    assert torch.equal(W_unrot_cpu, W_unrot_gpu)

    H_rot_cpu = rotate_hessian(H_cpu, su_cpu, 128, device="cpu")
    H_rot_gpu = rotate_hessian(H_cpu, su_gpu, 128, device=dev)
    assert torch.equal(H_rot_cpu, H_rot_gpu)

    # 3. block_ldl (default gpu_cholesky=False): 0-ULP bit-exact CPU vs GPU L_conv.
    L_cpu, Hw_cpu = block_ldl(H_rot_cpu, block_size=32, damp=0.01, device="cpu", gpu_cholesky=False)
    L_gpu_exact, Hw_gpu_exact = block_ldl(
        H_rot_cpu, block_size=32, damp=0.01, device=dev, gpu_cholesky=False
    )
    assert torch.equal(L_cpu, L_gpu_exact)
    assert torch.equal(Hw_cpu, Hw_gpu_exact)

    # 4. block_ldl (opt-in gpu_cholesky=True): empirical ~1e-16/1-ULP parity & valid L D L^T.
    L_gpu_fast, Hw_gpu_fast = block_ldl(
        H_rot_cpu, block_size=32, damp=0.01, device=dev, gpu_cholesky=True
    )
    assert float((L_cpu - L_gpu_fast).abs().max().item()) < 1e-11
    L_inv = torch.linalg.inv(L_gpu_fast)
    D = mm64(mm64(L_inv, Hw_gpu_fast), L_inv.T.contiguous())
    H_rec = mm64(mm64(L_gpu_fast, D), L_gpu_fast.T.contiguous())
    assert float((H_rec - Hw_gpu_fast).abs().max().item()) < 1e-11

    # 5. hessian_weighted_error & refit_scales_hessian: 0-ULP bit-exact across all scale modes.
    q_i8 = torch.randint(-64, 64, (N, K), generator=g, dtype=torch.int8)
    w_hat = q_i8.to(torch.float32) * 0.01
    err_cpu = hessian_weighted_error(W_rot_cpu, w_hat, Hw_cpu, device="cpu")
    err_gpu = hessian_weighted_error(W_rot_cpu, w_hat, Hw_cpu, device=dev)
    assert err_cpu == err_gpu

    for mode, init_shape in (("per_channel", (N,)), ("fixed", (1,)), ("per_128", (N, K // 128))):
        s_init = torch.full(init_shape, 0.01, dtype=torch.float16)
        s_cpu = refit_scales_hessian(
            W_rot_cpu,
            q_i8,
            s_init,
            Hw_cpu,
            scale_mode=mode,
            group_size=128,
            scale_dtype="fp16",
            device="cpu",
        )
        s_gpu = refit_scales_hessian(
            W_rot_cpu,
            q_i8,
            s_init,
            Hw_cpu,
            scale_mode=mode,
            group_size=128,
            scale_dtype="fp16",
            device=dev,
        )
        assert torch.equal(s_cpu, s_gpu), f"refit_scales_hessian mismatch for mode={mode}"


def test_gpu_ldlq_sweep_bit_exact_to_cpu() -> None:
    if not _cuda_available():
        return
    dev = torch.device("cuda:0")
    tp_i8 = _make_quick_tp_i8(seed=777)
    tp_biased_u32 = pack_biased_tp_u32(tp_i8)
    tp_biased_d = torch.from_numpy(tp_biased_u32.view(np.int32)).to(dev).contiguous()
    lib = load_srd_lib()

    g = torch.Generator().manual_seed(909)
    N, K = 160, 256
    W = torch.randn((N, K), generator=g, dtype=torch.float32) * (1.0 / math.sqrt(K))
    H = _make_spd_hessian(K, seed=909)
    L, _ = block_ldl(H, block_size=32, damp=0.01, device="cpu", gpu_cholesky=False)

    cfg = SRDConfig(preset="fast", use_ldlq=True, ldlq_block_size=32, device="cuda:0")
    # Include both Dense INT8 band and two SRD bands to exercise every branch in quantize_blocks_ldlq.
    bands = (
        BandSpec(0, 32, preset="dense_int8", scale_mode="per_channel", is_dense_int8=True),
        BandSpec(32, 96, preset="balanced", scale_mode="per_channel", is_dense_int8=False),
        BandSpec(96, 160, preset="fast", scale_mode="per_channel", is_dense_int8=False),
    )
    dense_scales = torch.full((32,), 0.01, dtype=torch.float16)
    s1 = expand_scales_to_blocks(torch.full((64,), 0.02, dtype=torch.float16), 64, K, "per_channel", 128).reshape(64, K // 32)
    s2 = expand_scales_to_blocks(torch.full((64,), 0.02, dtype=torch.float16), 64, K, "per_channel", 128).reshape(64, K // 32)
    band_scales = (None, s1, s2)

    pay_gpu, q_gpu, dq_gpu, wh_gpu = quantize_blocks_ldlq(
        W,
        L,
        tp_i8,
        cfg,
        bands=bands,
        band_block_scales=band_scales,
        dense_scales=dense_scales,
        tp_biased_d=tp_biased_d,
        lib=lib,
        device=dev,
    )

    # Force CPU LDLQ sweep path by masking ordered_gemm_hip.is_available -> False.
    with mock.patch("srd_quark_plugin.ordered_gemm_hip.is_available", return_value=False):
        pay_cpu, q_cpu, dq_cpu, wh_cpu = quantize_blocks_ldlq(
            W,
            L,
            tp_i8,
            cfg,
            bands=bands,
            band_block_scales=band_scales,
            dense_scales=dense_scales,
            tp_biased_d=tp_biased_d,
            lib=lib,
            device=dev,
        )

    assert np.array_equal(pay_gpu, pay_cpu)
    assert torch.equal(q_gpu, q_cpu)
    assert dq_gpu is not None and dq_cpu is not None and np.array_equal(dq_gpu, dq_cpu)
    assert torch.equal(wh_gpu, wh_cpu)


class _SiblingBlock(nn.Module):
    """Toy Transformer-style block where (q, k, v) and (gate, up) share identical inputs."""

    def __init__(self, hidden: int = 128, inter: int = 128) -> None:
        super().__init__()
        self.q_proj = nn.Linear(hidden, hidden, bias=False)
        self.k_proj = nn.Linear(hidden, hidden, bias=False)
        self.v_proj = nn.Linear(hidden, hidden, bias=False)
        self.gate_proj = nn.Linear(hidden, inter, bias=False)
        self.up_proj = nn.Linear(hidden, inter, bias=False)
        self.down_proj = nn.Linear(inter, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn = self.q_proj(x) + self.k_proj(x) + self.v_proj(x)
        h = torch.nn.functional.silu(attn)
        mlp = torch.nn.functional.silu(self.gate_proj(h)) * self.up_proj(h)
        return self.down_proj(mlp)


def test_shared_input_hessian_dedup_and_ldl_cache() -> None:
    if not _cuda_available():
        return
    dev = torch.device("cuda:0")
    torch.manual_seed(2026)
    model = _SiblingBlock(hidden=128, inter=128).to(dev).eval()
    batches = [torch.randn((2, 16, 128), device=dev) for _ in range(3)]
    names = ["q_proj", "k_proj", "v_proj", "gate_proj", "up_proj", "down_proj"]

    # 1. ActivationCapture sibling dedup vs no-dedup: hits > 0 and 0-ULP bit-identical Grams.
    cap_dedup = ActivationCapture(names, max_rows=64, capture_gram=True, gram_dedup_window=4).attach(model)
    cap_plain = ActivationCapture(names, max_rows=64, capture_gram=True, gram_dedup_window=0).attach(model)
    try:
        with torch.no_grad():
            for b in batches:
                model(b)
                cap_dedup.clear_step_cache()
                cap_plain.clear_step_cache()
    finally:
        cap_dedup.close()
        cap_plain.close()

    # Per batch: q_proj misses, k_proj & v_proj hit (+2); gate_proj misses, up_proj hits (+1); down_proj misses.
    # Across 3 batches -> 9 hits, 9 misses.
    assert cap_dedup.gram_cache_hits == 9, f"Expected 9 sibling gram hits, got {cap_dedup.gram_cache_hits}"
    assert cap_dedup.gram_cache_misses == 9, f"Expected 9 gram misses, got {cap_dedup.gram_cache_misses}"

    res_dedup = cap_dedup.result(documents=["b0", "b1", "b2"], tokens=96)
    res_plain = cap_plain.result(documents=["b0", "b1", "b2"], tokens=96)
    assert res_dedup.hash() == res_plain.hash()
    h_dedup = res_dedup.to_hessians()
    h_plain = res_plain.to_hessians()
    for n in names:
        assert torch.equal(h_dedup[n], h_plain[n])
    assert torch.equal(h_dedup["q_proj"], h_dedup["k_proj"])
    assert torch.equal(h_dedup["gate_proj"], h_dedup["up_proj"])

    # 2. SRDProcessor._collect_live_calibration aliases identical sibling Hessians & matches CPU bit-exactly.
    cfg_live = SRDConfig(
        preset="fast",
        use_hadamard=False,
        use_ldlq=True,
        scale_refit=True,
        calib_batches=3,
        max_calib_tokens=1024,
        device="cuda:0",
    )
    proc = SRDProcessor(model, cfg_live, calib_data=batches)
    targets = proc._select_target_linears()
    rms_live, h_live, _ = proc._collect_live_calibration(targets, collect_hessian=True, collect_sample=False)
    assert h_live["q_proj"] is h_live["k_proj"]
    assert h_live["q_proj"] is h_live["v_proj"]
    assert h_live["gate_proj"] is h_live["up_proj"]
    assert h_live["q_proj"] is not h_live["gate_proj"]
    for n in names:
        assert torch.equal(h_live[n], h_dedup[n])
        assert rms_live[n].shape == (128,)

    # 3. ldl_cache & precomputed_ldl bit-exactness with quantize_linear_weight.
    tp_i8 = _make_quick_tp_i8(seed=314)
    ldl_cache: dict = {}
    q_gate_cached = quantize_linear_weight(
        model.gate_proj.weight,
        tp_i8,
        cfg_live,
        hessian=h_live["gate_proj"],
        layer_name="gate_proj",
        ldl_cache=ldl_cache,
    )
    assert len(ldl_cache) == 1
    # up_proj shares the exact same H_I tensor (and use_hadamard=False, use_s_in=False) -> cache hit!
    with mock.patch("srd_quark_plugin.scaling.block_ldl", side_effect=AssertionError("expected ldl_cache hit")):
        q_up_cached = quantize_linear_weight(
            model.up_proj.weight,
            tp_i8,
            cfg_live,
            hessian=h_live["up_proj"],
            layer_name="up_proj",
            ldl_cache=ldl_cache,
        )
    q_up_fresh = quantize_linear_weight(
        model.up_proj.weight,
        tp_i8,
        cfg_live,
        hessian=h_live["up_proj"],
        layer_name="up_proj",
    )
    assert np.array_equal(q_up_cached.payloads, q_up_fresh.payloads)
    assert np.array_equal(q_up_cached.scales, q_up_fresh.scales)
    assert torch.equal(q_up_cached.w_hat, q_up_fresh.w_hat)

    # Also test explicit precomputed_ldl path.
    pre_ldl = block_ldl(h_live["gate_proj"], block_size=32, damp=cfg_live.ldlq_damp, device=dev)
    q_gate_pre = quantize_linear_weight(
        model.gate_proj.weight,
        tp_i8,
        cfg_live,
        precomputed_ldl=pre_ldl,
        layer_name="gate_proj",
    )
    assert np.array_equal(q_gate_pre.payloads, q_gate_cached.payloads)
    assert np.array_equal(q_gate_pre.scales, q_gate_cached.scales)
    assert torch.equal(q_gate_pre.w_hat, q_gate_cached.w_hat)

    # 4. End-to-end opt-in ldlq_gpu_cholesky=True parity check vs default False.
    cfg_fast_chol = SRDConfig(
        preset="fast",
        use_hadamard=True,
        hadamard_k=128,
        hadamard_n=128,
        use_ldlq=True,
        ldlq_gpu_cholesky=True,
        scale_refit=True,
        device="cuda:0",
    )
    cfg_ref_chol = SRDConfig(
        preset="fast",
        use_hadamard=True,
        hadamard_k=128,
        hadamard_n=128,
        use_ldlq=True,
        ldlq_gpu_cholesky=False,
        scale_refit=True,
        device="cuda:0",
    )
    q_fast = quantize_linear_weight(
        model.gate_proj.weight, tp_i8, cfg_fast_chol, hessian=h_live["gate_proj"], layer_name="gate_proj"
    )
    q_ref = quantize_linear_weight(
        model.gate_proj.weight, tp_i8, cfg_ref_chol, hessian=h_live["gate_proj"], layer_name="gate_proj"
    )
    assert abs(q_fast.sqnr_db - q_ref.sqnr_db) < 0.05


def test_fast_math_mode_config_and_math_equivalence() -> None:
    """Verify opt-in fast_fp64 / fast_fp32 modes match exact reference mathematically."""
    import pytest

    # Default math_mode must remain strict bit-exact.
    assert SRDConfig().math_mode == "exact"
    with pytest.raises(ValueError, match="math_mode"):
        SRDConfig(math_mode="invalid_mode")

    dev = torch.device("cuda:0") if _cuda_available() else torch.device("cpu")
    g = torch.Generator().manual_seed(2027)
    N, K, T = 128, 256, 320
    X = torch.randn((T, K), generator=g, dtype=torch.float32)
    # Inject realistic channel outliers so conditioning is non-trivial.
    X[:, [3, 19, 127]] *= 25.0
    W = torch.randn((N, K), generator=g, dtype=torch.float32) * (1.0 / math.sqrt(K))
    sign_u = make_sign_vector(K, 2027, "fast_test:su")
    sign_v = make_sign_vector(N, 2027, "fast_test:sv")

    H_ex = build_input_hessian(X, chunk_size=128, damp=0.01, device=dev, math_mode="exact")
    su_ex, sv_ex = compute_rotation_scales(W, sign_u, sign_v, 128, 64, device=dev, math_mode="exact")
    Wr_ex = rotate_weight(W, su_ex, sv_ex, 128, 64, device=dev, math_mode="exact")
    Wu_ex = unrotate_weight(Wr_ex, su_ex, sv_ex, 128, 64, device=dev, math_mode="exact")
    Hr_ex = rotate_hessian(H_ex, su_ex, 128, device=dev, math_mode="exact")
    L_ex, Hw_ex = block_ldl(Hr_ex, block_size=32, damp=0.01, device=dev, math_mode="exact")

    q_i8 = torch.randint(-64, 64, (N, K), generator=g, dtype=torch.int8)
    s_init = torch.full((N,), 0.01, dtype=torch.float16)
    sr_ex = refit_scales_hessian(
        Wr_ex, q_i8, s_init, Hw_ex, scale_mode="per_channel", group_size=128, scale_dtype="fp16", device=dev, math_mode="exact"
    )
    err_ex = hessian_weighted_error(Wr_ex, q_i8.to(torch.float32) * 0.01, Hw_ex, device=dev, math_mode="exact")

    for mode, h_tol, l_tol, w_tol in (
        ("fast_fp64", 1e-12, 1e-11, 1e-6),
        ("fast_fp32", 2e-5, 2e-4, 2e-5),
    ):
        H_f = build_input_hessian(X, chunk_size=128, damp=0.01, device=dev, math_mode=mode)
        assert H_f.dtype == torch.float64 and H_f.device.type == "cpu"
        rel_h = float((H_f - H_ex).abs().max().item()) / float(H_ex.abs().max().item())
        assert rel_h < h_tol, f"{mode}: build_input_hessian rel_diff={rel_h:.3e}"

        su_f, sv_f = compute_rotation_scales(W, sign_u, sign_v, 128, 64, device=dev, math_mode=mode)
        assert su_f is not None and sv_f is not None and su_ex is not None and sv_ex is not None
        assert float((su_f.float() - su_ex.float()).abs().max().item()) <= (0.0 if mode == "fast_fp64" else 1e-2)
        assert float((sv_f.float() - sv_ex.float()).abs().max().item()) <= (0.0 if mode == "fast_fp64" else 1e-2)

        Wr_f = rotate_weight(W, su_ex, sv_ex, 128, 64, device=dev, math_mode=mode)
        Wu_f = unrotate_weight(Wr_f, su_ex, sv_ex, 128, 64, device=dev, math_mode=mode)
        assert float((Wr_f - Wr_ex).abs().max().item()) < w_tol
        assert float((Wu_f - Wu_ex).abs().max().item()) < w_tol

        Hr_f = rotate_hessian(H_ex, su_ex, 128, device=dev, math_mode=mode)
        rel_hr = float((Hr_f - Hr_ex).abs().max().item()) / float(Hr_ex.abs().max().item())
        assert rel_hr < h_tol, f"{mode}: rotate_hessian rel_diff={rel_hr:.3e}"

        L_f, Hw_f = block_ldl(Hr_ex, block_size=32, damp=0.01, device=dev, math_mode=mode)
        rel_l = float((L_f - L_ex).abs().max().item()) / float(L_ex.abs().max().item())
        assert rel_l < l_tol, f"{mode}: block_ldl rel_diff={rel_l:.3e}"
        # Verify unit block diagonal & strict lower-triangularity.
        assert torch.allclose(L_f[:32, :32], torch.eye(32, dtype=torch.float64), atol=1e-6)
        assert float(L_f[:32, 32:].abs().max().item()) == 0.0

        sr_f = refit_scales_hessian(
            Wr_ex, q_i8, s_init, Hw_ex, scale_mode="per_channel", group_size=128, scale_dtype="fp16", device=dev, math_mode=mode
        )
        assert float((sr_f.float() - sr_ex.float()).abs().max().item()) <= (1e-4 if mode == "fast_fp64" else 2e-3)
        err_f = hessian_weighted_error(Wr_ex, q_i8.to(torch.float32) * 0.01, Hw_ex, device=dev, math_mode=mode)
        assert abs(err_f - err_ex) / max(abs(err_ex), 1e-12) < h_tol


def test_fast_math_end_to_end_quantization_and_capture() -> None:
    """Verify fast_fp64 / fast_fp32 end-to-end Phase 1+2+3 quantization & capture quality."""
    if not _cuda_available():
        return
    dev = torch.device("cuda:0")
    torch.manual_seed(515)
    tp_i8 = _make_quick_tp_i8(seed=515)
    N, K, T = 128, 256, 384
    X = torch.randn((T, K), dtype=torch.float32, device=dev)
    X[:, [0, 7, 63]] *= 15.0
    W = torch.randn((N, K), dtype=torch.float32) * (1.0 / math.sqrt(K))
    H_exact = build_input_hessian(X, chunk_size=128, damp=0.0, device=dev, math_mode="exact")
    sens = torch.linspace(1.0, 10.0, N, dtype=torch.float64)

    common = dict(
        preset="fast",
        use_hadamard=True,
        hadamard_k=128,
        hadamard_n=64,
        use_ldlq=True,
        scale_refit=True,
        use_n_banding=True,
        n_band_ratios=(0.5, 0.5),
        n_band_presets=("balanced", "fast"),
        n_band_scale_modes=("per_channel", "per_channel"),
        n_band_dense_top_frac=0.0,
        device="cuda:0",
    )
    q_ex = quantize_linear_weight(
        W, tp_i8, SRDConfig(**common, math_mode="exact"), hessian=H_exact, row_sensitivity=sens, layer_name="l0"
    )
    err_ex = hessian_weighted_error(W, q_ex.w_hat, H_exact, device=dev, math_mode="exact")

    for mode in ("fast_fp64", "fast_fp32"):
        q_f = quantize_linear_weight(
            W, tp_i8, SRDConfig(**common, math_mode=mode), hessian=H_exact, row_sensitivity=sens, layer_name="l0"
        )
        err_f = hessian_weighted_error(W, q_f.w_hat, H_exact, device=dev, math_mode="exact")
        # Quantization quality (SQNR & Hessian-weighted output error) must be virtually identical.
        assert abs(q_f.sqnr_db - q_ex.sqnr_db) < 0.05, f"{mode}: SQNR diff {q_f.sqnr_db:.3f} vs {q_ex.sqnr_db:.3f}"
        assert abs(err_f - err_ex) / max(err_ex, 1e-12) < 5e-3, f"{mode}: H-error diff {err_f:.6e} vs {err_ex:.6e}"

    # Verify ActivationCapture + SRDProcessor live calibration in fast_fp32 matches exact closely.
    model = _SiblingBlock(hidden=128, inter=128).to(dev).eval()
    batches = [torch.randn((2, 16, 128), device=dev) for _ in range(2)]
    names = ["q_proj", "k_proj", "v_proj", "gate_proj", "up_proj", "down_proj"]

    cap_ex = ActivationCapture(names, max_rows=32, capture_gram=True, math_mode="exact").attach(model)
    cap_f32 = ActivationCapture(names, max_rows=32, capture_gram=True, math_mode="fast_fp32").attach(model)
    try:
        with torch.inference_mode():
            for b in batches:
                model(b)
                cap_ex.clear_step_cache()
                cap_f32.clear_step_cache()
    finally:
        cap_ex.close()
        cap_f32.close()

    h_ex = cap_ex.result(documents=["b0", "b1"], tokens=64).to_hessians()
    h_f32 = cap_f32.result(documents=["b0", "b1"], tokens=64).to_hessians()
    for n in names:
        rel = float((h_f32[n] - h_ex[n]).abs().max().item()) / max(float(h_ex[n].abs().max().item()), 1e-12)
        assert rel < 1e-5, f"capture fast_fp32 gram rel_diff={rel:.3e} on {n}"

    # Verify SRDProcessor.apply() runs cleanly end-to-end with math_mode="fast_fp32".
    proc = SRDProcessor(
        model,
        SRDConfig(
            preset="fast",
            use_hadamard=True,
            hadamard_k=128,
            hadamard_n=64,
            use_ldlq=True,
            scale_refit=True,
            math_mode="fast_fp32",
            codebook_samples=20_000,
            codebook_iters=5,
            calib_batches=2,
            max_calib_tokens=1024,
            device="cuda:0",
        ),
        calib_data=batches,
    )
    proc.apply()
    assert len(proc.layer_stats) == len(names)
    for n in names:
        assert proc.layer_stats[n]["math_mode"] == "fast_fp32"
        assert proc.layer_stats[n]["use_ldlq"] is True
