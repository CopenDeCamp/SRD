"""Tests for SRD precision upgrades (Phases 1-3: Hadamard, LDLQ, N-banding)."""
from __future__ import annotations

import copy
import math
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from srd_quark_plugin import (
    ALLOWED_HADAMARD_PAIRS,
    PRESETS,
    SRDConfig,
    SRDLinear,
    SRDProcessor,
    apply_input_rotation,
    apply_output_unrotation,
    block_ldl,
    build_input_hessian,
    build_n_bands,
    build_srd_grid_lut,
    capture_activations,
    capture_output_sensitivity,
    compute_proxy_row_sensitivity,
    compute_rotation_scales,
    dot64,
    export_srd_safetensors,
    hessian_weighted_error,
    load_srd_lib,
    load_srd_safetensors,
    load_sensitivity,
    make_sign_vector,
    mm64,
    pack_biased_tp_u32,
    quantize_codebook,
    quantize_linear_weight,
    refit_scales,
    resolve_hadamard_pair,
    resolve_hadamard_size,
    resolve_n_band_align,
    rotate_hessian,
    rotate_weight,
    save_sensitivity,
    sum64,
    sum64_rows,
    sylvester_hadamard,
    unrotate_weight,
    validate_hadamard_pair,
)
from srd_quark_plugin.codec import CODEBOOK_SIZE
from srd_quark_plugin.corpus import Document

_SCRATCH_CB = Path(
    "/home/zen/.gemini/antigravity-acp/brain/"
    "30d4b16c-d0fd-4687-a77e-ee615fc0de8a/scratch/tp_unit_1103.npy"
)
_RAW0_SP = float(PRESETS["raw0"]["sp"])
_RAW0_SCALE = float(PRESETS["raw0"]["scale_fp16"])


def _cuda_available() -> bool:
    return torch.cuda.is_available()


def _get_test_codebook() -> tuple[np.ndarray, str | None]:
    if _SCRATCH_CB.is_file():
        tp_unit = np.load(_SCRATCH_CB)
        return quantize_codebook(tp_unit, _RAW0_SCALE, _RAW0_SP), str(_SCRATCH_CB)
    rng = np.random.default_rng(1103)
    tp_unit = rng.standard_normal((CODEBOOK_SIZE, 4)).astype(np.float32)
    tp_unit *= 1.0 / np.maximum(np.std(tp_unit), 1e-6)
    return quantize_codebook(tp_unit, _RAW0_SCALE, _RAW0_SP), None


class _ToyLM(nn.Module):
    def __init__(self, vocab: int = 64, hidden: int = 128) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab, hidden)
        self.fc1 = nn.Linear(hidden, hidden * 2, bias=True)
        self.fc2 = nn.Linear(hidden * 2, hidden, bias=True)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)

    def forward(self, input_ids: torch.Tensor, attention_mask=None, use_cache=None) -> torch.Tensor:
        h = self.embed(input_ids)
        h = h + 0.25 * self.fc2(F.silu(self.fc1(h)))
        return self.lm_head(h)


def _make_ar1_hessian(k: int, rho: float = 0.9) -> torch.Tensor:
    idx = torch.arange(k, dtype=torch.float64)
    return torch.pow(float(rho), (idx[:, None] - idx[None, :]).abs()).contiguous()


def _make_spiked_hessian(k: int, rank: int = 16, seed: int = 42) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    u = torch.randn((rank, k), generator=g, dtype=torch.float64) / math.sqrt(rank)
    h = mm64(u.T.contiguous(), u) + 0.05 * torch.eye(k, dtype=torch.float64)
    return (0.5 * (h + h.T)).contiguous()


def _weighted_mse(W: torch.Tensor, W_hat: torch.Tensor, weights: torch.Tensor) -> float:
    diff = W.detach().to(device="cpu", dtype=torch.float64) - W_hat.detach().to(device="cpu", dtype=torch.float64)
    row_mse = sum64_rows(diff * diff) / float(W.shape[1])
    w = weights.detach().to(device="cpu", dtype=torch.float64).reshape(-1)
    return float(dot64(row_mse, w) / sum64(w))


# ---------------------------------------------------------------------------
# Phase 1: Hadamard rotation + RMS-folded su/sv + scale_refit / grid / alpha
# ---------------------------------------------------------------------------


def test_hadamard_orthogonality_and_sign_determinism() -> None:
    for n in (1, 2, 16, 64, 128):
        H = sylvester_hadamard(n)
        assert H.shape == (n, n) and H.dtype == torch.float64
        prod = mm64(H.T.contiguous(), H)
        err = float((prod - torch.eye(n, dtype=torch.float64)).abs().max().item())
        assert err < 1e-13, f"H_{n} not orthogonal: max err={err}"

    assert resolve_hadamard_size(512, 128) == 128
    assert resolve_hadamard_size(192, 128) == 64
    assert resolve_hadamard_size(96, 128) == 32
    assert resolve_hadamard_size(30, 128) == 2
    assert resolve_hadamard_size(35, 128) == 1
    assert resolve_hadamard_size(512, 1) == 1

    s1 = make_sign_vector(256, 2026, "layer0:su")
    s2 = make_sign_vector(256, 2026, "layer0:su")
    s3 = make_sign_vector(256, 2026, "layer0:sv")
    assert torch.equal(s1, s2)
    assert not torch.equal(s1, s3)
    assert set(s1.tolist()) <= {-1.0, 1.0}


def test_rotation_roundtrip_and_zero_rows() -> None:
    g = torch.Generator().manual_seed(77)
    N, K = 128, 256
    W_unit = torch.randn((N, K), generator=g, dtype=torch.float32) * (1.0 / math.sqrt(K))
    sign_u = make_sign_vector(K, 2026, "test:su")
    sign_v = make_sign_vector(N, 2026, "test:sv")

    # 1. Standard unit-scale weight roundtrip < 1e-6 (plan acceptance criterion).
    for use_rms in (False, True):
        for had_n in (128, 1):
            su, sv = compute_rotation_scales(
                W_unit, sign_u, sign_v if had_n > 1 else None, 128, had_n, use_rms_scale=use_rms
            )
            assert su is not None and su.dtype == torch.float16
            if had_n > 1:
                assert sv is not None and sv.dtype == torch.float16
            W_rot = rotate_weight(W_unit, su, sv, 128, had_n)
            W_rec = unrotate_weight(W_rot, su, sv, 128, had_n)
            max_abs = float((W_unit - W_rec).abs().max().item())
            assert max_abs < 1e-6, f"Unit roundtrip failed (rms={use_rms}, had_n={had_n}): max_abs={max_abs}"

    # 2. Extreme row/column spread + exact zero row (no NaN/Inf, exact relative roundtrip).
    W = torch.randn((N, K), generator=g, dtype=torch.float32)
    W *= torch.exp(torch.linspace(-1.5, 1.5, N))[:, None]
    W[:, :16] *= 6.0
    W[3, :] = 0.0
    w_scale = float(W.abs().max().item())

    for use_rms in (False, True):
        for had_n in (128, 1):
            su, sv = compute_rotation_scales(
                W, sign_u, sign_v if had_n > 1 else None, 128, had_n, use_rms_scale=use_rms
            )
            assert su is not None and bool(torch.isfinite(su).all())
            if sv is not None:
                assert bool(torch.isfinite(sv).all())
            W_rot = rotate_weight(W, su, sv, 128, had_n)
            W_rec = unrotate_weight(W_rot, su, sv, 128, had_n)
            rel_abs = float((W - W_rec).abs().max().item()) / w_scale
            assert rel_abs < 1e-6, f"Spread roundtrip failed (rms={use_rms}, had_n={had_n}): rel={rel_abs}"
            zero_row_err = float(W_rec[3].abs().max().item())
            if had_n == 1:
                assert zero_row_err == 0.0
            else:
                assert zero_row_err < 1e-6

            # Verify online transform identity: ((x * su) H_K^T) @ W_rot^T @ H_N * sv == x @ W^T.
            x = torch.randn((7, K), generator=g, dtype=torch.float32)
            x_rot = apply_input_rotation(x, su, 128, use_fast_gpu=False)
            y_mid = mm64(x_rot, W_rot.T.contiguous()).to(torch.float32)
            y_online = apply_output_unrotation(y_mid, sv, had_n, use_fast_gpu=False)
            y_ref = mm64(x, W.T.contiguous()).to(torch.float32)
            y_scale = max(float(y_ref.abs().max().item()), 1.0)
            rel_y = float((y_online - y_ref).abs().max().item()) / y_scale
            assert rel_y < 1e-5, f"Online rotation mismatch (rms={use_rms}, had_n={had_n}): rel={rel_y}"

            if _cuda_available():
                x_gpu = x.cuda()
                su_gpu = su.cuda() if su is not None else None
                sv_gpu = sv.cuda() if sv is not None else None
                x_rot_gpu = apply_input_rotation(x_gpu, su_gpu, 128, use_fast_gpu=True).cpu()
                x_scale = max(float(x_rot.abs().max().item()), 1.0)
                assert float((x_rot_gpu - x_rot).abs().max().item()) / x_scale < 1e-5
                y_out_gpu = apply_output_unrotation(y_mid.cuda(), sv_gpu, had_n, use_fast_gpu=True).cpu()
                assert float((y_out_gpu - y_online).abs().max().item()) / y_scale < 1e-5

    # 3. Extreme dynamic range (1e5 ratio): FP16 su/sv must clamp cleanly with no Inf/NaN/zero.
    W_ext = torch.randn((N, K), generator=g, dtype=torch.float32) * 0.02
    W_ext[:, :8] *= 100.0
    W_ext[:, 8:16] *= 1e-5
    W_ext[:8, :] *= 100.0
    W_ext[8:16, :] *= 1e-5
    su_ext, sv_ext = compute_rotation_scales(W_ext, sign_u, sign_v, 128, 128, use_rms_scale=True, scale_dtype="fp16")
    assert su_ext is not None and sv_ext is not None
    assert su_ext.dtype == torch.float16 and sv_ext.dtype == torch.float16
    assert bool(torch.isfinite(su_ext).all()) and bool(torch.isfinite(sv_ext).all())
    assert float(su_ext.abs().min().item()) >= 9.9e-5 and float(su_ext.abs().max().item()) <= 65504.0
    assert float(sv_ext.abs().min().item()) >= 9.9e-5 and float(sv_ext.abs().max().item()) <= 65504.0


def test_hadamard_packed_vs_offline_and_export_roundtrip() -> None:
    if not _cuda_available():
        return
    tp_i8, cb_path = _get_test_codebook()
    g = torch.Generator().manual_seed(2026)
    lin = nn.Linear(256, 128, bias=True)
    with torch.no_grad():
        lin.weight.copy_(torch.randn((128, 256), generator=g, dtype=torch.float32) * 0.1)
        lin.bias.copy_(torch.randn((128,), generator=g, dtype=torch.float32) * 0.05)

    cfg = SRDConfig(
        preset="fast",
        scale_mode="per_channel",
        use_hadamard=True,
        hadamard_k=128,
        hadamard_n=128,
        hadamard_rms_scale=True,
        scale_refit=True,
        codebook_path=cb_path,
        device="cuda:0",
    )

    # 2-run bit-exact determinism.
    q1 = quantize_linear_weight(lin.weight, tp_i8, cfg, layer_name="lin")
    q2 = quantize_linear_weight(lin.weight, tp_i8, cfg, layer_name="lin")
    assert np.array_equal(q1.payloads, q2.payloads)
    assert np.array_equal(q1.scales, q2.scales)
    assert q1.su is not None and q1.su.dtype == np.float16
    assert q1.sv is not None and q1.sv.dtype == np.float16
    assert np.array_equal(q1.su, q2.su)
    assert np.array_equal(q1.sv, q2.sv)
    assert torch.equal(q1.w_hat, q2.w_hat)

    # Packed vs offline forward match (including bias!).
    tp_biased_u32 = pack_biased_tp_u32(tp_i8)
    packed = SRDLinear.from_quantized(q1, tp_biased_u32, bias=lin.bias, use_wmma=False)
    x = torch.randn((5, 256), generator=g, dtype=torch.float32)

    y_offline = F.linear(x, q1.w_hat, lin.bias)
    y_packed_cpu = packed(x)
    assert float((y_packed_cpu - y_offline).abs().max().item()) < 1e-4

    packed_gpu = copy.deepcopy(packed).cuda()
    y_packed_gpu = packed_gpu(x.cuda()).cpu()
    assert float((y_packed_gpu - y_offline).abs().max().item()) < 1e-4

    # Export -> load roundtrip bit-exactness on CPU.
    m_wrap = nn.Sequential(packed)
    with tempfile.TemporaryDirectory() as tmp:
        export_srd_safetensors(m_wrap, tmp, tp_i8=tp_i8, cfg=cfg)
        m_reloaded = nn.Sequential(nn.Linear(256, 128, bias=True))
        load_srd_safetensors(tmp, m_reloaded, device="cpu")
        assert isinstance(m_reloaded[0], SRDLinear)
        assert m_reloaded[0].su is not None and m_reloaded[0].su.dtype == torch.float16
        assert m_reloaded[0].sv is not None and m_reloaded[0].sv.dtype == torch.float16
        y_reloaded = m_reloaded(x)
        assert torch.equal(y_reloaded, y_packed_cpu), "Export/load output must be bit-identical"

    # Legacy FP32 su/sv checkpoint compatibility (no rot_scale_dtype field in srd_config.json).
    import json
    cfg_fp32 = SRDConfig(
        preset="fast",
        scale_mode="per_channel",
        scale_dtype="fp32",
        use_hadamard=True,
        hadamard_k=128,
        hadamard_n=128,
        hadamard_rms_scale=True,
        codebook_path=cb_path,
        device="cuda:0",
    )
    q32 = quantize_linear_weight(lin.weight, tp_i8, cfg_fp32, layer_name="lin32")
    assert q32.su is not None and q32.su.dtype == np.float32
    assert q32.sv is not None and q32.sv.dtype == np.float32
    packed32 = SRDLinear.from_quantized(q32, tp_biased_u32, bias=lin.bias, use_wmma=False)
    assert packed32.su is not None and packed32.su.dtype == torch.float32
    assert packed32.sv is not None and packed32.sv.dtype == torch.float32
    y_packed32 = packed32(x)
    with tempfile.TemporaryDirectory() as tmp32:
        export_srd_safetensors(nn.Sequential(packed32), tmp32, tp_i8=tp_i8, cfg=cfg_fp32)
        cfg_json_path = Path(tmp32) / "srd_config.json"
        meta = json.loads(cfg_json_path.read_text(encoding="utf-8"))
        assert meta["quantized_layers"]["0"]["rot_scale_dtype"] == "fp32"
        del meta["quantized_layers"]["0"]["rot_scale_dtype"]
        cfg_json_path.write_text(json.dumps(meta), encoding="utf-8")
        m_legacy = nn.Sequential(nn.Linear(256, 128, bias=True))
        load_srd_safetensors(tmp32, m_legacy, device="cpu")
        assert isinstance(m_legacy[0], SRDLinear)
        assert m_legacy[0].su is not None and m_legacy[0].su.dtype == torch.float32
        assert m_legacy[0].sv is not None and m_legacy[0].sv.dtype == torch.float32
        assert torch.equal(m_legacy(x), y_packed32)


def test_scale_refit_grid_and_auto_alpha() -> None:
    if not _cuda_available():
        return
    tp_i8, cb_path = _get_test_codebook()
    g = torch.Generator().manual_seed(314)
    N, K = 128, 256
    W = torch.randn((N, K), generator=g, dtype=torch.float32) * (1.0 / math.sqrt(K))
    # Adversarial channel_outliers distribution where fixed alpha=0.5 degrades output error.
    col_s = torch.ones((K,), dtype=torch.float32)
    col_s[:16] = 5.0
    col_s[16:32] = 0.25
    W = W * torch.exp(torch.linspace(-1.2, 1.2, N))[:, None] * col_s[None, :]
    act_s = torch.ones((K,), dtype=torch.float32)
    act_s[32:64] = 8.0
    act_s[:16] = 0.4
    X = torch.randn((256, K), generator=g, dtype=torch.float32) * act_s[None, :]

    # 1. scale_refit & scale_grid improve or match MSE across modes.
    for smode in ("per_channel", "per_128", "fixed"):
        cfg_base = SRDConfig(preset="fast", scale_mode=smode, scale_dtype="fp32", codebook_path=cb_path)
        cfg_refit = SRDConfig(preset="fast", scale_mode=smode, scale_dtype="fp32", scale_refit=True, codebook_path=cb_path)
        cfg_grid = SRDConfig(
            preset="fast", scale_mode=smode, scale_dtype="fp32", scale_refit=True,
            scale_grid=(0.92, 1.00, 1.08), codebook_path=cb_path,
        )
        qb = quantize_linear_weight(W, tp_i8, cfg_base)
        qr = quantize_linear_weight(W, tp_i8, cfg_refit)
        qg = quantize_linear_weight(W, tp_i8, cfg_grid)
        assert qr.mse <= qb.mse + 1e-12, f"scale_refit regressed on {smode}: {qr.mse} vs {qb.mse}"
        assert qg.mse <= qr.mse + 1e-12, f"scale_grid regressed on {smode}: {qg.mse} vs {qr.mse}"

    # 2. Lightweight strided scale_grid_sample_rows runs deterministically.
    cfg_sub = SRDConfig(
        preset="fast", scale_mode="per_channel", scale_grid=(0.92, 1.00, 1.08),
        scale_grid_sample_rows=32, codebook_path=cb_path,
    )
    qs1 = quantize_linear_weight(W, tp_i8, cfg_sub)
    qs2 = quantize_linear_weight(W, tp_i8, cfg_sub)
    assert np.array_equal(qs1.payloads, qs2.payloads)

    # 3. s_in_auto_alpha guarantees output-space error <= alpha=0.0 baseline.
    cfg_no_sin = SRDConfig(preset="fast", scale_mode="per_channel", use_s_in=False, codebook_path=cb_path)
    cfg_auto = SRDConfig(
        preset="fast", scale_mode="per_channel", use_s_in=True, s_in_auto_alpha=True, codebook_path=cb_path
    )
    q0 = quantize_linear_weight(W, tp_i8, cfg_no_sin)
    qa = quantize_linear_weight(W, tp_i8, cfg_auto, act_sample=X)
    H = build_input_hessian(X, damp=0.0)
    err0 = hessian_weighted_error(W, q0.w_hat, H)
    erra = hessian_weighted_error(W, qa.w_hat, H)
    assert erra <= err0 + 1e-9, f"s_in_auto_alpha degraded output error: {erra} vs {err0}"


def test_phase1_student_t_and_channel_outliers_sqnr() -> None:
    if not _cuda_available():
        return
    tp_i8, cb_path = _get_test_codebook()
    n, k = 512, 512

    # Student-t df=4
    g2 = torch.Generator().manual_seed(102)
    z2 = torch.randn((n, k), generator=g2, dtype=torch.float32)
    chi2 = sum64_rows(torch.randn((n, k, 4), generator=g2, dtype=torch.float32).square()).to(torch.float32)
    w_t = (z2 / torch.sqrt(chi2 / 4.0).clamp_min(1e-4)) * (1.0 / math.sqrt(k))

    # Channel outliers
    g3 = torch.Generator().manual_seed(103)
    w_out = torch.randn((n, k), generator=g3, dtype=torch.float32) * (1.0 / math.sqrt(k))
    row_s = torch.exp(torch.linspace(-1.2, 1.2, n))
    col_s = torch.ones((k,), dtype=torch.float32)
    col_s[: k // 16] = 5.0
    col_s[k // 16 : k // 8] = 0.25
    w_out = w_out * row_s[:, None] * col_s[None, :]
    act_s = torch.ones((k,), dtype=torch.float32)
    act_s[k // 8 : k // 4] = 8.0
    act_s[: k // 16] = 0.4
    x_ev = torch.randn((512, k), generator=g3, dtype=torch.float32) * act_s[None, :]

    cfg_had = SRDConfig(
        preset="balanced",
        scale_mode="per_channel",
        use_hadamard=True,
        hadamard_k=128,
        hadamard_n=128,
        hadamard_rms_scale=True,
        scale_refit=True,
        codebook_path=cb_path,
    )
    qt = quantize_linear_weight(w_t, tp_i8, cfg_had, layer_name="student_t_df4")
    assert qt.sqnr_db >= 22.5, f"student_t_df4 SQNR too low: {qt.sqnr_db:.2f} dB"

    qo = quantize_linear_weight(w_out, tp_i8, cfg_had, layer_name="channel_outliers")
    y_ref = mm64(x_ev, w_out.T.contiguous())
    y_err = mm64(x_ev, (w_out - qo.w_hat).T.contiguous())
    out_nmse = sum64(y_err * y_err) / sum64(y_ref * y_ref)
    out_sqnr = -10.0 * math.log10(out_nmse)
    assert out_sqnr >= 22.5, f"channel_outliers out_sqnr_db too low: {out_sqnr:.2f} dB"


# ---------------------------------------------------------------------------
# Phase 2: 32-column block LDLQ
# ---------------------------------------------------------------------------


def test_block_ldl_identity_and_factorization() -> None:
    K = 128
    L_id, _ = block_ldl(torch.eye(K, dtype=torch.float64), block_size=32, damp=0.01)
    assert torch.equal(L_id, torch.eye(K, dtype=torch.float64))

    H = _make_ar1_hessian(K, rho=0.9)
    L, H_work = block_ldl(H, block_size=32, damp=0.01)
    # Check block-unit lower triangular structure & reconstruct H_work = L D L^T.
    L_inv = torch.linalg.inv(L)
    D = mm64(mm64(L_inv, H_work), L_inv.T.contiguous())
    # Off-block-diagonal entries of D must be ~0.
    for i in range(0, K, 32):
        for j in range(0, K, 32):
            if i != j:
                off = float(D[i : i + 32, j : j + 32].abs().max().item())
                assert off < 1e-11, f"Non-zero off-diagonal block in D at ({i},{j}): {off}"
    H_rec = mm64(mm64(L, D), L.T.contiguous())
    assert float((H_rec - H_work).abs().max().item()) < 1e-11


def test_ldlq_identity_hessian_bit_exact_to_rtn() -> None:
    if not _cuda_available():
        return
    tp_i8, cb_path = _get_test_codebook()
    g = torch.Generator().manual_seed(55)
    N, K = 128, 256
    W = torch.randn((N, K), generator=g, dtype=torch.float32) * (1.0 / math.sqrt(K))
    H_eye = torch.eye(K, dtype=torch.float64)

    for use_had in (False, True):
        cfg_rtn = SRDConfig(
            preset="fast",
            scale_mode="per_channel",
            use_hadamard=use_had,
            hadamard_rms_scale=False,  # pure orthogonal signs keep H' = I exactly
            use_ldlq=False,
            codebook_path=cb_path,
        )
        cfg_ldlq = SRDConfig(
            preset="fast",
            scale_mode="per_channel",
            use_hadamard=use_had,
            hadamard_rms_scale=False,
            use_ldlq=True,
            codebook_path=cb_path,
        )
        q_rtn = quantize_linear_weight(W, tp_i8, cfg_rtn, layer_name="id_test")
        q_ldlq = quantize_linear_weight(W, tp_i8, cfg_ldlq, hessian=H_eye, layer_name="id_test")
        assert np.array_equal(q_rtn.payloads, q_ldlq.payloads), f"Payloads differ for H=I (had={use_had})"
        assert np.array_equal(q_rtn.scales, q_ldlq.scales), f"Scales differ for H=I (had={use_had})"
        assert torch.equal(q_rtn.w_hat, q_ldlq.w_hat), f"w_hat differs for H=I (had={use_had})"


def test_ldlq_correlated_hessian_strict_reduction_and_determinism() -> None:
    if not _cuda_available():
        return
    tp_i8, cb_path = _get_test_codebook()
    g = torch.Generator().manual_seed(88)
    N, K = 128, 256
    W = torch.randn((N, K), generator=g, dtype=torch.float32) * (1.0 / math.sqrt(K))

    # 1. AR(1) rho=0.92 (block-32 theoretical Schur complement bound is ~0.82 without Hadamard,
    #    stronger with 128-wide Hadamard mixing across 32-column blocks).
    # 2. Spiked low-rank covariance spanning all K columns (block-32 LDLQ achieves >50% reduction).
    cases = [
        ("ar1", _make_ar1_hessian(K, rho=0.92), 0.88),
        ("spiked", _make_spiked_hessian(K, rank=16, seed=42), 0.45),
    ]

    for tag, H, max_ratio in cases:
        for use_had in (False, True):
            cfg_rtn = SRDConfig(
                preset="fast",
                scale_mode="per_channel",
                use_hadamard=use_had,
                hadamard_rms_scale=True,
                use_ldlq=False,
                scale_refit=True,
                codebook_path=cb_path,
            )
            cfg_ldlq = SRDConfig(
                preset="fast",
                scale_mode="per_channel",
                use_hadamard=use_had,
                hadamard_rms_scale=True,
                use_ldlq=True,
                scale_refit=True,
                codebook_path=cb_path,
            )
            q_rtn = quantize_linear_weight(W, tp_i8, cfg_rtn, layer_name=tag)
            q_ldlq1 = quantize_linear_weight(W, tp_i8, cfg_ldlq, hessian=H, layer_name=tag)
            q_ldlq2 = quantize_linear_weight(W, tp_i8, cfg_ldlq, hessian=H, layer_name=tag)

            # 2-run bit-exact determinism.
            assert np.array_equal(q_ldlq1.payloads, q_ldlq2.payloads)
            assert np.array_equal(q_ldlq1.scales, q_ldlq2.scales)
            assert torch.equal(q_ldlq1.w_hat, q_ldlq2.w_hat)

            err_rtn = hessian_weighted_error(W, q_rtn.w_hat, H)
            err_ldlq = hessian_weighted_error(W, q_ldlq1.w_hat, H)
            assert err_ldlq < max_ratio * err_rtn, (
                f"Block LDLQ should reduce Hessian-weighted error ({tag}, had={use_had}): "
                f"ldlq={err_ldlq:.6e} vs rtn={err_rtn:.6e} (ratio={err_ldlq / err_rtn:.3f})"
            )


def test_phase2_correlated_acts_sqnr() -> None:
    if not _cuda_available():
        return
    tp_i8, cb_path = _get_test_codebook()
    n, k = 512, 512
    g4 = torch.Generator().manual_seed(104)
    w4 = torch.randn((n, k), generator=g4, dtype=torch.float32) * (1.0 / math.sqrt(k))
    v = torch.randn((32, k), generator=g4, dtype=torch.float32) * (1.0 / math.sqrt(32))
    u_cal = torch.randn((1024, 32), generator=g4, dtype=torch.float32)
    u_ev = torch.randn((512, 32), generator=g4, dtype=torch.float32)
    x_cal = mm64(u_cal, v).to(torch.float32) + 0.25 * torch.randn((1024, k), generator=g4, dtype=torch.float32)
    x_ev = mm64(u_ev, v).to(torch.float32) + 0.25 * torch.randn((512, k), generator=g4, dtype=torch.float32)
    H = build_input_hessian(x_cal, damp=0.0)

    cfg_ldlq = SRDConfig(
        preset="balanced",
        scale_mode="per_channel",
        use_hadamard=True,
        hadamard_k=128,
        hadamard_n=128,
        hadamard_rms_scale=True,
        use_ldlq=True,
        scale_refit=True,
        codebook_path=cb_path,
    )
    q = quantize_linear_weight(w4, tp_i8, cfg_ldlq, hessian=H, layer_name="correlated_acts")
    y_ref = mm64(x_ev, w4.T.contiguous())
    y_err = mm64(x_ev, (w4 - q.w_hat).T.contiguous())
    out_nmse = sum64(y_err * y_err) / sum64(y_ref * y_ref)
    out_sqnr = -10.0 * math.log10(out_nmse)
    assert out_sqnr >= 29.0, f"correlated_acts out_sqnr_db too low: {out_sqnr:.2f} dB"


def test_capture_gram_matches_build_input_hessian() -> None:
    torch.manual_seed(12)
    model = _ToyLM(vocab=64, hidden=128).eval()
    docs = [
        Document(id="d0", partition="calib", ids=torch.randint(0, 64, (1, 16)), tokens=16),
        Document(id="d1", partition="calib", ids=torch.randint(0, 64, (1, 16)), tokens=16),
    ]
    cap = capture_activations(
        model, docs, ["fc1", "fc2"], device=torch.device("cpu"), max_rows=64, capture_gram=True
    )
    hs = cap.to_hessians()
    assert set(hs.keys()) == {"fc1", "fc2"}
    assert hs["fc1"].shape == (128, 128)
    assert hs["fc2"].shape == (256, 256)
    # Because max_rows >= total tokens (32), sample == all tokens -> exact match with build_input_hessian!
    h_ref = build_input_hessian(cap.tensors["fc1"]["sample"], damp=0.0)
    assert float((hs["fc1"] - h_ref).abs().max().item()) < 1e-12


# ---------------------------------------------------------------------------
# Phase 3: Output sensitivity diag(H_O) (true Fisher) & N-direction banding
# ---------------------------------------------------------------------------


def test_capture_output_sensitivity_true_fisher_bit_exact() -> None:
    torch.manual_seed(2026)
    model = _ToyLM(vocab=64, hidden=128).eval()
    docs = [
        Document(id="doc0", partition="calib", ids=torch.randint(0, 64, (1, 20)), tokens=20),
        Document(id="doc1", partition="calib", ids=torch.randint(0, 64, (1, 20)), tokens=20),
    ]
    names = ["fc1", "fc2"]

    s1 = capture_output_sensitivity(model, docs, names, device=torch.device("cpu"), loss_mode="true_fisher", seed=2026)
    s2 = capture_output_sensitivity(model, docs, names, device=torch.device("cpu"), loss_mode="true_fisher", seed=2026)
    assert s1.hash() == s2.hash()
    for n in names:
        assert torch.equal(s1.diag_ho[n], s2.diag_ho[n])
        assert s1.diag_ho[n].dtype == torch.float64
        assert float(s1.diag_ho[n].min().item()) >= 0.0
        assert float(s1.diag_ho[n].max().item()) > 0.0

    # Verify save / load roundtrip bit-exactness.
    with tempfile.TemporaryDirectory() as tmp:
        p = save_sensitivity(s1, Path(tmp) / "sens.pt")
        s_loaded = load_sensitivity(p)
        assert s_loaded.hash() == s1.hash()
        for n in names:
            assert torch.equal(s_loaded.diag_ho[n], s1.diag_ho[n])

    # Verify optional CE mode and proxy fallback.
    s_ce = capture_output_sensitivity(model, docs, names, device=torch.device("cpu"), loss_mode="ce", seed=2026)
    assert float(s_ce.diag_ho["fc1"].max().item()) > 0.0
    proxy = compute_proxy_row_sensitivity(model.fc1.weight)
    assert proxy.shape == (256,) and proxy.dtype == torch.float64 and float(proxy.min().item()) > 0.0


def test_build_n_bands_alignment_and_permutation_invertibility() -> None:
    N = 512
    sens = torch.ones((N,), dtype=torch.float64)
    sens[100:176] = 10.0  # 76 high-sensitivity rows

    plan = build_n_bands(
        sens,
        ratios=(0.15, 0.35, 0.50),
        align=16,
        presets=("quality", "balanced", "fast"),
        scale_modes=("per_channel", "per_channel", "per_channel"),
        dense_top_frac=0.02,
    )
    assert plan.dense_rows == 16  # ceil(512 * 0.02) = 11 -> aligned to 16
    assert plan.row_perm.shape == (N,)
    assert plan.inv_row_perm.shape == (N,)
    # Exact invertibility
    arr = np.arange(N, dtype=np.int64)
    assert np.array_equal(arr[plan.row_perm][plan.inv_row_perm], arr)
    # Default Design A ("orig"): Dense top rows come first (highest sensitivity), while
    # remaining SRD rows stay in original ascending row order (non-clustered for Hadamard).
    assert list(plan.row_perm[:16]) == list(range(100, 116))
    assert list(plan.row_perm[16:]) == sorted(plan.row_perm[16:].tolist())
    # Legacy "desc" mode groups all 76 high-sensitivity rows at the front.
    plan_desc = build_n_bands(
        sens,
        ratios=(0.15, 0.35, 0.50),
        align=16,
        presets=("quality", "balanced", "fast"),
        scale_modes=("per_channel", "per_channel", "per_channel"),
        dense_top_frac=0.02,
        srd_row_order="desc",
    )
    assert set(plan_desc.row_perm[:76].tolist()) == set(range(100, 176))
    assert list(plan_desc.row_perm[:16]) == list(range(100, 116))
    # Contiguous 16-aligned slices covering [0, N)
    cursor = 0
    for b in plan.bands:
        assert b.start == cursor
        assert b.num_rows % 16 == 0
        cursor = b.end
    assert cursor == N

    # Zero-perm pure-4bit plan (Design A default produces exact identity permutation!)
    plan_zero = build_n_bands(sens, dense_top_frac=0.0)
    assert plan_zero.dense_rows == 0
    assert plan_zero.is_identity_perm
    assert not plan_zero.needs_runtime_perm

    # On realistic 4096-row LLM layer, top 2% dense INT8 aligns to 96 rows (2.34% -> ~4.10 bpw).
    plan_4k = build_n_bands(torch.arange(4096, dtype=torch.float64), dense_top_frac=0.02)
    assert plan_4k.dense_rows == 96
    assert (4.0 * (4096 - 96) + 8.0 * 96) / 4096.0 < 4.10


def test_n_banding_weighted_mse_and_packed_export() -> None:
    if not _cuda_available():
        return
    tp_i8, cb_path = _get_test_codebook()
    g = torch.Generator().manual_seed(999)
    N, K = 512, 512
    W = torch.randn((N, K), generator=g, dtype=torch.float32) * (1.0 / math.sqrt(K))
    bias = torch.randn((N,), generator=g, dtype=torch.float32) * 0.05
    # Top 15% rows have 10x output sensitivity.
    sens = torch.ones((N,), dtype=torch.float64)
    top_n = int(round(0.15 * N))
    sens[64 : 64 + top_n] = 10.0

    cfg_unif = SRDConfig(preset="balanced", scale_mode="per_channel", codebook_path=cb_path)
    # Verify invalid N-band hadamard_n (not 1 and not a multiple of n_band_align=16) is rejected.
    try:
        SRDConfig(use_hadamard=True, hadamard_k=128, hadamard_n=8, use_n_banding=True)
        raise AssertionError("Expected ValueError for hadamard_n=8 with use_n_banding=True")
    except ValueError:
        pass

    cfg_band = SRDConfig(
        preset="balanced",
        scale_mode="per_channel",
        use_hadamard=True,
        hadamard_k=128,
        hadamard_n=16,  # 128x16 group-aligned Hadamard inside each 16-aligned sensitivity band
        use_n_banding=True,
        codebook_path=cb_path,
    )

    q_unif = quantize_linear_weight(W, tp_i8, cfg_unif)
    q_band = quantize_linear_weight(W, tp_i8, cfg_band, row_sensitivity=sens, layer_name="skew_layer")
    assert q_band.had_n == 16 and q_band.had_k == 128
    assert q_band.dense_q_i8 is not None and q_band.dense_q_i8.shape == (16, K)
    assert q_band.band_meta is not None
    for bm in q_band.band_meta:
        assert (int(bm["end"]) - int(bm["start"])) % 16 == 0
    # Exact bpw on N=512, K=512: 4.0 + 4*(16/512) [dense] + 16/512 [fp16 scales] + 2*(16/512) [fp16 su+sv] = 4.21875
    assert q_band.su is not None and q_band.su.dtype == np.float16
    assert q_band.sv is not None and q_band.sv.dtype == np.float16
    assert abs(q_band.effective_bpw() - 4.21875) < 1e-9

    wmse_unif = _weighted_mse(W, q_unif.w_hat, sens)
    wmse_band = _weighted_mse(W, q_band.w_hat, sens)
    assert wmse_band < wmse_unif * 0.95, f"N-banding should reduce weighted MSE: {wmse_band:.6e} vs {wmse_unif:.6e}"

    # Verify packed vs offline output agreement (CPU, GPU, GPU WMMA, and export/reload).
    tp_biased_u32 = pack_biased_tp_u32(tp_i8)
    packed = SRDLinear.from_quantized(q_band, tp_biased_u32, bias=bias, use_wmma=False)
    x = torch.randn((6, K), generator=g, dtype=torch.float32)
    y_offline = F.linear(x, q_band.w_hat, bias)
    y_packed_cpu = packed(x)
    assert float((y_packed_cpu - y_offline).abs().max().item()) < 1e-4

    packed_wmma = SRDLinear.from_quantized(q_band, tp_biased_u32, bias=bias, use_wmma=True).cuda()
    assert packed_wmma._can_use_wmma_srd(x.cuda())
    y_wmma = packed_wmma(x.cuda()).cpu()
    # WMMA quantizes activations to INT8, so check close cosine / relative error (~1e-2).
    rel_err = float((y_wmma - y_offline).norm().item() / max(float(y_offline.norm().item()), 1e-8))
    assert rel_err < 0.03, f"WMMA banded output diverged: rel_err={rel_err}"

    # Export -> load bit-exact output roundtrip.
    m_wrap = nn.Sequential(packed)
    with tempfile.TemporaryDirectory() as tmp:
        export_srd_safetensors(m_wrap, tmp, tp_i8=tp_i8, cfg=cfg_band)
        m_reloaded = nn.Sequential(nn.Linear(K, N, bias=True))
        load_srd_safetensors(tmp, m_reloaded, device="cpu")
        assert torch.equal(m_reloaded(x), y_packed_cpu)

    # Also test group-aligned N-band Hadamard across 32, 64, 128 + pure-4bit LDLQ + heterogeneous scale modes.
    H = _make_ar1_hessian(K, rho=0.85)
    for g_n in (32, 64, 128):
        cfg_g = SRDConfig(
            preset="fast",
            use_hadamard=True,
            hadamard_k=128,
            hadamard_n=g_n,
            use_ldlq=(g_n == 32),
            use_n_banding=True,
            n_band_dense_top_frac=0.0,
            n_band_scale_modes=("per_128", "per_channel", "per_channel") if g_n == 32 else ("per_channel", "per_channel", "per_channel"),
            codebook_path=cb_path,
        )
        q_g = quantize_linear_weight(W, tp_i8, cfg_g, hessian=H if g_n == 32 else None, row_sensitivity=sens, layer_name=f"g{g_n}")
        assert q_g.had_n == g_n
        if g_n == 32:
            # Heterogeneous scale modes still require runtime permutation + per-band metadata.
            assert q_g.inv_row_perm is not None
            assert q_g.band_meta is not None
            for bm in q_g.band_meta:
                assert (int(bm["end"]) - int(bm["start"])) % g_n == 0
        else:
            # Design A ("orig") with dense=0% and uniform per_channel emits zero runtime perm!
            assert q_g.inv_row_perm is None
            assert q_g.row_perm is None
        packed_g = SRDLinear.from_quantized(q_g, tp_biased_u32, bias=bias, use_wmma=False)
        y_g_off = F.linear(x, q_g.w_hat, bias)
        y_g_pck = packed_g(x)
        assert float((y_g_pck - y_g_off).abs().max().item()) < 1e-4
        assert float((packed_g.dequantize_weight(include_s_in=True, include_rotation=True) - q_g.w_hat).abs().max().item()) < 1e-5
        if g_n == 32:
            with tempfile.TemporaryDirectory() as tmp:
                export_srd_safetensors(nn.Sequential(packed_g), tmp, tp_i8=tp_i8, cfg=cfg_g)
                m_rel = nn.Sequential(nn.Linear(K, N, bias=True))
                load_srd_safetensors(tmp, m_rel, device="cpu")
                assert torch.equal(m_rel(x), y_g_pck)


def test_processor_end_to_end_all_phases() -> None:
    if not _cuda_available():
        return
    _, cb_path = _get_test_codebook()
    torch.manual_seed(404)
    model = _ToyLM(vocab=64, hidden=128).eval()
    docs = [
        Document(id="p0", partition="calib", ids=torch.randint(0, 64, (1, 24)), tokens=24),
        Document(id="p1", partition="calib", ids=torch.randint(0, 64, (1, 24)), tokens=24),
    ]

    with tempfile.TemporaryDirectory() as tmp:
        cfg = SRDConfig(
            preset="fast",
            scale_mode="per_channel",
            use_hadamard=True,
            hadamard_k=128,
            hadamard_n=16,
            use_ldlq=True,
            use_n_banding=True,
            scale_refit=True,
            mode="packed",
            exclude_layers=["*lm_head*"],
            codebook_path=cb_path,
            export_dir=tmp,
            device="cuda:0",
        )
        proc = SRDProcessor(model, cfg, calib_data=docs)
        proc.apply()

        assert isinstance(model.fc1, SRDLinear)
        assert isinstance(model.fc2, SRDLinear)
        assert isinstance(model.lm_head, nn.Linear)
        assert proc.layer_stats["fc1"]["use_hadamard"] is True
        assert proc.layer_stats["fc1"]["use_ldlq"] is True
        assert proc.layer_stats["fc1"]["use_n_banding"] is True
        assert proc.layer_stats["fc1"]["dense_rows"] == 16

        sample_ids = docs[0].ids
        with torch.no_grad():
            out_orig = model(sample_ids)

        reloaded = _ToyLM(vocab=64, hidden=128).eval()
        load_srd_safetensors(tmp, reloaded, device="cpu")
        with torch.no_grad():
            out_reloaded = reloaded(sample_ids)
        assert torch.equal(out_orig, out_reloaded)


def test_allowed_hadamard_pairs_and_nband_integer_mult_grouping() -> None:
    expected_pairs = (
        (128, 128),
        (128, 64),
        (128, 32),
        (128, 16),
        (64, 64),
        (64, 32),
        (64, 16),
    )
    assert ALLOWED_HADAMARD_PAIRS == expected_pairs

    # All 7 allowed pairs pass config & validation; disallowed pairs are rejected.
    for hk, hn in expected_pairs:
        assert validate_hadamard_pair(hk, hn) == (hk, hn)
        cfg = SRDConfig(use_hadamard=True, hadamard_k=hk, hadamard_n=hn, use_n_banding=True)
        assert cfg.resolved_n_band_align() == hn
        assert cfg.resolved_n_band_align() == resolve_n_band_align(hn, None)

    for bad_pair in ((128, 1), (128, 8), (64, 128), (64, 8), (32, 32), (256, 128), (1, 1)):
        try:
            SRDConfig(use_hadamard=True, hadamard_k=bad_pair[0], hadamard_n=bad_pair[1])
            raise AssertionError(f"Expected ValueError for disallowed Hadamard pair {bad_pair}")
        except ValueError:
            pass

    # TP=2 Row-Parallel K=640 -> K_local=320 resolution picks 64x* automatically.
    assert resolve_hadamard_pair(320, 4096, 128, 32) == (64, 32)
    assert resolve_hadamard_pair(320, 4096, 128, 128) == (64, 64)
    assert resolve_hadamard_pair(320, 4096, 128, 16) == (64, 16)
    assert resolve_hadamard_pair(640, 4096, 128, 16) == (128, 16)
    assert resolve_hadamard_pair(640, 4096, 64, 32) == (64, 32)

    # N-band grouping alignment a * h (integer h >= 1) with lower bound a = had_n.
    for hn in (16, 32, 64, 128):
        for h in (1, 2, 3, 4, 5):
            assert resolve_n_band_align(hn, hn * h) == hn * h
            assert resolve_n_band_align(hn, group_mult=h) == hn * h
            cfg_by_align = SRDConfig(
                use_hadamard=True,
                hadamard_k=max(64, hn),
                hadamard_n=hn,
                use_n_banding=True,
                n_band_align=hn * h,
            )
            assert cfg_by_align.resolved_n_band_align() == hn * h
            cfg_by_mult = SRDConfig(
                use_hadamard=True,
                hadamard_k=max(64, hn),
                hadamard_n=hn,
                use_n_banding=True,
                n_band_group_mult=h,
            )
            assert cfg_by_mult.resolved_n_band_align() == hn * h

        for bad_align in (hn // 2, hn + 8, hn * 2 + 8):
            try:
                SRDConfig(
                    use_hadamard=True,
                    hadamard_k=max(64, hn),
                    hadamard_n=hn,
                    use_n_banding=True,
                    n_band_align=bad_align,
                )
                raise AssertionError(f"Expected ValueError for had_n={hn}, n_band_align={bad_align}")
            except ValueError:
                pass
        for bad_h in (0, -1):
            try:
                SRDConfig(
                    use_hadamard=True,
                    hadamard_k=max(64, hn),
                    hadamard_n=hn,
                    use_n_banding=True,
                    n_band_group_mult=bad_h,
                )
                raise AssertionError(f"Expected ValueError for had_n={hn}, n_band_group_mult={bad_h}")
            except ValueError:
                pass
        # Conflicting n_band_align and n_band_group_mult must fail.
        try:
            SRDConfig(
                use_hadamard=True,
                hadamard_k=max(64, hn),
                hadamard_n=hn,
                use_n_banding=True,
                n_band_align=hn * 2,
                n_band_group_mult=3,
            )
            raise AssertionError("Expected ValueError for conflicting n_band_align and n_band_group_mult")
        except ValueError:
            pass

    if not _cuda_available():
        return

    # End-to-end 64x16 with non-power-of-2 integer multiplier h=3 (band_align=48)
    # and 64x32 with h=2 (band_align=64) + explicit n_band_widths.
    tp_i8, cb_path = _get_test_codebook()
    tp_biased_u32 = pack_biased_tp_u32(tp_i8)
    g = torch.Generator().manual_seed(6432)
    N_a, K = 480, 320  # 480 = 48 * 10, K_local=320 (TP=2 of K=640)
    W_a = torch.randn((N_a, K), generator=g, dtype=torch.float32) * 0.05
    sens_a = torch.linspace(1.0, 10.0, N_a, dtype=torch.float32)

    # Case A: 64x16 with n_band_group_mult=3 -> band_align = 16 * 3 = 48 (ratios)
    cfg_a = SRDConfig(
        preset="fast",
        use_hadamard=True,
        hadamard_k=64,
        hadamard_n=16,
        use_n_banding=True,
        n_band_group_mult=3,
        n_band_dense_top_frac=0.0,
        codebook_path=cb_path,
        device="cuda:0",
    )
    q_a = quantize_linear_weight(W_a, tp_i8, cfg_a, row_sensitivity=sens_a, layer_name="tp_64x16_h3")
    assert (q_a.had_k, q_a.had_n) == (64, 16)
    assert q_a.band_align == 48
    assert q_a.band_meta is not None
    for bm in q_a.band_meta:
        assert (int(bm["end"]) - int(bm["start"])) % 48 == 0

    # Case B: 64x32 with n_band_group_mult=2 -> band_align = 32 * 2 = 64 and explicit n_band_widths
    N_b = 512
    W_b = torch.randn((N_b, K), generator=g, dtype=torch.float32) * 0.05
    bias_b = torch.randn((N_b,), generator=g, dtype=torch.float32) * 0.02
    x = torch.randn((4, K), generator=g, dtype=torch.float32)
    sens_b = torch.linspace(1.0, 10.0, N_b, dtype=torch.float32)
    cfg_b = SRDConfig(
        preset="fast",
        use_hadamard=True,
        hadamard_k=64,
        hadamard_n=32,
        use_n_banding=True,
        n_band_group_mult=2,
        n_band_dense_top_frac=0.02,  # ceil(512*0.02)=11 -> aligned to 64
        n_band_widths=(64, 128, 256),
        codebook_path=cb_path,
        device="cuda:0",
    )
    q_b = quantize_linear_weight(W_b, tp_i8, cfg_b, row_sensitivity=sens_b, layer_name="tp_64x32_h2")
    assert (q_b.had_k, q_b.had_n) == (64, 32)
    assert q_b.band_align == 64
    assert q_b.dense_q_i8 is not None and q_b.dense_q_i8.shape == (64, K)
    assert q_b.band_meta is not None
    preset_totals: dict[str, int] = {}
    for bm in q_b.band_meta:
        w_cur = int(bm["end"]) - int(bm["start"])
        assert w_cur % 64 == 0
        p_cur = str(bm["preset"])
        preset_totals[p_cur] = preset_totals.get(p_cur, 0) + w_cur
    assert preset_totals == {"dense_int8": 64, "quality": 64, "balanced": 128, "fast": 256}

    packed_b = SRDLinear.from_quantized(q_b, tp_biased_u32, bias=bias_b, use_wmma=False)
    assert packed_b.band_align == 64
    y_off = F.linear(x, q_b.w_hat, bias_b)
    y_pck = packed_b(x)
    assert float((y_pck - y_off).abs().max().item()) < 1e-4

    with tempfile.TemporaryDirectory() as tmp:
        export_srd_safetensors(nn.Sequential(packed_b), tmp, tp_i8=tp_i8, cfg=cfg_b)
        m_rel = nn.Sequential(nn.Linear(K, N_b, bias=True))
        load_srd_safetensors(tmp, m_rel, device="cpu")
        assert isinstance(m_rel[0], SRDLinear)
        assert (m_rel[0].had_k, m_rel[0].had_n) == (64, 32)
        assert m_rel[0].band_align == 64
        assert m_rel[0].su is not None and m_rel[0].su.dtype == torch.float16
        assert m_rel[0].sv is not None and m_rel[0].sv.dtype == torch.float16
        assert torch.equal(m_rel(x), y_pck)
