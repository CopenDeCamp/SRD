"""Unit and regression tests for PoC 1 and PoC 2 (2A + 2B) (beat EXL3-INT8)."""
from __future__ import annotations

import copy
import math
from pathlib import Path
import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from srd_quark_plugin import (
    PRECISION_PRESETS,
    SRDConfig,
    SRDLinear,
    block_ldl,
    build_srd_grid_lut,
    decode_srd_numpy,
    encode_srd_fast,
    hessian_weighted_error,
    load_srd_lib,
    load_srd_safetensors,
    mm64,
    pack_biased_tp_u32,
    pack_wmma_tiles,
    quantize_codebook,
    quantize_linear_weight,
    quantize_model_streaming,
    sum64,
    sum64_rows,
    wmma_gemm_srd,
)
from srd_quark_plugin.codec import CODEBOOK_SIZE, PRESETS


def _cuda_available() -> bool:
    return torch.cuda.is_available()


def _make_quick_tp_i8(seed: int = 2026) -> np.ndarray:
    rng = np.random.default_rng(seed)
    c = rng.standard_normal((CODEBOOK_SIZE, 4)).astype(np.float32) * 0.5
    return quantize_codebook(c, float(PRESETS["raw0"]["scale_fp16"]), float(PRESETS["raw0"]["sp"]))


def _make_synthetic_layer(kind: str, n: int = 512, k: int = 512, seed: int = 42):
    rng = np.random.default_rng(seed)
    if kind == "correlated_acts":
        W = (rng.standard_normal((n, k)) / math.sqrt(k)).astype(np.float32)
        rank = 32
        u = rng.standard_normal((1024, rank))
        v = rng.standard_normal((rank, k)) / math.sqrt(rank)
        X = (u @ v + 0.1 * rng.standard_normal((1024, k))).astype(np.float32)
    elif kind == "channel_outliers":
        W = (rng.standard_normal((n, k)) / math.sqrt(k)).astype(np.float32)
        W[:, :8] *= 12.0
        X = rng.standard_normal((1024, k)).astype(np.float32)
        X[:, :16] *= 8.0
    else:
        raise ValueError(f"Unknown synthetic kind={kind!r}")
    w_t = torch.from_numpy(W)
    x64 = torch.from_numpy(X.astype(np.float64))
    H = (mm64(x64.T.contiguous(), x64) / float(x64.shape[0])).to(torch.float32)
    sq = sum64_rows((x64 * x64).transpose(0, 1).contiguous())
    act_rms = torch.sqrt((sq / float(x64.shape[0])).clamp_min(1e-16)).to(torch.float32)
    return w_t, H, act_rms


class _MiniRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.to(torch.float32)
        rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * rms).to(x.dtype) * self.weight


class _MiniTransformerBlock(nn.Module):
    """Small Transformer block with RMSNorm + Self-Attention + SwiGLU MLP."""

    def __init__(self, hidden: int = 128, inter: int = 256, n_heads: int = 4) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = hidden // n_heads
        self.input_layernorm = _MiniRMSNorm(hidden)
        self.q_proj = nn.Linear(hidden, hidden, bias=False)
        self.k_proj = nn.Linear(hidden, hidden, bias=False)
        self.v_proj = nn.Linear(hidden, hidden, bias=False)
        self.o_proj = nn.Linear(hidden, hidden, bias=False)
        self.post_attention_layernorm = _MiniRMSNorm(hidden)
        self.gate_proj = nn.Linear(hidden, inter, bias=False)
        self.up_proj = nn.Linear(hidden, inter, bias=False)
        self.down_proj = nn.Linear(inter, hidden, bias=False)

    def forward(self, hidden_states: torch.Tensor, **kwargs) -> torch.Tensor:
        B, S, D = hidden_states.shape
        h = self.input_layernorm(hidden_states)
        q = self.q_proj(h).view(B, S, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(B, S, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(B, S, self.n_heads, self.head_dim).transpose(1, 2)
        attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, S, D)
        hidden_states = hidden_states + self.o_proj(attn_out)

        h2 = self.post_attention_layernorm(hidden_states)
        mlp = F.silu(self.gate_proj(h2)) * self.up_proj(h2)
        hidden_states = hidden_states + self.down_proj(mlp)
        return hidden_states


class _MiniTransformerLM(nn.Module):
    def __init__(self, vocab: int = 256, hidden: int = 128, inter: int = 256, n_layers: int = 2) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, hidden)
        self.layers = nn.ModuleList([_MiniTransformerBlock(hidden, inter) for _ in range(n_layers)])
        self.norm = _MiniRMSNorm(hidden)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False) -> torch.Tensor:
        h = self.embed_tokens(input_ids)
        for layer in self.layers:
            h = layer(h, use_cache=use_cache)
        return self.lm_head(self.norm(h))


# ---------------------------------------------------------------------------
# PoC 2A: LDLQ pre-scale grid search + Schur-complement d_diag exactness
# ---------------------------------------------------------------------------


def test_block_ldl_return_d_diag_matches_schur_complement() -> None:
    g = torch.Generator().manual_seed(101)
    K = 128
    u = torch.randn((K, K), generator=g, dtype=torch.float64) * (1.0 / math.sqrt(K))
    H = mm64(u.T.contiguous(), u) + 0.05 * torch.eye(K, dtype=torch.float64)

    L_2, Hw_2 = block_ldl(H, block_size=32, damp=0.01, math_mode="exact")
    L_3, Hw_3, d_diag = block_ldl(H, block_size=32, damp=0.01, math_mode="exact", return_d_diag=True)

    assert torch.equal(L_2, L_3)
    assert torch.equal(Hw_2, Hw_3)
    assert d_diag.shape == (K,)
    assert bool((d_diag > 0.0).all())

    # Verify exact identity: D = L^{-1} H_work L^{-T} has diagonal equal to d_diag.
    L_inv = torch.linalg.inv(L_3)
    D_mat = mm64(mm64(L_inv, Hw_3), L_inv.T.contiguous())
    expected_diag = torch.diag(D_mat)
    max_rel = float(((d_diag - expected_diag).abs() / expected_diag.abs().clamp_min(1e-12)).max().item())
    assert max_rel < 1e-12


@pytest.mark.parametrize("kind", ["correlated_acts", "channel_outliers"])
def test_poc2a_ldlq_scale_grid_non_degradation(kind: str) -> None:
    if not _cuda_available():
        pytest.skip("CUDA/HIP required")

    tp_i8 = _make_quick_tp_i8(seed=2026)
    W, H, act_rms = _make_synthetic_layer(kind, n=512, k=512, seed=42)

    cfg_base = SRDConfig(
        preset="balanced",
        use_hadamard=True,
        hadamard_k=128,
        hadamard_n=16,
        use_ldlq=True,
        scale_refit=True,
        device="cuda:0",
    )
    cfg_grid = SRDConfig(
        preset="balanced",
        use_hadamard=True,
        hadamard_k=128,
        hadamard_n=16,
        use_ldlq=True,
        ldlq_scale_grid=(0.95, 1.00, 1.05, 1.10),
        ldlq_scale_grid_sample_rows=64,
        scale_refit=True,
        device="cuda:0",
    )
    cfg_unit = SRDConfig(
        preset="balanced",
        use_hadamard=True,
        hadamard_k=128,
        hadamard_n=16,
        use_ldlq=True,
        ldlq_scale_grid=(1.00,),
        ldlq_scale_grid_sample_rows=64,
        scale_refit=True,
        device="cuda:0",
    )

    q_base = quantize_linear_weight(W, tp_i8, cfg_base, act_rms=act_rms, hessian=H, layer_name=kind)
    q_grid = quantize_linear_weight(W, tp_i8, cfg_grid, act_rms=act_rms, hessian=H, layer_name=kind)
    q_unit = quantize_linear_weight(W, tp_i8, cfg_unit, act_rms=act_rms, hessian=H, layer_name=kind)

    # Single-point grid=(1.0,) must be bit-identical to ldlq_scale_grid=None.
    assert np.array_equal(q_base.payloads, q_unit.payloads)
    assert np.array_equal(q_base.scales, q_unit.scales)

    err_base = hessian_weighted_error(W, q_base.w_hat, H, device="cuda:0", math_mode="exact")
    err_grid = hessian_weighted_error(W, q_grid.w_hat, H, device="cuda:0", math_mode="exact")
    # Allow tiny sampling variance (64 / 512 rows) at most 0.5% while ensuring no degradation.
    assert err_grid <= err_base * 1.005


# ---------------------------------------------------------------------------
# PoC 2B: Intra-block diagonal Hessian weighted encode
# ---------------------------------------------------------------------------


def test_poc2b_weighted_encode_bit_exact_determinism_and_wmma() -> None:
    if not _cuda_available():
        pytest.skip("CUDA/HIP required")

    tp_i8 = _make_quick_tp_i8(seed=1103)
    tp_biased_u32 = pack_biased_tp_u32(tp_i8)
    scale = float(PRESETS["raw0"]["scale_fp16"])
    dev = torch.device("cuda:0")
    lut_cache = build_srd_grid_lut(tp_i8, k_grid=2, device=dev)
    lib = load_srd_lib()

    rng = np.random.default_rng(777)
    B = 256
    X = rng.standard_normal((B, 32)).astype(np.float32)

    # 1. col_weights_32=None is bit-identical to default unweighted call.
    pay_unw_1, err_unw_1 = encode_srd_fast(
        X, tp_i8, scale, dmode=0, preset="balanced", lut_cache=lut_cache, lib=lib, device=dev, refine_M=8
    )
    pay_unw_2, err_unw_2 = encode_srd_fast(
        X,
        tp_i8,
        scale,
        dmode=0,
        preset="balanced",
        lut_cache=lut_cache,
        lib=lib,
        device=dev,
        refine_M=8,
        col_weights_32=None,
    )
    assert np.array_equal(pay_unw_1, pay_unw_2)
    assert np.array_equal(err_unw_1, err_unw_2)

    # 2. Strong 10:1 weight skew: weighted encode strictly lowers weighted MSE & is 100% deterministic.
    w32 = np.array([10.0] * 16 + [1.0] * 16, dtype=np.float32)
    pay_w_1, _ = encode_srd_fast(
        X,
        tp_i8,
        scale,
        dmode=0,
        preset="balanced",
        lut_cache=lut_cache,
        lib=lib,
        device=dev,
        refine_M=8,
        col_weights_32=w32,
    )
    pay_w_2, _ = encode_srd_fast(
        X,
        tp_i8,
        scale,
        dmode=0,
        preset="balanced",
        lut_cache=lut_cache,
        lib=lib,
        device=dev,
        refine_M=8,
        col_weights_32=w32,
    )
    assert np.array_equal(pay_w_1, pay_w_2), "Weighted encode must be 100% deterministic"

    q_unw = decode_srd_numpy(pay_unw_1, tp_biased_u32, 0).astype(np.float64) * scale
    q_w = decode_srd_numpy(pay_w_1, tp_biased_u32, 0).astype(np.float64) * scale
    x64 = X.astype(np.float64)
    w64 = w32.astype(np.float64)[None, :]
    wmse_unw = sum64(w64 * (x64 - q_unw) ** 2) / float(X.size)
    wmse_w = sum64(w64 * (x64 - q_w) ** 2) / float(X.size)
    assert wmse_w < wmse_unw, f"Expected weighted MSE {wmse_w} < unweighted MSE {wmse_unw}"

    # 3. SRDLinear.dequantize_codes() and wmma_gemm_srd decode weighted payloads with max_diff = 0.
    N, K = 64, 128
    W_test = rng.standard_normal((N, K)).astype(np.float32) * 0.1
    pay_nk, _ = encode_srd_fast(
        W_test.reshape(N * (K // 32), 32),
        tp_i8,
        scale,
        dmode=0,
        preset="balanced",
        lut_cache=lut_cache,
        lib=lib,
        device=dev,
        refine_M=8,
        col_weights_32=w32,
    )
    pay_nk = pay_nk.reshape(N, K // 32, 4)
    q_ref = decode_srd_numpy(pay_nk.reshape(-1, 4), tp_biased_u32, 0).reshape(N, K)

    mod = SRDLinear(in_features=K, out_features=N, dmode=0, scale_mode="fixed", use_wmma=True)
    mod.weight_payload.copy_(torch.from_numpy(np.ascontiguousarray(pay_nk).view(np.int32).copy()))
    mod.tp_biased.copy_(torch.from_numpy(tp_biased_u32.view(np.int32).copy()))
    mod.scales.fill_(scale)
    mod = mod.to(dev)

    q_dec = mod.dequantize_codes(lib=lib).cpu().numpy()
    assert int(np.max(np.abs(q_dec.astype(np.int32) - q_ref.astype(np.int32)))) == 0

    M = 32
    A_i8 = torch.randint(-64, 64, (M, K), dtype=torch.int8, device=dev)
    W_tiles = pack_wmma_tiles(mod.weight_payload)
    tp_biased_d = mod.tp_biased.contiguous()
    C_wmma = wmma_gemm_srd(A_i8, W_tiles, tp_biased_d, dmode=0, lib=lib).cpu().numpy()
    C_ref = A_i8.cpu().numpy().astype(np.int32) @ q_ref.astype(np.int32).T
    assert int(np.max(np.abs(C_wmma - C_ref))) == 0


# ---------------------------------------------------------------------------
# PoC 1: Block output MSE continuous-parameter finetuning
# ---------------------------------------------------------------------------


def test_poc1_block_finetune_guard_and_fp16_export_bit_exact(tmp_path: Path) -> None:
    if not _cuda_available():
        pytest.skip("CUDA/HIP required")

    torch.manual_seed(2026)
    model_orig = _MiniTransformerLM(vocab=128, hidden=128, inter=256, n_layers=2).eval()
    model_q = copy.deepcopy(model_orig)

    g = torch.Generator().manual_seed(99)
    calib_batches = [torch.randint(0, 128, (2, 32), generator=g) for _ in range(3)]
    eval_ids = torch.randint(0, 128, (2, 32), generator=g)

    tp_i8 = _make_quick_tp_i8(seed=2026)
    cb_path = tmp_path / "codebook_i8.npy"
    np.save(cb_path, tp_i8)

    cfg = SRDConfig(
        preset="fast",
        mode="packed",
        use_hadamard=True,
        hadamard_k=128,
        hadamard_n=16,
        use_ldlq=True,
        scale_refit=True,
        use_n_banding=True,
        n_band_dense_top_frac=0.125,
        use_block_finetune=True,
        block_finetune_steps=15,
        block_finetune_lr=5e-3,
        block_finetune_tune_rot_scales=True,
        scale_dtype="fp16",
        codebook_path=str(cb_path),
        device="cuda:0",
    )

    ckpt_dir = tmp_path / "ckpt"
    export_dir = tmp_path / "export"

    res = quantize_model_streaming(
        model_q,
        cfg,
        calib_batches,
        devices=["cuda:0"],
        checkpoint_dir=ckpt_dir,
        export_dir=export_dir,
    )

    assert len(res.block_finetune_stats) == 2
    accepted_any = False
    for b_idx, st in res.block_finetune_stats.items():
        assert math.isfinite(st["mse_before"])
        assert math.isfinite(st["mse_after"])
        if st["accepted"]:
            accepted_any = True
            assert st["mse_after"] < st["mse_before"]
            assert st["gain_db"] > 0.0
    assert accepted_any, f"Expected at least one block to improve with finetuning: {res.block_finetune_stats}"

    # Verify FP16 safetensors export -> load_srd_safetensors matches in-memory packed model bit-identically.
    model_reloaded = copy.deepcopy(model_orig)
    load_srd_safetensors(export_dir, model_reloaded, device="cuda:0")

    model_q.eval().to("cuda:0")
    model_reloaded.eval().to("cuda:0")
    with torch.no_grad():
        out_mem = model_q(eval_ids.to("cuda:0"))
        out_rel = model_reloaded(eval_ids.to("cuda:0"))
    max_diff = float((out_mem - out_rel).abs().max().item())
    assert max_diff == 0.0, f"Reloaded FP16 model drifted from in-memory packed model: max_diff={max_diff}"



# ---------------------------------------------------------------------------
# Opt-in precision preset ('base' vs 'fidelity' = PoC 1+2)
# ---------------------------------------------------------------------------


def test_precision_preset_opt_in_and_overrides() -> None:
    base = SRDConfig(use_hadamard=True, hadamard_k=128, hadamard_n=16, use_ldlq=True, use_n_banding=True)

    # 'base' preset leaves all fields untouched.
    cfg_base = base.with_precision_preset("base")
    assert cfg_base.to_dict() == base.to_dict()
    assert cfg_base.use_block_finetune is False
    assert cfg_base.ldlq_intra_block_hessian_weight is False
    assert cfg_base.ldlq_scale_grid is None

    # 'fidelity' preset enables PoC 1+2 without mutating the source config.
    cfg_fid = base.with_precision_preset("fidelity")
    assert base.use_block_finetune is False
    assert cfg_fid.ldlq_scale_grid == (0.96, 1.00, 1.04, 1.08)
    assert cfg_fid.ldlq_scale_grid_sample_rows == 32
    assert cfg_fid.ldlq_intra_block_hessian_weight is True
    assert cfg_fid.ldlq_weighted_refine_m == 4
    assert cfg_fid.use_block_finetune is True
    assert cfg_fid.block_finetune_steps == 30
    assert cfg_fid.block_finetune_lr == pytest.approx(3e-3)
    assert cfg_fid.block_finetune_max_batches == 16

    # Explicit overrides win over preset defaults.
    cfg_ov = base.with_precision_preset("fidelity", block_finetune_steps=15, block_finetune_lr=1e-3)
    assert cfg_ov.block_finetune_steps == 15
    assert cfg_ov.block_finetune_lr == pytest.approx(1e-3)
    assert cfg_ov.ldlq_intra_block_hessian_weight is True

    with pytest.raises(ValueError, match="Unknown precision preset"):
        base.with_precision_preset("nonexistent")

    # Verify CLI helper in scripts/quantize_streaming.py wires --precision-preset cleanly.
    import importlib.util

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "quantize_streaming.py"
    spec = importlib.util.spec_from_file_location("quantize_streaming_cli_test", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    parser = mod.build_parser()
    args_base = parser.parse_args(
        ["--model", "dummy", "--checkpoint-dir", "ckpt", "--use-hadamard", "--use-ldlq", "--use-n-banding"]
    )
    c_base = mod.build_config_from_args(args_base)
    assert c_base.use_block_finetune is False
    assert c_base.ldlq_scale_grid is None
    assert c_base.ldlq_intra_block_hessian_weight is False

    args_fid = parser.parse_args(
        [
            "--model",
            "dummy",
            "--checkpoint-dir",
            "ckpt",
            "--use-hadamard",
            "--use-ldlq",
            "--use-n-banding",
            "--precision-preset",
            "fidelity",
        ]
    )
    c_fid = mod.build_config_from_args(args_fid)
    for k, v in PRECISION_PRESETS["fidelity"].items():
        assert getattr(c_fid, k) == v

    args_ov = parser.parse_args(
        [
            "--model",
            "dummy",
            "--checkpoint-dir",
            "ckpt",
            "--precision-preset",
            "fidelity",
            "--block-finetune-steps",
            "20",
            "--ldlq-weighted-refine-m",
            "8",
        ]
    )
    c_ov = mod.build_config_from_args(args_ov)
    assert c_ov.use_block_finetune is True
    assert c_ov.block_finetune_steps == 20
    assert c_ov.ldlq_weighted_refine_m == 8
    assert c_ov.block_finetune_lr == pytest.approx(3e-3)
