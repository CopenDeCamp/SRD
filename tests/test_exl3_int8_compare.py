"""Tests for EXL3-INT8 (mul24) port and SRD vs EXL3-INT8 statistical comparison."""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (_REPO_ROOT / "src", _REPO_ROOT / "research", _REPO_ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from compare_srd_vs_exl3 import (  # noqa: E402
    compare_layers,
    compute_error_stats,
    run_gaussian_benchmark,
)
from exl3_int8 import (  # noqa: E402
    MUL24,
    decode_q,
    decode_trellis_int8,
    load_exl3_int8_lib,
    pack_trellis_exl3_int8,
    quantize_linear_exl3_int8,
    quantize_tiles_exl3_int8,
    states,
)
from srd_quark_plugin.numeric import mm64  # noqa: E402

_SCRATCH_CB = Path(
    "/home/zen/.gemini/antigravity-acp/brain/"
    "30d4b16c-d0fd-4687-a77e-ee615fc0de8a/scratch/tp_unit_1103.npy"
)


def _cuda_available() -> bool:
    return torch.cuda.is_available()


def test_exl3_int8_kernel_pack_and_decode_exact() -> None:
    if not _cuda_available():
        return
    lib = load_exl3_int8_lib()
    assert int(lib.exl3_int8_mul1_multiplier()) == MUL24

    rng = np.random.default_rng(2026)
    tiles_np = rng.standard_normal((16, 256)).astype(np.float32) * 0.8
    tiles_gpu = torch.from_numpy(tiles_np).cuda()

    # 1. Exact INT8-scored Viterbi -> packed trellis -> exl3_int8_ref.states & decode_q must bit-match.
    _, q_idx = quantize_tiles_exl3_int8(tiles_gpu, K=4, half_bit=False, exact_int8_score=True, lib=lib)
    trellis = pack_trellis_exl3_int8(q_idx.reshape(4, 4, 256), K=4, half_bit=False, lib=lib)
    trellis_np = trellis.cpu().view(torch.uint16).numpy()

    unpacked_states = states(trellis_np).reshape(16, 256)
    assert np.array_equal(unpacked_states, q_idx.cpu().numpy()), "Packed trellis states mismatch!"

    q_i8 = decode_q(trellis_np, mult=MUL24)  # [64, 64]
    assert q_i8.shape == (64, 64) and q_i8.dtype == np.int8

    # 2. Half-bit (3.5 bpw, K=3, half_bit=True) roundtrip check.
    _, q_idx_hb = quantize_tiles_exl3_int8(tiles_gpu, K=3, half_bit=True, exact_int8_score=True, lib=lib)
    trellis_hb = pack_trellis_exl3_int8(q_idx_hb.reshape(4, 4, 256), K=3, half_bit=True, lib=lib)
    assert trellis_hb.shape == (4, 4, 16 * 3 + 8)
    unpacked_hb = states(trellis_hb.cpu().view(torch.uint16).numpy()).reshape(16, 256)
    assert np.array_equal(unpacked_hb, q_idx_hb.cpu().numpy()), "Half-bit trellis states mismatch!"


def test_exl3_int8_layer_uncal_and_ldlq_hessian() -> None:
    if not _cuda_available():
        return
    g = torch.Generator().manual_seed(42)
    N, K = 256, 256
    W = torch.randn((N, K), generator=g, dtype=torch.float32) * (1.0 / math.sqrt(K))

    # Low-rank correlated activations with separate held-out eval activations.
    v = torch.randn((16, K), generator=g, dtype=torch.float32) * (1.0 / math.sqrt(16))
    u_cal = torch.randn((512, 16), generator=g, dtype=torch.float32)
    u_ev = torch.randn((256, 16), generator=g, dtype=torch.float32)
    X_cal = mm64(u_cal, v).to(torch.float32) + 0.05 * torch.randn((512, K), generator=g, dtype=torch.float32)
    X_ev = mm64(u_ev, v).to(torch.float32) + 0.05 * torch.randn((256, K), generator=g, dtype=torch.float32)
    H = (mm64(X_cal.T.contiguous(), X_cal) / float(X_cal.shape[0])).to(torch.float32)

    res_u = quantize_linear_exl3_int8(W, K_bits=4, H=None, seed=0)
    res_h = quantize_linear_exl3_int8(W, K_bits=4, H=H, seed=0)

    assert res_u.used_hessian is False
    assert res_h.used_hessian is True
    assert res_u.trellis.shape == (K // 16, N // 16, 64)
    assert res_u.sqnr_db_int8 > 22.0, f"Unexpectedly low EXL3-INT8 SQNR: {res_u.sqnr_db_int8:.2f} dB"

    # Re-decoding saved trellis independently matches res_u.w_hat_int8 bit-for-bit.
    redecoded = decode_trellis_int8(res_u.trellis, suh=res_u.suh, svh=res_u.svh)
    assert torch.equal(redecoded, res_u.w_hat_int8)

    st_u = compute_error_stats(W, res_u.w_hat_int8, x_act=X_ev)
    st_h = compute_error_stats(W, res_h.w_hat_int8, x_act=X_ev)
    assert st_h["out_nmse"] < st_u["out_nmse"], (
        f"LDLQ Hessian should reduce held-out output NMSE ({st_h['out_nmse']:.6f} vs {st_u['out_nmse']:.6f})"
    )


def test_srd_vs_exl3_comparison_pipeline() -> None:
    if not _cuda_available():
        return
    cb_path = str(_SCRATCH_CB) if _SCRATCH_CB.is_file() else None

    # 1. Gaussian benchmark (256 blocks/seed = 512 blocks for fast test)
    g_res = run_gaussian_benchmark(
        codebook_path=cb_path,
        srd_presets=("fast",),
        dmode=0,
        blocks_per_seed=256,
        device="cuda:0",
    )
    assert g_res["num_blocks"] == 512
    assert "srd_fast_raw0" in g_res["methods"]
    assert "exl3_int8_mul24_shelf" in g_res["methods"]
    assert "exl3_int8_mul24_exact_i8" in g_res["methods"]
    assert g_res["methods"]["exl3_int8_mul24_shelf"]["mse"] < 0.0052
    pd_key = "srd_fast_raw0_vs_exl3_int8_mul24_shelf"
    assert pd_key in g_res["paired_vs_exl3_shelf"]
    assert g_res["paired_vs_exl3_shelf"][pd_key]["n"] == 512

    # 2. Layer comparison with activations (auto 75/25 calib/eval split)
    g = torch.Generator().manual_seed(9)
    w = torch.randn((128, 128), generator=g, dtype=torch.float32) * 0.1
    x = torch.randn((64, 128), generator=g, dtype=torch.float32)
    l_res = compare_layers(
        [("toy_128", w, x)],
        codebook_path=cb_path,
        srd_preset="fast",
        dmode=0,
        device="cuda:0",
    )
    layer0 = l_res["per_layer"][0]
    assert layer0["n_calib"] == 48 and layer0["n_eval"] == 16
    methods = layer0["methods"]
    assert set(methods.keys()) == {
        "srd_per_channel",
        "srd_per_channel_sin",
        "srd_per_128",
        "exl3_int8_uncal",
        "exl3_int8_ldlq",
    }
    for m in methods.values():
        assert math.isfinite(m["nmse"]) and m["sqnr_db"] > 15.0
        assert math.isfinite(m["out_nmse"])
    assert "srd_per_channel_vs_exl3_int8_uncal" in l_res["overall_paired"]


if __name__ == "__main__":
    tests = [
        test_exl3_int8_kernel_pack_and_decode_exact,
        test_exl3_int8_layer_uncal_and_ldlq_hessian,
        test_srd_vs_exl3_comparison_pipeline,
    ]
    t0 = time.perf_counter()
    passed = 0
    for fn in tests:
        ts = time.perf_counter()
        fn()
        print(f"PASS {fn.__name__} ({time.perf_counter() - ts:.2f}s)")
        passed += 1
    print(f"{passed} passed in {time.perf_counter() - t0:.2f}s")
