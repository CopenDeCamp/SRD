"""Comprehensive tests for src/srd_quark_plugin (SRD AMD Quark plugin)."""
from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from srd_quark_plugin import (
    ACTIVATION_FORMAT,
    CODEBOOK_SIZE,
    PRESETS,
    SRD_ALGO_CONFIG_MAP,
    SRD_FORMAT_VERSION,
    Blocked,
    SRDConfig,
    SRDLinear,
    SRDProcessor,
    aggregate,
    build_srd_grid_lut,
    build_teacher,
    capture_activations,
    capture_to_act_rms,
    compare,
    count_srd_isa,
    decode_srd_gpu,
    decode_srd_numpy,
    decode_srd_reference,
    dot64,
    effective_bits,
    encode_srd_fast,
    evaluate_model,
    f64,
    layer_mse,
    layer_nmse,
    load_capture,
    load_srd_lib,
    load_srd_safetensors,
    load_teacher,
    logits_metrics,
    mm64,
    mv64,
    nmse,
    ordered_gemm_cpu,
    ordered_sum_cpu,
    ordered_sum_hip,
    pack_biased_tp_u32,
    pack_srd_block,
    paired_difference,
    quantize_codebook,
    quantize_linear_weight,
    read_corpus,
    save_capture,
    save_teacher,
    split_hash,
    sqnr_db,
    sum64,
    sum64_rows,
    unpack_srd_block,
)

# Use cached real 4D unit codebook if available; otherwise synthesize a valid deterministic codebook.
_SCRATCH_CB = Path(
    "/home/zen/.gemini/antigravity-acp/brain/"
    "30d4b16c-d0fd-4687-a77e-ee615fc0de8a/scratch/tp_unit_1103.npy"
)
_REPO_ROOT = Path(__file__).resolve().parents[1]
_RAW0_SP = float(PRESETS["raw0"]["sp"])
_RAW0_SCALE = float(PRESETS["raw0"]["scale_fp16"])


def _get_test_codebook(scale: float = _RAW0_SCALE, sp: float = _RAW0_SP) -> tuple[np.ndarray, str]:
    if _SCRATCH_CB.is_file():
        tp_unit = np.load(_SCRATCH_CB)
        return quantize_codebook(tp_unit, scale, sp), str(_SCRATCH_CB)
    rng = np.random.default_rng(1103)
    tp_unit = rng.standard_normal((CODEBOOK_SIZE, 4)).astype(np.float32)
    tp_unit *= 1.0 / np.maximum(np.std(tp_unit), 1e-6)
    return quantize_codebook(tp_unit, scale, sp), ""


def _cuda_available() -> bool:
    return torch.cuda.is_available()


class _DictDataset(Dataset):
    def __init__(self, batches: list[torch.Tensor]) -> None:
        self._batches = batches

    def __len__(self) -> int:
        return len(self._batches)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {"input_ids": self._batches[idx]}


class _ToyMLP(nn.Module):
    def __init__(self, hidden: int = 128) -> None:
        super().__init__()
        self.fc1 = nn.Linear(hidden, hidden * 2, bias=True)
        self.fc2 = nn.Linear(hidden * 2, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.silu(self.fc1(x)))


class _ToyTransformer(nn.Module):
    def __init__(self, vocab: int = 64, hidden: int = 128) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab, hidden)
        self.q_proj = nn.Linear(hidden, hidden, bias=True)
        self.k_proj = nn.Linear(hidden, hidden // 2, bias=False)
        self.mlp = _ToyMLP(hidden)
        self.odd_proj = nn.Linear(30, 16, bias=True)  # in_features % 32 != 0 -> must be skipped
        self.lm_head = nn.Linear(hidden, vocab, bias=False)  # excluded by pattern

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        h = self.embed(input_ids)
        q = self.q_proj(h)
        _ = self.k_proj(h)
        h = h + 0.25 * q + 0.25 * self.mlp(h)
        _ = self.odd_proj(h[..., :30])
        return self.lm_head(h)


def _make_heterogeneous_weight(n: int, k: int, seed: int = 7) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    w = torch.randn((n, k), generator=g, dtype=torch.float32)
    row_scales = torch.exp(torch.linspace(-1.5, 1.5, n))  # ~20x row spread
    col_scales = torch.ones((k,), dtype=torch.float32)
    col_scales[: k // 8] = 6.0  # outlier input columns
    col_scales[k // 8 : k // 4] = 0.25
    return w * row_scales[:, None] * col_scales[None, :]


def _py_ascending_sum(vals: np.ndarray) -> float:
    acc = 0.0
    for v in vals.reshape(-1):
        acc += float(v)
    return acc


def test_config_validation_and_roundtrip() -> None:
    cfg = SRDConfig()
    assert cfg.name == "srd"
    assert cfg.dmode == 0
    assert cfg.scale_mode == "per_channel"
    assert cfg.mode == "offline"
    assert cfg.preset == "balanced"
    assert abs(cfg.resolved_base_scale() - _RAW0_SCALE) < 1e-12
    assert abs(cfg.resolved_sp() - _RAW0_SP) < 1e-12

    d = cfg.to_dict()
    cfg2 = SRDConfig.from_dict(d)
    assert cfg2 == cfg

    for bad_kwargs in [
        {"dmode": 2},
        {"preset": "invalid"},
        {"scale_mode": "per_block"},
        {"scale_dtype": "bf16"},
        {"scale_mode": "per_128", "group_size": 48},
        {"mode": "hybrid"},
        {"act_scale_alpha": 1.5},
        {"s_in_clip_min": 5.0, "s_in_clip_max": 2.0},
        {"batch_blocks": 0},
    ]:
        raised = False
        try:
            SRDConfig(**bad_kwargs)
        except ValueError:
            raised = True
        assert raised, f"Expected ValueError for {bad_kwargs}"

    assert set(SRD_ALGO_CONFIG_MAP.keys()) >= {"llama", "qwen2", "qwen3", "mistral"}


def test_ordered_sum_cpu_and_hip_bit_exact() -> None:
    assert ordered_sum_cpu.is_available(), f"ordered_sum_cpu unavailable: {ordered_sum_cpu.status()}"

    # Adversarial cancellation sequence: order changes result drastically.
    arr = np.array([1e16, 1.0, -1e16, 1.0, 0.25, -0.25, 1e-3, -1e-3], dtype=np.float64)
    expected = _py_ascending_sum(arr)
    assert sum64(arr) == expected

    # Multi-row matrix triggering OpenMP (>= 4096 rows) with varied magnitudes.
    rng = np.random.default_rng(202604)
    mat_np = rng.standard_normal((4096, 37)).astype(np.float64)
    mat_np[0, :8] = arr
    mat_np[1, :8] = arr[::-1]
    mat_t = torch.from_numpy(mat_np)

    cpu_rows = sum64_rows(mat_t)
    # Check spot rows bit-exactly against strict Python ascending loop.
    for r in (0, 1, 17, 2048, 4095):
        assert float(cpu_rows[r].item()) == _py_ascending_sum(mat_np[r]), f"row {r} mismatch"

    cpu_total = sum64(mat_t)
    assert cpu_total == _py_ascending_sum(mat_np)

    if _cuda_available():
        assert ordered_sum_hip.is_available(), f"ordered_sum_hip unavailable: {ordered_sum_hip.status()}"
        mat_gpu = mat_t.cuda()
        hip_rows = ordered_sum_hip.ordered_sum_rows64(mat_gpu).cpu()
        assert torch.equal(hip_rows, cpu_rows), "ordered_sum_hip rows must bit-match ordered_sum_cpu"
        hip_total = ordered_sum_hip.ordered_sum64(mat_gpu)
        assert hip_total == cpu_total, f"ordered_sum_hip scalar mismatch: {hip_total} vs {cpu_total}"


def test_ordered_gemm_cpu_and_numeric_bit_exact() -> None:
    assert ordered_gemm_cpu.is_available(), f"ordered_gemm_cpu unavailable: {ordered_gemm_cpu.status()}"

    rng = np.random.default_rng(99)
    for m, k, n in ((7, 19, 29), (25, 33, 41)):
        a_np = rng.standard_normal((m, k)).astype(np.float64)
        b_np = rng.standard_normal((k, n)).astype(np.float64)
        a_t = torch.from_numpy(a_np)
        b_t = torch.from_numpy(b_np)

        got = mm64(a_t, b_t)
        # Strict Python ascending reference for every cell on small matrix and spot cells on larger.
        check_rows = range(m) if m <= 8 else (0, 1, 7, 8, 23, 24)
        check_cols = range(n) if n <= 30 else (0, 1, 7, 8, 23, 24, 40)
        for i in check_rows:
            for j in check_cols:
                acc = 0.0
                for p in range(k):
                    acc += float(a_np[i, p]) * float(b_np[p, j])
                assert float(got[i, j].item()) == acc, f"mm64 mismatch at ({i},{j}) for {(m, k, n)}"

    # dot64 & mv64 bit-exactness
    u_np = rng.standard_normal(53).astype(np.float64)
    v_np = rng.standard_normal(53).astype(np.float64)
    exp_dot = 0.0
    for p in range(53):
        exp_dot += float(u_np[p]) * float(v_np[p])
    assert dot64(torch.from_numpy(u_np), torch.from_numpy(v_np)) == exp_dot

    mat_np = rng.standard_normal((11, 53)).astype(np.float64)
    mv_got = mv64(torch.from_numpy(mat_np), torch.from_numpy(v_np))
    for i in range(11):
        acc = 0.0
        for p in range(53):
            acc += float(mat_np[i, p]) * float(v_np[p])
        assert float(mv_got[i].item()) == acc

    # Blocked fail-closed on non-finite input
    raised = False
    try:
        f64(torch.tensor([1.0, float("nan")]))
    except Blocked:
        raised = True
    assert raised, "f64 must raise Blocked on NaN"

    # Layer metric wrappers
    x = np.array([[1.0, -1.0, 2.0, -2.0]], dtype=np.float64)
    recon = np.array([[0.9, -1.1, 2.1, -1.9]], dtype=np.float64)
    assert abs(layer_mse(x, recon) - 0.01) < 1e-12
    assert abs(layer_nmse(x, recon) - 0.01 / 2.5) < 1e-12
    assert sqnr_db(x, recon) > 23.0
    assert effective_bits(0.0625) == 2.0
    pd = paired_difference(np.array([1.0, 2.0, 3.0]), np.array([0.5, 1.5, 2.5]))
    assert abs(pd["mean"] - 0.5) < 1e-12
    assert abs(nmse(torch.from_numpy(x), torch.from_numpy(recon)) - 0.01 / 2.5) < 1e-12


def test_corpus_teacher_and_evaluate_pipeline() -> None:
    # 1. Exact tie-breaking and KLD parity between compare() and scalar logits_metrics().
    teacher_logits = torch.tensor(
        [
            [2.0, 2.0, 1.0, 0.5, -1.0, -2.0],  # tie at 0 & 1 -> smallest id 0 wins
            [0.1, 1.5, 1.5, 1.5, -0.2, 0.0],   # 3-way tie at 1, 2, 3 -> id 1 wins
            [-0.5, 0.2, 3.0, 1.0, 0.0, -1.0],
        ],
        dtype=torch.float64,
    )
    student_logits = torch.tensor(
        [
            [1.9, 2.0, 1.1, 0.4, -0.9, -2.1],  # student picks 1; teacher top1 (0) is rank 2 (in top-5)
            [0.0, 1.5, 1.5, 1.5, -0.3, 0.1],   # tie at 1, 2, 3 -> student also picks 1
            [-0.4, 0.3, 2.8, 1.2, 0.1, -0.9],
        ],
        dtype=torch.float64,
    )
    labels = torch.tensor([1, 2, 2], dtype=torch.long)
    teacher_lp = torch.log_softmax(teacher_logits, dim=-1)

    fast_res = compare(teacher_lp, student_logits, labels, teacher_logits, tail=2)
    ref_res = logits_metrics(
        teacher_logits,
        student_logits,
        labels.tolist(),
        [True, True, True],
        topk=5,
        margin_edges=(0.0, 1.0, float("inf")),
    )
    assert abs(fast_res["all"]["mean_kld_teacher_student"] - ref_res["mean_kld_teacher_student"]) < 1e-13
    assert fast_res["all"]["top1"] == ref_res["top1"]
    assert fast_res["all"]["teacher_top1_in_student_top5"] == ref_res["teacher_top1_in_student_topk"]
    assert abs(fast_res["all"]["ppl_student"] - ref_res["ppl_student"]) < 1e-12
    assert abs(fast_res["all"]["nmse_raw_logits"] - nmse(teacher_logits, student_logits)) < 1e-14
    assert fast_res["tail"]["tokens"] == 2

    # 2. Corpus -> teacher cache -> tamper check -> evaluate_model identity check.
    torch.manual_seed(1234)
    model = _ToyTransformer(vocab=64, hidden=128)
    model.eval()
    dev = torch.device("cuda:0" if _cuda_available() else "cpu")
    model = model.to(dev)

    with tempfile.TemporaryDirectory() as tmp:
        cdir = Path(tmp) / "corpus"
        cdir.mkdir()
        rows = [
            {"id": "d0", "input_ids": [1, 5, 10, 15, 20, 25, 30, 35, 40, 45]},
            {"id": "too_short", "input_ids": [7]},  # must be dropped
            {"id": "d1", "input_ids": [2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28]},
        ]
        (cdir / "val.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

        docs = read_corpus(cdir, "val", max_length=12)
        assert [d.id for d in docs] == ["d0", "d1"]
        assert docs[0].tokens == 10
        assert docs[1].tokens == 12
        h1 = split_hash(docs)
        assert len(h1) == 64 and h1 == split_hash(docs)

        parts_dir = Path(tmp) / "parts"
        cache_path = Path(tmp) / "teacher.pt"
        payload = build_teacher(
            model,
            docs,
            device=dev,
            logits_dtype=torch.float32,
            store_logits=True,
            parts_dir=parts_dir,
        )
        assert payload["tokens"] == (10 - 1) + (12 - 1)
        # Resume path from shards must produce identical teacher_hash.
        payload2 = build_teacher(
            model,
            docs,
            device=dev,
            logits_dtype=torch.float32,
            store_logits=True,
            parts_dir=parts_dir,
        )
        assert payload2["teacher_hash"] == payload["teacher_hash"]

        save_teacher(payload, cache_path)
        loaded = load_teacher(cache_path)
        assert loaded["teacher_hash"] == payload["teacher_hash"]

        # Tamper detection.
        tampered_path = Path(tmp) / "tampered.pt"
        tampered = copy.deepcopy(loaded)
        tampered["documents"][0]["logprobs"][0, 0] += 1e-3
        torch.save(tampered, tampered_path)
        raised = False
        try:
            load_teacher(tampered_path)
        except ValueError:
            raised = True
        assert raised, "load_teacher must detect tampered logprobs"

        # Identity evaluation: student == teacher -> KLD=0, Top1=1, Top5=1, NMSE=0.
        summary = evaluate_model(model, loaded["documents"], device=dev)
        assert summary["all"]["tokens"] == payload["tokens"]
        assert abs(summary["all"]["mean_kld_teacher_student"]) < 1e-7
        assert summary["all"]["top1"] == 1.0
        assert summary["all"]["teacher_top1_in_student_top5"] == 1.0
        assert summary["all"]["nmse_raw_logits"] == 0.0
        agg_check = aggregate(summary["per_document"])
        assert agg_check["all"]["mean_kld_teacher_student"] == summary["all"]["mean_kld_teacher_student"]


def test_capture_and_processor_integration() -> None:
    if not _cuda_available():
        return
    _, cb_path = _get_test_codebook()

    torch.manual_seed(55)
    base_model = _ToyTransformer(vocab=64, hidden=128).cuda()
    with torch.no_grad():
        base_model.q_proj.weight.copy_(_make_heterogeneous_weight(128, 128, seed=41).cuda())
        base_model.mlp.fc1.weight.copy_(_make_heterogeneous_weight(256, 128, seed=42).cuda())

    with tempfile.TemporaryDirectory() as tmp:
        cdir = Path(tmp) / "corpus"
        cdir.mkdir()
        rows = [
            {"id": "c0", "input_ids": [3, 6, 9, 12, 15, 18, 21, 24]},
            {"id": "c1", "input_ids": [4, 8, 12, 16, 20, 24, 28, 32]},
        ]
        (cdir / "calib.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        docs = read_corpus(cdir, "calib", max_length=16)

        target_names = ["q_proj", "k_proj", "mlp.fc1", "mlp.fc2"]
        cap = capture_activations(base_model, docs, target_names, device=torch.device("cuda:0"), max_rows=16)
        assert cap.tokens == 16
        assert set(cap.tensors.keys()) == set(target_names)
        rms_from_result = cap.to_act_rms()
        assert rms_from_result["q_proj"].shape == (128,)
        assert rms_from_result["mlp.fc2"].shape == (256,)

        cap_path = Path(tmp) / "capture.pt"
        save_capture(cap, cap_path)
        loaded_cap = load_capture(cap_path)
        assert loaded_cap["format"] == ACTIVATION_FORMAT
        rms_from_loaded = capture_to_act_rms(loaded_cap)
        for name in target_names:
            assert torch.equal(rms_from_result[name], rms_from_loaded[name])

        # Feed CaptureResult vs loaded capture dict into SRDProcessor -> bit-identical quantization!
        cfg = SRDConfig(
            dmode=0,
            preset="fast",
            scale_mode="per_channel",
            use_s_in=True,
            mode="packed",
            exclude_layers=["*lm_head*"],
            codebook_path=cb_path or None,
            codebook_samples=4096,
            codebook_iters=4,
        )
        m1 = copy.deepcopy(base_model)
        p1 = SRDProcessor(m1, cfg, calib_data=cap)
        p1.apply()

        m2 = copy.deepcopy(base_model)
        p2 = SRDProcessor(m2, cfg, calib_data=loaded_cap)
        p2.apply()

        for name in target_names:
            assert p1.layer_stats[name]["used_act_rms"] is True
            assert p2.layer_stats[name]["used_act_rms"] is True
        assert torch.equal(m1.q_proj.weight_payload, m2.q_proj.weight_payload)
        assert torch.equal(m1.q_proj.scales, m2.q_proj.scales)
        assert torch.equal(m1.q_proj.s_in, m2.q_proj.s_in)


def test_codec_pack_unpack_and_decode_bit_exact() -> None:
    rng = np.random.default_rng(42)
    tp_i8, _ = _get_test_codebook()
    tp_biased_u32 = pack_biased_tp_u32(tp_i8)

    B = 128
    payloads = np.empty((B, 4), dtype=np.uint32)
    for b in range(B):
        u = int(rng.integers(0, 1 << 32, dtype=np.uint64))
        priv = rng.integers(0, CODEBOOK_SIZE, size=8, dtype=np.uint32)
        packed = pack_srd_block(u, priv)
        u2, priv2 = unpack_srd_block(packed)
        assert u2 == u
        assert np.array_equal(priv2, priv)
        payloads[b] = packed

    for dmode in (0, 1):
        ref = decode_srd_reference(payloads, tp_biased_u32, dmode)
        np_dec = decode_srd_numpy(payloads, tp_biased_u32, dmode)
        assert np.array_equal(ref, np_dec), f"CPU reference vs numpy mismatch for dmode={dmode}"

        if _cuda_available():
            pay_d = torch.from_numpy(payloads.view(np.int32).copy()).cuda()
            tp_d = torch.from_numpy(tp_biased_u32.view(np.int32).copy()).cuda()
            gpu_dec = decode_srd_gpu(pay_d, tp_d, dmode).cpu().numpy()
            assert np.array_equal(ref, gpu_dec), f"CPU reference vs GPU decode mismatch for dmode={dmode}"

    if _cuda_available():
        isa = count_srd_isa()
        assert "srd_raw0_i8" in isa
        assert isa["srd_raw0_i8"]["inst_per_weight"] <= 2.25, f"Unexpected ISA: {isa['srd_raw0_i8']}"


def test_fast_encoder_determinism_and_quality() -> None:
    if not _cuda_available():
        return
    tp_i8, cb_path = _get_test_codebook()
    tp_biased_u32 = pack_biased_tp_u32(tp_i8)
    lib = load_srd_lib()
    lut = build_srd_grid_lut(tp_i8, k_grid=2, device="cuda:0")

    rng = np.random.default_rng(2026)
    x = rng.standard_normal((256, 32)).astype(np.float32)

    p1, e1 = encode_srd_fast(x, tp_i8, _RAW0_SCALE, dmode=0, preset="balanced", lut_cache=lut, lib=lib)
    p2, e2 = encode_srd_fast(x, tp_i8, _RAW0_SCALE, dmode=0, preset="balanced", lut_cache=lut, lib=lib)
    assert np.array_equal(p1, p2), "Fast encoder must be strictly bit-deterministic"
    assert np.array_equal(e1, e2)

    q = decode_srd_numpy(p1, tp_biased_u32, dmode=0).astype(np.float32) * _RAW0_SCALE
    mse = layer_mse(x, q)
    if cb_path:
        # Real 4D unit codebook on N(0,1) achieves ~0.00442 MSE (> 23.5 dB SQNR)
        assert mse < 0.0052, f"Expected unit-Gaussian MSE < 0.0052, got {mse:.6f}"
    else:
        assert mse < 0.03, f"Expected finite reasonable MSE, got {mse:.6f}"


def test_scale_modes_heterogeneous_channels() -> None:
    if not _cuda_available():
        return
    tp_i8, _ = _get_test_codebook()
    lut = build_srd_grid_lut(tp_i8, k_grid=2, device="cuda:0")
    lib = load_srd_lib()
    tp_biased_d = torch.from_numpy(pack_biased_tp_u32(tp_i8).view(np.int32).copy()).cuda()

    W = _make_heterogeneous_weight(64, 256, seed=11)

    q_fixed = quantize_linear_weight(
        W, tp_i8, SRDConfig(scale_mode="fixed", preset="balanced"),
        lut_cache=lut, tp_biased_d=tp_biased_d, lib=lib,
    )
    q_pc = quantize_linear_weight(
        W, tp_i8, SRDConfig(scale_mode="per_channel", use_s_in=False, preset="balanced"),
        lut_cache=lut, tp_biased_d=tp_biased_d, lib=lib,
    )
    q_pc_sin = quantize_linear_weight(
        W, tp_i8, SRDConfig(scale_mode="per_channel", use_s_in=True, preset="balanced"),
        lut_cache=lut, tp_biased_d=tp_biased_d, lib=lib,
    )
    q_p128 = quantize_linear_weight(
        W, tp_i8, SRDConfig(scale_mode="per_128", group_size=128, preset="balanced"),
        lut_cache=lut, tp_biased_d=tp_biased_d, lib=lib,
    )

    assert q_fixed.scales.shape == (1,)
    assert q_pc.scales.shape == (64,)
    assert q_pc.s_in is None
    assert q_pc_sin.scales.shape == (64,)
    assert q_pc_sin.s_in is not None and q_pc_sin.s_in.shape == (256,)
    assert float(q_pc_sin.s_in.min()) >= 0.25 - 1e-6
    assert float(q_pc_sin.s_in.max()) <= 4.0 + 1e-6
    assert q_p128.scales.shape == (64, 2)

    assert q_pc.sqnr_db > q_fixed.sqnr_db + 5.0, (
        f"per_channel ({q_pc.sqnr_db:.2f} dB) should strongly beat fixed ({q_fixed.sqnr_db:.2f} dB)"
    )
    assert q_pc_sin.sqnr_db > q_pc.sqnr_db + 1.5, (
        f"per_channel+s_in ({q_pc_sin.sqnr_db:.2f} dB) should beat per_channel ({q_pc.sqnr_db:.2f} dB) on outlier cols"
    )
    assert q_p128.sqnr_db > q_pc.sqnr_db, (
        f"per_128 ({q_p128.sqnr_db:.2f} dB) should beat per_channel ({q_pc.sqnr_db:.2f} dB) on non-stationary groups"
    )


def test_srd_linear_forward_exact_and_wmma() -> None:
    if not _cuda_available():
        return
    tp_i8, _ = _get_test_codebook()
    lut = build_srd_grid_lut(tp_i8, k_grid=2, device="cuda:0")
    lib = load_srd_lib()

    lin = nn.Linear(256, 64, bias=True).cuda()
    with torch.no_grad():
        lin.weight.copy_(_make_heterogeneous_weight(64, 256, seed=19).cuda())
        lin.bias.copy_(torch.linspace(-0.5, 0.5, 64, device="cuda"))

    cfg = SRDConfig(scale_mode="per_channel", use_s_in=True, preset="balanced", use_wmma=False)
    mod, q = SRDLinear.from_linear(lin, tp_i8, cfg, lut_cache=lut, lib=lib)

    # Exact dequantized weight match.
    w_rec = mod.dequantize_weight(dtype=torch.float32, include_s_in=True).cpu()
    assert (w_rec - q.w_hat).abs().max().item() < 1e-6

    # CPU vs GPU code decode bit-exactness.
    codes_gpu = mod.dequantize_codes().cpu()
    codes_cpu = copy.deepcopy(mod).cpu().dequantize_codes()
    assert torch.equal(codes_gpu, codes_cpu)

    # Exact effective bpw accounting.
    expected_bpw = 4.0 + (64 * 16 + 256 * 32) / float(64 * 256)
    assert abs(mod.effective_bpw() - expected_bpw) < 1e-12

    # Exact dequant forward (both 2D non-multiple-of-16 and 3D).
    g = torch.Generator(device="cuda").manual_seed(123)
    x2 = torch.randn((17, 256), generator=g, device="cuda", dtype=torch.float32)
    x3 = torch.randn((2, 13, 256), generator=g, device="cuda", dtype=torch.float32)
    ref2 = F.linear(x2, q.w_hat.cuda(), lin.bias)
    ref3 = F.linear(x3, q.w_hat.cuda(), lin.bias)
    out2 = mod(x2)
    out3 = mod(x3)
    assert (out2 - ref2).abs().max().item() < 1e-4
    assert (out3 - ref3).abs().max().item() < 1e-4

    # Fused gfx1201 WMMA INT8 forward (non-multiple-of-16 M=17 padding AND M=32).
    mod.use_wmma = True
    out2_wmma = mod(x2)
    assert out2_wmma.shape == ref2.shape
    cos2 = F.cosine_similarity(out2_wmma.reshape(-1), ref2.reshape(-1), dim=0).item()
    assert cos2 > 0.999, f"WMMA M=17 cosine similarity too low: {cos2:.6f}"

    x32 = torch.randn((32, 256), generator=g, device="cuda", dtype=torch.float32)
    ref32 = F.linear(x32, q.w_hat.cuda(), lin.bias)
    out32_wmma = mod(x32)
    cos32 = F.cosine_similarity(out32_wmma.reshape(-1), ref32.reshape(-1), dim=0).item()
    assert cos32 > 0.999, f"WMMA M=32 cosine similarity too low: {cos32:.6f}"


def test_processor_offline_packed_and_safetensors_roundtrip() -> None:
    if not _cuda_available():
        return
    _, cb_path = _get_test_codebook()

    torch.manual_seed(77)
    base_model = _ToyTransformer(vocab=64, hidden=128).cuda()
    # Inject heterogeneous column scales so s_in calibration is clearly exercised.
    with torch.no_grad():
        base_model.q_proj.weight.copy_(_make_heterogeneous_weight(128, 128, seed=31).cuda())
        base_model.mlp.fc1.weight.copy_(_make_heterogeneous_weight(256, 128, seed=32).cuda())

    orig_lm_head = base_model.lm_head.weight.detach().clone()
    orig_odd = base_model.odd_proj.weight.detach().clone()

    calib_ids = [torch.randint(0, 64, (2, 16)) for _ in range(3)]
    calib_loader = DataLoader(_DictDataset(calib_ids), batch_size=None)
    test_ids = torch.randint(0, 64, (2, 12), device="cuda")

    with tempfile.TemporaryDirectory() as tmp:
        offline_dir = Path(tmp) / "offline_ckpt"
        packed_dir = Path(tmp) / "packed_ckpt"

        # 1. Offline mode + safetensors export.
        model_offline = copy.deepcopy(base_model)
        cfg_off = SRDConfig(
            dmode=0,
            preset="fast",
            scale_mode="per_channel",
            use_s_in=False,
            mode="offline",
            exclude_layers=["*lm_head*"],
            codebook_path=cb_path or None,
            codebook_samples=4096,
            codebook_iters=4,
            export_dir=str(offline_dir),
        )
        proc_off = SRDProcessor(model_offline, cfg_off)
        proc_off.apply()

        expected_layers = {"q_proj", "k_proj", "mlp.fc1", "mlp.fc2"}
        assert set(proc_off.layer_stats.keys()) == expected_layers
        assert isinstance(model_offline.q_proj, nn.Linear)
        assert isinstance(model_offline.mlp.fc1, nn.Linear)
        assert torch.equal(model_offline.lm_head.weight, orig_lm_head)
        assert torch.equal(model_offline.odd_proj.weight, orig_odd)
        assert (offline_dir / "srd_model.safetensors").is_file()
        assert (offline_dir / "srd_config.json").is_file()

        cfg_json = json.loads((offline_dir / "srd_config.json").read_text())
        assert cfg_json["format_version"] == SRD_FORMAT_VERSION
        assert set(cfg_json["quantized_layers"].keys()) == expected_layers

        # Reload offline-exported packed checkpoint into a fresh model and compare forward output.
        reloaded_from_off = _ToyTransformer(vocab=64, hidden=128).cuda()
        load_srd_safetensors(offline_dir, reloaded_from_off, device="cuda:0")
        assert isinstance(reloaded_from_off.q_proj, SRDLinear)
        with torch.no_grad():
            y_off = model_offline(test_ids)
            y_off_reload = reloaded_from_off(test_ids)
        assert (y_off - y_off_reload).abs().max().item() < 1e-4

        # 2. Packed mode + activation-aware s_in calibration + safetensors export.
        model_packed = copy.deepcopy(base_model)
        cfg_pack = SRDConfig(
            dmode=0,
            preset="fast",
            scale_mode="per_channel",
            use_s_in=True,
            mode="packed",
            exclude_layers=["*lm_head*"],
            calib_batches=2,
            codebook_path=cb_path or None,
            codebook_samples=4096,
            codebook_iters=4,
            export_dir=str(packed_dir),
        )
        proc_pack = SRDProcessor(model_packed, cfg_pack, calib_data=calib_loader)
        proc_pack.apply()

        assert set(proc_pack.layer_stats.keys()) == expected_layers
        for name in expected_layers:
            assert proc_pack.layer_stats[name]["used_act_rms"] is True
        assert isinstance(model_packed.q_proj, SRDLinear)
        assert isinstance(model_packed.mlp.fc2, SRDLinear)
        assert model_packed.q_proj.s_in is not None
        assert float(model_packed.q_proj.s_in.std().item()) > 0.01
        assert torch.equal(model_packed.lm_head.weight, orig_lm_head)
        assert torch.equal(model_packed.odd_proj.weight, orig_odd)

        # Standalone load (model=None) returns structured dictionary.
        raw_loaded = load_srd_safetensors(packed_dir, model=None, device="cpu")
        assert set(raw_loaded["layers"].keys()) == expected_layers
        assert raw_loaded["tp_i8"].shape == (CODEBOOK_SIZE, 4)

        # In-place reload into fresh model -> bit-exact tensors & forward output.
        model_reloaded = _ToyTransformer(vocab=64, hidden=128).cuda()
        load_srd_safetensors(packed_dir, model_reloaded, device="cuda:0")
        assert torch.equal(model_reloaded.q_proj.weight_payload, model_packed.q_proj.weight_payload)
        assert torch.equal(model_reloaded.q_proj.scales, model_packed.q_proj.scales)
        assert torch.equal(model_reloaded.q_proj.s_in, model_packed.q_proj.s_in)
        assert torch.equal(model_reloaded.q_proj.tp_biased, model_packed.q_proj.tp_biased)
        assert torch.equal(model_reloaded.lm_head.weight, orig_lm_head)
        with torch.no_grad():
            y_pack = model_packed(test_ids)
            y_reload = model_reloaded(test_ids)
        assert (y_pack - y_reload).abs().max().item() == 0.0


def test_quark_algorithm_registry_integration() -> None:
    """Verify real AMD Quark BaseAlgoConfig / BaseAlgoProcessor / ALGORITHM_REGISTRY registration."""
    quark_dir = _REPO_ROOT / "vendor" / "Quark"
    if not (quark_dir / "quark" / "torch" / "algorithm" / "registry.py").is_file():
        return

    code = f"""
import sys, types
from pathlib import Path

# Mount pure-Python package shells for quark/common and quark/torch/algorithm so we import the
# real vendor/Quark BaseAlgoConfig, BaseAlgoProcessor, QuarkAlgorithm, and ALGORITHM_REGISTRY
# without triggering Quark's unrelated C++ hw_emulation JIT build (which needs Python.h).
qroot = Path({str(quark_dir / "quark")!r})
for pkg_name, rel in [
    ("quark", ""),
    ("quark.common", "common"),
    ("quark.torch", "torch"),
    ("quark.torch.algorithm", "torch/algorithm"),
]:
    m = types.ModuleType(pkg_name)
    m.__path__ = [str(qroot / rel)]
    sys.modules[pkg_name] = m
sys.modules["quark"].__version__ = "0.0.0-test"

from quark.common.config import BaseAlgoConfig
from quark.torch.algorithm.processor import BaseAlgoProcessor
from quark.torch.algorithm.registry import ALGORITHM_REGISTRY

import srd_quark_plugin as rdp

assert issubclass(rdp.SRDConfig, BaseAlgoConfig), "SRDConfig must inherit BaseAlgoConfig"
assert issubclass(rdp.SRDProcessor, BaseAlgoProcessor), "SRDProcessor must inherit BaseAlgoProcessor"

algo = ALGORITHM_REGISTRY.get("srd")
assert algo is not None, "srd should auto-register into ALGORITHM_REGISTRY on import"
assert algo.name == "srd"
assert algo.algo_config is rdp.SRDConfig
assert algo.algo_processor is rdp.SRDProcessor

# Idempotent re-registration
algo2 = rdp.register_srd_plugin(strict=True)
assert algo2 is algo

built = algo.build_config({{"name": "srd", "scale_mode": "per_128", "mode": "packed", "group_size": 128}})
assert isinstance(built, rdp.SRDConfig)
assert built.scale_mode == "per_128"
assert built.mode == "packed"

llama_cfg = algo.algo_config_map["llama"]
assert isinstance(llama_cfg, rdp.SRDConfig)
assert "*lm_head*" in (llama_cfg.exclude_layers or [])
print("QUARK_REGISTRY_OK")
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{_REPO_ROOT / 'src'}:{quark_dir}"
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, f"Quark registry test failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "QUARK_REGISTRY_OK" in proc.stdout


def test_zero_dependency_on_axioq_quark_plugin() -> None:
    """Assert srd_quark_plugin has zero static or runtime dependency on axioq_quark_plugin."""
    pkg_dir = _REPO_ROOT / "src" / "srd_quark_plugin"
    for py_path in sorted(pkg_dir.rglob("*.py")):
        text = py_path.read_text(encoding="utf-8")
        assert "axioq_quark_plugin" not in text, f"Forbidden reference to axioq_quark_plugin in {py_path}"

    code = """
import sys

class _BlockAxioq:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "axioq_quark_plugin" or fullname.startswith("axioq_quark_plugin."):
            raise ImportError(f"Blocked import of {fullname}")
        return None

sys.meta_path.insert(0, _BlockAxioq())

import torch
import srd_quark_plugin as rdp

assert rdp.sum64(torch.tensor([1.0, 2.0, 3.0])) == 6.0
c = rdp.mm64(torch.eye(4, dtype=torch.float64), torch.ones((4, 2), dtype=torch.float64))
assert c.shape == (4, 2) and float(c.sum().item()) == 8.0
assert rdp.SRDConfig().name == "srd"
assert "axioq_quark_plugin" not in sys.modules
print("STANDALONE_OK")
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(_REPO_ROOT / "src")
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, f"Standalone test failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "STANDALONE_OK" in proc.stdout


if __name__ == "__main__":
    tests = [
        test_config_validation_and_roundtrip,
        test_ordered_sum_cpu_and_hip_bit_exact,
        test_ordered_gemm_cpu_and_numeric_bit_exact,
        test_corpus_teacher_and_evaluate_pipeline,
        test_capture_and_processor_integration,
        test_codec_pack_unpack_and_decode_bit_exact,
        test_fast_encoder_determinism_and_quality,
        test_scale_modes_heterogeneous_channels,
        test_srd_linear_forward_exact_and_wmma,
        test_processor_offline_packed_and_safetensors_roundtrip,
        test_quark_algorithm_registry_integration,
        test_zero_dependency_on_axioq_quark_plugin,
    ]
    t0 = time.perf_counter()
    passed = 0
    for fn in tests:
        ts = time.perf_counter()
        fn()
        dt = time.perf_counter() - ts
        print(f"PASS {fn.__name__} ({dt:.2f}s)")
        passed += 1
    print(f"{passed} passed in {time.perf_counter() - t0:.2f}s")
