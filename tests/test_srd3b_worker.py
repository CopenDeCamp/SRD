"""Unit tests for device-agnostic multi-GPU LPT work-stealing SRD-3b worker."""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pytest
import torch

from srd_quark_plugin import (
    SRD3BQuantSpec,
    StreamLDLCache,
    dispatch_work_stealing,
    make_sign_vector,
    mm64,
    parallel_quantize_srd3b_modules,
    quantize_srd3b_codebook,
    resolve_worker_devices,
)


@dataclass
class _DummyStreamStats:
    su_sign: np.ndarray
    H_I_whitened: torch.Tensor


def test_dispatch_work_stealing_lpt_load_balance_and_deterministic_key_order() -> None:
    """Verify LPT work-stealing balances uneven tasks across workers and preserves input key order."""
    # Simulate 4 independent worker slots using distinct virtual device strings via custom wrapper.
    # Use small sleep costs (in seconds) with heavy stragglers placed at the END of input list
    # to confirm LPT sorting dispatches heavy tasks first.
    costs = [0.005, 0.005, 0.005, 0.005, 0.030, 0.030, 0.030, 0.030]
    tasks = [(f"task_{i}", (i, c)) for i, c in enumerate(costs)]

    dispatch_order: List[int] = []
    order_lock = threading.Lock()
    worker_threads: set[int] = set()

    def _worker(item: Tuple[int, float], _dev: torch.device) -> int:
        idx, dur = item
        with order_lock:
            dispatch_order.append(idx)
            worker_threads.add(threading.get_ident())
        time.sleep(dur)
        return idx * 10

    # 4 CPU worker threads emulate 4 parallel GPUs without touching CUDA.
    devices = [torch.device("cpu")] * 4
    results, stats = dispatch_work_stealing(
        tasks,
        _worker,
        devices=devices,
        cost_fn=lambda item: item[1],
    )

    # Exact input key order preserved despite LPT reordering and async completion.
    assert list(results.keys()) == [f"task_{i}" for i in range(len(costs))]
    assert [results[f"task_{i}"] for i in range(len(costs))] == [i * 10 for i in range(len(costs))]
    assert stats.total_tasks == len(costs)

    # Heavy tasks (indices 4..7) must be dispatched before light tasks (0..3).
    assert set(dispatch_order[:4]) == {4, 5, 6, 7}
    assert set(dispatch_order[4:]) == {0, 1, 2, 3}
    # Wall time with 4 parallel workers should be well below serial sum (0.140s).
    assert stats.wall_seconds < 0.10


def test_dispatch_work_stealing_cancels_remaining_work_on_error() -> None:
    """Verify an exception aborts queued tasks and re-raises cleanly without deadlock."""
    started: List[int] = []
    lock = threading.Lock()
    tasks = [(i, i) for i in range(20)]

    def _worker(item: int, _dev: torch.device) -> int:
        with lock:
            started.append(item)
        if item == 1:
            raise RuntimeError("boom on task 1")
        time.sleep(0.02)
        return item

    with pytest.raises(RuntimeError, match="boom on task 1"):
        dispatch_work_stealing(tasks, _worker, devices=[torch.device("cpu")] * 4)

    # Should have aborted early instead of running all 20 tasks.
    assert len(started) < 20


def test_stream_ldl_cache_reuses_factorization_and_is_thread_safe() -> None:
    """Verify StreamLDLCache computes block_ldl strictly once per (layer, stream) under concurrency."""
    K = 128
    g = torch.Generator().manual_seed(2026)
    u = torch.randn((K, K), generator=g, dtype=torch.float64) * 0.1
    H = (mm64(u.T.contiguous(), u) + 0.1 * torch.eye(K, dtype=torch.float64)).to(torch.float32)
    su = make_sign_vector(K, 2026, "L18.mlp_in:u").numpy().astype(np.float32)
    st = _DummyStreamStats(su_sign=su, H_I_whitened=H)

    cache = StreamLDLCache()
    outputs: List[Tuple[torch.Tensor, torch.Tensor]] = []
    out_lock = threading.Lock()

    def _call(_item: int, dev: torch.device) -> int:
        l_d, d_d = cache.get_or_compute(
            18, "mlp_in", st, dev, had_k=128, damp=0.01, math_mode="exact"
        )
        with out_lock:
            outputs.append((l_d.clone(), d_d.clone()))
        return 1

    # 8 concurrent calls across 4 worker threads for the exact same (layer, stream).
    res, _ = dispatch_work_stealing(
        [(i, i) for i in range(8)],
        _call,
        devices=[torch.device("cpu")] * 4,
    )
    assert len(res) == 8
    assert cache.misses == 1
    assert cache.hits == 7

    # All 8 returned factorizations must be bit-identical.
    l0, d0 = outputs[0]
    for l_i, d_i in outputs[1:]:
        assert torch.equal(l_i, l0)
        assert torch.equal(d_i, d0)


def test_resolve_worker_devices_explicit_and_validation() -> None:
    devs = resolve_worker_devices(["cpu", torch.device("cpu")])
    assert devs == [torch.device("cpu"), torch.device("cpu")]

    devs_int = resolve_worker_devices([0, 2, 3])
    assert devs_int == [torch.device("cuda:0"), torch.device("cuda:2"), torch.device("cuda:3")]

    with pytest.raises(ValueError, match="non-empty"):
        resolve_worker_devices([])


def test_srd3b_quant_spec_layer_overrides_and_validation() -> None:
    """Verify per-layer dense_top_frac (glob & regex) and precedence on SRD3BQuantSpec."""
    spec = SRD3BQuantSpec(
        dense_top_frac=0.06,
        uniform_g_lim=256,
        layer_overrides=(
            {"pattern": "*layers.[0-3].self_attn.*", "dense_top_frac": 0.25, "use_3band_glim": True},
            {"pattern": ("*k_proj", "*v_proj"), "dense_top_frac": 1.0},
            {"pattern": "re:layers\\.4[0-9]\\.mlp\\.", "dense_top_frac": 0.0},
        ),
    )

    s_l0_q = spec.resolve_for_layer(0, "self_attn.q_proj")
    assert s_l0_q.dense_top_frac == pytest.approx(0.25)
    assert s_l0_q.use_3band_glim is True
    assert s_l0_q.layer_overrides == ()

    # Later rule (*k_proj) overrides earlier (*layers.[0-3].self_attn.*).
    s_l2_k = spec.resolve_for_layer(2, "self_attn.k_proj")
    assert s_l2_k.dense_top_frac == pytest.approx(1.0)
    assert s_l2_k.use_3band_glim is True

    # Regex rule for late MLPs -> 0.0 Dense
    s_l45_gate = spec.resolve_for_layer(45, "mlp.gate_proj")
    assert s_l45_gate.dense_top_frac == pytest.approx(0.0)

    # Unmatched layer keeps base defaults
    s_l20_down = spec.resolve_for_layer(20, "mlp.down_proj")
    assert s_l20_down.dense_top_frac == pytest.approx(0.06)
    assert s_l20_down.use_3band_glim is False

    # Invalid bounds & unknown override keys rejected
    with pytest.raises(ValueError, match="dense_top_frac"):
        SRD3BQuantSpec(dense_top_frac=1.2)
    with pytest.raises(ValueError, match="Unsupported SRD-3b layer_overrides key"):
        SRD3BQuantSpec(layer_overrides=({"pattern": "*", "bogus_key": 1},))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA/HIP GPU required for SRD-3b worker quantization")
def test_parallel_quantize_srd3b_per_layer_dense_top_frac_gpu() -> None:
    """Verify per-layer dense_top_frac (0.0, 0.25, 0.50, 1.0) end-to-end on GPU."""
    import torch.nn as nn

    @dataclass
    class _FullStats:
        mu: np.ndarray
        d_eff: np.ndarray
        su_whitened: np.ndarray
        su_sign: np.ndarray
        H_I_whitened: torch.Tensor

    class _DummyBlock(nn.Module):
        def __init__(self, K: int = 128, N: int = 256) -> None:
            super().__init__()
            self.self_attn = nn.Module()
            self.self_attn.q_proj = nn.Linear(K, N, bias=False)
            self.self_attn.k_proj = nn.Linear(K, N, bias=False)
            self.self_attn.o_proj = nn.Linear(K, N, bias=False)
            self.mlp = nn.Module()
            self.mlp.gate_proj = nn.Linear(K, N, bias=False)

    torch.manual_seed(2026)
    K, N = 128, 256  # shard_n = 128 for col-parallel (S=2), 256 for o_proj (S=1); align = had_n = 32
    layers = {0: _DummyBlock(K, N), 10: _DummyBlock(K, N)}

    all_stats: Dict[int, Dict[str, _FullStats]] = {}
    for l_idx in (0, 10):
        all_stats[l_idx] = {}
        for s_name in ("attn_in", "attn_out", "mlp_in"):
            u = torch.randn((K, K), dtype=torch.float64) * 0.05
            H = (mm64(u.T.contiguous(), u) + 0.1 * torch.eye(K, dtype=torch.float64)).to(torch.float32)
            su = make_sign_vector(K, 2026, f"L{l_idx}.{s_name}:u").numpy().astype(np.float32)
            all_stats[l_idx][s_name] = _FullStats(
                mu=np.zeros((K,), dtype=np.float32),
                d_eff=np.ones((K,), dtype=np.float64),
                su_whitened=su.astype(np.float16),
                su_sign=su,
                H_I_whitened=H,
            )

    rng = np.random.default_rng(1103)
    _, t_u16 = quantize_srd3b_codebook(rng.standard_normal((256, 4)).astype(np.float32))

    spec = SRD3BQuantSpec(
        dense_top_frac=0.0,
        uniform_g_lim=8,
        had_k=128,
        had_n=32,
        layer_overrides=(
            {"pattern": "*layers.0.self_attn.q_proj", "dense_top_frac": 0.25},  # 32/128 per shard
            {"pattern": "*layers.0.self_attn.k_proj", "dense_top_frac": 1.0},   # 128/128 pure Dense INT8
        ),
    )
    mod_list = [
        (0, "self_attn.q_proj"),   # layer_overrides -> 0.25 -> D=32, R=96 (S=2)
        (0, "self_attn.k_proj"),   # layer_overrides -> 1.00 -> D=128, R=0 (S=2)
        (0, "self_attn.o_proj"),   # dense_top_frac_by_key -> 0.50 -> D=128, R=128 (S=1)
        (10, "mlp.gate_proj"),     # base default -> 0.0 -> D=0, R=128 (S=2)
    ]

    res_grouped, _ = parallel_quantize_srd3b_modules(
        layers,
        all_stats,
        mod_list,
        t_u16,
        spec=spec,
        dense_top_frac_by_key={(0, "self_attn.o_proj"): 0.50},
        devices=[torch.device("cuda:0")],
        group_by_stream=True,
    )
    res_mod, _ = parallel_quantize_srd3b_modules(
        layers,
        all_stats,
        mod_list,
        t_u16,
        spec=spec,
        dense_top_frac_by_key={(0, "self_attn.o_proj"): 0.50},
        devices=[torch.device("cuda:0")],
        group_by_stream=False,
    )

    assert list(res_grouped.keys()) == mod_list
    assert res_grouped[(0, "self_attn.q_proj")].dense_per_shard == 32
    assert res_grouped[(0, "self_attn.q_proj")].srd_payloads_soa.shape == (2, 96 // 16, K // 32, 48)
    assert res_grouped[(0, "self_attn.k_proj")].dense_per_shard == 128
    assert res_grouped[(0, "self_attn.k_proj")].srd_payloads_soa.shape == (2, 0, K // 32, 48)
    assert res_grouped[(0, "self_attn.o_proj")].dense_per_shard == 128
    assert res_grouped[(0, "self_attn.o_proj")].dense_shards == 1
    assert res_grouped[(10, "mlp.gate_proj")].dense_per_shard == 0
    assert res_grouped[(10, "mlp.gate_proj")].dense_q_i8.shape == (2, 0, K)

    # Bit-exact match between group_by_stream=True and group_by_stream=False
    for key in mod_list:
        assert np.array_equal(res_grouped[key].srd_payloads_soa, res_mod[key].srd_payloads_soa)
        assert np.array_equal(res_grouped[key].dense_q_i8, res_mod[key].dense_q_i8)
        assert np.array_equal(res_grouped[key].row_perm, res_mod[key].row_perm)
