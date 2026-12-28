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
    StreamLDLCache,
    dispatch_work_stealing,
    make_sign_vector,
    mm64,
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
