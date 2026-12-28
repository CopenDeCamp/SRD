"""Unit tests for the codec-agnostic multi-GPU work-stealing substrate (worker.py)."""
from __future__ import annotations

import threading
import time
from typing import List, Tuple

import pytest
import torch

from srd_quark_plugin.worker import (
    WorkStealingStats,
    dispatch_work_stealing,
    resolve_worker_devices,
    warmup_gpu_blas,
)


def test_worker_module_has_no_srd3b_dependency() -> None:
    """Verify worker.py has zero imports from codec/srd3b/scaling modules (strict SRP)."""
    import ast
    import inspect
    from srd_quark_plugin import worker as worker_mod

    tree = ast.parse(inspect.getsource(worker_mod))
    imported: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            imported.append(node.module or "")
    for mod_name in imported:
        assert "srd3b" not in mod_name and "codec" not in mod_name and "scaling" not in mod_name


def test_worker_dispatch_lpt_and_key_order() -> None:
    costs = [0.004, 0.004, 0.025, 0.025]
    tasks = [(f"k{i}", (i, c)) for i, c in enumerate(costs)]
    order: List[int] = []
    lock = threading.Lock()

    def _fn(item: Tuple[int, float], _dev: torch.device) -> int:
        idx, dur = item
        with lock:
            order.append(idx)
        time.sleep(dur)
        return idx * 3

    res, stats = dispatch_work_stealing(
        tasks, _fn, devices=[torch.device("cpu")] * 2, cost_fn=lambda it: it[1]
    )
    assert isinstance(stats, WorkStealingStats)
    assert list(res.keys()) == ["k0", "k1", "k2", "k3"]
    assert list(res.values()) == [0, 3, 6, 9]
    assert set(order[:2]) == {2, 3}


def test_warmup_gpu_blas_cpu_noop_and_resolve_devices() -> None:
    warmup_gpu_blas(["cpu", torch.device("cpu")])
    assert resolve_worker_devices([0, "cpu"]) == [torch.device("cuda:0"), torch.device("cpu")]
    with pytest.raises(ValueError, match="non-empty"):
        resolve_worker_devices([])
