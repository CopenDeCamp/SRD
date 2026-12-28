"""Codec-agnostic multi-GPU LPT work-stealing dispatcher and BLAS warmup utilities.

Shared execution substrate for SRD-4b, SRD-3b, and any other multi-GPU task pool.
Decouples worker scheduling from codec-specific logic and model ``device_map``
placement, ensuring deterministic key ordering and main-thread rocBLAS/hipBLASLt
handle initialization before spawning concurrent GPU worker threads.
"""
from __future__ import annotations

import concurrent.futures
import queue
import threading
import time
from dataclasses import dataclass, field
from typing import (
    Callable,
    Dict,
    Hashable,
    List,
    Optional,
    Sequence,
    Tuple,
    TypeVar,
)

import torch

__all__ = [
    "WorkStealingStats",
    "dispatch_work_stealing",
    "resolve_worker_devices",
    "warmup_gpu_blas",
]

KeyT = TypeVar("KeyT", bound=Hashable)
ItemT = TypeVar("ItemT")
ResultT = TypeVar("ResultT")


@dataclass
class WorkStealingStats:
    """Per-worker timing and load-balance telemetry."""

    total_tasks: int
    wall_seconds: float
    tasks_per_device: Dict[str, int] = field(default_factory=dict)
    busy_seconds_per_device: Dict[str, float] = field(default_factory=dict)

    @property
    def load_balance_ratio(self) -> float:
        """``max_busy / mean_busy`` across active devices (1.0 is ideal)."""
        vals = [v for v in self.busy_seconds_per_device.values() if v > 0.0]
        if not vals:
            return 1.0
        mean_v = sum(vals) / float(len(vals))
        return max(vals) / mean_v if mean_v > 0.0 else 1.0


def resolve_worker_devices(
    devices: Optional[Sequence[torch.device | str | int]] = None,
) -> List[torch.device]:
    """Normalize explicit worker device list or default to all visible GPUs (or CPU)."""
    if devices is not None:
        resolved: List[torch.device] = []
        for d in devices:
            if isinstance(d, int):
                resolved.append(torch.device(f"cuda:{d}"))
            else:
                resolved.append(torch.device(d))
        if not resolved:
            raise ValueError("devices must be non-empty when explicitly provided")
        return resolved

    if torch.cuda.is_available() and torch.cuda.device_count() > 0:
        return [torch.device(f"cuda:{i}") for i in range(torch.cuda.device_count())]
    return [torch.device("cpu")]


def warmup_gpu_blas(devices: Sequence[torch.device | str | int]) -> None:
    """Warm up rocBLAS / hipBLASLt FP32 & FP64 handles on the main thread.

    Prevents concurrent first-time hipBLASLt handle initialization races when
    multiple GPU worker threads execute ``torch.mm`` / ``fast_mm`` simultaneously.
    Safe no-op for CPU devices.
    """
    seen: set[torch.device] = set()
    for raw_dev in devices:
        dev = torch.device(f"cuda:{raw_dev}") if isinstance(raw_dev, int) else torch.device(raw_dev)
        if dev.type != "cuda" or dev in seen:
            continue
        seen.add(dev)
        with torch.cuda.device(dev):
            z32 = torch.zeros((4, 4), dtype=torch.float32, device=dev)
            _ = torch.mm(z32, z32)
            z64 = torch.zeros((4, 4), dtype=torch.float64, device=dev)
            _ = torch.mm(z64, z64)
            torch.cuda.synchronize(dev)


def dispatch_work_stealing(
    tasks: Sequence[Tuple[KeyT, ItemT]],
    worker_fn: Callable[[ItemT, torch.device], ResultT],
    *,
    devices: Optional[Sequence[torch.device | str | int]] = None,
    cost_fn: Optional[Callable[[ItemT], float]] = None,
    on_task_done: Optional[Callable[[KeyT, torch.device, float], None]] = None,
    warmup_blas: bool = True,
) -> Tuple[Dict[KeyT, ResultT], WorkStealingStats]:
    """Execute ``tasks`` across ``devices`` using LPT work-stealing.

    Guarantees:
      * Workers pull dynamically from a shared queue whenever idle, eliminating
        static ``device_map`` imbalance.
      * When ``cost_fn`` is supplied, tasks are enqueued in descending cost order
        (Longest-Processing-Time-First) to minimize tail stragglers.
      * When ``warmup_blas=True`` and multiple CUDA/HIP devices are used,
        rocBLAS/hipBLASLt handles are warmed up on the main thread before
        worker threads spawn.
      * Returned ``dict`` preserves the exact input ``tasks`` key order regardless
        of completion order.
      * Any exception cancels remaining queued work and re-raises cleanly.
    """
    dev_list = resolve_worker_devices(devices)
    if not tasks:
        return {}, WorkStealingStats(
            total_tasks=0,
            wall_seconds=0.0,
            tasks_per_device={str(d): 0 for d in dev_list},
            busy_seconds_per_device={str(d): 0.0 for d in dev_list},
        )

    if warmup_blas and len(dev_list) > 1 and any(d.type == "cuda" for d in dev_list):
        warmup_gpu_blas(dev_list)

    indexed: List[Tuple[int, KeyT, ItemT]] = [(i, k, item) for i, (k, item) in enumerate(tasks)]
    if cost_fn is not None:
        # Descending cost; tie-break by original index for deterministic dispatch order.
        indexed.sort(key=lambda t: (-float(cost_fn(t[2])), t[0]))

    q: "queue.Queue[Tuple[KeyT, ItemT]]" = queue.Queue()
    for _, k, item in indexed:
        q.put((k, item))

    cancel = threading.Event()
    results_lock = threading.Lock()
    raw_results: Dict[KeyT, ResultT] = {}
    tasks_per_dev: Dict[str, int] = {str(d): 0 for d in dev_list}
    busy_per_dev: Dict[str, float] = {str(d): 0.0 for d in dev_list}

    def _run_worker(dev: torch.device) -> None:
        dev_key = str(dev)
        if dev.type == "cuda":
            torch.cuda.set_device(dev)
        while not cancel.is_set():
            try:
                key, item = q.get_nowait()
            except queue.Empty:
                break
            t_start = time.perf_counter()
            try:
                res = worker_fn(item, dev)
            except BaseException:
                cancel.set()
                raise
            finally:
                q.task_done()
            dt = time.perf_counter() - t_start
            with results_lock:
                raw_results[key] = res
                tasks_per_dev[dev_key] += 1
                busy_per_dev[dev_key] += dt
            if on_task_done is not None:
                on_task_done(key, dev, dt)

    t0 = time.perf_counter()
    if len(dev_list) == 1:
        _run_worker(dev_list[0])
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(dev_list)) as ex:
            futs = [ex.submit(_run_worker, d) for d in dev_list]
            first_exc: Optional[BaseException] = None
            for f in futs:
                try:
                    f.result()
                except BaseException as exc:
                    if first_exc is None:
                        first_exc = exc
            if first_exc is not None:
                raise first_exc

    wall = time.perf_counter() - t0
    ordered_results: Dict[KeyT, ResultT] = {k: raw_results[k] for k, _ in tasks}
    stats = WorkStealingStats(
        total_tasks=len(tasks),
        wall_seconds=wall,
        tasks_per_device=tasks_per_dev,
        busy_seconds_per_device=busy_per_dev,
    )
    return ordered_results, stats
