"""Device-agnostic multi-GPU work-stealing worker for SRD-3b module quantization.

Decouples quantization execution from the model's ``device_map`` so arbitrary
subsets of layers (e.g. late-layer MLPs or 4 spot-check layers) always saturate
all available GPUs evenly via Longest-Processing-Time-First (LPT) work-stealing,
with optional cross-config ``block_ldl`` caching and deterministic key ordering.
"""
from __future__ import annotations

import concurrent.futures
import math
import queue
import threading
import time
from dataclasses import dataclass, field, replace as dc_replace
from typing import (
    Any,
    Callable,
    Dict,
    Hashable,
    Iterable,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    TypeVar,
)

import numpy as np
import torch
import torch.nn as nn

from .config import _normalize_pattern_tuple, match_layer_pattern
from .ldlq import block_ldl
from .numeric import fast_mm, is_fast_math, math_dtype, mm64, sum64_rows, validate_math_mode
from .rotation import (
    apply_hadamard_left_f64,
    apply_hadamard_right_f64,
    make_sign_vector,
    rotate_hessian,
)
from .srd3b import (
    SRD3B_DEFAULT_SCALE,
    build_plan_a_n_bands,
    decode_srd3b_gpu,
    encode_srd3b_exact,
    load_srd3b_lib,
    pack_srd3b_soa_tiles,
)

__all__ = [
    "ALLOWED_SRD3B_OVERRIDE_KEYS",
    "DEFAULT_COL_PARALLEL_MODS",
    "DEFAULT_MOD_TO_STREAM",
    "PackedSRD3BModule",
    "SRD3BQuantSpec",
    "StreamLDLCache",
    "WorkStealingStats",
    "dispatch_work_stealing",
    "parallel_quantize_srd3b_modules",
    "quantize_srd3b_module_on_device",
    "resolve_worker_devices",
]

KeyT = TypeVar("KeyT", bound=Hashable)
ItemT = TypeVar("ItemT")
ResultT = TypeVar("ResultT")

DEFAULT_COL_PARALLEL_MODS: frozenset[str] = frozenset(
    {
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "self_attn.gate_proj",
        "mlp.gate_proj",
        "mlp.up_proj",
    }
)

DEFAULT_MOD_TO_STREAM: Dict[str, str] = {
    "self_attn.q_proj": "attn_in",
    "self_attn.k_proj": "attn_in",
    "self_attn.v_proj": "attn_in",
    "self_attn.gate_proj": "attn_in",
    "self_attn.o_proj": "attn_out",
    "mlp.gate_proj": "mlp_in",
    "mlp.up_proj": "mlp_in",
    "mlp.down_proj": "mlp_out",
}


ALLOWED_SRD3B_OVERRIDE_KEYS: frozenset[str] = frozenset(
    {
        "dense_top_frac",
        "use_3band_glim",
        "uniform_g_lim",
        "quality_g_lim",
        "balanced_g_lim",
        "ratios",
        "hessian_row_sens",
        "had_k",
        "had_n",
        "ldlq_damp",
        "math_mode",
        "seed",
    }
)


def _normalize_srd3b_override_entry(raw_entry: Any) -> Dict[str, Any]:
    if not isinstance(raw_entry, Mapping):
        raise ValueError(f"Each entry in layer_overrides must be a mapping, got {type(raw_entry).__name__}")
    if "pattern" not in raw_entry:
        raise ValueError(f"Each entry in layer_overrides must contain a 'pattern' key, got {dict(raw_entry)!r}")
    pats = _normalize_pattern_tuple(raw_entry["pattern"])
    entry: Dict[str, Any] = {"pattern": pats}
    for k, v in raw_entry.items():
        if k == "pattern":
            continue
        if k not in ALLOWED_SRD3B_OVERRIDE_KEYS:
            raise ValueError(
                f"Unsupported SRD-3b layer_overrides key {k!r}; allowed keys: {sorted(ALLOWED_SRD3B_OVERRIDE_KEYS)}"
            )
        if k == "ratios":
            entry[k] = tuple(float(x) for x in v)
        elif k in ("dense_top_frac", "ldlq_damp"):
            entry[k] = float(v)
        elif k in ("uniform_g_lim", "quality_g_lim", "balanced_g_lim", "had_k", "had_n", "seed"):
            entry[k] = int(v)
        elif k in ("use_3band_glim", "hessian_row_sens"):
            entry[k] = bool(v)
        elif k == "math_mode":
            entry[k] = validate_math_mode(str(v))
        else:
            entry[k] = v
    if len(entry) <= 1:
        raise ValueError(f"layer_overrides entry for {pats!r} specifies no override fields")
    return entry


@dataclass(frozen=True)
class SRD3BQuantSpec:
    """Quantization hyperparameters for one SRD-3b + Plan A Dense INT8 pass.

    Supports per-layer overrides via ``layer_overrides`` using the exact same
    glob / ``re:<regex>`` schema as :class:`~srd_quark_plugin.config.SRDConfig`
    (e.g. ``{"pattern": "*layers.[0-3].self_attn.*", "dense_top_frac": 0.25}`` or
    ``{"pattern": "*k_proj", "dense_top_frac": 1.0}`` for pure Dense INT8).
    """

    dense_top_frac: float = 0.06
    use_3band_glim: bool = False
    uniform_g_lim: int = 256
    quality_g_lim: int = 4096
    balanced_g_lim: int = 2048
    ratios: Tuple[float, float] = (0.20, 0.80)
    hessian_row_sens: bool = False
    had_k: int = 128
    had_n: int = 32
    ldlq_damp: float = 0.01
    math_mode: str = "fast_fp32"
    seed: int = 2026
    layer_overrides: Tuple[Dict[str, Any], ...] = ()

    def __post_init__(self) -> None:
        dtf = float(self.dense_top_frac)
        if (not math.isfinite(dtf)) or not (0.0 <= dtf <= 1.0):
            raise ValueError(f"dense_top_frac must be in [0, 1], got {self.dense_top_frac}")
        object.__setattr__(self, "dense_top_frac", dtf)
        object.__setattr__(self, "ratios", tuple(float(r) for r in self.ratios))
        object.__setattr__(self, "math_mode", validate_math_mode(self.math_mode))
        if self.layer_overrides:
            norm = tuple(_normalize_srd3b_override_entry(e) for e in self.layer_overrides)
        else:
            norm = ()
        object.__setattr__(self, "layer_overrides", norm)

    def resolve_for_layer(
        self,
        layer_idx: int,
        mod_name: str,
        *,
        full_name: Optional[str] = None,
    ) -> "SRD3BQuantSpec":
        """Return a layer-resolved :class:`SRD3BQuantSpec` with matching ``layer_overrides`` applied in order."""
        if not self.layer_overrides:
            return self
        candidates = [
            f"layers.{int(layer_idx)}.{mod_name}",
            f"L{int(layer_idx)}.{mod_name}",
            str(mod_name),
        ]
        if full_name:
            candidates.insert(0, str(full_name))
        merged: Dict[str, Any] = {}
        for ov in self.layer_overrides:
            pat = ov["pattern"]
            if any(match_layer_pattern(cand, pat) for cand in candidates):
                for k, v in ov.items():
                    if k != "pattern":
                        merged[k] = v
        if not merged:
            return dc_replace(self, layer_overrides=())
        return dc_replace(self, layer_overrides=(), **merged)


@dataclass
class PackedSRD3BModule:
    """Compact CPU storage for one quantized SRD-3b + Plan A Dense INT8 module.

    Field names match ``PackedSRD3BModuleData`` in ``scripts/step3_muse_glimmer_scan.py``
    for drop-in compatibility with ``SRD3BScanLinear`` and ``W3A16Linear``.
    """

    layer_idx: int
    mod_name: str
    out_features: int
    in_features: int
    dense_shards: int
    dense_per_shard: int
    srd_payloads_soa: np.ndarray  # [S, srd_per_shard//16, K//32, 48] int32
    srd_scales: np.ndarray        # [S, srd_per_shard] float16
    dense_q_i8: np.ndarray        # [S, dense_per_shard, K] int8
    dense_scales: np.ndarray      # [S, dense_per_shard] float16
    mu: np.ndarray                # [K] float32
    su_whitened: np.ndarray       # [K] float16
    sv: np.ndarray                # [N] float16
    mean_bias: np.ndarray         # [N] float32 (orig channel order)
    row_perm: np.ndarray          # [N] int32 (perm -> orig)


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


class StreamLDLCache:
    """Thread-safe host-RAM cache of ``(L, d_diag)`` keyed by ``(layer_idx, stream, damp, math_mode)``.

    Reusing this cache across multiple quantization specs (e.g. sweeping
    ``G_lim`` or ``dense_top_frac``) avoids redundant ``rotate_hessian`` +
    ``block_ldl`` factorizations.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._key_locks: Dict[Tuple[int, str, float, str], threading.Lock] = {}
        self._store: Dict[Tuple[int, str, float, str], Tuple[torch.Tensor, torch.Tensor]] = {}
        self.hits: int = 0
        self.misses: int = 0

    def get_or_compute(
        self,
        layer_idx: int,
        stream_name: str,
        st: Any,
        device: torch.device,
        *,
        had_k: int = 128,
        damp: float = 0.01,
        math_mode: str = "fast_fp32",
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return ``(L_d, d_diag_d)`` on ``device``, computing once and caching on CPU."""
        mode = validate_math_mode(math_mode)
        key = (int(layer_idx), str(stream_name), float(damp), mode)
        with self._lock:
            cached = self._store.get(key)
            if cached is not None:
                self.hits += 1
                l_cpu, d_cpu = cached
                return l_cpu.to(device=device), d_cpu.to(device=device)
            klock = self._key_locks.setdefault(key, threading.Lock())

        with klock:
            with self._lock:
                cached = self._store.get(key)
                if cached is not None:
                    self.hits += 1
                    l_cpu, d_cpu = cached
                    return l_cpu.to(device=device), d_cpu.to(device=device)

            dt = math_dtype(mode)
            su_t = torch.from_numpy(np.asarray(st.su_sign, dtype=np.float32)).to(device=device, dtype=dt)
            h_d = st.H_I_whitened.to(device=device, dtype=dt)
            h_rot = rotate_hessian(h_d, su_t, int(had_k), device=device, return_device=True, math_mode=mode)
            l_d, _, d_diag_d = block_ldl(
                h_rot,
                block_size=32,
                damp=float(damp),
                return_d_diag=True,
                device=device,
                return_device=True,
                math_mode=mode,
            )
            del h_d, h_rot

            l_cpu = l_d.detach().cpu().contiguous()
            d_cpu = d_diag_d.detach().cpu().contiguous()
            with self._lock:
                self._store[key] = (l_cpu, d_cpu)
                self.misses += 1
            return l_d, d_diag_d

    def clear(self) -> None:
        with self._lock:
            self._store.clear()
            self._key_locks.clear()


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


def dispatch_work_stealing(
    tasks: Sequence[Tuple[KeyT, ItemT]],
    worker_fn: Callable[[ItemT, torch.device], ResultT],
    *,
    devices: Optional[Sequence[torch.device | str | int]] = None,
    cost_fn: Optional[Callable[[ItemT], float]] = None,
    on_task_done: Optional[Callable[[KeyT, torch.device, float], None]] = None,
) -> Tuple[Dict[KeyT, ResultT], WorkStealingStats]:
    """Execute ``tasks`` across ``devices`` using LPT work-stealing.

    Guarantees:
      * Workers pull dynamically from a shared queue whenever idle, eliminating
        static ``device_map`` imbalance.
      * When ``cost_fn`` is supplied, tasks are enqueued in descending cost order
        (Longest-Processing-Time-First) to minimize tail stragglers.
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


def _get_submodule(root: nn.Module, dotted_name: str) -> nn.Module:
    cur = root
    for part in dotted_name.split("."):
        cur = getattr(cur, part)
    return cur


def _mm_by_mode(a: torch.Tensor, b: torch.Tensor, math_mode: str, device: torch.device) -> torch.Tensor:
    mode = validate_math_mode(math_mode)
    if is_fast_math(mode):
        dt = math_dtype(mode)
        return fast_mm(a.to(device=device, dtype=dt), b.to(device=device, dtype=dt)).to(dtype=torch.float32)
    return mm64(a.to(device="cpu", dtype=torch.float64), b.to(device="cpu", dtype=torch.float64)).to(
        device=device, dtype=torch.float32
    )


def quantize_srd3b_module_on_device(
    layer_idx: int,
    mod_name: str,
    weight: torch.Tensor,
    st: Any,
    L_d: torch.Tensor,
    d_diag_d: torch.Tensor,
    tp_d: torch.Tensor,
    device: torch.device,
    *,
    spec: SRD3BQuantSpec = SRD3BQuantSpec(),
    dense_shards: Optional[int] = None,
    col_parallel_mods: Iterable[str] = DEFAULT_COL_PARALLEL_MODS,
    lib: Any = None,
) -> PackedSRD3BModule:
    """Quantize one ``[N, K]`` weight tensor to SRD-3b + Plan A Dense INT8 on ``device``.

    Deterministic with respect to ``(layer_idx, mod_name, spec)`` and independent
    of which GPU executes the task.
    """
    if weight.device.type == "cuda" and device.type == "cuda" and weight.device != device:
        # Stage through host RAM instead of concurrent cross-GPU P2P while source GPU executes BLAS.
        W_f32 = weight.detach().to(device="cpu", dtype=torch.float32).to(device=device)
    else:
        W_f32 = weight.detach().to(device=device, dtype=torch.float32)
    N, K = int(W_f32.shape[0]), int(W_f32.shape[1])
    K32 = K // 32

    mu_np = np.asarray(st.mu, dtype=np.float32)
    mu_d = torch.from_numpy(mu_np).to(device=device, dtype=torch.float64)
    mean_bias = (
        sum64_rows(W_f32.to(dtype=torch.float64) * mu_d.unsqueeze(0))
        .to(dtype=torch.float32)
        .cpu()
        .numpy()
        .copy()
    )

    d_eff_d = torch.from_numpy(np.asarray(st.d_eff, dtype=np.float32)).to(device=device)
    W_pre = W_f32 * d_eff_d.unsqueeze(0)

    eff_dense_shards = (
        int(dense_shards)
        if dense_shards is not None
        else (2 if mod_name in set(col_parallel_mods) else 1)
    )

    if spec.hessian_row_sens:
        WH = _mm_by_mode(W_pre, st.H_I_whitened, spec.math_mode, device)
        row_sens = sum64_rows((WH * W_pre).to(dtype=torch.float64)).clamp_min(0.0).cpu()
    else:
        row_sens = sum64_rows((W_pre * W_pre).to(dtype=torch.float64)).cpu()

    plan_a = build_plan_a_n_bands(
        row_sens,
        had_n=int(spec.had_n),
        dense_shards=eff_dense_shards,
        dense_top_frac=float(spec.dense_top_frac),
        ratios=spec.ratios,
        presets=("quality", "balanced"),
        srd_row_order=("desc" if spec.use_3band_glim else "orig"),
    )
    perm_d = torch.from_numpy(plan_a.row_perm).to(device=device, dtype=torch.long)
    W_perm = W_pre[perm_d]

    su_d = torch.from_numpy(np.asarray(st.su_sign, dtype=np.float32)).to(device=device, dtype=torch.float32)
    sv_sign = make_sign_vector(N, int(spec.seed), f"L{layer_idx}.{mod_name}:v").to(
        device=device, dtype=torch.float32
    )
    W_rot = W_perm * sv_sign.unsqueeze(1) * su_d.unsqueeze(0)
    W_rot = apply_hadamard_left_f64(W_rot, int(spec.had_n), device=device, math_mode=spec.math_mode)
    W_rot = apply_hadamard_right_f64(W_rot, int(spec.had_k), device=device, math_mode=spec.math_mode)

    shard_n = plan_a.shard_n
    D = plan_a.dense_per_shard
    R = shard_n - D

    srd_soa_shards = np.empty((eff_dense_shards, R // 16, K32, 48), dtype=np.int32)
    srd_scl_shards = np.empty((eff_dense_shards, R), dtype=np.float16)
    dense_q_shards = np.empty((eff_dense_shards, D, K), dtype=np.int8)
    dense_s_shards = np.empty((eff_dense_shards, D), dtype=np.float16)

    for s in range(eff_dense_shards):
        r_base = s * shard_n
        if D > 0:
            Wd = W_rot[r_base : r_base + D]
            ds_fp16 = (
                (Wd.abs().amax(dim=1).clamp_min(1e-8) / 127.0)
                .clamp_min(1e-7)
                .to(dtype=torch.float16)
            )
            ds_f32 = ds_fp16.to(dtype=torch.float32)
            dq = torch.empty((D, K), dtype=torch.int8, device=device)
            E_d = torch.zeros((D, K), dtype=torch.float32, device=device)
            for bj in range(K32 - 1, -1, -1):
                c0, c1 = bj * 32, (bj + 1) * 32
                blk = (
                    Wd[:, c0:c1] + _mm_by_mode(E_d[:, c1:], L_d[c1:, c0:c1], spec.math_mode, device)
                    if bj < K32 - 1
                    else Wd[:, c0:c1]
                )
                qb = torch.round(blk / ds_f32.unsqueeze(1)).clamp(-127.0, 127.0).to(dtype=torch.int8)
                dq[:, c0:c1] = qb
                E_d[:, c0:c1] = Wd[:, c0:c1] - qb.to(dtype=torch.float32) * ds_f32.unsqueeze(1)
            dense_q_shards[s] = dq.cpu().numpy()
            dense_s_shards[s] = ds_fp16.cpu().numpy()

        if R > 0:
            Wr = W_rot[r_base + D : r_base + shard_n]
            row_e = sum64_rows((Wr * Wr).to(dtype=torch.float64))
            row_rms = torch.sqrt((row_e / float(K)).clamp_min(1e-16)).to(dtype=torch.float32)
            s_fp16 = (row_rms * SRD3B_DEFAULT_SCALE).clamp_min(1e-7).to(dtype=torch.float16)
            s_f32 = s_fp16.to(dtype=torch.float32)
            pay_s = torch.empty((R, K32, 3), dtype=torch.int32, device=device)
            E_r = torch.zeros((R, K), dtype=torch.float32, device=device)

            if spec.use_3band_glim:
                band_slices: List[Tuple[int, int, int]] = []
                for bspec in plan_a.shard_plans[s].srd_bands:
                    g_val = int(spec.quality_g_lim if bspec.preset == "quality" else spec.balanced_g_lim)
                    r0, r1 = int(bspec.start) - D, int(bspec.end) - D
                    if r1 > r0:
                        band_slices.append((r0, r1, g_val))
            else:
                band_slices = [(0, R, int(spec.uniform_g_lim))]

            for bj in range(K32 - 1, -1, -1):
                c0, c1 = bj * 32, (bj + 1) * 32
                blk = (
                    Wr[:, c0:c1] + _mm_by_mode(E_r[:, c1:], L_d[c1:, c0:c1], spec.math_mode, device)
                    if bj < K32 - 1
                    else Wr[:, c0:c1]
                )
                for r0, r1, g_val in band_slices:
                    pay_b, _ = encode_srd3b_exact(
                        blk[r0:r1],
                        tp_d,
                        s_f32[r0:r1],
                        G_lim=g_val,
                        col_weights_32=d_diag_d[c0:c1],
                        device=device,
                        return_device=True,
                        lib=lib,
                    )
                    pay_s[r0:r1, bj, :] = pay_b
                    q_b = decode_srd3b_gpu(pay_b, tp_d, lib=lib).reshape(r1 - r0, 32)
                    E_r[r0:r1, c0:c1] = (
                        Wr[r0:r1, c0:c1] - q_b.to(dtype=torch.float32) * s_f32[r0:r1].unsqueeze(1)
                    )
            srd_soa_shards[s] = pack_srd3b_soa_tiles(pay_s).cpu().numpy()
            srd_scl_shards[s] = s_fp16.cpu().numpy()

    return PackedSRD3BModule(
        layer_idx=int(layer_idx),
        mod_name=str(mod_name),
        out_features=N,
        in_features=K,
        dense_shards=eff_dense_shards,
        dense_per_shard=D,
        srd_payloads_soa=srd_soa_shards,
        srd_scales=srd_scl_shards,
        dense_q_i8=dense_q_shards,
        dense_scales=dense_s_shards,
        mu=mu_np.copy(),
        su_whitened=np.asarray(st.su_whitened, dtype=np.float16).copy(),
        sv=sv_sign.to(dtype=torch.float16).cpu().numpy(),
        mean_bias=mean_bias,
        row_perm=plan_a.row_perm.astype(np.int32),
    )


def parallel_quantize_srd3b_modules(
    layers: Sequence[nn.Module] | Mapping[int, nn.Module],
    all_stats: Mapping[int, Mapping[str, Any]],
    mod_list: Sequence[Tuple[int, str]],
    tp_u16: np.ndarray | torch.Tensor,
    *,
    spec: SRD3BQuantSpec = SRD3BQuantSpec(),
    spec_by_key: Optional[Mapping[Tuple[int, str], SRD3BQuantSpec]] = None,
    dense_top_frac_by_key: Optional[Mapping[Tuple[int, str], float]] = None,
    devices: Optional[Sequence[torch.device | str | int]] = None,
    ldl_cache: Optional[StreamLDLCache] = None,
    mod_to_stream: Mapping[str, str] = DEFAULT_MOD_TO_STREAM,
    col_parallel_mods: Iterable[str] = DEFAULT_COL_PARALLEL_MODS,
    group_by_stream: bool = True,
    lib: Any = None,
    on_task_done: Optional[Callable[[Any, torch.device, float], None]] = None,
) -> Tuple[Dict[Tuple[int, str], PackedSRD3BModule], WorkStealingStats]:
    """Quantize ``mod_list`` across ``devices`` using device-agnostic LPT work-stealing.

    Unlike static ``device_map``-bound workers, this distributes work evenly across
    all specified GPUs regardless of which layers are selected, caches/reuses
    ``block_ldl`` factorizations per ``(layer_idx, stream)``, and returns results
    in the exact order of ``mod_list``.

    Per-layer spec resolution precedence for each ``(layer_idx, mod_name)``:
      1. ``spec.resolve_for_layer(layer_idx, mod_name)`` (pattern ``layer_overrides``)
      2. ``spec_by_key[(layer_idx, mod_name)]`` if provided
      3. ``dense_top_frac_by_key[(layer_idx, mod_name)]`` if provided
    """
    dev_list = resolve_worker_devices(devices)
    if lib is None and any(d.type == "cuda" for d in dev_list):
        lib = load_srd3b_lib()

    tp_cpu = (
        tp_u16.detach().cpu().contiguous()
        if isinstance(tp_u16, torch.Tensor)
        else torch.from_numpy(np.ascontiguousarray(tp_u16).copy())
    )
    tp_by_dev: Dict[str, torch.Tensor] = {}
    for d in dev_list:
        if d.type == "cuda":
            # Warm up rocBLAS/hipBLASLt handles on the main thread before multi-GPU worker threads start.
            with torch.cuda.device(d):
                z32 = torch.zeros((4, 4), dtype=torch.float32, device=d)
                _ = torch.mm(z32, z32)
                z64 = torch.zeros((4, 4), dtype=torch.float64, device=d)
                _ = torch.mm(z64, z64)
                torch.cuda.synchronize(d)
        tp_by_dev[str(d)] = tp_cpu.to(device=d)

    cache = ldl_cache if ldl_cache is not None else StreamLDLCache()
    col_par_set = frozenset(col_parallel_mods)

    resolved_specs: Dict[Tuple[int, str], SRD3BQuantSpec] = {}
    for l_idx, m_name in mod_list:
        key = (int(l_idx), str(m_name))
        if spec_by_key is not None and key in spec_by_key:
            eff = spec_by_key[key].resolve_for_layer(key[0], key[1])
        else:
            eff = spec.resolve_for_layer(key[0], key[1])
        if dense_top_frac_by_key is not None and key in dense_top_frac_by_key:
            eff = dc_replace(eff, dense_top_frac=float(dense_top_frac_by_key[key]))
        resolved_specs[key] = eff

    def _get_layer(idx: int) -> nn.Module:
        return layers[idx]  # type: ignore[index]

    def _module_cost(l_idx: int, m_name: str) -> float:
        w = _get_submodule(_get_layer(l_idx), m_name).weight
        eff = resolved_specs[(int(l_idx), str(m_name))]
        if eff.use_3band_glim:
            r_sum = sum(eff.ratios) or 1.0
            q_frac = eff.ratios[0] / r_sum
            eff_g = q_frac * float(eff.quality_g_lim) + (1.0 - q_frac) * float(eff.balanced_g_lim)
        else:
            eff_g = float(eff.uniform_g_lim)
        # SRD-3b search cost scales with (1 - dense_top_frac) * eff_g; pure Dense INT8 gets small floor.
        srd_factor = max(0.05, (1.0 - float(eff.dense_top_frac)) * (eff_g / 256.0))
        return float(int(w.shape[0]) * int(w.shape[1])) * srd_factor

    if group_by_stream:
        # Group modules sharing (layer_idx, stream) so L_d stays resident on one GPU.
        grouped: Dict[Tuple[int, str], List[str]] = {}
        group_order: List[Tuple[int, str]] = []
        for l_idx, m_name in mod_list:
            s_name = mod_to_stream[m_name]
            gk = (int(l_idx), s_name)
            if gk not in grouped:
                grouped[gk] = []
                group_order.append(gk)
            grouped[gk].append(str(m_name))

        tasks: List[Tuple[Tuple[int, str], Tuple[int, str, List[str]]]] = [
            (gk, (gk[0], gk[1], grouped[gk])) for gk in group_order
        ]

        def _cost_group(item: Tuple[int, str, List[str]]) -> float:
            l_idx, _, m_names = item
            return sum(_module_cost(l_idx, m) for m in m_names)

        def _worker_group(
            item: Tuple[int, str, List[str]], dev: torch.device
        ) -> Dict[Tuple[int, str], PackedSRD3BModule]:
            l_idx, s_name, m_names = item
            layer = _get_layer(l_idx)
            st = all_stats[l_idx][s_name]
            tp_d = tp_by_dev[str(dev)]
            local_ldl: Dict[Tuple[int, float, str], Tuple[torch.Tensor, torch.Tensor]] = {}
            out_local: Dict[Tuple[int, str], PackedSRD3BModule] = {}
            for m_name in m_names:
                eff_spec = resolved_specs[(l_idx, m_name)]
                ldl_key = (int(eff_spec.had_k), float(eff_spec.ldlq_damp), str(eff_spec.math_mode))
                if ldl_key not in local_ldl:
                    local_ldl[ldl_key] = cache.get_or_compute(
                        l_idx,
                        s_name,
                        st,
                        dev,
                        had_k=eff_spec.had_k,
                        damp=eff_spec.ldlq_damp,
                        math_mode=eff_spec.math_mode,
                    )
                L_d, d_diag_d = local_ldl[ldl_key]
                lin = _get_submodule(layer, m_name)
                out_local[(l_idx, m_name)] = quantize_srd3b_module_on_device(
                    l_idx,
                    m_name,
                    lin.weight,
                    st,
                    L_d,
                    d_diag_d,
                    tp_d,
                    dev,
                    spec=eff_spec,
                    col_parallel_mods=col_par_set,
                    lib=lib,
                )
            local_ldl.clear()
            return out_local

        grouped_res, stats = dispatch_work_stealing(
            tasks,
            _worker_group,
            devices=dev_list,
            cost_fn=_cost_group,
            on_task_done=on_task_done,
        )
        flat: Dict[Tuple[int, str], PackedSRD3BModule] = {}
        for sub in grouped_res.values():
            flat.update(sub)
        ordered = {(int(l_idx), str(m_name)): flat[(int(l_idx), str(m_name))] for l_idx, m_name in mod_list}
        return ordered, stats

    # Fine-grained per-module work-stealing (useful when a single stream has many large projections).
    mod_tasks: List[Tuple[Tuple[int, str], Tuple[int, str]]] = [
        ((int(l_idx), str(m_name)), (int(l_idx), str(m_name))) for l_idx, m_name in mod_list
    ]

    def _cost_mod(item: Tuple[int, str]) -> float:
        return _module_cost(item[0], item[1])

    def _worker_mod(item: Tuple[int, str], dev: torch.device) -> PackedSRD3BModule:
        l_idx, m_name = item
        s_name = mod_to_stream[m_name]
        eff_spec = resolved_specs[(l_idx, m_name)]
        layer = _get_layer(l_idx)
        st = all_stats[l_idx][s_name]
        L_d, d_diag_d = cache.get_or_compute(
            l_idx,
            s_name,
            st,
            dev,
            had_k=eff_spec.had_k,
            damp=eff_spec.ldlq_damp,
            math_mode=eff_spec.math_mode,
        )
        tp_d = tp_by_dev[str(dev)]
        lin = _get_submodule(layer, m_name)
        res = quantize_srd3b_module_on_device(
            l_idx,
            m_name,
            lin.weight,
            st,
            L_d,
            d_diag_d,
            tp_d,
            dev,
            spec=eff_spec,
            col_parallel_mods=col_par_set,
            lib=lib,
        )
        del L_d, d_diag_d
        return res

    return dispatch_work_stealing(
        mod_tasks,
        _worker_mod,
        devices=dev_list,
        cost_fn=_cost_mod,
        on_task_done=on_task_done,
    )
