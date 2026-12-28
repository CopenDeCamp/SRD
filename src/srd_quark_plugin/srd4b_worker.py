"""Device-agnostic multi-GPU work-stealing worker for SRD-4b module quantization.

Symmetric counterpart to :mod:`srd_quark_plugin.srd3b_worker` built on top of
the shared codec-agnostic :mod:`srd_quark_plugin.worker` substrate.

Use this module for independent per-layer multi-GPU SRD-4b quantization (data-free
or pre-captured calibration statistics / Hessians / §2 whitening), where each
target ``nn.Linear`` is dispatched dynamically across all visible GPUs via LPT
work-stealing instead of being bound to ``device_map``. For inter-block error
propagating sequential quantization, see :mod:`srd_quark_plugin.streaming`.
"""
from __future__ import annotations

import ctypes
import fnmatch
from dataclasses import replace as dc_replace
from typing import (
    Callable,
    Dict,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Union,
)

import numpy as np
import torch
import torch.nn as nn

from .codec import BLOCK_WEIGHTS
from .config import SRDConfig
from .scaling import (
    DeviceQuantContext,
    QuantizedSRDWeight,
    build_device_quant_contexts,
    quantize_linear_weight,
)
from .worker import (
    WorkStealingStats,
    dispatch_work_stealing,
    resolve_worker_devices,
)

__all__ = [
    "SRD4BQuantSpec",
    "parallel_quantize_srd4b_modules",
    "select_srd4b_target_linears",
]

#: Symmetric alias for :class:`SRDConfig` (mirrors ``SRD3BQuantSpec`` without duplicating schema).
SRD4BQuantSpec = SRDConfig

WeightOrLinear = Union[nn.Linear, torch.Tensor]


def select_srd4b_target_linears(
    model: nn.Module,
    *,
    include_layers: Optional[Sequence[str]] = None,
    exclude_layers: Optional[Sequence[str]] = None,
    in_align: int = BLOCK_WEIGHTS,
    out_align: int = 16,
) -> Tuple[List[Tuple[str, nn.Linear]], List[str]]:
    """Collect ``(name, nn.Linear)`` targets eligible for SRD-4b quantization.

    Returns ``(targets, skipped_reasons)`` preserving ``model.named_modules()`` order.
    """
    targets: List[Tuple[str, nn.Linear]] = []
    skipped: List[str] = []
    for name, mod in model.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        if include_layers is not None and not any(fnmatch.fnmatch(name, pat) for pat in include_layers):
            skipped.append(name)
            continue
        if exclude_layers is not None and any(fnmatch.fnmatch(name, pat) for pat in exclude_layers):
            skipped.append(name)
            continue
        N, K = int(mod.weight.shape[0]), int(mod.weight.shape[1])
        if (in_align > 1 and K % in_align != 0) or (out_align > 1 and N % out_align != 0):
            skipped.append(f"{name} (shape {N}x{K})")
            continue
        targets.append((name, mod))
    return targets, skipped


def _extract_weight_tensor(obj: WeightOrLinear) -> torch.Tensor:
    if isinstance(obj, nn.Linear):
        return obj.weight.detach()
    if isinstance(obj, torch.Tensor):
        return obj.detach()
    raise TypeError(f"Expected nn.Linear or torch.Tensor, got {type(obj).__name__}")


def _resolve_layer_cfg(
    name: str,
    base_cfg: SRDConfig,
    cfg_by_key: Optional[Mapping[str, SRDConfig]],
    dense_top_frac_by_key: Optional[Mapping[str, float]],
) -> SRDConfig:
    """Resolve effective ``SRDConfig`` for ``name`` with the same 3-tier precedence as SRD-3b.

    Precedence:
      1. ``base_cfg.resolve_for_layer(name)`` (pattern ``layer_overrides``)
      2. ``cfg_by_key[name].resolve_for_layer(name)`` if provided
      3. ``dense_top_frac_by_key[name]`` if provided (enables ``use_n_banding=True`` when > 0)
    """
    if cfg_by_key is not None and name in cfg_by_key:
        eff = cfg_by_key[name].resolve_for_layer(name)
    else:
        eff = base_cfg.resolve_for_layer(name)
    if dense_top_frac_by_key is not None and name in dense_top_frac_by_key:
        dtf = float(dense_top_frac_by_key[name])
        eff = dc_replace(
            eff,
            use_n_banding=(eff.use_n_banding or dtf > 0.0),
            n_band_dense_top_frac=dtf,
        )
    return eff


def _collect_all_referenced_cfg_for_contexts(
    base_cfg: SRDConfig,
    resolved_cfgs: Mapping[str, SRDConfig],
) -> SRDConfig:
    """Build a lightweight union ``SRDConfig`` so ``build_device_quant_contexts`` prepares all needed LUTs."""
    all_presets: List[str] = []
    for c in (base_cfg, *resolved_cfgs.values()):
        for p in c.all_referenced_presets():
            if p not in all_presets:
                all_presets.append(p)
    if not all_presets:
        return base_cfg
    synth_overrides = tuple({"pattern": f"__ctx_{i}__", "preset": p} for i, p in enumerate(all_presets))
    return dc_replace(base_cfg, layer_overrides=synth_overrides)


def parallel_quantize_srd4b_modules(
    targets: Union[Sequence[Tuple[str, WeightOrLinear]], Mapping[str, WeightOrLinear]],
    tp_i8: np.ndarray,
    cfg: SRDConfig,
    *,
    act_rms_map: Optional[Mapping[str, torch.Tensor]] = None,
    act_sample_map: Optional[Mapping[str, torch.Tensor]] = None,
    act_mean_map: Optional[Mapping[str, torch.Tensor]] = None,
    act_std_map: Optional[Mapping[str, torch.Tensor]] = None,
    hessian_map: Optional[Mapping[str, torch.Tensor]] = None,
    hessian_is_centered: bool = False,
    row_sensitivity_map: Optional[Mapping[str, torch.Tensor]] = None,
    cfg_by_key: Optional[Mapping[str, SRDConfig]] = None,
    dense_top_frac_by_key: Optional[Mapping[str, float]] = None,
    keep_w_hat: bool = False,
    devices: Optional[Sequence[torch.device | str | int]] = None,
    device_contexts: Optional[Mapping[torch.device, DeviceQuantContext]] = None,
    lib: Optional[ctypes.CDLL] = None,
    on_task_done: Optional[Callable[[str, torch.device, float], None]] = None,
) -> Tuple[Dict[str, QuantizedSRDWeight], WorkStealingStats]:
    """Quantize ``targets`` to SRD-4b across ``devices`` using LPT work-stealing.

    Mirrors :func:`~srd_quark_plugin.srd3b_worker.parallel_quantize_srd3b_modules`:
      * Resolves per-layer config via ``cfg.layer_overrides`` → ``cfg_by_key`` →
        ``dense_top_frac_by_key``.
      * Pre-builds per-GPU ``DeviceQuantContext`` (``tp_biased``, all referenced
        ``32^4`` LUTs, and main-thread rocBLAS/hipBLASLt handle warmup) unless
        ``device_contexts`` is already supplied.
      * Stages cross-GPU weights via host RAM to avoid concurrent P2P transfer races.
      * Schedules layers in descending parameter-count order (LPT) across all
        worker devices and returns results in the exact input key order.
    """
    items: List[Tuple[str, WeightOrLinear]] = (
        list(targets.items()) if isinstance(targets, Mapping) else list(targets)
    )
    dev_list = resolve_worker_devices(devices)
    if not items:
        return {}, WorkStealingStats(
            total_tasks=0,
            wall_seconds=0.0,
            tasks_per_device={str(d): 0 for d in dev_list},
            busy_seconds_per_device={str(d): 0.0 for d in dev_list},
        )

    resolved_cfgs: Dict[str, SRDConfig] = {
        str(name): _resolve_layer_cfg(str(name), cfg, cfg_by_key, dense_top_frac_by_key)
        for name, _ in items
    }

    need_ctx_build = device_contexts is None or not all(d in device_contexts for d in dev_list)
    if need_ctx_build:
        ctx_cfg = _collect_all_referenced_cfg_for_contexts(cfg, resolved_cfgs)
        contexts: Mapping[torch.device, DeviceQuantContext] = build_device_quant_contexts(
            tp_i8, ctx_cfg, dev_list, lib=lib
        )
    else:
        contexts = device_contexts  # type: ignore[assignment]

    tasks: List[Tuple[str, Tuple[str, torch.Tensor]]] = [
        (str(name), (str(name), _extract_weight_tensor(obj))) for name, obj in items
    ]

    def _worker(item: Tuple[str, torch.Tensor], dev: torch.device) -> QuantizedSRDWeight:
        lname, weight = item
        if weight.device.type == "cuda" and dev.type == "cuda" and weight.device != dev:
            w_in = weight.to(device="cpu")
        else:
            w_in = weight
        q = quantize_linear_weight(
            w_in,
            tp_i8,
            resolved_cfgs[lname],
            act_rms=act_rms_map.get(lname) if act_rms_map is not None else None,
            act_sample=act_sample_map.get(lname) if act_sample_map is not None else None,
            act_mean=act_mean_map.get(lname) if act_mean_map is not None else None,
            act_std=act_std_map.get(lname) if act_std_map is not None else None,
            hessian=hessian_map.get(lname) if hessian_map is not None else None,
            hessian_is_centered=hessian_is_centered,
            row_sensitivity=row_sensitivity_map.get(lname) if row_sensitivity_map is not None else None,
            layer_name=lname,
            worker_devices=[dev],
            device_contexts=contexts,
        )
        if not keep_w_hat:
            q.drop_w_hat()
        return q

    return dispatch_work_stealing(
        tasks,
        _worker,
        devices=dev_list,
        cost_fn=lambda item: float(int(item[1].numel())),
        on_task_done=on_task_done,
        warmup_blas=not need_ctx_build,
    )
