"""AMD Quark algorithm processor for SRD weight quantization."""
from __future__ import annotations

import fnmatch
import time
from collections.abc import Mapping
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from . import ordered_gemm_hip, ordered_sum_hip
from .capture import (
    CaptureResult,
    _same_live_tensor,
    _tensor_version,
    capture_to_act_mean_std,
    capture_to_act_rms,
    capture_to_hessians,
)
from .codec import (
    BLOCK_WEIGHTS,
    FAST_ENCODER_PRESETS,
    build_srd_grid_lut,
    load_or_train_codebook,
    load_srd_lib,
    pack_biased_tp_u32,
)
from .config import SRDConfig
from .corpus import Document
from .export import export_srd_safetensors
from .metrics import sum64_rows
from .module import SRDLinear
from .numeric import fast_mm, fast_sum_rows, is_fast_math, math_dtype, mm64
from .scaling import QuantizedSRDWeight, quantize_linear_weight
from .sensitivity import SensitivityResult, capture_output_sensitivity, load_sensitivity

__all__ = ["SRDProcessor"]


def _set_submodule(root: nn.Module, dotted_name: str, new_module: nn.Module) -> None:
    parts = dotted_name.split(".")
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], new_module)


def _move_to_device(obj: Any, device: torch.device) -> Any:
    if isinstance(obj, torch.Tensor):
        return obj.to(device)
    if isinstance(obj, Mapping):
        return {k: _move_to_device(v, device) for k, v in obj.items()}
    if isinstance(obj, tuple):
        return tuple(_move_to_device(v, device) for v in obj)
    if isinstance(obj, list):
        return [_move_to_device(v, device) for v in obj]
    return obj


def _infer_model_device(model: nn.Module) -> torch.device:
    for p in model.parameters():
        return p.device
    for b in model.buffers():
        return b.device
    return torch.device("cpu")


class SRDProcessor:
    """Algorithm processor for SRD weight quantization.

    Workflow inside :meth:`apply`:
      1. Select target ``nn.Linear`` modules matching ``include_layers`` /
         ``exclude_layers`` whose ``in_features`` is a multiple of 32 (and
         ``group_size`` when ``scale_mode == "per_128"``).
      2. Resolve per-layer calibration statistics (activation RMS, optional
         input Hessian ``H_I`` for Phase 2 LDLQ, optional activation samples
         for ``s_in_auto_alpha``, and optional output sensitivity ``diag(H_O)``
         for Phase 3 N-direction banding).
      3. Load or train the deterministic 4D unit codebook (``tp_i8``), pack
         ``tp_biased``, and build the ``32^4`` fast-encoder LUT once on GPU.
      4. Quantize each layer via :func:`quantize_linear_weight`:
         * ``mode == "offline"``: write dequantized weights back into ``nn.Linear``.
         * ``mode == "packed"``: replace ``nn.Linear`` with packed :class:`SRDLinear`.
      5. Optionally export a packed ``safetensors`` checkpoint if ``export_dir`` is set.
    """

    def __init__(
        self,
        model: nn.Module,
        quant_algo_config: SRDConfig,
        calib_data: Any = None,
        *,
        hessians: Optional[Mapping[str, torch.Tensor]] = None,
        sensitivity: Optional[SensitivityResult | Mapping[str, torch.Tensor]] = None,
    ) -> None:
        if not isinstance(quant_algo_config, SRDConfig):
            if isinstance(quant_algo_config, Mapping):
                quant_algo_config = SRDConfig.from_dict(dict(quant_algo_config))
            else:
                raise TypeError(f"Expected SRDConfig, got {type(quant_algo_config).__name__}")
        self.model = model
        self.config = quant_algo_config
        self.calib_data = calib_data
        self._explicit_hessians = dict(hessians) if hessians is not None else None
        self._explicit_sensitivity = sensitivity

        self.tp_i8: Optional[np.ndarray] = None
        self.layer_stats: Dict[str, Dict[str, Any]] = {}
        self.quantized_weights: Dict[str, QuantizedSRDWeight] = {}

    def _matches_filters(self, name: str) -> bool:
        inc = self.config.include_layers
        exc = self.config.exclude_layers
        if inc is not None and not any(fnmatch.fnmatch(name, pat) for pat in inc):
            return False
        if exc is not None and any(fnmatch.fnmatch(name, pat) for pat in exc):
            return False
        return True

    def _select_target_linears(self) -> List[Tuple[str, nn.Linear]]:
        targets: List[Tuple[str, nn.Linear]] = []
        for name, mod in self.model.named_modules():
            if not isinstance(mod, nn.Linear):
                continue
            if not self._matches_filters(name):
                continue
            eff_cfg = self.config.resolve_for_layer(name)
            needs_group = eff_cfg.scale_mode == "per_128" or (
                eff_cfg.use_n_banding and any(m == "per_128" for m in eff_cfg.n_band_scale_modes)
            )
            K = int(mod.in_features)
            if K % BLOCK_WEIGHTS != 0:
                continue
            if needs_group and K % int(eff_cfg.group_size) != 0:
                continue
            targets.append((name, mod))
        return targets

    def _is_live_calib_iterable(self) -> bool:
        if self.calib_data is None:
            return False
        if isinstance(self.calib_data, (CaptureResult, Mapping)):
            return False
        return True

    def _resolve_calibration(
        self,
        targets: List[Tuple[str, nn.Linear]],
        *,
        need_rms: bool,
        need_hessian: bool,
        need_sample: bool,
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        """Resolve ``(act_rms_map, hessian_map, sample_map)`` from pre-captured or live data."""
        act_rms_map: Dict[str, torch.Tensor] = {}
        hessian_map: Dict[str, torch.Tensor] = {}
        sample_map: Dict[str, torch.Tensor] = {}
        if not targets:
            return act_rms_map, hessian_map, sample_map

        target_dims = {name: int(mod.in_features) for name, mod in targets}

        if self._explicit_hessians is not None:
            for name, k_dim in target_dims.items():
                if name in self._explicit_hessians:
                    h = torch.as_tensor(self._explicit_hessians[name], dtype=torch.float64)
                    if tuple(h.shape) == (k_dim, k_dim):
                        hessian_map[name] = h

        if self.calib_data is None:
            return act_rms_map, hessian_map, sample_map

        def _extract_from_capture_tensors(tensors_map: Mapping[str, Any]) -> None:
            if need_rms:
                raw_rms = capture_to_act_rms(tensors_map)
                for k, v in raw_rms.items():
                    if k in target_dims and int(v.numel()) == target_dims[k]:
                        act_rms_map[k] = v
            if need_hessian:
                raw_h = capture_to_hessians(tensors_map, device=self.config.device, math_mode=self.config.math_mode)
                for k, v in raw_h.items():
                    if k in target_dims and k not in hessian_map and tuple(v.shape) == (target_dims[k], target_dims[k]):
                        hessian_map[k] = v
            if need_sample:
                for k, entry in tensors_map.items():
                    if k in target_dims and isinstance(entry, Mapping) and entry.get("sample") is not None:
                        s = torch.as_tensor(entry["sample"], dtype=torch.float32)
                        if s.ndim >= 2 and int(s.shape[-1]) == target_dims[k]:
                            sample_map[k] = s

        if isinstance(self.calib_data, CaptureResult):
            _extract_from_capture_tensors(self.calib_data.tensors)
            return act_rms_map, hessian_map, sample_map

        if isinstance(self.calib_data, Mapping):
            if "tensors" in self.calib_data and isinstance(self.calib_data["tensors"], Mapping):
                _extract_from_capture_tensors(self.calib_data["tensors"])
                return act_rms_map, hessian_map, sample_map
            if any(
                isinstance(v, Mapping) and ("channel_sumsq" in v or "gram" in v or "sample" in v)
                for v in self.calib_data.values()
            ):
                _extract_from_capture_tensors(self.calib_data)
                return act_rms_map, hessian_map, sample_map
            for name, k_dim in target_dims.items():
                if name in self.calib_data:
                    t = torch.as_tensor(self.calib_data[name], dtype=torch.float32)
                    if t.ndim == 1 and int(t.numel()) == k_dim and need_rms:
                        act_rms_map[name] = t
                    elif t.ndim == 2 and tuple(t.shape) == (k_dim, k_dim) and need_hessian and name not in hessian_map:
                        hessian_map[name] = t.to(dtype=torch.float64)
            return act_rms_map, hessian_map, sample_map

        # Live calibration pass
        live_rms, live_h, live_s = self._collect_live_calibration(
            targets,
            collect_hessian=need_hessian and (len(hessian_map) < len(targets)),
            collect_sample=need_sample,
        )
        if need_rms:
            act_rms_map.update(live_rms)
        if need_hessian:
            for k, v in live_h.items():
                if k not in hessian_map:
                    hessian_map[k] = v
        if need_sample:
            sample_map.update(live_s)
        return act_rms_map, hessian_map, sample_map

    def _resolve_activation_rms(
        self,
        targets: List[Tuple[str, nn.Linear]],
    ) -> Dict[str, torch.Tensor]:
        """Resolve per-layer ``act_rms`` from CaptureResult, precomputed mapping, or live batches."""
        rms, _, _ = self._resolve_calibration(targets, need_rms=True, need_hessian=False, need_sample=False)
        return rms

    def _collect_live_calibration(
        self,
        targets: List[Tuple[str, nn.Linear]],
        *,
        collect_hessian: bool = False,
        collect_sample: bool = False,
        max_sample_rows: int = 512,
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        """Collect per-input-channel RMS and optional Hessian / sample via ordered FP64 ops.

        Uses GPU ordered kernels (:mod:`ordered_gemm_hip` / :mod:`ordered_sum_hip`)
        when activations are on CUDA/HIP (0-ULP bit-identical to CPU) and deduplicates
        per-batch ``X^T X`` / ``sumsq`` across sibling layers receiving the exact
        same input activation tensor (e.g. ``q/k/v``, ``gate/up``).
        """
        if self.calib_data is None or not targets:
            return {}, {}, {}

        max_tokens = int(self.config.max_calib_tokens)
        max_batches = self.config.calib_batches

        sq_sums: Dict[str, torch.Tensor] = {
            name: torch.zeros((int(mod.in_features),), dtype=torch.float64)
            for name, mod in targets
        }
        gram_sums: Dict[str, torch.Tensor] = (
            {
                name: torch.zeros((int(mod.in_features), int(mod.in_features)), dtype=torch.float64)
                for name, mod in targets
            }
            if collect_hessian
            else {}
        )
        sample_bufs: Dict[str, List[torch.Tensor]] = {name: [] for name, _ in targets} if collect_sample else {}
        sample_counts: Dict[str, int] = {name: 0 for name, _ in targets}
        tok_counts: Dict[str, int] = {name: 0 for name, _ in targets}
        # Track sequence of shared input IDs per layer to alias identical H_I tensors.
        input_sigs: Dict[str, List[int]] = {name: [] for name, _ in targets}
        # Bounded live-tensor cache cleared after each batch:
        # entries = (x_ref, x_ver, take_rows, cache_id, batch_sq_cpu, batch_gram_cpu_or_None)
        step_cache: List[Tuple[torch.Tensor, Optional[int], int, int, torch.Tensor, Optional[torch.Tensor]]] = []
        next_cache_id = [0]
        handles = []

        def _make_hook(layer_name: str, k_dim: int):
            def _pre_hook(_mod: nn.Module, inputs: Tuple[Any, ...]) -> None:
                if not inputs or not isinstance(inputs[0], torch.Tensor):
                    return
                remaining = max_tokens - tok_counts[layer_name]
                if remaining <= 0:
                    return
                x = inputs[0].detach()
                if x.numel() == 0 or int(x.shape[-1]) != k_dim:
                    return
                x_2d = x.reshape(-1, k_dim)
                take_rows = min(int(x_2d.shape[0]), remaining)
                if take_rows <= 0:
                    return

                # Check bounded sibling-input cache (holds live refs so data_ptr cannot be reused).
                hit_entry: Optional[Tuple[int, torch.Tensor, Optional[torch.Tensor]]] = None
                for idx, (ref_t, ref_ver, ref_take, cid, c_sq, c_gram) in enumerate(step_cache):
                    if ref_take == take_rows and _same_live_tensor(x, ref_t, ref_ver):
                        hit_entry = (cid, c_sq, c_gram)
                        if idx != len(step_cache) - 1:
                            step_cache.append(step_cache.pop(idx))
                        break

                if hit_entry is not None:
                    cid, batch_sq, batch_gram = hit_entry
                else:
                    x_slice = x_2d[:take_rows]
                    fast = is_fast_math(self.config.math_mode)
                    if fast:
                        dt = math_dtype(self.config.math_mode)
                        x_t = x_slice.to(dtype=dt)
                        batch_sq = fast_sum_rows((x_t * x_t).transpose(0, 1), dtype=torch.float64).cpu()
                        batch_gram = (
                            fast_mm(x_t.transpose(0, 1), x_t).to(device="cpu", dtype=torch.float64).contiguous()
                            if collect_hessian
                            else None
                        )
                    else:
                        use_gpu = (
                            x_slice.is_cuda
                            and ordered_sum_hip.is_available(x_slice.device)
                            and (not collect_hessian or ordered_gemm_hip.is_available(x_slice.device))
                        )
                        if use_gpu:
                            x_f64_d = x_slice.to(dtype=torch.float64).contiguous()
                            batch_sq = sum64_rows((x_f64_d * x_f64_d).transpose(0, 1).contiguous()).cpu()
                            batch_gram = (
                                mm64(x_f64_d.transpose(0, 1).contiguous(), x_f64_d).cpu()
                                if collect_hessian
                                else None
                            )
                        else:
                            x_f64 = x_slice.to(device="cpu", dtype=torch.float64).contiguous()
                            batch_sq = sum64_rows((x_f64 * x_f64).transpose(0, 1).contiguous())
                            batch_gram = (
                                mm64(x_f64.transpose(0, 1).contiguous(), x_f64)
                                if collect_hessian
                                else None
                            )
                    cid = next_cache_id[0]
                    next_cache_id[0] += 1
                    step_cache.append((x, _tensor_version(x), take_rows, cid, batch_sq, batch_gram))
                    if len(step_cache) > 4:
                        step_cache.pop(0)

                sq_sums[layer_name] = sq_sums[layer_name] + batch_sq
                if collect_hessian and batch_gram is not None:
                    gram_sums[layer_name] = gram_sums[layer_name] + batch_gram
                if collect_sample and sample_counts[layer_name] < max_sample_rows:
                    take_s = min(max_sample_rows - sample_counts[layer_name], take_rows)
                    sample_bufs[layer_name].append(
                        x_2d[:take_s].to(device="cpu", dtype=torch.float32).contiguous()
                    )
                    sample_counts[layer_name] += take_s
                tok_counts[layer_name] += take_rows
                input_sigs[layer_name].append(cid)

            return _pre_hook

        for name, mod in targets:
            handles.append(mod.register_forward_pre_hook(_make_hook(name, int(mod.in_features))))

        was_training = self.model.training
        model_dev = _infer_model_device(self.model)
        try:
            self.model.eval()
            with torch.no_grad():
                for batch_idx, batch in enumerate(self.calib_data):
                    if max_batches is not None and batch_idx >= int(max_batches):
                        break
                    if all(tok_counts[name] >= max_tokens for name, _ in targets):
                        break
                    if isinstance(batch, Document):
                        batch = {"input_ids": batch.ids}
                    moved = _move_to_device(batch, model_dev)
                    if isinstance(moved, Mapping):
                        self.model(**moved)
                    elif isinstance(moved, (tuple, list)):
                        if len(moved) > 0 and isinstance(moved[0], Mapping):
                            self.model(**moved[0])
                        else:
                            try:
                                self.model(*moved)
                            except TypeError:
                                if len(moved) > 0:
                                    self.model(moved[0])
                    else:
                        self.model(moved)
                    step_cache.clear()
        finally:
            step_cache.clear()
            for h in handles:
                h.remove()
            if was_training:
                self.model.train()

        act_rms: Dict[str, torch.Tensor] = {}
        hessians: Dict[str, torch.Tensor] = {}
        samples: Dict[str, torch.Tensor] = {}
        canonical_h_by_sig: Dict[Tuple[int, ...], torch.Tensor] = {}
        for name, _ in targets:
            cnt = tok_counts[name]
            if cnt > 0:
                act_rms[name] = torch.sqrt((sq_sums[name] / float(cnt)).clamp_min(1e-16)).to(dtype=torch.float32)
                if collect_hessian:
                    sig_key = tuple(input_sigs[name])
                    if sig_key in canonical_h_by_sig:
                        hessians[name] = canonical_h_by_sig[sig_key]
                        gram_sums.pop(name, None)
                    else:
                        g_mat = gram_sums.pop(name)
                        h = g_mat / float(cnt)
                        del g_mat
                        h_sym = (0.5 * (h + h.transpose(0, 1))).contiguous()
                        del h
                        canonical_h_by_sig[sig_key] = h_sym
                        hessians[name] = h_sym
                if collect_sample and sample_bufs[name]:
                    samples[name] = torch.cat(sample_bufs[name], dim=0).contiguous()
        return act_rms, hessians, samples

    def _resolve_sensitivity(
        self,
        targets: List[Tuple[str, nn.Linear]],
    ) -> Dict[str, torch.Tensor]:
        """Resolve per-layer ``diag(H_O)[N]`` from explicit arg, file path, or live true-Fisher pass."""
        if not targets:
            return {}
        target_out = {name: int(mod.out_features) for name, mod in targets}

        if self._explicit_sensitivity is not None:
            raw = (
                self._explicit_sensitivity.diag_ho
                if isinstance(self._explicit_sensitivity, SensitivityResult)
                else self._explicit_sensitivity
            )
            return {
                k: torch.as_tensor(v, dtype=torch.float64).detach().cpu().reshape(-1)
                for k, v in raw.items()
                if k in target_out and int(torch.as_tensor(v).numel()) == target_out[k]
            }

        if self.config.sensitivity_path is not None:
            res = load_sensitivity(self.config.sensitivity_path)
            return {
                k: v for k, v in res.diag_ho.items() if k in target_out and int(v.numel()) == target_out[k]
            }

        if self._is_live_calib_iterable():
            docs: List[Any] = []
            max_batches = self.config.calib_batches
            for idx, batch in enumerate(self.calib_data):
                if max_batches is not None and idx >= int(max_batches):
                    break
                docs.append(batch)
            if docs:
                try:
                    res = capture_output_sensitivity(
                        self.model,
                        docs,
                        [name for name, _ in targets],
                        device=_infer_model_device(self.model),
                        loss_mode="true_fisher",
                        seed=self.config.hadamard_seed,
                        math_mode=self.config.math_mode,
                    )
                    return res.diag_ho
                except Exception:
                    return {}
        return {}

    def apply(self) -> None:
        """Run SRD quantization across all selected ``nn.Linear`` layers in ``self.model``."""
        cfg = self.config
        targets = self._select_target_linears()
        if not targets:
            return

        need_whitening = bool(
            cfg.use_act_whitening or any(cfg.resolve_for_layer(name).use_act_whitening for name, _ in targets)
        )
        need_rms = bool(cfg.use_s_in or cfg.use_n_banding)
        need_hessian = bool(cfg.use_ldlq)
        need_sample = bool((cfg.use_s_in and cfg.s_in_auto_alpha) or need_whitening)

        act_rms_map: Dict[str, torch.Tensor] = {}
        act_mean_map: Dict[str, torch.Tensor] = {}
        act_std_map: Dict[str, torch.Tensor] = {}
        hessian_map: Dict[str, torch.Tensor] = {}
        sample_map: Dict[str, torch.Tensor] = {}
        if need_whitening and isinstance(self.calib_data, (CaptureResult, Mapping)):
            act_mean_map, act_std_map = capture_to_act_mean_std(self.calib_data)
        if (need_rms or need_hessian or need_sample) and (
            self.calib_data is not None or self._explicit_hessians is not None
        ):
            act_rms_map, hessian_map, sample_map = self._resolve_calibration(
                targets,
                need_rms=need_rms,
                need_hessian=need_hessian,
                need_sample=need_sample,
            )

        sensitivity_map: Dict[str, torch.Tensor] = {}
        if cfg.use_n_banding:
            sensitivity_map = self._resolve_sensitivity(targets)

        _, tp_i8 = load_or_train_codebook(
            cfg.codebook_path,
            cfg.resolved_base_scale(),
            cfg.resolved_sp(),
            seed=cfg.codebook_seed,
            n_samples=cfg.codebook_samples,
            iters=cfg.codebook_iters,
            device=cfg.device,
        )
        self.tp_i8 = tp_i8

        dev = torch.device(cfg.device)
        k_grid = int(FAST_ENCODER_PRESETS[cfg.preset]["k_grid"])
        lut_cache = build_srd_grid_lut(tp_i8, k_grid=k_grid, device=dev)
        lib = load_srd_lib()
        tp_biased_u32 = pack_biased_tp_u32(tp_i8)
        tp_biased_d = torch.from_numpy(tp_biased_u32.view(np.int32)).to(dev).contiguous()

        self.layer_stats.clear()
        self.quantized_weights.clear()
        ldl_cache: Dict[Any, Tuple[torch.Tensor, torch.Tensor]] = {}

        try:
            for name, mod in targets:
                t0 = time.perf_counter()
                orig_device = mod.weight.device
                orig_dtype = mod.weight.dtype
                q = quantize_linear_weight(
                    mod.weight,
                    tp_i8,
                    cfg,
                    act_rms=act_rms_map.get(name),
                    act_sample=sample_map.get(name),
                    act_mean=act_mean_map.get(name),
                    act_std=act_std_map.get(name),
                    hessian=hessian_map.get(name),
                    row_sensitivity=sensitivity_map.get(name),
                    layer_name=name,
                    lut_cache=lut_cache,
                    tp_biased_d=tp_biased_d,
                    lib=lib,
                    ldl_cache=ldl_cache,
                )
                elapsed = time.perf_counter() - t0
                N, K = int(mod.out_features), int(mod.in_features)
                eff_bpw = q.effective_bpw()

                eff_cfg = cfg.resolve_for_layer(name)
                dense_n = int(q.dense_q_i8.shape[0]) if q.dense_q_i8 is not None else 0
                self.layer_stats[name] = {
                    "shape": [N, K],
                    "scale_mode": q.scale_mode,
                    "use_s_in": bool(q.s_in is not None),
                    "used_act_rms": name in act_rms_map,
                    "use_hadamard": bool(q.had_k > 1 or q.had_n > 1),
                    "had_k": int(q.had_k),
                    "had_n": int(q.had_n),
                    "use_ldlq": bool(eff_cfg.use_ldlq and name in hessian_map),
                    "math_mode": str(eff_cfg.math_mode),
                    "use_n_banding": bool(eff_cfg.use_n_banding),
                    "dense_rows": dense_n,
                    "dense_frac": float(dense_n) / float(N) if N > 0 else 0.0,
                    "dense_outlier_frac": float(eff_cfg.n_band_dense_outlier_frac) if eff_cfg.use_n_banding else 0.0,
                    "effective_bpw": float(eff_bpw),
                    "mse": float(q.mse),
                    "nmse": float(q.nmse),
                    "sqnr_db": float(q.sqnr_db),
                    "elapsed_s": float(elapsed),
                }

                if cfg.mode == "offline":
                    with torch.no_grad():
                        mod.weight.data.copy_(q.w_hat.to(device=orig_device, dtype=orig_dtype))
                    if cfg.export_dir is not None:
                        q.drop_w_hat()
                        self.quantized_weights[name] = q
                else:
                    packed_mod = SRDLinear.from_quantized(
                        q,
                        tp_biased_u32,
                        bias=mod.bias,
                        use_wmma=cfg.use_wmma,
                    ).to(orig_device)
                    _set_submodule(self.model, name, packed_mod)

                if cfg.verbose:
                    print(
                        f"[SRD] {name} ({N}x{K}, {q.scale_mode}, bpw={eff_bpw:.4f}): "
                        f"SQNR={q.sqnr_db:.2f} dB, NMSE={q.nmse:.6f} ({elapsed:.3f}s)"
                    )
        finally:
            ldl_cache.clear()

        if cfg.export_dir is not None:
            export_srd_safetensors(
                self.model,
                cfg.export_dir,
                tp_i8=tp_i8,
                cfg=cfg,
                quantized_layers=self.quantized_weights if cfg.mode == "offline" else None,
                layer_stats=self.layer_stats,
            )
