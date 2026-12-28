"""Capture real Linear input activations for SRD ``s_in`` and LDLQ calibration.

Installs forward hooks on target ``nn.Linear`` modules and records per-tensor:
* ordered ascending FP64 streaming per-channel statistics (``count``,
  ``channel_sum``, ``channel_sumsq``) matching ``sum64_rows``;
* a bounded sample of FP32 activation rows for offline diagnostics;
* optional ordered FP64 Gram matrix ``gram = X^T X`` (``capture_gram=True``)
  for Phase 2 block LDLQ input Hessian ``H_I = gram / count``, GPU-accelerated
  via bit-exact :mod:`ordered_gemm_hip` with sibling-layer input deduplication
  (reusing ``X^T X`` across ``q/k/v``, ``gate/up``, etc. sharing identical inputs).

Compatible with both ``axioq_activation_capture_v1`` and
``srd_activation_capture_v1`` checkpoint files.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import torch

from . import ordered_gemm_hip
from .numeric import fast_mm, fast_sum_rows, is_fast_math, math_dtype, mm64, require, validate_math_mode

__all__ = [
    "ACTIVATION_FORMAT",
    "ActivationCapture",
    "CaptureResult",
    "capture_activations",
    "capture_to_act_mean_std",
    "capture_to_act_rms",
    "capture_to_hessians",
    "load_capture",
    "save_capture",
]

ACTIVATION_FORMAT = "srd_activation_capture_v1"
_ACCEPTED_FORMATS = (ACTIVATION_FORMAT, "axioq_activation_capture_v1")


def _tensor_version(t: torch.Tensor) -> Optional[int]:
    """Return tensor autograd version counter, or ``None`` for inference tensors."""
    try:
        return int(t._version)
    except RuntimeError:
        return None


def _same_live_tensor(a: torch.Tensor, b: torch.Tensor, b_ver: Optional[int]) -> bool:
    if a is b:
        return _tensor_version(a) == b_ver
    return (
        a.device == b.device
        and a.dtype == b.dtype
        and a.shape == b.shape
        and a.stride() == b.stride()
        and a.data_ptr() == b.data_ptr()
        and _tensor_version(a) == b_ver
    )


def _compute_batch_gram_f64(x: torch.Tensor, *, math_mode: str = "exact") -> torch.Tensor:
    """Compute ``X^T X`` on GPU (when available) or CPU, returning CPU FP64."""
    k = int(x.shape[-1])
    x_det = x.detach()
    if is_fast_math(math_mode):
        dt = math_dtype(math_mode)
        rows = x_det.to(dtype=torch.float32).reshape(-1, k).to(dtype=dt)
        if int(rows.shape[0]) == 0:
            return torch.zeros((k, k), dtype=torch.float64)
        gram = fast_mm(rows.transpose(0, 1), rows)
        return gram.to(device="cpu", dtype=torch.float64).contiguous()
    if x_det.is_cuda and ordered_gemm_hip.is_available(x_det.device):
        rows_d = x_det.to(dtype=torch.float32).reshape(-1, k).to(dtype=torch.float64).contiguous()
        if int(rows_d.shape[0]) == 0:
            return torch.zeros((k, k), dtype=torch.float64)
        gram_d = mm64(rows_d.transpose(0, 1).contiguous(), rows_d)
        return gram_d.cpu().contiguous()
    rows_c = x_det.to(device="cpu", dtype=torch.float32).reshape(-1, k).to(dtype=torch.float64).contiguous()
    if int(rows_c.shape[0]) == 0:
        return torch.zeros((k, k), dtype=torch.float64)
    return mm64(rows_c.transpose(0, 1).contiguous(), rows_c)


@dataclass
class _GramBox:
    """Shared FP64 Gram accumulator across sibling layers seeing identical inputs."""

    gram: torch.Tensor
    owners: List[str]
    batches: int = 1
    last_token: int = -1
    last_delta: Optional[torch.Tensor] = None
    seen_this_token: Set[str] = field(default_factory=set)


@dataclass
class _Stats:
    rows: int = 0
    total: int = 0
    channel_sum: Optional[torch.Tensor] = None
    channel_sumsq: Optional[torch.Tensor] = None
    sample: Optional[torch.Tensor] = None
    gram: Optional[torch.Tensor] = None
    gram_box: Optional[_GramBox] = None
    capture_gram: bool = False
    math_mode: str = "exact"

    def update(
        self,
        x: torch.Tensor,
        max_rows: int,
        *,
        precomputed_gram: Optional[torch.Tensor] = None,
        gram_handled: bool = False,
    ) -> None:
        x_det = x.detach()
        k = int(x_det.shape[-1])
        if self.channel_sum is None:
            self.channel_sum = torch.zeros(k, dtype=torch.float64)
            self.channel_sumsq = torch.zeros(k, dtype=torch.float64)
            if self.capture_gram and not gram_handled:
                self.gram = torch.zeros((k, k), dtype=torch.float64)
        require(int(self.channel_sum.numel()) == k, "activation width changed between batches")
        if is_fast_math(self.math_mode):
            dt = math_dtype(self.math_mode)
            flat_dev = x_det.to(dtype=torch.float32).reshape(-1, k)
            n_rows = int(flat_dev.shape[0])
            if n_rows > 0:
                rows_t = flat_dev.to(dtype=dt)
                self.channel_sum.add_(fast_sum_rows(rows_t.transpose(0, 1), dtype=torch.float64).cpu())
                self.channel_sumsq.add_(
                    fast_sum_rows((rows_t * rows_t).transpose(0, 1), dtype=torch.float64).cpu()
                )
                if self.capture_gram and not gram_handled and self.gram is not None:
                    if precomputed_gram is not None:
                        self.gram.add_(precomputed_gram)
                    else:
                        self.gram.add_(_compute_batch_gram_f64(x_det, math_mode=self.math_mode))
            self.total += n_rows
            if self.sample is None:
                self.sample = flat_dev[:max_rows].cpu().clone()
            elif int(self.sample.shape[0]) < max_rows:
                take = min(max_rows - int(self.sample.shape[0]), n_rows)
                if take > 0:
                    self.sample = torch.cat((self.sample, flat_dev[:take].cpu()), dim=0)
            return

        flat = x_det.to(torch.float32).reshape(-1, k).cpu()
        # Strictly ascending FP64 accumulation over rows (one accumulator per channel).
        rows = flat.to(torch.float64)
        for i in range(int(rows.shape[0])):
            row = rows[i]
            self.channel_sum += row
            self.channel_sumsq += row * row
        if self.capture_gram and not gram_handled and self.gram is not None and int(rows.shape[0]) > 0:
            if precomputed_gram is not None:
                self.gram.add_(precomputed_gram)
            else:
                self.gram.add_(_compute_batch_gram_f64(x_det, math_mode="exact"))
        self.total += int(flat.shape[0])
        if self.sample is None:
            self.sample = flat[:max_rows].clone()
        elif int(self.sample.shape[0]) < max_rows:
            take = min(max_rows - int(self.sample.shape[0]), int(flat.shape[0]))
            self.sample = torch.cat((self.sample, flat[:take]), dim=0)


@dataclass
class CaptureResult:
    tensors: Dict[str, Dict[str, object]]
    documents: List[str]
    tokens: int

    def hash(self) -> str:
        digest = hashlib.sha256()
        for name in sorted(self.tensors):
            entry = self.tensors[name]
            digest.update(name.encode("utf-8"))
            digest.update(b"\0")
            digest.update(memoryview(entry["sample"].contiguous().numpy().astype("<f4", copy=False)))
            digest.update(memoryview(entry["channel_sum"].contiguous().numpy().astype("<f8", copy=False)))
            digest.update(memoryview(entry["channel_sumsq"].contiguous().numpy().astype("<f8", copy=False)))
            if "gram" in entry and entry["gram"] is not None:
                digest.update(memoryview(entry["gram"].contiguous().numpy().astype("<f8", copy=False)))
        return digest.hexdigest()

    def to_act_rms(self, eps: float = 1e-8) -> Dict[str, torch.Tensor]:
        """Convert captured per-channel ``channel_sumsq`` / ``count`` to ``act_rms[K]`` (fp32)."""
        return capture_to_act_rms(self.tensors, eps=eps)

    def to_act_mean_std(self) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        """Convert captured ``channel_sum`` / ``channel_sumsq`` / ``count`` to ``(mean, std)`` (fp32)."""
        return capture_to_act_mean_std(self.tensors)

    def to_hessians(
        self, *, device: Optional[torch.device | str] = None, math_mode: str = "exact"
    ) -> Dict[str, torch.Tensor]:
        """Extract ``{layer_name: H_I[K, K] (fp64)}`` from captured ``gram`` or ``sample``."""
        return capture_to_hessians(self.tensors, device=device, math_mode=math_mode)


def capture_to_act_rms(
    capture: CaptureResult | Mapping[str, Any],
    *,
    eps: float = 1e-8,
) -> Dict[str, torch.Tensor]:
    """Extract ``{layer_name: act_rms[K] (fp32)}`` from a :class:`CaptureResult` or loaded capture."""
    if isinstance(capture, CaptureResult):
        tensors = capture.tensors
    elif isinstance(capture, Mapping) and "tensors" in capture and isinstance(capture["tensors"], Mapping):
        tensors = capture["tensors"]
    else:
        tensors = capture
    out: Dict[str, torch.Tensor] = {}
    for name, entry in tensors.items():
        if not isinstance(entry, Mapping) or "channel_sumsq" not in entry or "count" not in entry:
            continue
        cnt = int(entry["count"])
        if cnt <= 0:
            continue
        sumsq = torch.as_tensor(entry["channel_sumsq"], dtype=torch.float64)
        out[str(name)] = torch.sqrt((sumsq / float(cnt)).clamp_min(eps * eps)).to(dtype=torch.float32)
    return out


def capture_to_act_mean_std(
    capture: CaptureResult | Mapping[str, Any],
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    """Extract ``(act_mean_map, act_std_map)`` in FP32 from ordered FP64 capture sums."""
    if isinstance(capture, CaptureResult):
        tensors = capture.tensors
    elif isinstance(capture, Mapping) and "tensors" in capture and isinstance(capture["tensors"], Mapping):
        tensors = capture["tensors"]
    else:
        tensors = capture
    mean_out: Dict[str, torch.Tensor] = {}
    std_out: Dict[str, torch.Tensor] = {}
    for name, entry in tensors.items():
        if (
            not isinstance(entry, Mapping)
            or "channel_sum" not in entry
            or "channel_sumsq" not in entry
            or "count" not in entry
        ):
            continue
        cnt = int(entry["count"])
        if cnt <= 0:
            continue
        c_sum = torch.as_tensor(entry["channel_sum"], dtype=torch.float64)
        c_sumsq = torch.as_tensor(entry["channel_sumsq"], dtype=torch.float64)
        mu64 = c_sum / float(cnt)
        var64 = (c_sumsq / float(cnt) - mu64 * mu64).clamp_min(0.0)
        mean_out[str(name)] = mu64.to(dtype=torch.float32)
        std_out[str(name)] = torch.sqrt(var64).to(dtype=torch.float32)
    return mean_out, std_out


def capture_to_hessians(
    capture: CaptureResult | Mapping[str, Any],
    *,
    device: Optional[torch.device | str] = None,
    math_mode: str = "exact",
    pop_gram: bool = False,
) -> Dict[str, torch.Tensor]:
    """Extract ``{layer_name: H_I[K, K] (fp64)}`` from captured ``gram`` (or fallback ``sample``).

    Sibling layers sharing the exact same ``gram`` storage and ``count`` reuse a
    single computed FP64 Hessian tensor (reducing host RAM by ~55% on Transformer
    models). Pass ``pop_gram=True`` when the caller owns a mutable capture dict
    to release raw ``gram`` tensors immediately after each group is converted.
    """
    if isinstance(capture, CaptureResult):
        tensors = capture.tensors
    elif isinstance(capture, Mapping) and "tensors" in capture and isinstance(capture["tensors"], Mapping):
        tensors = capture["tensors"]
    else:
        tensors = capture
    fast = is_fast_math(math_mode)
    use_gpu = False
    gpu_dev: Optional[torch.device] = None
    if device is not None:
        cand = torch.device(device)
        if cand.type == "cuda" and (fast or ordered_gemm_hip.is_available(cand)):
            use_gpu = True
            gpu_dev = cand
    out: Dict[str, torch.Tensor] = {}

    # Group entries sharing identical Gram storage + count so siblings (q/k/v, gate/up)
    # compute and store H once, and remain safe against pointer reuse when pop_gram=True.
    gram_groups: Dict[Tuple[Any, ...], List[Tuple[str, Any]]] = {}
    sample_items: List[Tuple[str, Any]] = []
    for name, entry in tensors.items():
        if not isinstance(entry, Mapping):
            continue
        if "gram" in entry and entry["gram"] is not None and int(entry.get("count", 0)) > 0:
            raw_g = entry["gram"]
            cnt = int(entry["count"])
            if isinstance(raw_g, torch.Tensor):
                key: Tuple[Any, ...] = (
                    raw_g.device.type,
                    raw_g.device.index,
                    raw_g.untyped_storage().data_ptr(),
                    int(raw_g.storage_offset()),
                    tuple(raw_g.shape),
                    tuple(raw_g.stride()),
                    raw_g.dtype,
                    cnt,
                )
            else:
                key = ("obj", id(raw_g), cnt)
            gram_groups.setdefault(key, []).append((str(name), entry))
        elif "sample" in entry and entry["sample"] is not None:
            sample_items.append((str(name), entry))

    for group in gram_groups.values():
        first_entry = group[0][1]
        gram = torch.as_tensor(first_entry["gram"], dtype=torch.float64).detach().cpu().contiguous()
        cnt = int(first_entry["count"])
        h = gram / float(cnt)
        del gram
        h_sym = (0.5 * (h + h.transpose(0, 1))).contiguous()
        del h
        for name, entry in group:
            out[name] = h_sym
            if pop_gram and isinstance(entry, dict):
                entry.pop("gram", None)

    for name, entry in sample_items:
        s = torch.as_tensor(entry["sample"], dtype=torch.float64).detach()
        if s.ndim >= 2 and int(s.shape[0]) > 0:
            if fast:
                dt = math_dtype(math_mode)
                dev = gpu_dev if (use_gpu and gpu_dev is not None) else torch.device("cpu")
                s2d = s.to(device=dev, dtype=dt).reshape(-1, int(s.shape[-1]))
                h = (fast_mm(s2d.transpose(0, 1), s2d) / float(int(s2d.shape[0]))).to(
                    device="cpu", dtype=torch.float64
                )
            elif use_gpu and gpu_dev is not None:
                s2d = s.to(device=gpu_dev).reshape(-1, int(s.shape[-1])).contiguous()
                denom_d = torch.tensor(float(int(s2d.shape[0])), dtype=torch.float64, device=gpu_dev)
                h = (mm64(s2d.transpose(0, 1).contiguous(), s2d) / denom_d).cpu()
            else:
                s2d = s.cpu().reshape(-1, int(s.shape[-1])).contiguous()
                h = mm64(s2d.transpose(0, 1).contiguous(), s2d) / float(int(s2d.shape[0]))
            out[name] = (0.5 * (h + h.transpose(0, 1))).contiguous()
    return out


class ActivationCapture:
    """Forward-hook recorder for the input activations of named Linears."""

    def __init__(
        self,
        names: Sequence[str],
        *,
        max_rows: int = 256,
        capture_gram: bool = False,
        gram_dedup_window: int = 4,
        math_mode: str = "exact",
    ) -> None:
        require(len(names) > 0, "capture needs at least one tensor name")
        require(max_rows > 0, "max_rows must be positive")
        self.names = tuple(names)
        self.max_rows = int(max_rows)
        self.capture_gram = bool(capture_gram)
        self.math_mode = validate_math_mode(math_mode)
        self._gram_dedup_window = max(0, int(gram_dedup_window))
        self._stats: Dict[str, _Stats] = {
            name: _Stats(capture_gram=self.capture_gram, math_mode=self.math_mode) for name in self.names
        }
        self._handles: List[object] = []
        self._attached: List[str] = []
        # Bounded live-tensor cache of recent batch Gram matrices so sibling layers
        # sharing the exact same input tensor (e.g. q/k/v, gate/up) compute X^T X once
        # AND share a single FP64 Gram accumulator (CoW-safe on input divergence).
        self._gram_cache: List[Tuple[torch.Tensor, Optional[int], torch.Tensor, _GramBox, int]] = []
        self._active_boxes: List[_GramBox] = []
        self._gram_call_id: int = 0
        self.gram_cache_hits: int = 0
        self.gram_cache_misses: int = 0

    def _finalize_gram_box(self, box: _GramBox) -> None:
        """Detach any sibling that did not observe ``box.last_delta`` and release the delta."""
        if box.last_delta is None:
            return
        unseen = [owner for owner in box.owners if owner not in box.seen_this_token]
        if unseen:
            pre_gram = box.gram - box.last_delta
            for owner in unseen:
                box.owners.remove(owner)
                self._stats[owner].gram_box = _GramBox(
                    gram=pre_gram.clone(),
                    owners=[owner],
                    batches=max(0, box.batches - 1),
                )
            del pre_gram
        box.last_delta = None
        box.seen_this_token.clear()

    def clear_step_cache(self) -> None:
        """Release cached live input tensor references between forward passes."""
        for box in self._active_boxes:
            self._finalize_gram_box(box)
        self._active_boxes.clear()
        self._gram_cache.clear()

    def _accumulate_gram_shared(self, name: str, x: torch.Tensor) -> None:
        x_det = x.detach()
        stats = self._stats[name]
        if self._gram_dedup_window > 0:
            for idx, (ref_t, ref_ver, gram_cpu, entry_box, entry_token) in enumerate(self._gram_cache):
                if _same_live_tensor(x_det, ref_t, ref_ver):
                    self.gram_cache_hits += 1
                    if idx != len(self._gram_cache) - 1:
                        self._gram_cache.append(self._gram_cache.pop(idx))
                    if stats.gram_box is None:
                        if stats.total == 0 and entry_box.batches == 1 and entry_box.last_token == entry_token:
                            stats.gram_box = entry_box
                            entry_box.owners.append(name)
                            entry_box.seen_this_token.add(name)
                        else:
                            stats.gram_box = _GramBox(gram=gram_cpu.clone(), owners=[name], batches=1)
                        return
                    if stats.gram_box is entry_box and entry_box.last_token == entry_token:
                        entry_box.seen_this_token.add(name)
                        return
                    # Layer has an existing box different from entry_box -> detach if shared and update.
                    cur_box = stats.gram_box
                    if len(cur_box.owners) > 1:
                        if cur_box.last_delta is not None and name not in cur_box.seen_this_token:
                            base = cur_box.gram - cur_box.last_delta
                            prev_batches = max(0, cur_box.batches - 1)
                        else:
                            base = cur_box.gram.clone()
                            prev_batches = cur_box.batches
                        cur_box.owners.remove(name)
                        cur_box.seen_this_token.discard(name)
                        base.add_(gram_cpu)
                        stats.gram_box = _GramBox(gram=base, owners=[name], batches=prev_batches + 1)
                    else:
                        cur_box.last_delta = None
                        cur_box.seen_this_token.clear()
                        cur_box.gram.add_(gram_cpu)
                        cur_box.batches += 1
                    return

        self.gram_cache_misses += 1
        gram_cpu = _compute_batch_gram_f64(x_det, math_mode=self.math_mode)
        self._gram_call_id += 1
        call_token = self._gram_call_id

        if stats.gram_box is None:
            box = _GramBox(
                gram=gram_cpu,
                owners=[name],
                batches=1,
                last_token=call_token,
                last_delta=None,
                seen_this_token={name},
            )
            stats.gram_box = box
        else:
            cur_box = stats.gram_box
            if cur_box.last_delta is not None:
                if name not in cur_box.seen_this_token:
                    # Sibling diverged from the shared box on this step: fork with pre-step Gram.
                    base = cur_box.gram - cur_box.last_delta
                    base.add_(gram_cpu)
                    cur_box.owners.remove(name)
                    box = _GramBox(
                        gram=base,
                        owners=[name],
                        batches=cur_box.batches,
                        last_token=call_token,
                        last_delta=None,
                        seen_this_token={name},
                    )
                    stats.gram_box = box
                else:
                    # Same owner called again before clear_step_cache(): finalize prior step first.
                    self._finalize_gram_box(cur_box)
                    cur_box.gram.add_(gram_cpu)
                    cur_box.batches += 1
                    cur_box.last_token = call_token
                    if len(cur_box.owners) > 1:
                        cur_box.last_delta = gram_cpu
                        cur_box.seen_this_token = {name}
                        self._active_boxes.append(cur_box)
                    else:
                        cur_box.seen_this_token = {name}
                    box = cur_box
            else:
                cur_box.gram.add_(gram_cpu)
                cur_box.batches += 1
                cur_box.last_token = call_token
                if len(cur_box.owners) > 1:
                    cur_box.last_delta = gram_cpu
                    cur_box.seen_this_token = {name}
                    self._active_boxes.append(cur_box)
                else:
                    cur_box.seen_this_token = {name}
                box = cur_box

        if self._gram_dedup_window > 0:
            self._gram_cache.append((x_det, _tensor_version(x_det), gram_cpu, box, call_token))
            if len(self._gram_cache) > self._gram_dedup_window:
                self._gram_cache.pop(0)

    def _hook(self, name: str):
        def hook(module, inputs, output):
            if not inputs:
                return
            x0 = inputs[0]
            if self.capture_gram and x0.numel() > 0:
                self._accumulate_gram_shared(name, x0)
            self._stats[name].update(x0, self.max_rows, gram_handled=self.capture_gram)

        return hook

    def attach(self, model) -> "ActivationCapture":
        """Attach to every ``nn.Linear`` whose qualified name is in ``names``."""
        found = {}
        for qualified, module in model.named_modules():
            if qualified in self._stats and isinstance(module, torch.nn.Linear):
                found[qualified] = module
        missing = [n for n in self.names if n not in found]
        if missing:
            raise KeyError(
                f"{len(missing)} tensor name(s) are not nn.Linear modules: {missing[:5]}"
            )
        for name, module in found.items():
            self._handles.append(module.register_forward_hook(self._hook(name)))
            self._attached.append(name)
        return self

    def close(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        self.clear_step_cache()

    def __enter__(self) -> "ActivationCapture":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def result(self, *, documents: Sequence[str], tokens: int) -> CaptureResult:
        self.clear_step_cache()
        out: Dict[str, Dict[str, object]] = {}
        for name in self._attached:
            stats = self._stats[name]
            require(stats.total > 0, f"{name}: no activation captured")
            entry: Dict[str, object] = {
                "channel_sum": stats.channel_sum,
                "channel_sumsq": stats.channel_sumsq,
                "count": stats.total,
                "sample": stats.sample,
            }
            if self.capture_gram:
                gram_t = stats.gram_box.gram if stats.gram_box is not None else stats.gram
                if gram_t is not None:
                    entry["gram"] = gram_t
            out[name] = entry
        return CaptureResult(tensors=out, documents=list(documents), tokens=int(tokens))


def capture_activations(
    model,
    documents: Iterable,
    names: Sequence[str],
    *,
    device: torch.device,
    max_rows: int = 256,
    max_length: Optional[int] = None,
    capture_gram: bool = False,
    progress=None,
    math_mode: str = "exact",
) -> CaptureResult:
    """Run the corpus once and capture the requested Linear inputs."""
    progress = progress or (lambda message: None)
    documents = list(documents)
    capture = ActivationCapture(
        names, max_rows=max_rows, capture_gram=capture_gram, math_mode=math_mode
    ).attach(model)
    doc_ids: List[str] = []
    tokens = 0
    try:
        for index, doc in enumerate(documents):
            ids = doc.ids
            if max_length is not None and int(ids.shape[1]) > int(max_length):
                ids = ids[:, : int(max_length)]
            ids = ids.to(device)
            with torch.inference_mode():
                try:
                    model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False)
                except TypeError:
                    model(input_ids=ids)
            capture.clear_step_cache()
            doc_ids.append(doc.id)
            tokens += int(ids.shape[1])
            progress(f"[{index + 1}/{len(documents)}] {str(doc.id)[:12]} tokens={int(ids.shape[1])}")
            del ids
            if device.type == "cuda":
                torch.cuda.empty_cache()
    finally:
        capture.close()
    return capture.result(documents=doc_ids, tokens=tokens)


def save_capture(result: CaptureResult, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": ACTIVATION_FORMAT,
        "tensors": result.tensors,
        "documents": result.documents,
        "tokens": result.tokens,
        "capture_hash": result.hash(),
    }
    torch.save(payload, path)
    return path


def load_capture(path: str | Path) -> Dict[str, object]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("format") not in _ACCEPTED_FORMATS:
        raise ValueError(f"{path}: not an activation capture (format={payload.get('format')!r})")
    return payload
