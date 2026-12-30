"""Output-side Hessian diagonal ``diag(H_O)`` sensitivity capture (lightweight YAQA).

Captures per-output-channel second-order sensitivity:

    diag(H_O)[n] = E_{y ~ p_theta}[ (d log p_theta(y | x) / d z_n)^2 ]

using deterministic true Fisher sampling (``loss_mode="true_fisher"``, default),
optional task cross-entropy (``loss_mode="ce"``), or block-local Hutchinson
Rademacher backward (:func:`capture_block_local_sensitivity`, Method B — works
block-by-block in streaming mode for both 2D ``nn.Linear`` and 3D split MoE
``Experts`` without full-model backward). All squared-gradient accumulations
strictly use ordered ascending FP64 ``sum64_rows`` in ``math_mode="exact"``.
"""
from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .corpus import Document
from .numeric import fast_mm, fast_sum_rows, is_fast_math, math_dtype, mm64, require, sum64_rows

__all__ = [
    "SENSITIVITY_FORMAT",
    "VALID_N_BAND_SENSITIVITY_MODES",
    "VALID_OUTLIER_METRICS",
    "SensitivityResult",
    "capture_block_local_sensitivity",
    "capture_output_sensitivity",
    "capture_streaming_output_sensitivity",
    "compute_proxy_row_sensitivity",
    "compute_row_outlier_score",
    "compute_yaqa_row_score",
    "is_degenerate_sensitivity",
    "load_sensitivity",
    "save_sensitivity",
]

SENSITIVITY_FORMAT = "srd_output_sensitivity_v1"
VALID_OUTLIER_METRICS: Tuple[str, ...] = ("kurtosis_max", "kurtosis", "crest", "max_norm")
VALID_N_BAND_SENSITIVITY_MODES: Tuple[str, ...] = ("yaqa_loss", "ho")


@dataclass
class SensitivityResult:
    """Per-layer output sensitivity ``diag(H_O)[N]`` (FP64, CPU)."""

    diag_ho: Dict[str, torch.Tensor]
    tokens: int
    documents: List[str]
    loss_mode: str = "true_fisher"
    seed: int = 2026

    def hash(self) -> str:
        digest = hashlib.sha256()
        digest.update(self.loss_mode.encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(int(self.seed)).encode("ascii"))
        digest.update(b"\0")
        for name in sorted(self.diag_ho):
            t = self.diag_ho[name].detach().cpu().to(dtype=torch.float64).contiguous()
            digest.update(name.encode("utf-8"))
            digest.update(b"\0")
            digest.update(memoryview(t.numpy().astype("<f8", copy=False)))
        return digest.hexdigest()


def _doc_seed(base_seed: int, index: int, doc_id: str) -> int:
    raw = hashlib.sha256(f"srd_true_fisher_v1:{int(base_seed)}:{int(index)}:{doc_id}".encode("utf-8")).digest()
    # Keep within signed 63-bit range accepted by torch.Generator.manual_seed
    return int.from_bytes(raw[:8], "little") & ((1 << 63) - 1)


def _block_probe_seed(base_seed: int, block_idx: int, batch_idx: int, probe_idx: int) -> int:
    raw = hashlib.sha256(
        f"srd_local_hutch_v1:{int(base_seed)}:{int(block_idx)}:{int(batch_idx)}:{int(probe_idx)}".encode("utf-8")
    ).digest()
    return int.from_bytes(raw[:8], "little") & ((1 << 63) - 1)


def _extract_logits(output: Any) -> torch.Tensor:
    if isinstance(output, torch.Tensor):
        return output
    if hasattr(output, "logits") and isinstance(output.logits, torch.Tensor):
        return output.logits
    if isinstance(output, Mapping) and "logits" in output and isinstance(output["logits"], torch.Tensor):
        return output["logits"]
    if isinstance(output, (tuple, list)) and len(output) > 0 and isinstance(output[0], torch.Tensor):
        return output[0]
    raise TypeError(f"Cannot extract logits tensor from model output of type {type(output).__name__}")


def _forward_model(model: nn.Module, item: Any, device: torch.device, max_length: Optional[int]) -> tuple[torch.Tensor, Optional[torch.Tensor], str, int]:
    """Run one forward item and return ``(logits, input_ids_or_None, doc_id, token_count)``."""
    if isinstance(item, Document):
        ids = item.ids
        if max_length is not None and int(ids.shape[1]) > int(max_length):
            ids = ids[:, : int(max_length)]
        ids = ids.to(device)
        try:
            out = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False)
        except TypeError:
            out = model(input_ids=ids)
        return _extract_logits(out), ids, str(item.id), int(ids.shape[1])

    if isinstance(item, Mapping):
        moved: Dict[str, Any] = {}
        ids_t: Optional[torch.Tensor] = None
        for k, v in item.items():
            if isinstance(v, torch.Tensor):
                vt = v
                if k in ("input_ids", "attention_mask") and max_length is not None and vt.ndim >= 2 and int(vt.shape[1]) > int(max_length):
                    vt = vt[:, : int(max_length)]
                vt = vt.to(device)
                moved[k] = vt
                if k == "input_ids":
                    ids_t = vt
            else:
                moved[k] = v
        out = model(**moved)
        toks = int(ids_t.numel()) if ids_t is not None else int(_extract_logits(out).reshape(-1, _extract_logits(out).shape[-1]).shape[0])
        return _extract_logits(out), ids_t, f"map_{toks}", toks

    if isinstance(item, torch.Tensor):
        t = item
        if max_length is not None and t.ndim >= 2 and t.dtype in (torch.int32, torch.int64) and int(t.shape[1]) > int(max_length):
            t = t[:, : int(max_length)]
        t = t.to(device)
        if t.dtype in (torch.int32, torch.int64):
            try:
                out = model(input_ids=t)
            except TypeError:
                out = model(t)
            return _extract_logits(out), t, f"ids_{int(t.numel())}", int(t.numel())
        out = model(t)
        logits = _extract_logits(out)
        toks = int(logits.reshape(-1, logits.shape[-1]).shape[0])
        return logits, None, f"tensor_{toks}", toks

    raise TypeError(f"Unsupported calibration item type: {type(item).__name__}")


def capture_output_sensitivity(
    model: nn.Module,
    documents: Iterable[Any],
    names: Sequence[str],
    *,
    device: torch.device | str,
    max_length: Optional[int] = None,
    loss_mode: str = "true_fisher",
    seed: int = 2026,
    tail_chunk_size: int = 256,
    progress=None,
    math_mode: str = "exact",
) -> SensitivityResult:
    """Capture per-output-channel ``diag(H_O)[N]`` (FP64) via backward hooks.

    Parameters
    ----------
    loss_mode:
        * ``"true_fisher"`` (default): unbiased KL Hessian estimator obtained by
          sampling pseudo-labels ``y_tilde ~ p_theta(. | x)`` with a deterministic
          CPU generator seeded per document and backpropagating
          ``-sum log p_theta(y_tilde | x)``.
        * ``"ce"``: empirical Fisher via next-token cross-entropy on ground-truth
          ``input_ids`` (comparison/fallback mode).
    """
    if loss_mode not in ("true_fisher", "ce"):
        raise ValueError(f"loss_mode must be 'true_fisher' or 'ce', got {loss_mode!r}")
    require(len(names) > 0, "capture_output_sensitivity needs at least one layer name")
    dev = torch.device(device)
    progress = progress or (lambda _msg: None)
    docs = list(documents)
    require(len(docs) > 0, "capture_output_sensitivity needs at least one document/batch")

    name_set = set(names)
    found: Dict[str, nn.Linear] = {}
    for qualified, mod in model.named_modules():
        if qualified in name_set and isinstance(mod, nn.Linear):
            found[qualified] = mod
    missing = [n for n in names if n not in found]
    if missing:
        raise KeyError(f"{len(missing)} layer name(s) are not nn.Linear modules: {missing[:5]}")

    accum: Dict[str, torch.Tensor] = {
        n: torch.zeros((int(found[n].out_features),), dtype=torch.float64) for n in names
    }
    counts: Dict[str, int] = {n: 0 for n in names}

    handles = []

    def _make_pre_hook():
        def _pre_hook(_mod: nn.Module, inputs: tuple[Any, ...]):
            if not inputs or not isinstance(inputs[0], torch.Tensor):
                return None
            x0 = inputs[0]
            if x0.is_floating_point() and not x0.requires_grad:
                x_req = x0.detach().requires_grad_(True)
                return (x_req, *inputs[1:])
            return None

        return _pre_hook

    fast = is_fast_math(math_mode)
    grad_dt = math_dtype(math_mode)

    def _make_bwd_hook(layer_name: str, out_features: int):
        def _bwd_hook(_mod: nn.Module, _grad_in, grad_out):
            if not grad_out or grad_out[0] is None:
                return
            g = grad_out[0].detach()
            if g.numel() == 0:
                return
            if fast:
                g_2d = g.reshape(-1, out_features).to(dtype=grad_dt)
                g_sq = fast_sum_rows((g_2d * g_2d).transpose(0, 1), dtype=torch.float64).cpu()
            else:
                g_2d = g.reshape(-1, out_features).to(device="cpu", dtype=torch.float64)
                # Ordered ascending FP64 sum over token axis: transpose to [N, T_cur] for sum64_rows.
                g_sq = sum64_rows((g_2d * g_2d).transpose(0, 1).contiguous())
            accum[layer_name] = accum[layer_name] + g_sq
            counts[layer_name] += int(g_2d.shape[0])

        return _bwd_hook

    saved_req_grad: Dict[int, bool] = {}
    was_training = model.training
    doc_ids: List[str] = []
    total_tokens = 0

    try:
        model.eval()
        for p in model.parameters():
            saved_req_grad[id(p)] = p.requires_grad
            p.requires_grad_(False)

        for n in names:
            mod = found[n]
            handles.append(mod.register_forward_pre_hook(_make_pre_hook()))
            handles.append(mod.register_full_backward_hook(_make_bwd_hook(n, int(mod.out_features))))

        t_chunk = max(1, int(tail_chunk_size))
        with torch.enable_grad():
            for idx, item in enumerate(docs):
                logits, ids_t, doc_id, tok_count = _forward_model(model, item, dev, max_length)
                if logits.ndim == 3 and int(logits.shape[1]) >= 2:
                    shift_logits = logits[:, :-1, :].reshape(-1, int(logits.shape[-1]))
                    shift_ids = ids_t[:, 1:].reshape(-1) if ids_t is not None else None
                else:
                    shift_logits = logits.reshape(-1, int(logits.shape[-1]))
                    shift_ids = None

                n_pos = int(shift_logits.shape[0])
                grad_shift = torch.empty_like(shift_logits)
                gen = (
                    torch.Generator(device="cpu").manual_seed(_doc_seed(seed, idx, doc_id))
                    if loss_mode == "true_fisher"
                    else None
                )
                use_shift_ids = (
                    loss_mode == "ce"
                    and shift_ids is not None
                    and int(shift_ids.numel()) == n_pos
                )
                for t0 in range(0, n_pos, t_chunk):
                    t1 = min(n_pos, t0 + t_chunk)
                    lc_f32 = shift_logits[t0:t1].detach().to(dtype=torch.float32).requires_grad_(True)
                    if loss_mode == "true_fisher":
                        assert gen is not None
                        probs_c = torch.softmax(lc_f32.detach(), dim=-1).cpu()
                        targets_c = (
                            torch.multinomial(probs_c, num_samples=1, generator=gen)
                            .squeeze(-1)
                            .to(device=lc_f32.device)
                        )
                        del probs_c
                    elif use_shift_ids:
                        assert shift_ids is not None
                        targets_c = shift_ids[t0:t1].to(device=lc_f32.device, dtype=torch.long)
                    else:
                        targets_c = lc_f32.detach().argmax(dim=-1)
                    loss_c = F.cross_entropy(lc_f32, targets_c, reduction="sum")
                    loss_c.backward()
                    assert lc_f32.grad is not None
                    grad_shift[t0:t1] = lc_f32.grad.detach().to(dtype=shift_logits.dtype)
                    del lc_f32, targets_c, loss_c

                shift_logits.backward(grad_shift)

                doc_ids.append(doc_id)
                total_tokens += int(tok_count)
                progress(f"[{idx + 1}/{len(docs)}] {doc_id[:16]} tokens={tok_count} mode={loss_mode}")

                del logits, shift_logits, grad_shift
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
    finally:
        for h in handles:
            h.remove()
        for p in model.parameters():
            if id(p) in saved_req_grad:
                p.requires_grad_(saved_req_grad[id(p)])
        if was_training:
            model.train()

    diag_ho: Dict[str, torch.Tensor] = {}
    for n in names:
        cnt = counts[n]
        if cnt > 0:
            diag_ho[n] = (accum[n] / float(cnt)).contiguous()
        else:
            diag_ho[n] = torch.zeros_like(accum[n])

    return SensitivityResult(
        diag_ho=diag_ho,
        tokens=int(total_tokens),
        documents=doc_ids,
        loss_mode=loss_mode,
        seed=int(seed),
    )


def _reduce_grad_sq_rows(g: torch.Tensor, out_features: int, *, fast: bool, grad_dt: torch.dtype) -> Tuple[torch.Tensor, int]:
    """Sum ``g^2`` across the token axis, returning ``([out_features] fp64 CPU, n_tokens)``."""
    g_det = g.detach()
    if g_det.numel() == 0:
        return torch.zeros((out_features,), dtype=torch.float64), 0
    if fast:
        g_2d = g_det.reshape(-1, out_features).to(dtype=grad_dt)
        g_sq = fast_sum_rows((g_2d * g_2d).transpose(0, 1), dtype=torch.float64).cpu()
        return g_sq, int(g_2d.shape[0])
    g_2d = g_det.reshape(-1, out_features).to(device="cpu", dtype=torch.float64)
    g_sq = sum64_rows((g_2d * g_2d).transpose(0, 1).contiguous())
    return g_sq, int(g_2d.shape[0])


def capture_block_local_sensitivity(
    block: nn.Module,
    block_linears: Sequence[Tuple[str, str, nn.Linear]],
    block_experts: Sequence[Tuple[str, str, nn.Module]],
    hiddens: Sequence[torch.Tensor],
    kwargs_list: Sequence[Mapping[str, Any]],
    call_block_fn: Callable[[nn.Module, torch.Tensor, Mapping[str, Any], torch.device], torch.Tensor],
    *,
    device: torch.device | str,
    block_idx: int = 0,
    max_tokens: Optional[int] = None,
    num_probes: int = 1,
    seed: int = 2026,
    math_mode: str = "exact",
) -> Dict[str, torch.Tensor]:
    """Capture block-local ``diag(H_O^local)`` via deterministic Hutchinson Rademacher backward (Method B).

    For each calibration micro-batch ``(hs, kw)`` entering ``block``, freezes all
    block parameters (allocating zero weight gradients), runs ``y = block(hs, **kw)``
    with ``hs.requires_grad_(True)``, and backpropagates a deterministic Rademacher
    probe ``v in {-1, +1}`` via ``y.backward(v)``. This yields an unbiased estimator of
    per-output-channel Jacobian squared norm ``E[ ||d y_block / d z_n||_2^2 ]`` for:

      * Every target 2D ``nn.Linear``: ``result[full_name] -> [N]`` (FP64 CPU)
      * Every target 3D fused ``Experts`` module (logically split):
          - ``result[f"{full_exp}.gate_proj"] -> [E, I]`` (FP64 CPU)
          - ``result[f"{full_exp}.up_proj"]   -> [E, I]`` (FP64 CPU)
          - ``result[f"{full_exp}.down_proj"] -> [E, H]`` (FP64 CPU)

    In ``math_mode="exact"``, all squared-gradient reductions strictly use ordered
    ascending FP64 ``sum64_rows`` and CPU-seeded Rademacher probes.
    """
    if not block_linears and not block_experts:
        return {}

    dev = torch.device(device)
    fast = is_fast_math(math_mode)
    grad_dt = math_dtype(math_mode)
    n_probes = max(1, int(num_probes))

    lin_accum: Dict[str, torch.Tensor] = {
        full: torch.zeros((int(mod.out_features),), dtype=torch.float64)
        for full, _loc, mod in block_linears
    }
    lin_counts: Dict[str, int] = {full: 0 for full, _loc, _mod in block_linears}

    exp_accum: Dict[str, torch.Tensor] = {}
    exp_counts: Dict[str, torch.Tensor] = {}
    for full, _loc, emod in block_experts:
        E = int(emod.gate_up_proj.shape[0])
        I_dim = int(emod.gate_up_proj.shape[1]) // 2
        H_dim = int(emod.down_proj.shape[1])
        exp_accum[f"{full}.gate_proj"] = torch.zeros((E, I_dim), dtype=torch.float64)
        exp_accum[f"{full}.up_proj"] = torch.zeros((E, I_dim), dtype=torch.float64)
        exp_accum[f"{full}.down_proj"] = torch.zeros((E, H_dim), dtype=torch.float64)
        exp_counts[f"{full}.gate_proj"] = torch.zeros((E,), dtype=torch.int64)
        exp_counts[f"{full}.up_proj"] = torch.zeros((E,), dtype=torch.int64)
        exp_counts[f"{full}.down_proj"] = torch.zeros((E,), dtype=torch.int64)

    handles = []
    saved_req_grad: Dict[int, bool] = {}
    saved_exp_fwds: List[Tuple[nn.Module, Any]] = []
    was_training = block.training

    def _make_linear_fwd_hook(layer_name: str, out_features: int):
        def _fwd_hook(_mod: nn.Module, _inp: tuple[Any, ...], out: Any) -> None:
            if not isinstance(out, torch.Tensor) or not out.requires_grad:
                return

            def _grad_hook(g: torch.Tensor) -> None:
                g_sq, cnt = _reduce_grad_sq_rows(g, out_features, fast=fast, grad_dt=grad_dt)
                if cnt > 0:
                    lin_accum[layer_name] = lin_accum[layer_name] + g_sq
                    lin_counts[layer_name] += cnt

            out.register_hook(_grad_hook)

        return _fwd_hook

    def _make_tracked_experts_fwd(full_name: str, emod: nn.Module):
        E = int(emod.gate_up_proj.shape[0])
        I_dim = int(emod.gate_up_proj.shape[1]) // 2
        H_dim = int(emod.down_proj.shape[1])
        g_key = f"{full_name}.gate_proj"
        u_key = f"{full_name}.up_proj"
        d_key = f"{full_name}.down_proj"

        def _tracked_fwd(
            hidden_states: torch.Tensor,
            top_k_index: torch.Tensor,
            top_k_weights: torch.Tensor,
        ) -> torch.Tensor:
            final_hidden_states = torch.zeros_like(hidden_states)
            with torch.no_grad():
                expert_mask = F.one_hot(top_k_index, num_classes=E + 1).permute(2, 1, 0)
                expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

            for expert_idx_t in expert_hit:
                e = int(expert_idx_t[0].item())
                if e == E:
                    continue
                top_k_pos, token_idx = torch.where(expert_mask[e])
                cur = hidden_states[token_idx]
                w_g, w_u = emod.gate_up_proj[e].chunk(2, dim=0)
                gate = F.linear(cur, w_g)
                up = F.linear(cur, w_u)

                if gate.requires_grad:
                    def _gh(g: torch.Tensor, _e: int = e) -> None:
                        sq, cnt = _reduce_grad_sq_rows(g, I_dim, fast=fast, grad_dt=grad_dt)
                        if cnt > 0:
                            exp_accum[g_key][_e] = exp_accum[g_key][_e] + sq
                            exp_counts[g_key][_e] += cnt

                    gate.register_hook(_gh)

                if up.requires_grad:
                    def _uh(g: torch.Tensor, _e: int = e) -> None:
                        sq, cnt = _reduce_grad_sq_rows(g, I_dim, fast=fast, grad_dt=grad_dt)
                        if cnt > 0:
                            exp_accum[u_key][_e] = exp_accum[u_key][_e] + sq
                            exp_counts[u_key][_e] += cnt

                    up.register_hook(_uh)

                mid = emod.act_fn(gate) * up
                dn = F.linear(mid, emod.down_proj[e])

                if dn.requires_grad:
                    def _dh(g: torch.Tensor, _e: int = e) -> None:
                        sq, cnt = _reduce_grad_sq_rows(g, H_dim, fast=fast, grad_dt=grad_dt)
                        if cnt > 0:
                            exp_accum[d_key][_e] = exp_accum[d_key][_e] + sq
                            exp_counts[d_key][_e] += cnt

                    dn.register_hook(_dh)

                weighted = dn * top_k_weights[token_idx, top_k_pos, None]
                final_hidden_states.index_add_(0, token_idx, weighted.to(final_hidden_states.dtype))

            return final_hidden_states

        return _tracked_fwd

    try:
        block.eval()
        for p in block.parameters():
            if not p.is_meta:
                saved_req_grad[id(p)] = p.requires_grad
                p.requires_grad_(False)

        for full, _loc, lmod in block_linears:
            handles.append(lmod.register_forward_hook(_make_linear_fwd_hook(full, int(lmod.out_features))))

        for full, _loc, emod in block_experts:
            saved_exp_fwds.append((emod, emod.forward))
            emod.forward = _make_tracked_experts_fwd(full, emod)  # type: ignore[method-assign]

        seen_tokens = 0
        with torch.enable_grad():
            for b_idx, (hs, kw) in enumerate(zip(hiddens, kwargs_list)):
                if max_tokens is not None and seen_tokens >= int(max_tokens):
                    break
                tok_b = int(hs.shape[0] * hs.shape[1]) if hs.ndim >= 2 else int(hs.shape[0])
                for p_idx in range(n_probes):
                    hs_in = hs.to(device=dev).detach().requires_grad_(True)
                    y = call_block_fn(block, hs_in, kw, dev)
                    if not y.requires_grad:
                        del hs_in, y
                        continue
                    gen = torch.Generator(device="cpu").manual_seed(
                        _block_probe_seed(seed, block_idx, b_idx, p_idx)
                    )
                    v_cpu = torch.randint(0, 2, y.shape, generator=gen, dtype=torch.int8) * 2 - 1
                    v = v_cpu.to(device=y.device, dtype=y.dtype)
                    y.backward(v)
                    del hs_in, y, v, v_cpu
                seen_tokens += tok_b
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
    finally:
        for h in handles:
            h.remove()
        for emod, orig_fwd in saved_exp_fwds:
            emod.forward = orig_fwd  # type: ignore[method-assign]
        for p in block.parameters():
            if id(p) in saved_req_grad:
                p.requires_grad_(saved_req_grad[id(p)])
        if was_training:
            block.train()

    result: Dict[str, torch.Tensor] = {}
    for full, _loc, _lmod in block_linears:
        cnt = lin_counts[full]
        if cnt > 0:
            result[full] = (lin_accum[full] / float(cnt)).contiguous()
        else:
            result[full] = torch.zeros_like(lin_accum[full])

    for key, acc in exp_accum.items():
        cnts = exp_counts[key]
        out_t = torch.zeros_like(acc)
        nz = cnts > 0
        if bool(nz.any()):
            out_t[nz] = acc[nz] / cnts[nz].to(dtype=torch.float64).unsqueeze(-1)
        result[key] = out_t.contiguous()

    return result


def is_degenerate_sensitivity(
    sensitivity: Optional[torch.Tensor | np.ndarray],
    *,
    rel_tol: float = 1e-12,
) -> bool:
    """Return ``True`` if ``sensitivity`` is missing, non-finite, non-positive, or constant.

    Guards against flat/degenerate estimators such as block-local Rademacher backward
    on residual-endpoint layers (``mlp.down_proj`` / ``experts.down_proj``), where
    ``g = v in {-1, +1}`` produces ``g^2 == 1.0`` for every channel and would cause
    deterministic tie-breaking to blindly pick rows ``0, 1, 2, ...``.
    """
    if sensitivity is None:
        return True
    t = torch.as_tensor(sensitivity, dtype=torch.float64).detach().cpu().reshape(-1)
    if t.numel() <= 1:
        return True
    if not bool(torch.isfinite(t).all()):
        return True
    max_v = float(t.max().item())
    min_v = float(t.min().item())
    if max_v <= 0.0:
        return True
    return (max_v - min_v) <= float(rel_tol) * max_v


def _get_submodule_by_path(root: nn.Module, dotted_path: str) -> nn.Module:
    cur: nn.Module = root
    if not dotted_path:
        return cur
    for part in dotted_path.split("."):
        cur = getattr(cur, part)
    return cur


def resolve_model_tail_modules(
    model: nn.Module,
    block_list_path: str,
) -> Tuple[List[Tuple[str, nn.Module]], Optional[Tuple[str, nn.Module]]]:
    """Locate post-block tail modules ``(post_norms, lm_head)`` for streaming backward.

    Supports standard decoder-only LMs (``norm`` / ``final_layernorm`` / ``ln_f`` + ``lm_head``),
    multimodal VLMs (``model.language_model.norm`` + ``lm_head``), and Hyper-Connection
    MoE models (``hyper_connection_mixer`` + ``lm_head``).
    """
    parent_prefix = block_list_path.rsplit(".", 1)[0] if "." in block_list_path else ""
    parent_mod = _get_submodule_by_path(model, parent_prefix) if parent_prefix else model

    post_norms: List[Tuple[str, nn.Module]] = []
    for attr in ("hyper_connection_mixer", "norm", "final_layernorm", "ln_f"):
        sub = getattr(parent_mod, attr, None)
        if isinstance(sub, nn.Module):
            full = f"{parent_prefix}.{attr}" if parent_prefix else attr
            post_norms.append((full, sub))

    head_entry: Optional[Tuple[str, nn.Module]] = None
    lm_head = getattr(model, "lm_head", None)
    if isinstance(lm_head, nn.Module):
        head_entry = ("lm_head", lm_head)
    else:
        get_out = getattr(model, "get_output_embeddings", None)
        if callable(get_out):
            out_emb = get_out()
            if isinstance(out_emb, nn.Module):
                found_name = ""
                for mod_name, mod_obj in model.named_modules():
                    if mod_obj is out_emb:
                        found_name = mod_name
                        break
                head_entry = (found_name or "lm_head", out_emb)
    return post_norms, head_entry


def _apply_post_norms(
    post_norms: Sequence[Tuple[str, nn.Module]],
    hidden_states: torch.Tensor,
) -> torch.Tensor:
    h = hidden_states
    for _name, mod in post_norms:
        h = mod(h)
    return h


def _apply_lm_head(
    model: nn.Module,
    lm_head: nn.Module,
    hidden_states: torch.Tensor,
) -> torch.Tensor:
    logits = lm_head(hidden_states)
    if isinstance(logits, (tuple, list)):
        logits = logits[0]
    cfg = getattr(model, "config", None)
    text_cfg = getattr(cfg, "text_config", cfg) if cfg is not None else None
    softcap = getattr(text_cfg, "final_logit_softcapping", None) if text_cfg is not None else None
    if softcap is not None and float(softcap) > 0.0:
        cap = float(softcap)
        logits = torch.tanh(logits / cap) * cap
    return logits


def _apply_model_tail(
    model: nn.Module,
    post_norms: Sequence[Tuple[str, nn.Module]],
    lm_head: nn.Module,
    hidden_states: torch.Tensor,
) -> torch.Tensor:
    h = _apply_post_norms(post_norms, hidden_states)
    return _apply_lm_head(model, lm_head, h)


def _select_strided_batch_indices(
    hiddens: Sequence[torch.Tensor],
    max_tokens: Optional[int],
) -> List[int]:
    n = len(hiddens)
    if n == 0:
        return []
    tok_counts = [
        int(h.shape[0] * h.shape[1]) if h.ndim >= 2 else int(h.shape[0])
        for h in hiddens
    ]
    total_toks = sum(tok_counts)
    if max_tokens is None or int(max_tokens) <= 0 or total_toks <= int(max_tokens):
        return list(range(n))
    avg_tok = max(1.0, float(total_toks) / float(n))
    target_k = max(1, min(n, int(round(float(max_tokens) / avg_tok))))
    idxs = [int(i) for i in np.unique(np.linspace(0, n - 1, target_k, dtype=np.int64))]
    return idxs


def capture_streaming_output_sensitivity(
    model: nn.Module,
    blocks: nn.ModuleList,
    block_list_path: str,
    hiddens: Sequence[torch.Tensor],
    kwargs_list: Sequence[Mapping[str, Any]],
    call_block_fn: Callable[[nn.Module, torch.Tensor, Mapping[str, Any], torch.device], torch.Tensor],
    select_block_targets_fn: Callable[
        [nn.Module, str],
        Tuple[Sequence[Tuple[str, str, nn.Linear]], Sequence[Tuple[str, str, nn.Module]]],
    ],
    *,
    device: torch.device | str,
    load_block_fn: Optional[Callable[[int, nn.Module, torch.device], Any]] = None,
    release_block_fn: Optional[Callable[[int, nn.Module, Any], None]] = None,
    load_tail_fn: Optional[Callable[[torch.device], Any]] = None,
    release_tail_fn: Optional[Callable[[Any], None]] = None,
    input_ids_list: Optional[Sequence[Optional[torch.Tensor]]] = None,
    doc_ids: Optional[Sequence[str]] = None,
    max_tokens: Optional[int] = None,
    chunk_batches: int = 8,
    tail_chunk_size: int = 256,
    loss_mode: str = "true_fisher",
    seed: int = 2026,
    math_mode: str = "exact",
    progress: Optional[Callable[[str], None]] = None,
) -> SensitivityResult:
    """Capture true global ``diag(H_O)`` via block-checkpointed streaming backward.

    Mathematically equivalent to :func:`capture_output_sensitivity` (exact full-model
    true Fisher / CE backward across all decoder blocks, including ``mlp.down_proj``
    and 3D split MoE ``experts.down_proj``), while keeping peak GPU VRAM bounded to
    a single decoder block at a time (compatible with ``--lazy-load``).

    Execution per micro-chunk of ``chunk_batches`` sequences:
      1. **Forward (``0 -> L - 1``)**: stream one block at a time onto ``device``
         with ``torch.no_grad()``, caching only inter-block boundary activations
         ``h_b`` on CPU.
      2. **Tail Backward**: run post-block norm/mixer + ``lm_head`` on ``h_L`` and
         backpropagate deterministic true Fisher (or CE) loss to obtain ``g_L = dL/dh_L``.
      3. **Reverse Backward (``L - 1 -> 0``)**: stream one block at a time in reverse,
         recompute the single block forward with ``h_b.requires_grad_(True)``, call
         ``y_b.backward(g_{b+1})`` to accumulate exact per-channel ``g^2`` for every
         target 2D ``nn.Linear`` and 3D split MoE ``Experts`` layer, and propagate
         ``g_b = h_b.grad`` to block ``b - 1``.
    """
    if loss_mode not in ("true_fisher", "ce"):
        raise ValueError(f"loss_mode must be 'true_fisher' or 'ce', got {loss_mode!r}")
    num_blocks = len(blocks)
    require(num_blocks > 0, "capture_streaming_output_sensitivity requires at least one block")
    require(len(hiddens) > 0, "capture_streaming_output_sensitivity requires at least one hidden batch")
    require(len(hiddens) == len(kwargs_list), "hiddens and kwargs_list must have equal length")

    dev = torch.device(device)
    fast = is_fast_math(math_mode)
    grad_dt = math_dtype(math_mode)
    log = progress or (lambda _msg: None)
    chunk_sz = max(1, int(chunk_batches))

    post_norms, head_entry = resolve_model_tail_modules(model, block_list_path)
    if head_entry is None:
        raise RuntimeError(
            "capture_streaming_output_sensitivity could not locate an output lm_head module on model"
        )
    _head_name, lm_head_mod = head_entry

    selected = _select_strided_batch_indices(hiddens, max_tokens)
    require(len(selected) > 0, "No calibration batches selected for streaming sensitivity")

    lin_accum: Dict[str, torch.Tensor] = {}
    lin_counts: Dict[str, int] = {}
    exp_accum: Dict[str, torch.Tensor] = {}
    exp_counts: Dict[str, torch.Tensor] = {}

    used_doc_ids: List[str] = []
    total_tokens = 0
    was_model_training = model.training
    model.eval()

    def _default_load_block(_b_idx: int, blk: nn.Module, target_dev: torch.device) -> torch.device:
        orig_dev = torch.device("cpu")
        for p in blk.parameters():
            if not p.is_meta:
                orig_dev = p.device
                break
        if orig_dev != target_dev:
            blk.to(target_dev)
        return orig_dev

    def _default_release_block(_b_idx: int, blk: nn.Module, state: Any) -> None:
        if isinstance(state, torch.device) and state != dev:
            blk.to(state)

    def _default_load_tail(target_dev: torch.device) -> List[Tuple[nn.Module, torch.device]]:
        saved: List[Tuple[nn.Module, torch.device]] = []
        seen_ids: set[int] = set()
        for _n, m in (*post_norms, (head_entry[0], lm_head_mod)):
            if id(m) in seen_ids:
                continue
            seen_ids.add(id(m))
            orig_d = torch.device("cpu")
            for p in m.parameters():
                if not p.is_meta:
                    orig_d = p.device
                    break
            saved.append((m, orig_d))
            if orig_d != target_dev:
                m.to(target_dev)
        return saved

    def _default_release_tail(state: Any) -> None:
        if not isinstance(state, list):
            return
        for m, orig_d in state:
            if orig_d != dev:
                m.to(orig_d)

    eff_load_block = load_block_fn if load_block_fn is not None else _default_load_block
    eff_release_block = release_block_fn if release_block_fn is not None else _default_release_block
    eff_load_tail = load_tail_fn if load_tail_fn is not None else _default_load_tail
    eff_release_tail = release_tail_fn if release_tail_fn is not None else _default_release_tail

    def _make_linear_fwd_hook(layer_name: str, out_features: int):
        def _fwd_hook(_mod: nn.Module, _inp: tuple[Any, ...], out: Any) -> None:
            if not isinstance(out, torch.Tensor) or not out.requires_grad:
                return

            def _grad_hook(g: torch.Tensor) -> None:
                g_sq, cnt = _reduce_grad_sq_rows(g, out_features, fast=fast, grad_dt=grad_dt)
                if cnt > 0:
                    lin_accum[layer_name] = lin_accum[layer_name] + g_sq
                    lin_counts[layer_name] += cnt

            out.register_hook(_grad_hook)

        return _fwd_hook

    def _make_tracked_experts_fwd(full_name: str, emod: nn.Module):
        E = int(emod.gate_up_proj.shape[0])
        I_dim = int(emod.gate_up_proj.shape[1]) // 2
        H_dim = int(emod.down_proj.shape[1])
        g_key = f"{full_name}.gate_proj"
        u_key = f"{full_name}.up_proj"
        d_key = f"{full_name}.down_proj"

        def _tracked_fwd(
            hidden_states: torch.Tensor,
            top_k_index: torch.Tensor,
            top_k_weights: torch.Tensor,
        ) -> torch.Tensor:
            final_hidden_states = torch.zeros_like(hidden_states)
            with torch.no_grad():
                expert_mask = F.one_hot(top_k_index, num_classes=E + 1).permute(2, 1, 0)
                expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

            for expert_idx_t in expert_hit:
                e = int(expert_idx_t[0].item())
                if e == E:
                    continue
                top_k_pos, token_idx = torch.where(expert_mask[e])
                cur = hidden_states[token_idx]
                w_g, w_u = emod.gate_up_proj[e].chunk(2, dim=0)
                gate = F.linear(cur, w_g)
                up = F.linear(cur, w_u)

                if gate.requires_grad:
                    def _gh(g: torch.Tensor, _e: int = e) -> None:
                        sq, cnt = _reduce_grad_sq_rows(g, I_dim, fast=fast, grad_dt=grad_dt)
                        if cnt > 0:
                            exp_accum[g_key][_e] = exp_accum[g_key][_e] + sq
                            exp_counts[g_key][_e] += cnt

                    gate.register_hook(_gh)

                if up.requires_grad:
                    def _uh(g: torch.Tensor, _e: int = e) -> None:
                        sq, cnt = _reduce_grad_sq_rows(g, I_dim, fast=fast, grad_dt=grad_dt)
                        if cnt > 0:
                            exp_accum[u_key][_e] = exp_accum[u_key][_e] + sq
                            exp_counts[u_key][_e] += cnt

                    up.register_hook(_uh)

                mid = emod.act_fn(gate) * up
                dn = F.linear(mid, emod.down_proj[e])

                if dn.requires_grad:
                    def _dh(g: torch.Tensor, _e: int = e) -> None:
                        sq, cnt = _reduce_grad_sq_rows(g, H_dim, fast=fast, grad_dt=grad_dt)
                        if cnt > 0:
                            exp_accum[d_key][_e] = exp_accum[d_key][_e] + sq
                            exp_counts[d_key][_e] += cnt

                    dn.register_hook(_dh)

                weighted = dn * top_k_weights[token_idx, top_k_pos, None]
                final_hidden_states.index_add_(0, token_idx, weighted.to(final_hidden_states.dtype))

            return final_hidden_states

        return _tracked_fwd

    n_chunks = (len(selected) + chunk_sz - 1) // chunk_sz
    try:
        for chunk_idx in range(n_chunks):
            c_indices = selected[chunk_idx * chunk_sz : (chunk_idx + 1) * chunk_sz]
            c_kwargs = [kwargs_list[i] for i in c_indices]
            cur_h: List[torch.Tensor] = [hiddens[i].detach().cpu().contiguous() for i in c_indices]

            # 1. Forward pass across blocks 0 -> L - 1, checkpointing boundary activations on CPU.
            saved_h: List[Optional[List[torch.Tensor]]] = [None] * num_blocks
            for b_idx in range(num_blocks):
                saved_h[b_idx] = cur_h
                blk = blocks[b_idx]
                b_state = eff_load_block(b_idx, blk, dev)
                try:
                    blk.eval()
                    with torch.no_grad():
                        next_h = [
                            call_block_fn(blk, hs, kw, dev).detach().cpu().contiguous()
                            for hs, kw in zip(cur_h, c_kwargs)
                        ]
                finally:
                    eff_release_block(b_idx, blk, b_state)
                    if dev.type == "cuda":
                        torch.cuda.empty_cache()
                cur_h = next_h

            # 2. Tail backward (norm / hyper_connection_mixer + lm_head -> true Fisher or CE loss).
            cur_grads: List[torch.Tensor] = []
            t_state = eff_load_tail(dev)
            tail_saved_req: Dict[int, bool] = {}
            tail_mods = [m for _n, m in post_norms] + [lm_head_mod]
            try:
                for m in tail_mods:
                    m.eval()
                    for p in m.parameters():
                        if not p.is_meta and id(p) not in tail_saved_req:
                            tail_saved_req[id(p)] = p.requires_grad
                            p.requires_grad_(False)

                t_chunk = max(1, int(tail_chunk_size))
                with torch.enable_grad():
                    for local_i, orig_idx in enumerate(c_indices):
                        h_last = cur_h[local_i].to(device=dev).detach().requires_grad_(True)
                        h_norm = _apply_post_norms(post_norms, h_last)
                        ids_t = (
                            input_ids_list[orig_idx]
                            if (input_ids_list is not None and orig_idx < len(input_ids_list))
                            else None
                        )
                        tok_cnt = (
                            int(ids_t.numel())
                            if ids_t is not None
                            else int(h_norm.shape[0] * h_norm.shape[1]) if h_norm.ndim >= 2 else int(h_norm.shape[0])
                        )
                        if doc_ids is not None and orig_idx < len(doc_ids):
                            doc_id = str(doc_ids[orig_idx])
                        else:
                            doc_id = f"doc_{orig_idx}_{tok_cnt}"

                        shifted = h_norm.ndim == 3 and int(h_norm.shape[1]) >= 2
                        if shifted:
                            h_shift = h_norm[:, :-1, :]
                            shift_ids = ids_t[:, 1:].reshape(-1) if ids_t is not None else None
                        else:
                            h_shift = h_norm
                            shift_ids = None

                        d_model = int(h_shift.shape[-1])
                        h_shift_flat = h_shift.detach().reshape(-1, d_model)
                        n_pos = int(h_shift_flat.shape[0])
                        g_shift_flat = torch.zeros_like(h_shift_flat)
                        gen = (
                            torch.Generator(device="cpu").manual_seed(_doc_seed(seed, orig_idx, doc_id))
                            if loss_mode == "true_fisher"
                            else None
                        )
                        use_shift_ids = (
                            loss_mode == "ce"
                            and shift_ids is not None
                            and int(shift_ids.numel()) == n_pos
                        )
                        for t0 in range(0, n_pos, t_chunk):
                            t1 = min(n_pos, t0 + t_chunk)
                            hc = h_shift_flat[t0:t1].detach().requires_grad_(True)
                            lc = _apply_lm_head(model, lm_head_mod, hc)
                            lc_f32 = lc.to(dtype=torch.float32)
                            if loss_mode == "true_fisher":
                                assert gen is not None
                                probs_c = torch.softmax(lc_f32.detach(), dim=-1).cpu()
                                targets_c = (
                                    torch.multinomial(probs_c, num_samples=1, generator=gen)
                                    .squeeze(-1)
                                    .to(device=lc_f32.device)
                                )
                                del probs_c
                            elif use_shift_ids:
                                assert shift_ids is not None
                                targets_c = shift_ids[t0:t1].to(device=lc_f32.device, dtype=torch.long)
                            else:
                                targets_c = lc_f32.detach().argmax(dim=-1)
                            loss_c = F.cross_entropy(lc_f32, targets_c, reduction="sum")
                            loss_c.backward()
                            assert hc.grad is not None
                            g_shift_flat[t0:t1] = hc.grad.detach()
                            del hc, lc, lc_f32, targets_c, loss_c

                        if shifted:
                            g_h_norm = torch.zeros_like(h_norm)
                            g_h_norm[:, :-1, :] = g_shift_flat.reshape(
                                int(h_norm.shape[0]), int(h_norm.shape[1]) - 1, d_model
                            )
                        else:
                            g_h_norm = g_shift_flat.reshape_as(h_norm)

                        if post_norms and h_norm.requires_grad:
                            h_norm.backward(g_h_norm)
                            assert h_last.grad is not None
                            grad_last = h_last.grad.detach().cpu().contiguous()
                        else:
                            grad_last = g_h_norm.detach().cpu().contiguous()

                        cur_grads.append(grad_last)
                        used_doc_ids.append(doc_id)
                        total_tokens += int(tok_cnt)
                        del h_last, h_norm, h_shift, h_shift_flat, g_shift_flat, g_h_norm, grad_last
            finally:
                for m in tail_mods:
                    for p in m.parameters():
                        if id(p) in tail_saved_req:
                            p.requires_grad_(tail_saved_req[id(p)])
                eff_release_tail(t_state)
                if dev.type == "cuda":
                    torch.cuda.empty_cache()

            del cur_h

            # 3. Reverse backward pass across blocks L - 1 -> 0 (one block in VRAM at a time).
            for b_idx in range(num_blocks - 1, -1, -1):
                blk = blocks[b_idx]
                b_prefix = f"{block_list_path}.{b_idx}"
                b_hiddens = saved_h[b_idx]
                assert b_hiddens is not None
                saved_h[b_idx] = None  # Free CPU checkpoint as soon as consumed.

                b_state = eff_load_block(b_idx, blk, dev)
                blk.eval()
                b_linears, b_experts = select_block_targets_fn(blk, b_prefix)

                for full, _loc, lmod in b_linears:
                    if full not in lin_accum:
                        lin_accum[full] = torch.zeros((int(lmod.out_features),), dtype=torch.float64)
                        lin_counts[full] = 0
                for full, _loc, emod in b_experts:
                    g_k = f"{full}.gate_proj"
                    if g_k not in exp_accum:
                        E = int(emod.gate_up_proj.shape[0])
                        I_dim = int(emod.gate_up_proj.shape[1]) // 2
                        H_dim = int(emod.down_proj.shape[1])
                        exp_accum[g_k] = torch.zeros((E, I_dim), dtype=torch.float64)
                        exp_accum[f"{full}.up_proj"] = torch.zeros((E, I_dim), dtype=torch.float64)
                        exp_accum[f"{full}.down_proj"] = torch.zeros((E, H_dim), dtype=torch.float64)
                        exp_counts[g_k] = torch.zeros((E,), dtype=torch.int64)
                        exp_counts[f"{full}.up_proj"] = torch.zeros((E,), dtype=torch.int64)
                        exp_counts[f"{full}.down_proj"] = torch.zeros((E,), dtype=torch.int64)

                handles = []
                saved_req_grad: Dict[int, bool] = {}
                saved_exp_fwds: List[Tuple[nn.Module, Any]] = []
                next_grads: List[torch.Tensor] = []

                try:
                    for p in blk.parameters():
                        if not p.is_meta:
                            saved_req_grad[id(p)] = p.requires_grad
                            p.requires_grad_(False)

                    for full, _loc, lmod in b_linears:
                        handles.append(
                            lmod.register_forward_hook(_make_linear_fwd_hook(full, int(lmod.out_features)))
                        )
                    for full, _loc, emod in b_experts:
                        saved_exp_fwds.append((emod, emod.forward))
                        emod.forward = _make_tracked_experts_fwd(full, emod)  # type: ignore[method-assign]

                    with torch.enable_grad():
                        for hs, kw, g_out_cpu in zip(b_hiddens, c_kwargs, cur_grads):
                            hs_in = hs.to(device=dev).detach().requires_grad_(True)
                            y = call_block_fn(blk, hs_in, kw, dev)
                            if y.requires_grad:
                                g_out = g_out_cpu.to(device=y.device, dtype=y.dtype)
                                y.backward(g_out)
                                if b_idx > 0:
                                    assert hs_in.grad is not None
                                    next_grads.append(hs_in.grad.detach().cpu().contiguous())
                                del g_out
                            elif b_idx > 0:
                                next_grads.append(torch.zeros_like(hs))
                            del hs_in, y
                finally:
                    for h in handles:
                        h.remove()
                    for emod, orig_fwd in saved_exp_fwds:
                        emod.forward = orig_fwd  # type: ignore[method-assign]
                    for p in blk.parameters():
                        if id(p) in saved_req_grad:
                            p.requires_grad_(saved_req_grad[id(p)])
                    eff_release_block(b_idx, blk, b_state)
                    if dev.type == "cuda":
                        torch.cuda.empty_cache()

                cur_grads = next_grads
                del b_hiddens

            log(
                f"[global_sens] chunk {chunk_idx + 1}/{n_chunks} "
                f"({len(c_indices)} batch(es), cumulative_tokens={total_tokens}, mode={loss_mode})"
            )
    finally:
        if was_model_training:
            model.train()

    diag_ho: Dict[str, torch.Tensor] = {}
    for name, acc in lin_accum.items():
        cnt = lin_counts[name]
        if cnt > 0:
            diag_ho[name] = (acc / float(cnt)).contiguous()
        else:
            diag_ho[name] = torch.zeros_like(acc)

    for key, acc in exp_accum.items():
        cnts = exp_counts[key]
        out_t = torch.zeros_like(acc)
        nz = cnts > 0
        if bool(nz.any()):
            out_t[nz] = acc[nz] / cnts[nz].to(dtype=torch.float64).unsqueeze(-1)
        diag_ho[key] = out_t.contiguous()

    return SensitivityResult(
        diag_ho=diag_ho,
        tokens=int(total_tokens),
        documents=used_doc_ids,
        loss_mode=str(loss_mode),
        seed=int(seed),
    )


def compute_proxy_row_sensitivity(
    W: torch.Tensor,
    act_rms: Optional[torch.Tensor] = None,
    *,
    math_mode: str = "exact",
) -> torch.Tensor:
    """Gradient-free fallback sensitivity: row energy ``mean_k (W_{n,k} * act_rms_k)^2``."""
    if W.ndim != 2:
        raise ValueError(f"Expected 2D weight [N, K], got shape {tuple(W.shape)}")
    if is_fast_math(math_mode):
        dt = math_dtype(math_mode)
        W_t = W.detach().to(dtype=dt)
        K = int(W_t.shape[1])
        if act_rms is not None:
            a_t = act_rms.detach().to(device=W_t.device, dtype=dt).reshape(1, K)
            W_eff = W_t * a_t
        else:
            W_eff = W_t
        return (fast_sum_rows(W_eff * W_eff, dtype=torch.float64).cpu() / float(K)).contiguous()
    W_f64 = W.detach().to(device="cpu", dtype=torch.float64).contiguous()
    K = int(W_f64.shape[1])
    if act_rms is not None:
        a_f64 = act_rms.detach().to(device="cpu", dtype=torch.float64).reshape(1, K)
        W_eff = W_f64 * a_f64
    else:
        W_eff = W_f64
    return (sum64_rows(W_eff * W_eff) / float(K)).contiguous()


def compute_yaqa_row_score(
    diag_ho: torch.Tensor,
    W: torch.Tensor,
    *,
    hessian: Optional[torch.Tensor] = None,
    act_rms: Optional[torch.Tensor] = None,
    device: Optional[torch.device | str] = None,
    math_mode: str = "exact",
) -> torch.Tensor:
    """YAQA second-order KL-loss row score ``diag(H_O)[n] * E_out[n]`` (FP64, CPU).

    Weights output sensitivity ``diag(H_O)[n]`` by per-row output variance
    ``E_out[n] = (1 / K) * w_n^T H_I w_n`` (when input Hessian ``H_I`` is available)
    or its diagonal approximation :func:`compute_proxy_row_sensitivity`.
    Strictly uses ordered FP64 ``mm64`` / ``sum64_rows`` in ``math_mode="exact"``.
    """
    if W.ndim != 2:
        raise ValueError(f"Expected 2D weight [N, K], got shape {tuple(W.shape)}")
    N, K = int(W.shape[0]), int(W.shape[1])
    ho = torch.as_tensor(diag_ho, dtype=torch.float64).detach().cpu().reshape(-1)
    if int(ho.numel()) != N:
        raise ValueError(f"diag_ho length {int(ho.numel())} does not match weight rows N={N}")

    if hessian is not None:
        if hessian.ndim != 2 or tuple(hessian.shape) != (K, K):
            raise ValueError(f"Expected hessian shape ({K}, {K}), got {tuple(hessian.shape)}")
        if is_fast_math(math_mode):
            dt = math_dtype(math_mode)
            dev = (
                torch.device(device)
                if device is not None
                else (hessian.device if hessian.is_cuda else W.device)
            )
            W_t = W.detach().to(device=dev, dtype=dt)
            H_t = hessian.detach().to(device=dev, dtype=dt)
            WH = fast_mm(W_t, H_t)
            row_energy = (fast_sum_rows(WH * W_t, dtype=torch.float64).cpu() / float(K)).clamp_min(0.0)
        else:
            W_f64 = W.detach().to(device="cpu", dtype=torch.float64).contiguous()
            H_f64 = hessian.detach().to(device="cpu", dtype=torch.float64).contiguous()
            WH = mm64(W_f64, H_f64)
            row_energy = (sum64_rows((WH * W_f64).contiguous()) / float(K)).clamp_min(0.0)
    else:
        row_energy = compute_proxy_row_sensitivity(W, act_rms=act_rms, math_mode=math_mode).clamp_min(0.0)

    if is_degenerate_sensitivity(ho):
        return row_energy.contiguous()
    if float(row_energy.max().item()) <= 0.0:
        return ho.contiguous()
    return (ho * row_energy).contiguous()


def compute_row_outlier_score(
    W: torch.Tensor,
    *,
    metric: str = "kurtosis_max",
    math_mode: str = "exact",
) -> torch.Tensor:
    """Data-independent per-row weight outlier score ``[N]`` (FP64, CPU).

    Used to mix extreme heavy-tail / spike weight rows into the Dense INT8 band
    so rows under-represented in calibration data are not dropped.

    Supported metrics:
      * ``"kurtosis_max"`` (default): ``max_abs[n] * sqrt(1 + max(0, excess_kurtosis[n]))``.
        Highlights heavy-tailed spike rows while suppressing near-zero dead rows.
      * ``"kurtosis"``: non-negative excess kurtosis ``max(0, m4 / m2^2 - 3)``.
      * ``"crest"``: peak-to-RMS ratio ``max_abs[n] / rms[n]``.
      * ``"max_norm"``: row infinity norm ``max_k |W[n, k]|``.

    All floating-point reductions strictly use ordered ascending FP64
    :func:`sum64_rows` when ``math_mode="exact"``.
    """
    if W.ndim != 2:
        raise ValueError(f"Expected 2D weight [N, K], got shape {tuple(W.shape)}")
    metric_s = str(metric)
    if metric_s not in VALID_OUTLIER_METRICS:
        raise ValueError(
            f"Unknown outlier metric {metric!r}; expected one of {VALID_OUTLIER_METRICS}"
        )

    K = int(W.shape[1])
    if K <= 0:
        raise ValueError(f"Weight width K must be positive, got {K}")

    fast = is_fast_math(math_mode)
    if fast:
        dt = math_dtype(math_mode)
        W_t = W.detach().to(dtype=dt)
        max_abs = W_t.abs().amax(dim=1).to(device="cpu", dtype=torch.float64)
        if metric_s == "max_norm":
            return max_abs.contiguous()
        if metric_s == "crest":
            row_sq = fast_sum_rows(W_t * W_t, dtype=torch.float64).cpu() / float(K)
            rms = torch.sqrt(row_sq.clamp_min(0.0))
            return torch.where(rms > 1e-15, max_abs / rms.clamp_min(1e-15), torch.zeros_like(rms)).contiguous()
        mean = (fast_sum_rows(W_t, dtype=torch.float64).cpu() / float(K)).to(device=W_t.device, dtype=dt)
        d = W_t - mean.unsqueeze(1)
        d2 = d * d
        m2 = fast_sum_rows(d2, dtype=torch.float64).cpu() / float(K)
        m4 = fast_sum_rows(d2 * d2, dtype=torch.float64).cpu() / float(K)
        denom = (m2 * m2).clamp_min(1e-30)
        ex_kurt = torch.where(m2 > 1e-15, (m4 / denom - 3.0).clamp_min(0.0), torch.zeros_like(m2))
        if metric_s == "kurtosis":
            return ex_kurt.contiguous()
        return (max_abs * torch.sqrt(1.0 + ex_kurt)).contiguous()

    W_f64 = W.detach().to(device="cpu", dtype=torch.float64).contiguous()
    max_abs = W_f64.abs().amax(dim=1)
    if metric_s == "max_norm":
        return max_abs.contiguous()
    if metric_s == "crest":
        row_sq = sum64_rows((W_f64 * W_f64).contiguous()) / float(K)
        rms = torch.sqrt(row_sq.clamp_min(0.0))
        return torch.where(rms > 1e-15, max_abs / rms.clamp_min(1e-15), torch.zeros_like(rms)).contiguous()

    mean = sum64_rows(W_f64) / float(K)
    d = W_f64 - mean.unsqueeze(1)
    d2 = (d * d).contiguous()
    m2 = sum64_rows(d2) / float(K)
    m4 = sum64_rows((d2 * d2).contiguous()) / float(K)
    denom = (m2 * m2).clamp_min(1e-30)
    ex_kurt = torch.where(m2 > 1e-15, (m4 / denom - 3.0).clamp_min(0.0), torch.zeros_like(m2))
    if metric_s == "kurtosis":
        return ex_kurt.contiguous()
    return (max_abs * torch.sqrt(1.0 + ex_kurt)).contiguous()


def save_sensitivity(result: SensitivityResult, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": SENSITIVITY_FORMAT,
        "diag_ho": {k: v.detach().cpu().to(dtype=torch.float64).contiguous() for k, v in result.diag_ho.items()},
        "tokens": int(result.tokens),
        "documents": list(result.documents),
        "loss_mode": str(result.loss_mode),
        "seed": int(result.seed),
        "sensitivity_hash": result.hash(),
    }
    torch.save(payload, path)
    return path


def load_sensitivity(path: str | Path) -> SensitivityResult:
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    if payload.get("format") != SENSITIVITY_FORMAT:
        raise ValueError(f"{path}: not an output sensitivity file (format={payload.get('format')!r})")
    diag_ho = {
        str(k): torch.as_tensor(v, dtype=torch.float64).detach().cpu().contiguous()
        for k, v in payload["diag_ho"].items()
    }
    return SensitivityResult(
        diag_ho=diag_ho,
        tokens=int(payload["tokens"]),
        documents=[str(d) for d in payload.get("documents", [])],
        loss_mode=str(payload.get("loss_mode", "true_fisher")),
        seed=int(payload.get("seed", 2026)),
    )
