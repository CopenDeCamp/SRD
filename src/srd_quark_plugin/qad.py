"""Fixed-code continuous-parameter QAD (Quantization-Aware Distillation) for SRD.

Phase 1 QAD keeps all discrete SRD codes (``weight_payload``, ``dense_q_i8``,
``inv_row_perm``) fixed from PTQ and optimizes only continuous scale parameters
(``scales`` / ``band_scales_*``, ``dense_scales``, and optional ``su`` / ``sv``,
plus optional norms and ``lm_head``) end-to-end against offline Top-k teacher
log-probabilities using sequence-chunked KL divergence.

After optimization, learned log-multipliers are rounded back to each
``SRDLinear`` module's storage dtype (``fp16`` / ``fp32``), ``invalidate_wmma_cache()``
is called, and a strict ``sum64``-based non-degradation check verifies the
rounded ``SRDLinear`` model before accepting the update.
"""
from __future__ import annotations

import ctypes
import gc
import math
import random
import warnings
from dataclasses import asdict, dataclass
from typing import Any, Callable, Dict, Iterable, List, Mapping, NamedTuple, Optional, Sequence, Tuple

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint as _torch_checkpoint

from .block_finetune import (
    _clamp_rot_preserving_sign_and_zero,
    _set_submodule,
    _TunableSRDLinear,
)
from .evaluate import evaluate_model
from .module import SRDExperts, SRDLinear, SRDStackedLinear
from .numeric import sum64, sum64_rows
from .rotation import _cast_rot_scale, sylvester_hadamard
from .scaling import _cast_scale_dtype
from .teacher import input_device

__all__ = [
    "QADConfig",
    "TunableSRDLinear",
    "WrappedSRDRecord",
    "run_qad_distillation",
    "sequence_chunked_topk_kl_loss",
    "unwrap_and_round_qad",
    "wrap_model_for_qad",
]


@dataclass(frozen=True)
class QADConfig:
    """Hyperparameters for Phase 1 fixed-code continuous-parameter SRD QAD."""

    steps: int = 200
    lr: float = 1e-3
    min_lr_ratio: float = 0.1
    warmup_steps: int = 10
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    grad_accum_steps: int = 4
    chunk_size: int = 128
    include_tail_kl: bool = True
    tune_rot_scales: bool = True
    tune_norms: bool = False
    tune_lm_head: bool = False
    eval_every: int = 50
    strict_non_degradation: bool = True
    seed: int = 2026

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class WrappedSRDRecord(NamedTuple):
    """Mapping between a replaced ``SRDLinear`` module and its ``TunableSRDLinear`` wrapper."""

    name: str
    orig_module: SRDLinear
    wrapper: "TunableSRDLinear"


def _infer_scale_dtype(mod: SRDLinear) -> str:
    if mod.heterogeneous_bands and mod._srd_band_count > 0:
        return "fp16" if getattr(mod, "band_scales_0").dtype == torch.float16 else "fp32"
    if mod.dense_scales is not None and mod.scales.numel() == 0:
        return "fp16" if mod.dense_scales.dtype == torch.float16 else "fp32"
    return "fp16" if mod.scales.dtype == torch.float16 else "fp32"


def _infer_rot_scale_dtype(mod: SRDLinear, fallback: str) -> str:
    if mod.su is not None:
        return "fp16" if mod.su.dtype == torch.float16 else "fp32"
    if mod.sv is not None:
        return "fp16" if mod.sv.dtype == torch.float16 else "fp32"
    return fallback


class TunableSRDLinear(_TunableSRDLinear):
    """Differentiable fixed-code wrapper constructed directly from an ``SRDLinear``.

    Inherits log-multiplier parameterization (``effective = orig * exp(delta)``,
    ``delta`` clamped to ``[-2.0, 2.0]``) and forward computation from
    :class:`_TunableSRDLinear`, and adds direct ``SRDLinear`` construction and
    atomic rounded write-back.
    """

    def _effective_band_scale(self, rd_idx: int) -> torch.Tensor:
        assert self.band_scale_deltas is not None
        orig_buf = getattr(self, f"orig_band_scale_{rd_idx}")
        return orig_buf * torch.exp(self.band_scale_deltas[rd_idx])

    @classmethod
    def from_srd_linear(
        cls,
        mod: SRDLinear,
        *,
        tune_rot_scales: bool = True,
        lib: Optional[ctypes.CDLL] = None,
    ) -> "TunableSRDLinear":
        """Create a differentiable wrapper around ``mod`` by decoding its codes once."""
        if not isinstance(mod, SRDLinear):
            raise TypeError(f"Expected SRDLinear, got {type(mod).__name__}")

        inst = cls.__new__(cls)
        nn.Module.__init__(inst)

        device = mod.weight_payload.device
        inst.out_features = int(mod.out_features)
        inst.in_features = int(mod.in_features)
        inst.scale_mode = str(mod.scale_mode)
        inst.group_size = int(mod.group_size)
        inst.had_k = int(mod.had_k)
        inst.had_n = int(mod.had_n)
        inst.dmode = int(mod.dmode)
        inst.tune_rot_scales = bool(tune_rot_scales)
        inst.heterogeneous_bands = bool(mod.heterogeneous_bands)
        inst.band_meta = [dict(b) for b in mod.band_meta] if mod.band_meta is not None else None
        inst.dense_rows = int(mod.dense_rows)
        inst.srd_rows = int(mod.srd_rows)

        # Free any cached WMMA tiles on the original module before allocating decoded QAD buffers.
        mod.invalidate_wmma_cache()

        # Decode fixed SRD payloads once into an int8 buffer on `device`.
        q_i8 = mod.dequantize_codes(lib=lib).detach().to(device=device, dtype=torch.int8).contiguous()
        inst.register_buffer("q_i8", q_i8)

        # Optional Dense INT8 top rows (share read-only tensor when already on `device`).
        if inst.dense_rows > 0 and mod.dense_q_i8 is not None and mod.dense_scales is not None:
            dq_src = mod.dense_q_i8.detach()
            dq_buf = dq_src if (dq_src.device == device and dq_src.dtype == torch.int8 and dq_src.is_contiguous()) else dq_src.to(device=device, dtype=torch.int8).contiguous()
            inst.register_buffer("dense_q_i8", dq_buf)
            ds_t = mod.dense_scales.detach().to(device=device, dtype=torch.float32).contiguous().clone()
            inst.register_buffer("orig_dense_scales", ds_t)
            inst.dense_scale_delta = nn.Parameter(torch.zeros_like(ds_t))
        else:
            inst.register_buffer("dense_q_i8", None)
            inst.register_buffer("orig_dense_scales", None)
            inst.dense_scale_delta = None

        # SRD scales (homogeneous or heterogeneous bands).
        inst._orig_band_scales = []
        if inst.heterogeneous_bands and inst.band_meta is not None:
            inst.register_buffer("orig_scales", None)
            inst.scale_delta = None
            deltas: List[nn.Parameter] = []
            for idx in range(int(mod._srd_band_count)):
                bs_t = (
                    getattr(mod, f"band_scales_{idx}")
                    .detach()
                    .to(device=device, dtype=torch.float32)
                    .contiguous()
                    .clone()
                )
                inst.register_buffer(f"orig_band_scale_{idx}", bs_t)
                inst._orig_band_scales.append(bs_t)
                deltas.append(nn.Parameter(torch.zeros_like(bs_t)))
            inst.band_scale_deltas = nn.ParameterList(deltas)
        elif inst.srd_rows > 0:
            sc_t = mod.scales.detach().to(device=device, dtype=torch.float32).contiguous().clone()
            inst.register_buffer("orig_scales", sc_t)
            inst.scale_delta = nn.Parameter(torch.zeros_like(sc_t))
            inst.band_scale_deltas = None
        else:
            inst.register_buffer("orig_scales", None)
            inst.scale_delta = None
            inst.band_scale_deltas = None

        if mod.s_in is not None:
            inst.register_buffer(
                "s_in",
                mod.s_in.detach().to(device=device, dtype=torch.float32).contiguous().clone(),
            )
        else:
            inst.register_buffer("s_in", None)

        if mod.inv_row_perm is not None:
            inst.register_buffer(
                "inv_row_perm",
                mod.inv_row_perm.detach().to(device=device, dtype=torch.int64).contiguous().clone(),
            )
        else:
            inst.register_buffer("inv_row_perm", None)

        if mod.act_mu is not None:
            inst.register_buffer(
                "act_mu",
                mod.act_mu.detach().to(device=device, dtype=torch.float32).contiguous().clone(),
            )
        else:
            inst.register_buffer("act_mu", None)

        if mod.mean_bias is not None:
            inst.register_buffer(
                "mean_bias",
                mod.mean_bias.detach().to(device=device, dtype=torch.float32).contiguous().clone(),
            )
        else:
            inst.register_buffer("mean_bias", None)

        if mod.bias is not None:
            inst.register_buffer(
                "bias_buf",
                mod.bias.detach().to(device=device, dtype=torch.float32).contiguous().clone(),
            )
        else:
            inst.register_buffer("bias_buf", None)

        if mod.su is not None:
            su_t = mod.su.detach().to(device=device, dtype=torch.float32).contiguous().clone()
            inst.register_buffer("orig_su", su_t)
            if inst.tune_rot_scales and inst.had_k > 1:
                inst.su_delta = nn.Parameter(torch.zeros_like(su_t))
            else:
                inst.su_delta = None
        else:
            inst.register_buffer("orig_su", None)
            inst.su_delta = None

        if mod.sv is not None:
            sv_t = mod.sv.detach().to(device=device, dtype=torch.float32).contiguous().clone()
            inst.register_buffer("orig_sv", sv_t)
            if inst.tune_rot_scales and inst.had_n > 1:
                inst.sv_delta = nn.Parameter(torch.zeros_like(sv_t))
            else:
                inst.sv_delta = None
        else:
            inst.register_buffer("orig_sv", None)
            inst.sv_delta = None

        if inst.had_k > 1:
            inst.register_buffer(
                "h_k",
                sylvester_hadamard(inst.had_k).to(device=device, dtype=torch.float32).contiguous(),
            )
        else:
            inst.register_buffer("h_k", None)

        if inst.had_n > 1:
            inst.register_buffer(
                "h_n",
                sylvester_hadamard(inst.had_n).to(device=device, dtype=torch.float32).contiguous(),
            )
        else:
            inst.register_buffer("h_n", None)

        return inst

    @torch.no_grad()
    def apply_to_srd_linear(
        self,
        mod: SRDLinear,
        *,
        scale_dtype: Optional[str] = None,
        rot_scale_dtype: Optional[str] = None,
    ) -> bool:
        """Round effective continuous scales and atomically write them back to ``mod``.

        Returns ``False`` without mutating ``mod`` if any effective scale is
        non-finite (NaN or Inf). Always calls ``mod.invalidate_wmma_cache()``
        after writing back.
        """
        resolved_scale_dtype = _infer_scale_dtype(mod) if scale_dtype is None else str(scale_dtype)
        resolved_rot_dtype = (
            _infer_rot_scale_dtype(mod, resolved_scale_dtype)
            if rot_scale_dtype is None
            else str(rot_scale_dtype)
        )

        # Stage all rounded tensors and validate finiteness before mutating `mod`.
        staged_dense_scales: Optional[torch.Tensor] = None
        ds_eff = self._effective_dense_scales()
        if self.dense_rows > 0 and mod.dense_scales is not None and ds_eff is not None:
            ds_raw = ds_eff.detach().to(device="cpu", dtype=torch.float32)
            if not bool(torch.isfinite(ds_raw).all()):
                return False
            ds_cast = _cast_scale_dtype(ds_raw.clamp_min(1e-7), resolved_scale_dtype)
            if not bool(torch.isfinite(ds_cast).all()):
                return False
            staged_dense_scales = ds_cast

        staged_band_scales: List[torch.Tensor] = []
        staged_scales: Optional[torch.Tensor] = None
        if self.srd_rows > 0:
            if self.heterogeneous_bands and self.band_scale_deltas is not None:
                for idx in range(int(mod._srd_band_count)):
                    bs_raw = self._effective_band_scale(idx).detach().to(device="cpu", dtype=torch.float32)
                    if not bool(torch.isfinite(bs_raw).all()):
                        return False
                    bs_cast = _cast_scale_dtype(bs_raw.clamp_min(1e-7), resolved_scale_dtype)
                    if not bool(torch.isfinite(bs_cast).all()):
                        return False
                    staged_band_scales.append(bs_cast)
            else:
                sc_eff = self._effective_scales()
                if sc_eff is not None:
                    sc_raw = sc_eff.detach().to(device="cpu", dtype=torch.float32)
                    if not bool(torch.isfinite(sc_raw).all()):
                        return False
                    sc_cast = _cast_scale_dtype(sc_raw.clamp_min(1e-7), resolved_scale_dtype)
                    if not bool(torch.isfinite(sc_cast).all()):
                        return False
                    staged_scales = sc_cast

        staged_su: Optional[torch.Tensor] = None
        if self.orig_su is not None and self.su_delta is not None and mod.su is not None:
            su_eff = self._effective_su()
            assert su_eff is not None
            su_raw = su_eff.detach().to(device="cpu", dtype=torch.float32)
            if not bool(torch.isfinite(su_raw).all()):
                return False
            su_clamped = _clamp_rot_preserving_sign_and_zero(su_raw, self.orig_su.detach().cpu())
            su_cast = _cast_rot_scale(su_clamped, resolved_rot_dtype)
            if not bool(torch.isfinite(su_cast).all()):
                return False
            staged_su = su_cast

        staged_sv: Optional[torch.Tensor] = None
        if self.orig_sv is not None and self.sv_delta is not None and mod.sv is not None:
            sv_eff = self._effective_sv()
            assert sv_eff is not None
            sv_raw = sv_eff.detach().to(device="cpu", dtype=torch.float32)
            if not bool(torch.isfinite(sv_raw).all()):
                return False
            sv_clamped = _clamp_rot_preserving_sign_and_zero(sv_raw, self.orig_sv.detach().cpu())
            sv_cast = _cast_rot_scale(sv_clamped, resolved_rot_dtype)
            if not bool(torch.isfinite(sv_cast).all()):
                return False
            staged_sv = sv_cast

        # Atomic commit into `mod`.
        if staged_dense_scales is not None and mod.dense_scales is not None:
            mod.dense_scales.copy_(
                staged_dense_scales.to(device=mod.dense_scales.device, dtype=mod.dense_scales.dtype)
            )
        if staged_band_scales:
            for idx, bs_cast in enumerate(staged_band_scales):
                buf = getattr(mod, f"band_scales_{idx}")
                buf.copy_(bs_cast.to(device=buf.device, dtype=buf.dtype))
        elif staged_scales is not None:
            mod.scales.copy_(staged_scales.to(device=mod.scales.device, dtype=mod.scales.dtype))
        if staged_su is not None and mod.su is not None:
            mod.su.copy_(staged_su.to(device=mod.su.device, dtype=mod.su.dtype))
        if staged_sv is not None and mod.sv is not None:
            mod.sv.copy_(staged_sv.to(device=mod.sv.device, dtype=mod.sv.dtype))

        mod.invalidate_wmma_cache()
        return True


def _is_norm_module(mod: nn.Module) -> bool:
    if isinstance(mod, (nn.LayerNorm, nn.GroupNorm)):
        return True
    cls_name = type(mod).__name__.lower()
    if "norm" in cls_name and isinstance(getattr(mod, "weight", None), nn.Parameter):
        return True
    return False


def _find_lm_head_module(model: nn.Module) -> Optional[nn.Module]:
    if hasattr(model, "get_output_embeddings") and callable(model.get_output_embeddings):
        try:
            out_emb = model.get_output_embeddings()
            if isinstance(out_emb, nn.Module):
                return out_emb
        except Exception:
            pass
    lm_head = getattr(model, "lm_head", None)
    if isinstance(lm_head, nn.Module):
        return lm_head
    return None


def wrap_model_for_qad(
    model: nn.Module,
    *,
    tune_rot_scales: bool = True,
    tune_norms: bool = False,
    tune_lm_head: bool = False,
    lib: Optional[ctypes.CDLL] = None,
) -> Tuple[List[WrappedSRDRecord], List[nn.Parameter], Dict[str, bool]]:
    """Freeze ``model`` and wrap every ``SRDLinear`` with :class:`TunableSRDLinear`.

    ``SRDExperts`` / ``SRDStackedLinear`` modules are currently skipped with a
    warning (Phase 1 targets Dense ``SRDLinear`` paths).

    Returns ``(wrapped_records, trainable_params, saved_req_grad)``.
    """
    saved_req_grad: Dict[str, bool] = {name: p.requires_grad for name, p in model.named_parameters()}
    for p in model.parameters():
        p.requires_grad_(False)

    wrapped_records: List[WrappedSRDRecord] = []
    trainable_params: List[nn.Parameter] = []
    seen_param_ids: set[int] = set()
    skipped_moe: List[str] = []
    skipped_moe_prefixes: List[str] = []

    def _add_trainable(p: Optional[nn.Parameter]) -> None:
        if p is None or id(p) in seen_param_ids:
            return
        p.requires_grad_(True)
        seen_param_ids.add(id(p))
        trainable_params.append(p)

    # Snapshot module list before mutating hierarchy.
    named_mods = list(model.named_modules())
    for name, mod in named_mods:
        if isinstance(mod, SRDExperts):
            skipped_moe.append(name)
            skipped_moe_prefixes.append(f"{name}.")
            continue
        if isinstance(mod, SRDStackedLinear):
            if not any(name.startswith(pref) for pref in skipped_moe_prefixes):
                skipped_moe.append(name)
            continue
        if isinstance(mod, SRDLinear):
            wrapper = TunableSRDLinear.from_srd_linear(
                mod,
                tune_rot_scales=tune_rot_scales,
                lib=lib,
            )
            _set_submodule(model, name, wrapper)
            wrapped_records.append(WrappedSRDRecord(name=name, orig_module=mod, wrapper=wrapper))
            for p in wrapper.parameters():
                if p.requires_grad:
                    _add_trainable(p)

    if skipped_moe:
        preview = ", ".join(skipped_moe[:5])
        suffix = f" (+{len(skipped_moe) - 5} more)" if len(skipped_moe) > 5 else ""
        warnings.warn(
            f"QAD Phase 1 skips MoE SRDExperts/SRDStackedLinear modules ({len(skipped_moe)}): "
            f"{preview}{suffix}. Only SRDLinear layers are wrapped.",
            UserWarning,
            stacklevel=2,
        )

    if tune_norms:
        for _, mod in model.named_modules():
            if _is_norm_module(mod):
                weight = getattr(mod, "weight", None)
                if isinstance(weight, nn.Parameter):
                    _add_trainable(weight)
                bias = getattr(mod, "bias", None)
                if isinstance(bias, nn.Parameter):
                    _add_trainable(bias)

    if tune_lm_head:
        lm_head = _find_lm_head_module(model)
        if lm_head is not None and not isinstance(lm_head, TunableSRDLinear):
            for p in lm_head.parameters():
                _add_trainable(p)

    return wrapped_records, trainable_params, saved_req_grad


@torch.no_grad()
def unwrap_and_round_qad(
    model: nn.Module,
    wrapped_records: Sequence[WrappedSRDRecord],
    saved_req_grad: Mapping[str, bool],
    *,
    commit: bool = True,
) -> bool:
    """Restore original ``SRDLinear`` modules into ``model``, optionally committing rounded scales."""
    all_ok = True
    for rec in wrapped_records:
        name, orig_mod, wrapper = rec
        if commit:
            if not wrapper.apply_to_srd_linear(orig_mod):
                all_ok = False
        _set_submodule(model, name, orig_mod)

    for name, p in model.named_parameters():
        if name in saved_req_grad:
            p.requires_grad_(bool(saved_req_grad[name]))
    return all_ok


def _topk_kl_chunk_fn(
    h_chunk: torch.Tensor,
    lm_head: nn.Module,
    idx_chunk: torch.Tensor,
    t_logp_chunk: torch.Tensor,
    tail_chunk: Optional[torch.Tensor],
    include_tail_kl: bool,
) -> torch.Tensor:
    head_weight = getattr(lm_head, "weight", None)
    if isinstance(head_weight, torch.Tensor) and head_weight.is_floating_point():
        h_in = h_chunk.to(device=head_weight.device, dtype=head_weight.dtype)
    else:
        h_in = h_chunk
    logits = lm_head(h_in).to(dtype=torch.float32)
    idx_d = idx_chunk.to(device=logits.device, dtype=torch.long)
    t_logp_d = t_logp_chunk.to(device=logits.device, dtype=torch.float32)

    log_z = torch.logsumexp(logits, dim=-1, keepdim=True)
    s_topk_logp = logits.gather(-1, idx_d) - log_z
    p_t = torch.exp(t_logp_d)
    kl_chunk = (p_t * (t_logp_d - s_topk_logp)).sum(dim=-1)

    if include_tail_kl and tail_chunk is not None:
        tp_d = tail_chunk.to(device=logits.device, dtype=torch.float32)
        pos_mask = tp_d > 0.0
        if bool(pos_mask.any()):
            s_tail = (1.0 - torch.exp(s_topk_logp).sum(dim=-1)).clamp_min(1e-7)
            tail_kl = tp_d * (torch.log(tp_d.clamp_min(1e-7)) - torch.log(s_tail))
            kl_chunk = kl_chunk + torch.where(pos_mask, tail_kl, torch.zeros_like(tail_kl))

    return kl_chunk.sum()


def sequence_chunked_topk_kl_loss(
    hidden_states: torch.Tensor,
    lm_head: nn.Module,
    topk_indices: torch.Tensor,
    topk_logprobs: torch.Tensor,
    tail_prob: Optional[torch.Tensor] = None,
    *,
    chunk_size: int = 128,
    include_tail_kl: bool = True,
) -> torch.Tensor:
    """Compute mean Top-k (+ optional tail) KL divergence without materializing ``[T, V]``.

    Args:
        hidden_states: ``[1, T, H]``, ``[B, T, H]``, or ``[T, H]`` tensor.
        lm_head: Module mapping ``[C, H] -> [C, V]`` (or ``nn.Identity`` for precomputed logits).
        topk_indices: ``[T, K]`` (or ``[B, T, K]``) integer vocabulary indices.
        topk_logprobs: ``[T, K]`` (or ``[B, T, K]``) teacher log-probabilities.
        tail_prob: Optional ``[T]`` (or ``[B, T]``) residual probability mass ``1 - sum(p_topk)``.
        chunk_size: Number of token positions processed per ``lm_head`` chunk.
        include_tail_kl: Add residual tail bucket KL where ``tail_prob > 0``.
    """
    if int(chunk_size) <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    chunk_size = int(chunk_size)

    if hidden_states.ndim < 2:
        raise ValueError(f"Expected hidden_states with ndim >= 2, got shape {tuple(hidden_states.shape)}")
    H = int(hidden_states.shape[-1])
    h_2d = hidden_states.reshape(-1, H)
    T = int(h_2d.shape[0])
    if T <= 0:
        raise ValueError("Empty hidden_states passed to sequence_chunked_topk_kl_loss")

    K = int(topk_indices.shape[-1])
    idx_2d = topk_indices.reshape(-1, K)
    t_logp_2d = topk_logprobs.reshape(-1, K)
    if int(idx_2d.shape[0]) != T or int(t_logp_2d.shape[0]) != T:
        raise ValueError(
            f"Sequence length mismatch: hidden_states has {T}, "
            f"topk_indices has {int(idx_2d.shape[0])}, topk_logprobs has {int(t_logp_2d.shape[0])}"
        )

    tail_1d: Optional[torch.Tensor] = None
    if tail_prob is not None:
        tail_1d = tail_prob.reshape(-1)
        if int(tail_1d.shape[0]) != T:
            raise ValueError(f"tail_prob length {int(tail_1d.shape[0])} != {T}")

    use_ckpt = T > chunk_size and torch.is_grad_enabled() and h_2d.requires_grad
    total_kl: Optional[torch.Tensor] = None
    for start in range(0, T, chunk_size):
        stop = min(start + chunk_size, T)
        h_chunk = h_2d[start:stop]
        idx_chunk = idx_2d[start:stop]
        t_logp_chunk = t_logp_2d[start:stop]
        tail_chunk = None if tail_1d is None else tail_1d[start:stop]
        if use_ckpt:
            def _run(h_c: torch.Tensor, _i=idx_chunk, _lp=t_logp_chunk, _tp=tail_chunk) -> torch.Tensor:
                return _topk_kl_chunk_fn(h_c, lm_head, _i, _lp, _tp, include_tail_kl)

            chunk_sum = _torch_checkpoint(_run, h_chunk, use_reentrant=False)
        else:
            chunk_sum = _topk_kl_chunk_fn(
                h_chunk, lm_head, idx_chunk, t_logp_chunk, tail_chunk, include_tail_kl
            )
        total_kl = chunk_sum if total_kl is None else (total_kl + chunk_sum)

    assert total_kl is not None
    return total_kl / float(T)


def _full_kl_chunk_fn(
    h_chunk: torch.Tensor,
    lm_head: nn.Module,
    t_lp_chunk: torch.Tensor,
) -> torch.Tensor:
    head_weight = getattr(lm_head, "weight", None)
    if isinstance(head_weight, torch.Tensor) and head_weight.is_floating_point():
        h_in = h_chunk.to(device=head_weight.device, dtype=head_weight.dtype)
    else:
        h_in = h_chunk
    logits = lm_head(h_in).to(dtype=torch.float32)
    s_lp = torch.log_softmax(logits, dim=-1)
    t_lp = t_lp_chunk.to(device=logits.device, dtype=torch.float32)
    return (torch.exp(t_lp) * (t_lp - s_lp)).sum(dim=-1).sum()


def _sequence_chunked_full_kl_loss(
    hidden_states: torch.Tensor,
    lm_head: nn.Module,
    teacher_logprobs: torch.Tensor,
    *,
    chunk_size: int = 128,
) -> torch.Tensor:
    """Fallback chunked full-vocabulary KL when training cache is ``axioq_teacher_v1``."""
    H = int(hidden_states.shape[-1])
    h_2d = hidden_states.reshape(-1, H)
    T = int(h_2d.shape[0])
    V = int(teacher_logprobs.shape[-1])
    t_lp_2d = teacher_logprobs.reshape(-1, V)
    use_ckpt = T > chunk_size and torch.is_grad_enabled() and h_2d.requires_grad
    total_kl: Optional[torch.Tensor] = None
    for start in range(0, T, chunk_size):
        stop = min(start + chunk_size, T)
        h_chunk = h_2d[start:stop]
        t_chunk = t_lp_2d[start:stop]
        if use_ckpt:
            def _run(h_c: torch.Tensor, _t=t_chunk) -> torch.Tensor:
                return _full_kl_chunk_fn(h_c, lm_head, _t)

            chunk_sum = _torch_checkpoint(_run, h_chunk, use_reentrant=False)
        else:
            chunk_sum = _full_kl_chunk_fn(h_chunk, lm_head, t_chunk)
        total_kl = chunk_sum if total_kl is None else (total_kl + chunk_sum)
    assert total_kl is not None
    return total_kl / float(T)


class _LogitPostprocessHead(nn.Module):
    """Wraps ``lm_head`` with model-configured ``output_multiplier`` and ``final_logit_softcapping``."""

    def __init__(
        self,
        base_head: nn.Module,
        *,
        output_multiplier: Optional[float] = None,
        final_logit_softcapping: Optional[float] = None,
    ) -> None:
        super().__init__()
        self.base_head = base_head
        self.output_multiplier = (
            float(output_multiplier)
            if (output_multiplier is not None and float(output_multiplier) != 1.0)
            else None
        )
        self.final_logit_softcapping = (
            float(final_logit_softcapping)
            if (final_logit_softcapping is not None and float(final_logit_softcapping) > 0.0)
            else None
        )

    @property
    def weight(self) -> Optional[torch.Tensor]:
        w = getattr(self.base_head, "weight", None)
        return w if isinstance(w, torch.Tensor) else None

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        logits = self.base_head(hidden_states)
        if self.output_multiplier is not None:
            logits = logits * self.output_multiplier
        if self.final_logit_softcapping is not None:
            cap = self.final_logit_softcapping
            logits = torch.tanh(logits / cap) * cap
        return logits


def _extract_logit_postprocess_params(model: nn.Module) -> Tuple[Optional[float], Optional[float]]:
    """Discover ``(output_multiplier, final_logit_softcapping)`` from ``model`` or ``model.config``."""
    cfg = getattr(model, "config", None)
    tcfg = getattr(cfg, "text_config", None) if cfg is not None else None

    out_mult: Optional[float] = None
    softcap: Optional[float] = None
    for obj in (cfg, tcfg, model):
        if obj is None:
            continue
        if out_mult is None:
            val = getattr(obj, "output_multiplier", None)
            if isinstance(val, (int, float)):
                out_mult = float(val)
        if softcap is None:
            val = getattr(obj, "final_logit_softcapping", None)
            if isinstance(val, (int, float)):
                softcap = float(val)
    return out_mult, softcap


def _resolve_backbone_and_head(model: nn.Module) -> Tuple[Optional[nn.Module], Optional[nn.Module]]:
    """Return ``(backbone, lm_head)`` if hidden states can be extracted without running ``lm_head``.

    Automatically wraps ``lm_head`` when the model applies post-head ``output_multiplier``
    or ``final_logit_softcapping`` (e.g. MuseGlimmer, Gemma-2/3) so chunked student logits
    stay on the exact same temperature and softcapping scale as ``model(input_ids=...)``.
    """
    lm_head = _find_lm_head_module(model)
    if lm_head is None:
        return None, None
    backbone: Optional[nn.Module] = None
    cand = getattr(model, "model", None)
    if isinstance(cand, nn.Module) and cand is not model:
        backbone = cand
    elif hasattr(model, "get_decoder") and callable(model.get_decoder):
        try:
            dec = model.get_decoder()
            if isinstance(dec, nn.Module) and dec is not model:
                backbone = dec
        except Exception:
            backbone = None
    elif isinstance(getattr(model, "transformer", None), nn.Module):
        backbone = getattr(model, "transformer")
    if backbone is None:
        return None, None

    out_mult, softcap = _extract_logit_postprocess_params(model)
    if (out_mult is not None and out_mult != 1.0) or (softcap is not None and softcap > 0.0):
        lm_head = _LogitPostprocessHead(
            lm_head,
            output_multiplier=out_mult,
            final_logit_softcapping=softcap,
        )
    return backbone, lm_head


def _extract_hidden_states(out: Any) -> torch.Tensor:
    if hasattr(out, "last_hidden_state") and out.last_hidden_state is not None:
        return out.last_hidden_state
    if isinstance(out, (tuple, list)) and len(out) > 0 and isinstance(out[0], torch.Tensor):
        return out[0]
    if isinstance(out, torch.Tensor):
        return out
    raise TypeError(f"Cannot extract hidden states from backbone output of type {type(out).__name__}")


def _extract_logits(out: Any) -> torch.Tensor:
    return out.logits if hasattr(out, "logits") else out


def _forward_doc_kl_loss(
    model: nn.Module,
    record: Mapping[str, Any],
    device: torch.device,
    *,
    chunk_size: int,
    include_tail_kl: bool,
) -> torch.Tensor:
    ids = record["ids"].to(device=device)
    attn_mask = torch.ones_like(ids)
    backbone, lm_head = _resolve_backbone_and_head(model)

    if backbone is not None and lm_head is not None:
        try:
            out = backbone(input_ids=ids, attention_mask=attn_mask, use_cache=False)
        except TypeError:
            out = backbone(input_ids=ids)
        hidden = _extract_hidden_states(out)[:, :-1, :]
        head_mod = lm_head
    else:
        try:
            out = model(input_ids=ids, attention_mask=attn_mask, use_cache=False)
        except TypeError:
            out = model(input_ids=ids)
        hidden = _extract_logits(out)[:, :-1, :]
        head_mod = nn.Identity()

    if "topk_indices" in record and "topk_logprobs" in record:
        return sequence_chunked_topk_kl_loss(
            hidden,
            head_mod,
            record["topk_indices"],
            record["topk_logprobs"],
            record.get("tail_prob"),
            chunk_size=chunk_size,
            include_tail_kl=include_tail_kl,
        )
    if "logprobs" in record:
        return _sequence_chunked_full_kl_loss(
            hidden,
            head_mod,
            record["logprobs"],
            chunk_size=chunk_size,
        )
    raise ValueError(
        f"Teacher record {record.get('id')!r} has neither topk_indices/topk_logprobs nor logprobs"
    )


def _unpack_documents(teacher: Any) -> List[Dict[str, Any]]:
    if isinstance(teacher, Mapping) and "documents" in teacher:
        return list(teacher["documents"])
    return list(teacher)


def _evaluate_topk_validation_sum64(
    model: nn.Module,
    documents: Sequence[Mapping[str, Any]],
    *,
    device: torch.device,
    include_tail_kl: bool = True,
    chunk_size: int = 128,
) -> Dict[str, Any]:
    """Ordered FP64 ``sum64`` / ``sum64_rows`` validation fallback for Top-k-only val caches.

    Evaluates ``lm_head`` in token chunks and upcasts to FP64 on CPU to avoid
    materializing ``[T, V]`` FP64 logits in GPU VRAM or host RAM.
    """
    total_tokens = 0
    kld_parts: List[float] = []
    top1_hits = 0
    backbone, lm_head = _resolve_backbone_and_head(model)
    head_weight = getattr(lm_head, "weight", None) if lm_head is not None else None

    for rec in documents:
        ids = rec["ids"].to(device=device)
        idx_all = rec["topk_indices"].to(dtype=torch.long, device="cpu")
        t_lp_all = rec["topk_logprobs"].to(dtype=torch.float64, device="cpu")
        tp_all = (
            rec["tail_prob"].to(dtype=torch.float64, device="cpu")
            if (include_tail_kl and "tail_prob" in rec and rec["tail_prob"] is not None)
            else None
        )
        T = int(idx_all.shape[0])
        doc_kl_chunks: List[torch.Tensor] = []

        with torch.inference_mode():
            if backbone is not None and lm_head is not None:
                try:
                    out = backbone(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False)
                except TypeError:
                    out = backbone(input_ids=ids)
                hidden_2d = _extract_hidden_states(out)[:, :-1, :].reshape(T, -1)
                del out
                for start in range(0, T, chunk_size):
                    stop = min(start + chunk_size, T)
                    h_c = hidden_2d[start:stop]
                    if isinstance(head_weight, torch.Tensor) and head_weight.is_floating_point():
                        h_c = h_c.to(device=head_weight.device, dtype=head_weight.dtype)
                    logits_c = lm_head(h_c).detach().cpu().to(dtype=torch.float64)
                    idx_c = idx_all[start:stop]
                    t_lp_c = t_lp_all[start:stop]
                    max_z = logits_c.max(dim=-1, keepdim=True).values
                    log_z = max_z.squeeze(-1) + torch.log(sum64_rows(torch.exp(logits_c - max_z)))
                    s_topk_lp = logits_c.gather(-1, idx_c) - log_z.unsqueeze(-1)
                    kl_c = sum64_rows(torch.exp(t_lp_c) * (t_lp_c - s_topk_lp))
                    if tp_all is not None:
                        tp_c = tp_all[start:stop]
                        s_tail = (1.0 - sum64_rows(torch.exp(s_topk_lp))).clamp_min(1e-7)
                        tail_kl = tp_c * (torch.log(tp_c.clamp_min(1e-7)) - torch.log(s_tail))
                        kl_c = kl_c + torch.where(tp_c > 0.0, tail_kl, torch.zeros_like(tail_kl))
                    doc_kl_chunks.append(kl_c)
                    top1_hits += int((idx_c[:, 0] == logits_c.argmax(dim=-1)).to(torch.int64).sum().item())
                del hidden_2d
            else:
                try:
                    out = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False)
                except TypeError:
                    out = model(input_ids=ids)
                logits_cpu = _extract_logits(out)[:, :-1, :].detach().cpu().squeeze(0)
                del out
                for start in range(0, T, chunk_size):
                    stop = min(start + chunk_size, T)
                    logits_c = logits_cpu[start:stop].to(dtype=torch.float64)
                    idx_c = idx_all[start:stop]
                    t_lp_c = t_lp_all[start:stop]
                    max_z = logits_c.max(dim=-1, keepdim=True).values
                    log_z = max_z.squeeze(-1) + torch.log(sum64_rows(torch.exp(logits_c - max_z)))
                    s_topk_lp = logits_c.gather(-1, idx_c) - log_z.unsqueeze(-1)
                    kl_c = sum64_rows(torch.exp(t_lp_c) * (t_lp_c - s_topk_lp))
                    if tp_all is not None:
                        tp_c = tp_all[start:stop]
                        s_tail = (1.0 - sum64_rows(torch.exp(s_topk_lp))).clamp_min(1e-7)
                        tail_kl = tp_c * (torch.log(tp_c.clamp_min(1e-7)) - torch.log(s_tail))
                        kl_c = kl_c + torch.where(tp_c > 0.0, tail_kl, torch.zeros_like(tail_kl))
                    doc_kl_chunks.append(kl_c)
                    top1_hits += int((idx_c[:, 0] == logits_c.argmax(dim=-1)).to(torch.int64).sum().item())
                del logits_cpu

        if doc_kl_chunks:
            kld_parts.append(sum64(torch.cat(doc_kl_chunks, dim=0)))
        total_tokens += T
        if device.type == "cuda":
            torch.cuda.empty_cache()

    total_kld = sum64(torch.tensor(kld_parts, dtype=torch.float64)) if kld_parts else 0.0
    return {
        "tokens": total_tokens,
        "all": {
            "tokens": total_tokens,
            "mean_kld_teacher_student": (total_kld / total_tokens) if total_tokens > 0 else float("nan"),
            "top1": (top1_hits / total_tokens) if total_tokens > 0 else float("nan"),
        },
    }


def _evaluate_validation(
    model: nn.Module,
    val_docs: Sequence[Dict[str, Any]],
    *,
    device: torch.device,
    include_tail_kl: bool,
) -> Dict[str, Any]:
    if not val_docs:
        return {}
    was_training = model.training
    model.eval()
    try:
        if "logprobs" in val_docs[0]:
            return evaluate_model(model, val_docs, device=device)
        return _evaluate_topk_validation_sum64(
            model, val_docs, device=device, include_tail_kl=include_tail_kl
        )
    finally:
        if was_training:
            model.train()


def _snapshot_srd_buffers(model: nn.Module) -> Dict[str, Dict[str, torch.Tensor]]:
    """Capture CPU clones of all continuous buffers on every ``SRDLinear``."""
    snap: Dict[str, Dict[str, torch.Tensor]] = {}
    for name, mod in model.named_modules():
        if not isinstance(mod, SRDLinear):
            continue
        entry: Dict[str, torch.Tensor] = {
            "scales": mod.scales.detach().cpu().clone(),
        }
        if mod.heterogeneous_bands:
            for idx in range(int(mod._srd_band_count)):
                key = f"band_scales_{idx}"
                entry[key] = getattr(mod, key).detach().cpu().clone()
        if mod.dense_scales is not None:
            entry["dense_scales"] = mod.dense_scales.detach().cpu().clone()
        if mod.su is not None:
            entry["su"] = mod.su.detach().cpu().clone()
        if mod.sv is not None:
            entry["sv"] = mod.sv.detach().cpu().clone()
        snap[name] = entry
    return snap


@torch.no_grad()
def _restore_srd_buffers(model: nn.Module, snap: Mapping[str, Mapping[str, torch.Tensor]]) -> None:
    for name, mod in model.named_modules():
        if not isinstance(mod, SRDLinear) or name not in snap:
            continue
        for buf_name, saved_t in snap[name].items():
            buf = getattr(mod, buf_name, None)
            if isinstance(buf, torch.Tensor):
                buf.copy_(saved_t.to(device=buf.device, dtype=buf.dtype))
        mod.invalidate_wmma_cache()


def _snapshot_extra_tunable_params(
    model: nn.Module,
    *,
    tune_norms: bool,
    tune_lm_head: bool,
) -> Dict[str, torch.Tensor]:
    """Capture CPU clones of any non-SRD parameters that may be unfrozen during QAD."""
    snap: Dict[str, torch.Tensor] = {}
    if not tune_norms and not tune_lm_head:
        return snap
    param_to_name = {id(p): name for name, p in model.named_parameters()}
    if tune_norms:
        for _, mod in model.named_modules():
            if _is_norm_module(mod):
                for attr in ("weight", "bias"):
                    p = getattr(mod, attr, None)
                    if isinstance(p, nn.Parameter) and id(p) in param_to_name:
                        snap[param_to_name[id(p)]] = p.detach().cpu().clone()
    if tune_lm_head:
        lm_head = _find_lm_head_module(model)
        if lm_head is not None and not isinstance(lm_head, SRDLinear):
            for p in lm_head.parameters():
                if id(p) in param_to_name:
                    snap[param_to_name[id(p)]] = p.detach().cpu().clone()
    return snap


@torch.no_grad()
def _restore_extra_tunable_params(model: nn.Module, snap: Mapping[str, torch.Tensor]) -> None:
    if not snap:
        return
    named = dict(model.named_parameters())
    for name, saved_t in snap.items():
        p = named.get(name)
        if p is not None:
            p.data.copy_(saved_t.to(device=p.device, dtype=p.dtype))


def _lr_multiplier(step_idx: int, total_steps: int, warmup_steps: int, min_lr_ratio: float) -> float:
    """Linear warmup followed by cosine decay down to ``min_lr_ratio``."""
    total_steps = max(int(total_steps), 1)
    warmup_steps = max(0, min(int(warmup_steps), total_steps))
    if warmup_steps > 0 and step_idx < warmup_steps:
        return float(step_idx + 1) / float(warmup_steps)
    denom = max(total_steps - warmup_steps, 1)
    progress = min(max(float(step_idx - warmup_steps) / float(denom), 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return float(min_lr_ratio) + (1.0 - float(min_lr_ratio)) * cosine


def _strip_eval_internals(eval_summary: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not eval_summary:
        return None
    out: Dict[str, Any] = {}
    if "tokens" in eval_summary:
        out["tokens"] = int(eval_summary["tokens"])
    for sec in ("all", "tail"):
        if sec in eval_summary and isinstance(eval_summary[sec], Mapping):
            out[sec] = {
                k: v for k, v in eval_summary[sec].items() if not str(k).startswith("_")
            }
    return out


def run_qad_distillation(
    model: nn.Module,
    teacher_train: Any,
    cfg: Optional[QADConfig] = None,
    *,
    teacher_val: Optional[Any] = None,
    device: Optional[torch.device | str] = None,
    lib: Optional[ctypes.CDLL] = None,
    progress: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Run Phase 1 fixed-code continuous-parameter QAD on an SRD model.

    Steps:
        1. Measure baseline validation metrics via ``evaluate_model`` (``sum64``).
        2. Snapshot original ``SRDLinear`` buffers and any tunable norm/head params.
        3. Wrap ``SRDLinear`` modules with :class:`TunableSRDLinear`, enable
           gradient checkpointing (when available), and enforce ``use_cache=False``.
        4. Optimize with AdamW + linear warmup + cosine annealing using
           :func:`sequence_chunked_topk_kl_loss`, tracking best validation state.
        5. Restore best state, round and commit back to ``SRDLinear``
           (calling ``invalidate_wmma_cache()``).
        6. Re-evaluate the rounded ``SRDLinear`` model via ``evaluate_model``.
           When ``cfg.strict_non_degradation`` is ``True``, roll back to the
           exact pre-QAD snapshot if rounded KLD fails to improve over baseline.
    """
    cfg = cfg if cfg is not None else QADConfig()
    progress = progress or (lambda _msg: None)

    train_docs = _unpack_documents(teacher_train)
    if not train_docs:
        raise ValueError("teacher_train contains no documents")
    val_docs = _unpack_documents(teacher_val) if teacher_val is not None else []

    if device is None:
        default_dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        try:
            first_p = next(model.parameters())
            if first_p.device.type != "meta":
                default_dev = first_p.device
        except StopIteration:
            pass
        run_device = input_device(model, default_dev)
    else:
        run_device = torch.device(device)

    # 1. Baseline validation before wrapping (on original SRDLinear modules).
    baseline_eval: Optional[Dict[str, Any]] = None
    baseline_kld: Optional[float] = None
    if val_docs:
        baseline_eval = _evaluate_validation(
            model, val_docs, device=run_device, include_tail_kl=cfg.include_tail_kl
        )
        baseline_kld = float(baseline_eval["all"]["mean_kld_teacher_student"])
        progress(
            f"[qad] baseline val kld={baseline_kld:.6f} "
            f"top1={float(baseline_eval['all'].get('top1', float('nan'))):.4f}"
        )

    # 2. Exact CPU snapshots for strict rollback.
    orig_srd_snap = _snapshot_srd_buffers(model)
    orig_extra_snap = _snapshot_extra_tunable_params(
        model, tune_norms=cfg.tune_norms, tune_lm_head=cfg.tune_lm_head
    )

    # 3. Wrap model and configure training settings.
    wrapped_records, trainable_params, saved_req_grad = wrap_model_for_qad(
        model,
        tune_rot_scales=cfg.tune_rot_scales,
        tune_norms=cfg.tune_norms,
        tune_lm_head=cfg.tune_lm_head,
        lib=lib,
    )
    num_wrapped = len(wrapped_records)
    num_trainable_scalars = sum(int(p.numel()) for p in trainable_params)

    if not trainable_params:
        unwrap_and_round_qad(model, wrapped_records, saved_req_grad, commit=False)
        return {
            "config": cfg.to_dict(),
            "accepted": False,
            "rolled_back": False,
            "commit_ok": False,
            "num_wrapped_layers": num_wrapped,
            "num_trainable_params": 0,
            "best_step": 0,
            "history": [],
            "baseline_kld": baseline_kld,
            "qad_kld": baseline_kld,
            "rounded_kld": baseline_kld,
            "final_kld": baseline_kld,
            "baseline_eval": _strip_eval_internals(baseline_eval),
            "qad_eval": _strip_eval_internals(baseline_eval),
            "rounded_eval": _strip_eval_internals(baseline_eval),
        }

    was_training = model.training
    model_cfg = getattr(model, "config", None)
    saved_use_cache = getattr(model_cfg, "use_cache", None) if model_cfg is not None else None
    enabled_gc = False
    input_grad_hook_handle = None
    unwrapped = False

    history: List[Dict[str, Any]] = []
    best_val_kld: float = float("inf") if baseline_kld is None else float(baseline_kld)
    best_step: int = 0
    best_state: Optional[List[torch.Tensor]] = None
    best_val_eval: Optional[Dict[str, Any]] = None

    try:
        if model_cfg is not None and saved_use_cache is not None:
            model_cfg.use_cache = False

        if hasattr(model, "gradient_checkpointing_enable") and not getattr(
            model, "is_gradient_checkpointing", False
        ):
            try:
                model.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False}
                )
                enabled_gc = True
            except TypeError:
                try:
                    model.gradient_checkpointing_enable()
                    enabled_gc = True
                except Exception:
                    enabled_gc = False
            except Exception:
                enabled_gc = False

            if enabled_gc and hasattr(model, "get_input_embeddings"):
                try:
                    in_emb = model.get_input_embeddings()
                    if isinstance(in_emb, nn.Module):
                        def _make_grads_require(_module, _inp, output):
                            if isinstance(output, torch.Tensor) and output.is_floating_point():
                                output.requires_grad_(True)
                            return output

                        input_grad_hook_handle = in_emb.register_forward_hook(_make_grads_require)
                except Exception:
                    input_grad_hook_handle = None

        model.train()
        opt = torch.optim.AdamW(
            trainable_params,
            lr=float(cfg.lr),
            weight_decay=float(cfg.weight_decay),
        )
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt,
            lr_lambda=lambda s: _lr_multiplier(s, cfg.steps, cfg.warmup_steps, cfg.min_lr_ratio),
        )

        rng = random.Random(int(cfg.seed))
        doc_order: List[int] = []
        order_cursor = 0

        def _next_doc() -> Dict[str, Any]:
            nonlocal doc_order, order_cursor
            if order_cursor >= len(doc_order):
                doc_order = list(range(len(train_docs)))
                rng.shuffle(doc_order)
                order_cursor = 0
            idx = doc_order[order_cursor]
            order_cursor += 1
            return train_docs[idx]

        grad_accum = max(int(cfg.grad_accum_steps), 1)

        for step in range(1, int(cfg.steps) + 1):
            opt.zero_grad(set_to_none=True)
            step_loss_val = 0.0
            valid_micro = 0
            for _ in range(grad_accum):
                doc = _next_doc()
                loss = _forward_doc_kl_loss(
                    model,
                    doc,
                    run_device,
                    chunk_size=cfg.chunk_size,
                    include_tail_kl=cfg.include_tail_kl,
                )
                if not bool(torch.isfinite(loss)):
                    del loss
                    continue
                (loss / float(grad_accum)).backward()
                step_loss_val += float(loss.detach().item())
                del loss
                valid_micro += 1

            if valid_micro > 0:
                if float(cfg.grad_clip) > 0.0:
                    torch.nn.utils.clip_grad_norm_(trainable_params, float(cfg.grad_clip))
                opt.step()
                for rec in wrapped_records:
                    rec.wrapper.clamp_parameters_()
            sched.step()

            mean_step_loss = (step_loss_val / valid_micro) if valid_micro > 0 else float("nan")
            cur_lr = float(opt.param_groups[0]["lr"])
            entry: Dict[str, Any] = {
                "step": step,
                "train_kl": mean_step_loss,
                "lr": cur_lr,
            }

            should_eval = (
                bool(val_docs)
                and int(cfg.eval_every) > 0
                and (step % int(cfg.eval_every) == 0 or step == int(cfg.steps))
            )
            if should_eval:
                val_eval = _evaluate_validation(
                    model, val_docs, device=run_device, include_tail_kl=cfg.include_tail_kl
                )
                val_kld = float(val_eval["all"]["mean_kld_teacher_student"])
                entry["val_kld"] = val_kld
                entry["val_top1"] = float(val_eval["all"].get("top1", float("nan")))
                if math.isfinite(val_kld) and val_kld < best_val_kld:
                    best_val_kld = val_kld
                    best_step = step
                    best_val_eval = val_eval
                    best_state = [p.detach().cpu().clone() for p in trainable_params]
                progress(
                    f"[qad] step {step}/{cfg.steps} train_kl={mean_step_loss:.6f} "
                    f"val_kld={val_kld:.6f} best_kld={best_val_kld:.6f} lr={cur_lr:.3e}"
                )
            elif step == 1 or step == int(cfg.steps) or (step % 25 == 0):
                progress(
                    f"[qad] step {step}/{cfg.steps} train_kl={mean_step_loss:.6f} lr={cur_lr:.3e}"
                )

            history.append(entry)

        # Restore best continuous state (if validation improved during training).
        if best_state is not None:
            with torch.no_grad():
                for p, saved_p in zip(trainable_params, best_state):
                    p.data.copy_(saved_p.to(device=p.device, dtype=p.dtype))
            qad_eval = best_val_eval
        elif val_docs:
            qad_eval = _evaluate_validation(
                model, val_docs, device=run_device, include_tail_kl=cfg.include_tail_kl
            )
        else:
            qad_eval = None

        qad_kld = (
            float(qad_eval["all"]["mean_kld_teacher_student"])
            if qad_eval is not None and "all" in qad_eval
            else None
        )

        # 5. Unwrap and commit rounded scales back to SRDLinear.
        commit_ok = unwrap_and_round_qad(model, wrapped_records, saved_req_grad, commit=True)
        unwrapped = True

    finally:
        if input_grad_hook_handle is not None:
            input_grad_hook_handle.remove()
        if enabled_gc and hasattr(model, "gradient_checkpointing_disable"):
            try:
                model.gradient_checkpointing_disable()
            except Exception:
                pass
        if model_cfg is not None and saved_use_cache is not None:
            model_cfg.use_cache = saved_use_cache
        if not unwrapped:
            unwrap_and_round_qad(model, wrapped_records, saved_req_grad, commit=False)
        # Release wrapper decoded INT8 q_i8 buffers and optimizer states before post-round eval.
        wrapped_records.clear()
        trainable_params.clear()
        best_state = None
        if "opt" in locals():
            del opt
        if "sched" in locals():
            del sched
        gc.collect()
        if run_device.type == "cuda":
            torch.cuda.empty_cache()
        model.train(was_training)

    # 6. Re-evaluate rounded SRDLinear model and enforce strict non-degradation guard.
    rounded_eval: Optional[Dict[str, Any]] = None
    rounded_kld: Optional[float] = None
    if val_docs:
        rounded_eval = _evaluate_validation(
            model, val_docs, device=run_device, include_tail_kl=cfg.include_tail_kl
        )
        rounded_kld = float(rounded_eval["all"]["mean_kld_teacher_student"])
        progress(
            f"[qad] post-round val kld={rounded_kld:.6f} "
            f"(baseline={baseline_kld:.6f})"
        )

    accepted = bool(commit_ok)
    if val_docs and cfg.strict_non_degradation:
        if (
            not commit_ok
            or rounded_kld is None
            or baseline_kld is None
            or not math.isfinite(rounded_kld)
            or rounded_kld >= baseline_kld
        ):
            accepted = False

    rolled_back = False
    if not accepted:
        _restore_srd_buffers(model, orig_srd_snap)
        _restore_extra_tunable_params(model, orig_extra_snap)
        rolled_back = True
        progress("[qad] strict non-degradation guard triggered: rolled back to pre-QAD checkpoint")

    final_kld = baseline_kld if rolled_back else rounded_kld
    return {
        "config": cfg.to_dict(),
        "accepted": accepted,
        "rolled_back": rolled_back,
        "commit_ok": bool(commit_ok),
        "num_wrapped_layers": num_wrapped,
        "num_trainable_params": num_trainable_scalars,
        "best_step": best_step,
        "history": history,
        "baseline_kld": baseline_kld,
        "qad_kld": qad_kld,
        "rounded_kld": rounded_kld,
        "final_kld": final_kld,
        "baseline_eval": _strip_eval_internals(baseline_eval),
        "qad_eval": _strip_eval_internals(qad_eval),
        "rounded_eval": _strip_eval_internals(rounded_eval),
    }
