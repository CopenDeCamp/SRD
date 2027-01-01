"""Safetensors checkpoint export and reload for SRD models (Dense & MoE)."""
from __future__ import annotations

import gc
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from safetensors.torch import load_file, save_file

from .codec import CODEBOOK_SIZE, pack_biased_tp_u32
from .config import SRDConfig
from .module import SRDExperts, SRDLinear, SRDStackedLinear
from .scaling import QuantizedSRDWeight

__all__ = [
    "ENGRAM_FILENAME",
    "MTP_FILENAME",
    "SRD_FORMAT_VERSION",
    "SRDT_V3_FORMAT_VERSION",
    "VISION_FILENAME",
    "compute_srdt_v3_band_perm",
    "export_srd_safetensors",
    "is_engram_key",
    "is_mtp_key",
    "is_vision_key",
    "load_srd_safetensors",
    "pack_srdt_v3_payload_bytes",
    "srdt_v3_payload_byte_size",
]

SRD_FORMAT_VERSION = "srd_v1"
SRDT_V3_FORMAT_VERSION = "srdt_v3"
ENGRAM_FILENAME = "engram.safetensors"
MTP_FILENAME = "mtp.safetensors"
VISION_FILENAME = "vision.safetensors"
_CODEBOOK_I8_KEY = "srd.tp_i8"
_CODEBOOK_BIASED_KEY = "srd.tp_biased"
_VISION_PATH_SEGMENTS = frozenset(
    {"visual", "vision_tower", "vision_model", "multi_modal_projector", "mm_projector"}
)


def is_engram_key(key: str) -> bool:
    """Return ``True`` for PLE N-gram (Engram) lookup table and companion index keys."""
    if ".ngram_embedding." in key or key.endswith(".ngram_embedding.weight"):
        return True
    if ".ple_embedding." in key and (
        key.endswith(".layer_multipliers")
        or key.endswith(".ngram_heads_offsets")
        or key.endswith(".ngram_heads_vocab_sizes")
    ):
        return True
    return False


def is_mtp_key(key: str) -> bool:
    """Return ``True`` for Multi-Token Prediction (MTP) parameter and buffer keys."""
    return key == "mtp" or key.startswith("mtp.") or ".mtp." in key


def is_vision_key(key: str) -> bool:
    """Return ``True`` for VLM vision encoder / multimodal projector keys."""
    return any(part in _VISION_PATH_SEGMENTS for part in key.split("."))


def _is_engram_table_weight_key(key: str) -> bool:
    return ".ngram_embedding." in key or key.endswith(".ngram_embedding.weight")


def _set_submodule(root: nn.Module, dotted_name: str, new_module: nn.Module) -> None:
    parts = dotted_name.split(".")
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], new_module)


def _get_submodule(root: nn.Module, dotted_name: str) -> nn.Module:
    cur = root
    for part in dotted_name.split("."):
        cur = getattr(cur, part)
    return cur


def _pack_stacked_linear_module(
    prefix: str,
    mod: SRDStackedLinear,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    tensors: Dict[str, torch.Tensor] = {}
    if mod.srd_rows > 0:
        tensors[f"{prefix}.weight_payload"] = mod.weight_payload.detach().cpu().contiguous()
        if mod.scales.numel() > 0:
            tensors[f"{prefix}.scales"] = mod.scales.detach().cpu().contiguous()
    if mod.s_in is not None:
        tensors[f"{prefix}.s_in"] = mod.s_in.detach().cpu().contiguous()
    if mod.su is not None:
        tensors[f"{prefix}.su"] = mod.su.detach().cpu().contiguous()
    if mod.sv is not None:
        tensors[f"{prefix}.sv"] = mod.sv.detach().cpu().contiguous()
    if mod.dense_q_i8 is not None and mod.dense_scales is not None:
        tensors[f"{prefix}.dense_q_i8"] = mod.dense_q_i8.detach().cpu().contiguous()
        tensors[f"{prefix}.dense_scales"] = mod.dense_scales.detach().cpu().contiguous()
    if mod.inv_row_perm is not None:
        tensors[f"{prefix}.inv_row_perm"] = mod.inv_row_perm.detach().cpu().contiguous()
    if mod.heterogeneous_bands:
        for idx in range(mod._srd_band_count):
            tensors[f"{prefix}.band_scales_{idx}"] = (
                getattr(mod, f"band_scales_{idx}").detach().cpu().contiguous()
            )

    scale_dtype = "fp16" if mod.scales.dtype == torch.float16 else "fp32"
    if mod.heterogeneous_bands and mod._srd_band_count > 0:
        scale_dtype = "fp16" if getattr(mod, "band_scales_0").dtype == torch.float16 else "fp32"
    elif mod.dense_scales is not None and mod.scales.numel() == 0:
        scale_dtype = "fp16" if mod.dense_scales.dtype == torch.float16 else "fp32"

    rot_scale_dtype = scale_dtype
    if mod.su is not None:
        rot_scale_dtype = "fp16" if mod.su.dtype == torch.float16 else "fp32"
    elif mod.sv is not None:
        rot_scale_dtype = "fp16" if mod.sv.dtype == torch.float16 else "fp32"

    meta: Dict[str, Any] = {
        "num_experts": int(mod.num_experts),
        "in_features": int(mod.in_features),
        "out_features": int(mod.out_features),
        "dmode": int(mod.dmode),
        "scale_mode": str(mod.scale_mode),
        "scale_dtype": scale_dtype,
        "rot_scale_dtype": rot_scale_dtype,
        "group_size": int(mod.group_size),
        "has_s_in": mod.s_in is not None,
        "had_k": int(mod.had_k),
        "had_n": int(mod.had_n),
        "has_su": mod.su is not None,
        "has_sv": mod.sv is not None,
        "dense_rows": int(mod.dense_rows),
        "has_inv_row_perm": mod.inv_row_perm is not None,
        "band_meta": mod.band_meta,
        "band_align": mod.band_align,
        "heterogeneous_bands": bool(mod.heterogeneous_bands),
        "effective_bpw": float(mod.effective_bpw()),
    }
    return tensors, meta


def _load_stacked_linear_module(
    prefix: str,
    meta: Mapping[str, Any],
    tensors: Mapping[str, torch.Tensor],
    tp_biased: torch.Tensor,
    consumed_keys: set[str],
) -> SRDStackedLinear:
    het_bands = bool(meta.get("heterogeneous_bands", False))
    scale_dtype = str(meta.get("scale_dtype", "fp16"))
    rot_scale_dtype = meta.get("rot_scale_dtype", None)
    if rot_scale_dtype is None:
        su_k = f"{prefix}.su"
        sv_k = f"{prefix}.sv"
        if su_k in tensors:
            rot_scale_dtype = "fp16" if tensors[su_k].dtype == torch.float16 else "fp32"
        elif sv_k in tensors:
            rot_scale_dtype = "fp16" if tensors[sv_k].dtype == torch.float16 else "fp32"
        else:
            rot_scale_dtype = scale_dtype

    mod = SRDStackedLinear(
        num_experts=int(meta["num_experts"]),
        in_features=int(meta["in_features"]),
        out_features=int(meta["out_features"]),
        dmode=int(meta["dmode"]),
        scale_mode=str(meta["scale_mode"]),
        scale_dtype=scale_dtype,
        rot_scale_dtype=str(rot_scale_dtype),
        group_size=int(meta.get("group_size", 128)),
        use_s_in=bool(meta.get("has_s_in", False)),
        had_k=int(meta.get("had_k", 1)),
        had_n=int(meta.get("had_n", 1)),
        has_su=bool(meta.get("has_su", False)),
        has_sv=bool(meta.get("has_sv", False)),
        dense_rows=int(meta.get("dense_rows", 0)),
        has_inv_row_perm=bool(meta.get("has_inv_row_perm", False)),
        band_meta=meta.get("band_meta", None),
        band_align=meta.get("band_align", None),
        heterogeneous_bands=het_bands,
    )
    pay_k = f"{prefix}.weight_payload"
    scl_k = f"{prefix}.scales"
    if mod.srd_rows > 0:
        mod.weight_payload.copy_(tensors[pay_k])
    mod.tp_biased.copy_(tp_biased)
    if not het_bands and mod.srd_rows > 0:
        mod.scales.copy_(tensors[scl_k])
    consumed_keys.update((pay_k, scl_k))

    if meta.get("has_s_in", False) and mod.s_in is not None:
        sin_k = f"{prefix}.s_in"
        mod.s_in.copy_(tensors[sin_k])
        consumed_keys.add(sin_k)
    if meta.get("has_su", False) and mod.su is not None:
        su_k = f"{prefix}.su"
        mod.su.copy_(tensors[su_k])
        consumed_keys.add(su_k)
    if meta.get("has_sv", False) and mod.sv is not None:
        sv_k = f"{prefix}.sv"
        mod.sv.copy_(tensors[sv_k])
        consumed_keys.add(sv_k)
    if int(meta.get("dense_rows", 0)) > 0 and mod.dense_q_i8 is not None and mod.dense_scales is not None:
        dq_k = f"{prefix}.dense_q_i8"
        ds_k = f"{prefix}.dense_scales"
        mod.dense_q_i8.copy_(tensors[dq_k])
        mod.dense_scales.copy_(tensors[ds_k])
        consumed_keys.update((dq_k, ds_k))
    if meta.get("has_inv_row_perm", False) and mod.inv_row_perm is not None:
        perm_k = f"{prefix}.inv_row_perm"
        mod.inv_row_perm.copy_(tensors[perm_k])
        consumed_keys.add(perm_k)
    if het_bands:
        for idx in range(mod._srd_band_count):
            bs_k = f"{prefix}.band_scales_{idx}"
            getattr(mod, f"band_scales_{idx}").copy_(tensors[bs_k])
            consumed_keys.add(bs_k)
    return mod


def _assign_state_tensor(model: nn.Module, key: str, tensor: torch.Tensor, target_device: torch.device) -> bool:
    """Copy or assign ``tensor`` into ``model`` at ``key``, supporting ``meta`` tensors."""
    if "." in key:
        parent_name, attr = key.rsplit(".", 1)
        try:
            parent = _get_submodule(model, parent_name)
        except AttributeError:
            return False
    else:
        parent = model
        attr = key

    if attr in parent._parameters:
        cur = parent._parameters[attr]
        if cur is None:
            return False
        if cur.is_meta:
            parent._parameters[attr] = nn.Parameter(
                tensor.to(device=target_device, dtype=cur.dtype).contiguous(),
                requires_grad=cur.requires_grad,
            )
        else:
            cur.data.copy_(tensor.to(device=cur.device, dtype=cur.dtype))
        return True

    if attr in parent._buffers:
        cur_b = parent._buffers[attr]
        if cur_b is None:
            return False
        if cur_b.is_meta:
            parent._buffers[attr] = tensor.to(device=target_device, dtype=cur_b.dtype).contiguous()
        else:
            cur_b.data.copy_(tensor.to(device=cur_b.device, dtype=cur_b.dtype))
        return True

    return False


def export_srd_safetensors(
    model: nn.Module,
    save_dir: str | Path,
    *,
    tp_i8: Optional[np.ndarray] = None,
    cfg: Optional[SRDConfig] = None,
    quantized_layers: Optional[Mapping[str, QuantizedSRDWeight]] = None,
    layer_stats: Optional[Mapping[str, Dict[str, Any]]] = None,
    separate_engram: bool = True,
    separate_mtp: bool = True,
    separate_vision: bool = True,
) -> Path:
    """Export an SRD-quantized model to ``srd_model.safetensors`` + ``srd_config.json``.

    Supports both ``SRDLinear`` (2D dense) and ``SRDExperts`` (3D split MoE).
    When ``separate_engram`` / ``separate_mtp`` / ``separate_vision`` are enabled
    and matching unquantized tensors are present, they are written to standalone
    ``engram.safetensors`` / ``mtp.safetensors`` / ``vision.safetensors`` files in
    ``save_dir`` instead of being bundled inside ``srd_model.safetensors``.
    """
    out_dir = Path(save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tensors: Dict[str, torch.Tensor] = {}
    engram_tensors: Dict[str, torch.Tensor] = {}
    mtp_tensors: Dict[str, torch.Tensor] = {}
    vision_tensors: Dict[str, torch.Tensor] = {}
    layer_meta: Dict[str, Dict[str, Any]] = {}
    experts_meta: Dict[str, Dict[str, Any]] = {}
    quantized_prefixes: set[str] = set()
    tp_biased_shared: Optional[torch.Tensor] = None

    # 1. Collect packed SRDLinear and SRDExperts modules already present in the model.
    for name, mod in model.named_modules():
        if isinstance(mod, SRDExperts):
            quantized_prefixes.add(name)
            quantized_prefixes.add(f"{name}.gate_proj")
            quantized_prefixes.add(f"{name}.up_proj")
            quantized_prefixes.add(f"{name}.down_proj")
            g_t, g_m = _pack_stacked_linear_module(f"{name}.gate_proj", mod.gate_proj)
            u_t, u_m = _pack_stacked_linear_module(f"{name}.up_proj", mod.up_proj)
            d_t, d_m = _pack_stacked_linear_module(f"{name}.down_proj", mod.down_proj)
            tensors.update(g_t)
            tensors.update(u_t)
            tensors.update(d_t)
            if tp_biased_shared is None:
                tp_biased_shared = mod.gate_proj.tp_biased.detach().cpu().contiguous()
            e_meta: Dict[str, Any] = {
                "num_experts": int(mod.num_experts),
                "hidden_dim": int(mod.hidden_dim),
                "intermediate_dim": int(mod.intermediate_dim),
                "act_name": str(mod.act_name),
                "effective_bpw": float(mod.effective_bpw()),
                "gate_proj": g_m,
                "up_proj": u_m,
                "down_proj": d_m,
            }
            if layer_stats and name in layer_stats:
                e_meta["stats"] = dict(layer_stats[name])
            experts_meta[name] = e_meta
            continue

        if isinstance(mod, SRDLinear):
            quantized_prefixes.add(name)
            if mod.srd_rows > 0:
                tensors[f"{name}.weight_payload"] = mod.weight_payload.detach().cpu().contiguous()
                if mod.scales.numel() > 0:
                    tensors[f"{name}.scales"] = mod.scales.detach().cpu().contiguous()
            if mod.s_in is not None:
                tensors[f"{name}.s_in"] = mod.s_in.detach().cpu().contiguous()
            if mod.su is not None:
                tensors[f"{name}.su"] = mod.su.detach().cpu().contiguous()
            if mod.sv is not None:
                tensors[f"{name}.sv"] = mod.sv.detach().cpu().contiguous()
            if mod.dense_q_i8 is not None and mod.dense_scales is not None:
                tensors[f"{name}.dense_q_i8"] = mod.dense_q_i8.detach().cpu().contiguous()
                tensors[f"{name}.dense_scales"] = mod.dense_scales.detach().cpu().contiguous()
            if mod.inv_row_perm is not None:
                tensors[f"{name}.inv_row_perm"] = mod.inv_row_perm.detach().cpu().contiguous()
            if mod.act_mu is not None:
                tensors[f"{name}.act_mu"] = mod.act_mu.detach().cpu().contiguous()
            if mod.mean_bias is not None:
                tensors[f"{name}.mean_bias"] = mod.mean_bias.detach().cpu().contiguous()
            if mod.heterogeneous_bands:
                for idx in range(mod._srd_band_count):
                    b_s = getattr(mod, f"band_scales_{idx}")
                    tensors[f"{name}.band_scales_{idx}"] = b_s.detach().cpu().contiguous()
            if mod.bias is not None:
                tensors[f"{name}.bias"] = mod.bias.detach().cpu().contiguous()
            if tp_biased_shared is None:
                tp_biased_shared = mod.tp_biased.detach().cpu().contiguous()

            scale_dtype = "fp16" if mod.scales.dtype == torch.float16 else "fp32"
            if mod.heterogeneous_bands and mod._srd_band_count > 0:
                scale_dtype = "fp16" if getattr(mod, "band_scales_0").dtype == torch.float16 else "fp32"
            elif mod.dense_scales is not None and mod.scales.numel() == 0:
                scale_dtype = "fp16" if mod.dense_scales.dtype == torch.float16 else "fp32"

            rot_scale_dtype = scale_dtype
            if mod.su is not None:
                rot_scale_dtype = "fp16" if mod.su.dtype == torch.float16 else "fp32"
            elif mod.sv is not None:
                rot_scale_dtype = "fp16" if mod.sv.dtype == torch.float16 else "fp32"

            meta: Dict[str, Any] = {
                "in_features": mod.in_features,
                "out_features": mod.out_features,
                "dmode": mod.dmode,
                "scale_mode": mod.scale_mode,
                "scale_dtype": scale_dtype,
                "rot_scale_dtype": rot_scale_dtype,
                "group_size": mod.group_size,
                "has_s_in": mod.s_in is not None,
                "has_bias": mod.bias is not None,
                "had_k": mod.had_k,
                "had_n": mod.had_n,
                "has_su": mod.su is not None,
                "has_sv": mod.sv is not None,
                "dense_rows": mod.dense_rows,
                "has_inv_row_perm": mod.inv_row_perm is not None,
                "has_act_mu": mod.act_mu is not None,
                "has_mean_bias": mod.mean_bias is not None,
                "band_meta": mod.band_meta,
                "band_align": mod.band_align,
                "heterogeneous_bands": mod.heterogeneous_bands,
                "effective_bpw": mod.effective_bpw(),
            }
            if layer_stats and name in layer_stats:
                meta.update(layer_stats[name])
            layer_meta[name] = meta

    # 2. Also export any offline-quantized layers provided via quantized_layers.
    if quantized_layers:
        for name, q in quantized_layers.items():
            if name in quantized_prefixes:
                continue
            quantized_prefixes.add(name)
            pay_i32 = torch.from_numpy(np.ascontiguousarray(q.payloads).view(np.int32).copy())
            het_bands = q.band_scales is not None
            scales_t = (
                torch.ones((1,), dtype=torch.float16 if np.asarray(q.band_scales[0]).dtype == np.float16 else torch.float32)
                if het_bands and q.band_scales
                else torch.from_numpy(np.ascontiguousarray(q.scales).copy())
            )
            N = int(q.w_hat.shape[0]) if q.w_hat is not None else int(q.out_features)
            K = int(q.w_hat.shape[1]) if q.w_hat is not None else int(q.in_features)
            dense_rows = int(q.dense_q_i8.shape[0]) if q.dense_q_i8 is not None else 0
            srd_rows = N - dense_rows

            if srd_rows > 0:
                tensors[f"{name}.weight_payload"] = pay_i32
                if scales_t.numel() > 0:
                    tensors[f"{name}.scales"] = scales_t
            if q.s_in is not None:
                tensors[f"{name}.s_in"] = torch.from_numpy(np.ascontiguousarray(q.s_in, dtype=np.float32).copy())
            if q.su is not None:
                tensors[f"{name}.su"] = torch.from_numpy(np.ascontiguousarray(q.su).copy())
            if q.sv is not None:
                tensors[f"{name}.sv"] = torch.from_numpy(np.ascontiguousarray(q.sv).copy())
            if q.dense_q_i8 is not None and q.dense_scales is not None:
                tensors[f"{name}.dense_q_i8"] = torch.from_numpy(np.ascontiguousarray(q.dense_q_i8, dtype=np.int8).copy())
                tensors[f"{name}.dense_scales"] = torch.from_numpy(np.ascontiguousarray(q.dense_scales).copy())
            if q.inv_row_perm is not None:
                tensors[f"{name}.inv_row_perm"] = torch.from_numpy(
                    np.ascontiguousarray(q.inv_row_perm, dtype=np.int64).copy()
                )
            if q.act_mu is not None:
                tensors[f"{name}.act_mu"] = torch.from_numpy(
                    np.ascontiguousarray(q.act_mu, dtype=np.float32).copy()
                )
            if q.mean_bias is not None:
                tensors[f"{name}.mean_bias"] = torch.from_numpy(
                    np.ascontiguousarray(q.mean_bias, dtype=np.float32).copy()
                )
            if het_bands and q.band_scales is not None:
                for idx, bs in enumerate(q.band_scales):
                    tensors[f"{name}.band_scales_{idx}"] = torch.from_numpy(np.ascontiguousarray(bs).copy())

            sub = _get_submodule(model, name)
            has_bias = isinstance(sub, nn.Linear) and sub.bias is not None
            if has_bias:
                tensors[f"{name}.bias"] = sub.bias.detach().cpu().contiguous()

            scale_dtype = "fp16" if scales_t.dtype == torch.float16 else "fp32"
            if q.dense_scales is not None and scales_t.numel() == 0:
                scale_dtype = "fp16" if np.asarray(q.dense_scales).dtype == np.float16 else "fp32"

            rot_scale_dtype = scale_dtype
            if q.su is not None:
                rot_scale_dtype = "fp16" if np.asarray(q.su).dtype == np.float16 else "fp32"
            elif q.sv is not None:
                rot_scale_dtype = "fp16" if np.asarray(q.sv).dtype == np.float16 else "fp32"

            meta = {
                "in_features": K,
                "out_features": N,
                "dmode": q.dmode,
                "scale_mode": q.scale_mode,
                "scale_dtype": scale_dtype,
                "rot_scale_dtype": rot_scale_dtype,
                "group_size": q.group_size,
                "has_s_in": q.s_in is not None,
                "has_bias": has_bias,
                "had_k": q.had_k,
                "had_n": q.had_n,
                "has_su": q.su is not None,
                "has_sv": q.sv is not None,
                "dense_rows": dense_rows,
                "has_inv_row_perm": q.inv_row_perm is not None,
                "has_act_mu": q.act_mu is not None,
                "has_mean_bias": q.mean_bias is not None,
                "band_meta": q.band_meta,
                "band_align": q.band_align,
                "heterogeneous_bands": het_bands,
                "effective_bpw": q.effective_bpw(),
                "mse": float(q.mse),
                "nmse": float(q.nmse),
                "sqnr_db": float(q.sqnr_db),
            }
            if layer_stats and name in layer_stats:
                meta.update(layer_stats[name])
            layer_meta[name] = meta

    # 3. Store shared codebook once (16 KiB) instead of duplicating per layer.
    if tp_i8 is not None:
        tp_arr = np.asarray(tp_i8, dtype=np.int8)
        tensors[_CODEBOOK_I8_KEY] = torch.from_numpy(np.ascontiguousarray(tp_arr).copy())
        tp_biased_u32 = pack_biased_tp_u32(tp_arr)
        tensors[_CODEBOOK_BIASED_KEY] = torch.from_numpy(tp_biased_u32.view(np.int32).copy())
    elif tp_biased_shared is not None:
        tensors[_CODEBOOK_BIASED_KEY] = tp_biased_shared
    else:
        raise ValueError("Cannot export SRD checkpoint without tp_i8 or at least one quantized module")

    # 4. Preserve all non-quantized parameters & buffers from model.state_dict().
    other_keys: List[str] = []
    seen_ptrs: Dict[Tuple[int, Tuple[int, ...], torch.dtype], str] = {}
    for key, val in model.state_dict().items():
        owner = key.rsplit(".", 1)[0] if "." in key else ""
        if owner in quantized_prefixes:
            continue
        if separate_engram and is_engram_key(key):
            engram_tensors[key] = val.detach().cpu().contiguous()
            continue
        if separate_mtp and is_mtp_key(key):
            mtp_tensors[key] = val.detach().cpu().contiguous()
            continue
        if separate_vision and is_vision_key(key):
            vision_tensors[key] = val.detach().cpu().contiguous()
            continue
        t_cpu = val.detach().cpu().contiguous()
        ptr_sig = (int(val.untyped_storage().data_ptr()), tuple(val.shape), val.dtype)
        prev_key = seen_ptrs.get(ptr_sig)
        if prev_key is not None:
            if key == "lm_head.weight" and "embed_tokens.weight" in prev_key:
                continue
            if prev_key == "lm_head.weight" and "embed_tokens.weight" in key:
                tensors.pop(prev_key, None)
                if prev_key in other_keys:
                    other_keys.remove(prev_key)
                seen_ptrs[ptr_sig] = key
            else:
                t_cpu = t_cpu.clone()
        else:
            seen_ptrs[ptr_sig] = key
        tensors[key] = t_cpu
        other_keys.append(key)

    weights_path = out_dir / "srd_model.safetensors"
    save_file(tensors, str(weights_path), metadata={"format": SRD_FORMAT_VERSION})
    tensors.clear()
    seen_ptrs.clear()

    engram_file: Optional[str] = None
    engram_keys: List[str] = []
    if engram_tensors:
        engram_path = out_dir / ENGRAM_FILENAME
        save_file(engram_tensors, str(engram_path), metadata={"format": SRD_FORMAT_VERSION, "kind": "engram"})
        engram_file = ENGRAM_FILENAME
        engram_keys = sorted(engram_tensors.keys())
        engram_tensors.clear()

    mtp_file: Optional[str] = None
    mtp_keys: List[str] = []
    if mtp_tensors:
        mtp_path = out_dir / MTP_FILENAME
        save_file(mtp_tensors, str(mtp_path), metadata={"format": SRD_FORMAT_VERSION, "kind": "mtp"})
        mtp_file = MTP_FILENAME
        mtp_keys = sorted(mtp_tensors.keys())
        mtp_tensors.clear()

    vision_file: Optional[str] = None
    vision_keys: List[str] = []
    if vision_tensors:
        vision_path = out_dir / VISION_FILENAME
        save_file(vision_tensors, str(vision_path), metadata={"format": SRD_FORMAT_VERSION, "kind": "vision"})
        vision_file = VISION_FILENAME
        vision_keys = sorted(vision_tensors.keys())
        vision_tensors.clear()
    gc.collect()

    cfg_payload: Dict[str, Any] = {
        "format_version": SRD_FORMAT_VERSION,
        "codec": cfg.to_dict() if cfg is not None else {},
        "codebook_size": CODEBOOK_SIZE,
        "quantized_layers": layer_meta,
        "other_keys": other_keys,
    }
    if experts_meta:
        cfg_payload["quantized_experts"] = experts_meta
    if engram_file is not None:
        cfg_payload["engram_file"] = engram_file
        cfg_payload["engram_keys"] = engram_keys
    if mtp_file is not None:
        cfg_payload["mtp_file"] = mtp_file
        cfg_payload["mtp_keys"] = mtp_keys
    if vision_file is not None:
        cfg_payload["vision_file"] = vision_file
        cfg_payload["vision_keys"] = vision_keys

    config_path = out_dir / "srd_config.json"
    config_path.write_text(json.dumps(cfg_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return weights_path


def load_srd_safetensors(
    save_dir: str | Path,
    model: Optional[nn.Module] = None,
    *,
    device: str | torch.device = "cpu",
    use_wmma: bool = False,
    load_engram: bool = True,
    engram_device: str | torch.device = "cpu",
    load_mtp: bool = True,
    load_vision: bool = True,
) -> Any:
    """Load an exported SRD checkpoint from ``save_dir``.

    Supports both ``SRDLinear`` (2D dense) and ``SRDExperts`` (3D split MoE),
    optional separate ``engram.safetensors`` (kept on ``engram_device``, default
    CPU for the large lookup table while small index buffers move to ``device``),
    optional separate ``mtp.safetensors`` and ``vision.safetensors``,
    and ``meta``-initialized model skeletons.
    """
    in_dir = Path(save_dir)
    config_path = in_dir / "srd_config.json"
    weights_path = in_dir / "srd_model.safetensors"
    cfg_payload = json.loads(config_path.read_text(encoding="utf-8"))
    if cfg_payload.get("format_version") != SRD_FORMAT_VERSION:
        raise ValueError(f"Unsupported SRD checkpoint version: {cfg_payload.get('format_version')!r}")

    tensors = load_file(str(weights_path), device="cpu")
    tp_biased = tensors[_CODEBOOK_BIASED_KEY].to(dtype=torch.int32).contiguous()
    tp_i8 = tensors[_CODEBOOK_I8_KEY].numpy() if _CODEBOOK_I8_KEY in tensors else None

    target_dev = torch.device(device)
    engram_dev = torch.device(engram_device)
    layers: Dict[str, SRDLinear] = {}
    experts: Dict[str, SRDExperts] = {}
    consumed_keys = {_CODEBOOK_BIASED_KEY}
    if _CODEBOOK_I8_KEY in tensors:
        consumed_keys.add(_CODEBOOK_I8_KEY)

    for name, meta in cfg_payload.get("quantized_layers", {}).items():
        het_bands = bool(meta.get("heterogeneous_bands", False))
        scale_dtype = str(meta.get("scale_dtype", "fp16"))
        rot_scale_dtype = meta.get("rot_scale_dtype", None)
        if rot_scale_dtype is None:
            su_k = f"{name}.su"
            sv_k = f"{name}.sv"
            if su_k in tensors:
                rot_scale_dtype = "fp16" if tensors[su_k].dtype == torch.float16 else "fp32"
            elif sv_k in tensors:
                rot_scale_dtype = "fp16" if tensors[sv_k].dtype == torch.float16 else "fp32"
            else:
                rot_scale_dtype = scale_dtype

        mod = SRDLinear(
            in_features=int(meta["in_features"]),
            out_features=int(meta["out_features"]),
            dmode=int(meta["dmode"]),
            scale_mode=str(meta["scale_mode"]),
            scale_dtype=scale_dtype,
            rot_scale_dtype=str(rot_scale_dtype),
            group_size=int(meta.get("group_size", 128)),
            use_s_in=bool(meta.get("has_s_in", False)),
            bias=bool(meta.get("has_bias", False)),
            use_wmma=use_wmma,
            had_k=int(meta.get("had_k", 1)),
            had_n=int(meta.get("had_n", 1)),
            has_su=bool(meta.get("has_su", False)),
            has_sv=bool(meta.get("has_sv", False)),
            dense_rows=int(meta.get("dense_rows", 0)),
            has_inv_row_perm=bool(meta.get("has_inv_row_perm", False)),
            has_act_mu=bool(meta.get("has_act_mu", False)),
            has_mean_bias=bool(meta.get("has_mean_bias", False)),
            band_meta=meta.get("band_meta", None),
            band_align=meta.get("band_align", None),
            heterogeneous_bands=het_bands,
        )
        pay_k = f"{name}.weight_payload"
        scl_k = f"{name}.scales"
        if mod.srd_rows > 0:
            mod.weight_payload.copy_(tensors[pay_k])
        mod.tp_biased.copy_(tp_biased)
        if not het_bands and mod.srd_rows > 0:
            mod.scales.copy_(tensors[scl_k])
        consumed_keys.update((pay_k, scl_k))

        if meta.get("has_s_in", False) and mod.s_in is not None:
            sin_k = f"{name}.s_in"
            mod.s_in.copy_(tensors[sin_k])
            consumed_keys.add(sin_k)
        if meta.get("has_su", False) and mod.su is not None:
            su_k = f"{name}.su"
            mod.su.copy_(tensors[su_k])
            consumed_keys.add(su_k)
        if meta.get("has_sv", False) and mod.sv is not None:
            sv_k = f"{name}.sv"
            mod.sv.copy_(tensors[sv_k])
            consumed_keys.add(sv_k)
        if int(meta.get("dense_rows", 0)) > 0 and mod.dense_q_i8 is not None and mod.dense_scales is not None:
            dq_k = f"{name}.dense_q_i8"
            ds_k = f"{name}.dense_scales"
            mod.dense_q_i8.copy_(tensors[dq_k])
            mod.dense_scales.copy_(tensors[ds_k])
            consumed_keys.update((dq_k, ds_k))
        if meta.get("has_inv_row_perm", False) and mod.inv_row_perm is not None:
            perm_k = f"{name}.inv_row_perm"
            mod.inv_row_perm.copy_(tensors[perm_k])
            consumed_keys.add(perm_k)
        if meta.get("has_act_mu", False) and mod.act_mu is not None:
            mu_k = f"{name}.act_mu"
            mod.act_mu.copy_(tensors[mu_k])
            consumed_keys.add(mu_k)
        if meta.get("has_mean_bias", False) and mod.mean_bias is not None:
            mb_k = f"{name}.mean_bias"
            mod.mean_bias.copy_(tensors[mb_k])
            consumed_keys.add(mb_k)
        if het_bands:
            for idx in range(mod._srd_band_count):
                bs_k = f"{name}.band_scales_{idx}"
                getattr(mod, f"band_scales_{idx}").copy_(tensors[bs_k])
                consumed_keys.add(bs_k)
        if meta.get("has_bias", False) and mod.bias is not None:
            bias_k = f"{name}.bias"
            mod.bias = nn.Parameter(tensors[bias_k].clone())
            consumed_keys.add(bias_k)

        layers[name] = mod.to(target_dev)

    for name, emeta in cfg_payload.get("quantized_experts", {}).items():
        g_mod = _load_stacked_linear_module(
            f"{name}.gate_proj", emeta["gate_proj"], tensors, tp_biased, consumed_keys
        )
        u_mod = _load_stacked_linear_module(
            f"{name}.up_proj", emeta["up_proj"], tensors, tp_biased, consumed_keys
        )
        d_mod = _load_stacked_linear_module(
            f"{name}.down_proj", emeta["down_proj"], tensors, tp_biased, consumed_keys
        )
        exp_mod = SRDExperts(
            g_mod, u_mod, d_mod, act_name=str(emeta.get("act_name", "silu"))
        )
        experts[name] = exp_mod.to(target_dev)

    for ck in consumed_keys:
        tensors.pop(ck, None)
    other_tensors = tensors

    if model is None:
        engram_tensors: Dict[str, torch.Tensor] = {}
        engram_file = cfg_payload.get("engram_file")
        if load_engram and engram_file:
            engram_path = in_dir / str(engram_file)
            if engram_path.is_file():
                engram_tensors = load_file(str(engram_path), device="cpu")

        mtp_tensors: Dict[str, torch.Tensor] = {}
        mtp_file = cfg_payload.get("mtp_file")
        if load_mtp and mtp_file:
            mtp_path = in_dir / str(mtp_file)
            if mtp_path.is_file():
                mtp_tensors = load_file(str(mtp_path), device="cpu")

        vision_tensors: Dict[str, torch.Tensor] = {}
        vision_file = cfg_payload.get("vision_file")
        if load_vision and vision_file:
            vision_path = in_dir / str(vision_file)
            if vision_path.is_file():
                vision_tensors = load_file(str(vision_path), device="cpu")

        out: Dict[str, Any] = {
            "config": cfg_payload,
            "tp_i8": tp_i8,
            "tp_biased": tp_biased,
            "layers": layers,
            "other_tensors": other_tensors,
        }
        if experts:
            out["experts"] = experts
        if engram_tensors:
            out["engram_tensors"] = engram_tensors
        if mtp_tensors:
            out["mtp_tensors"] = mtp_tensors
        if vision_tensors:
            out["vision_tensors"] = vision_tensors
        return out

    # Attach modules and free main safetensors dict before loading large companion files.
    for name, mod in layers.items():
        _set_submodule(model, name, mod)
    layers.clear()
    for name, emod in experts.items():
        _set_submodule(model, name, emod)
    experts.clear()

    for k in list(other_tensors.keys()):
        v = other_tensors.pop(k)
        _assign_state_tensor(model, k, v, target_dev)
    gc.collect()

    engram_file = cfg_payload.get("engram_file")
    if load_engram and engram_file:
        engram_path = in_dir / str(engram_file)
        if engram_path.is_file():
            engram_tensors = load_file(str(engram_path), device="cpu")
            for k in list(engram_tensors.keys()):
                v = engram_tensors.pop(k)
                dest_dev = engram_dev if _is_engram_table_weight_key(k) else target_dev
                _assign_state_tensor(model, k, v, dest_dev)
            del engram_tensors
            gc.collect()

    mtp_file = cfg_payload.get("mtp_file")
    if load_mtp and mtp_file:
        mtp_path = in_dir / str(mtp_file)
        if mtp_path.is_file():
            mtp_tensors = load_file(str(mtp_path), device="cpu")
            for k in list(mtp_tensors.keys()):
                v = mtp_tensors.pop(k)
                _assign_state_tensor(model, k, v, target_dev)
            del mtp_tensors
            gc.collect()

    vision_file = cfg_payload.get("vision_file")
    if load_vision and vision_file:
        vision_path = in_dir / str(vision_file)
        if vision_path.is_file():
            vision_tensors = load_file(str(vision_path), device="cpu")
            for k in list(vision_tensors.keys()):
                v = vision_tensors.pop(k)
                _assign_state_tensor(model, k, v, target_dev)
            del vision_tensors
            gc.collect()

    return model


def srdt_v3_payload_byte_size(
    k: int,
    n_den: int,
    n_mid: int,
    n_base: int,
    base_bits: int,
) -> int:
    """Exact byte length of the unified 16B-aligned Word-Major 3-band ``srdt_v3`` payload."""
    if k <= 0 or (k % 32) != 0:
        raise ValueError(f"srdt_v3 requires K > 0 multiple of 32, got {k}")
    if base_bits not in (3, 4):
        raise ValueError(f"srdt_v3 base_bits must be 3 or 4, got {base_bits}")
    if n_den < 0 or n_mid < 0 or n_base < 0 or (n_den % 32) != 0 or (n_mid % 32) != 0 or (n_base % 32) != 0:
        raise ValueError(f"srdt_v3 band row counts must be non-negative multiples of 32: {(n_den, n_mid, n_base)}")
    n_words = k // 32
    mid_bits = 5 if base_bits == 4 else 4
    return n_words * (n_den * 32 + n_mid * (mid_bits * 4) + n_base * (base_bits * 4))


def compute_srdt_v3_band_perm(
    n_rows: int,
    dense_shards: int,
    n_den: int,
    n_mid: int,
    n_base: int,
) -> np.ndarray:
    """Return the H32-block-aligned permutation mapping contiguous band order to shard-interleaved order.

    When ``dense_shards > 1`` and multiple bands are non-empty, ``quantize_3band_module_ldlq``
    packs ``payload_wm`` contiguously by band ``[den_s0, den_s1, mid_s0, mid_s1, base_s0, base_s1]``
    while keeping ``row_scales`` / ``sv`` in shard-interleaved order. Because every per-shard band
    size is a multiple of 32, permuting intact 32-row H32 blocks commutes bit-exactly with ``H32``.
    """
    if n_den + n_mid + n_base != n_rows:
        raise ValueError(f"Band sizes {(n_den, n_mid, n_base)} do not sum to N={n_rows}")
    s_cnt = int(dense_shards)
    if s_cnt <= 1 or (n_den % s_cnt) != 0 or (n_mid % s_cnt) != 0 or (n_base % s_cnt) != 0:
        return np.arange(n_rows, dtype=np.int64)
    shard_n = n_rows // s_cnt
    nd_s = n_den // s_cnt
    nm_s = n_mid // s_cnt
    nb_s = n_base // s_cnt
    den_rows: List[int] = []
    mid_rows: List[int] = []
    base_rows: List[int] = []
    for s in range(s_cnt):
        r0 = s * shard_n
        if nd_s > 0:
            den_rows.extend(range(r0, r0 + nd_s))
        if nm_s > 0:
            mid_rows.extend(range(r0 + nd_s, r0 + nd_s + nm_s))
        if nb_s > 0:
            base_rows.extend(range(r0 + nd_s + nm_s, r0 + shard_n))
    return np.asarray(den_rows + mid_rows + base_rows, dtype=np.int64)


def pack_srdt_v3_payload_bytes(
    payload_wm: Mapping[str, torch.Tensor],
    k: int,
    n_den: int,
    n_mid: int,
    n_base: int,
    base_bits: int,
) -> torch.Tensor:
    """Concatenate Word-Major 3-band tensors into one contiguous ``uint8`` buffer for ``srdt_v3``.

    Exact sub-buffer order (every sub-buffer is 16-byte aligned since band counts are multiples of 32):
      - Band 0 (Dense INT8, ``n_den > 0``): ``den_lo`` (``K/32 * n_den * 16`` B), ``den_hi`` (``K/32 * n_den * 16`` B)
      - Band 1 (Mid Trellis, ``n_mid > 0``):
          * ``base_bits == 4`` (5b mid): ``s5_st2`` (8 B/row/w), ``s5_m0`` (4 B/row/w), ``s5_m12`` (8 B/row/w)
          * ``base_bits == 3`` (4b mid): ``s4_u4`` (16 B/row/w)
      - Band 2 (Base Trellis, ``n_base > 0``):
          * ``base_bits == 4`` (4b base): ``s4_u4`` (16 B/row/w)
          * ``base_bits == 3`` (3b base): ``s3_st`` (4 B/row/w), ``s3_pv`` (8 B/row/w)
    """
    expected = srdt_v3_payload_byte_size(k, n_den, n_mid, n_base, base_bits)
    n_words = k // 32
    chunks: List[np.ndarray] = []

    def _append(key: str, want_bytes: int) -> None:
        if key not in payload_wm:
            raise KeyError(f"Missing {key!r} in payload_wm (keys={sorted(payload_wm.keys())})")
        arr = np.ascontiguousarray(payload_wm[key].detach().cpu().numpy()).view(np.uint8).reshape(-1)
        if int(arr.size) != want_bytes:
            raise ValueError(f"{key} byte size {arr.size} != expected {want_bytes}")
        chunks.append(arr)

    if n_den > 0:
        _append("den_lo", n_words * n_den * 16)
        _append("den_hi", n_words * n_den * 16)
    if n_mid > 0:
        if base_bits == 4:
            _append("s5_st2", n_words * n_mid * 8)
            _append("s5_m0", n_words * n_mid * 4)
            _append("s5_m12", n_words * n_mid * 8)
        else:
            _append("s4_u4", n_words * n_mid * 16)
    if n_base > 0:
        if base_bits == 4:
            _append("s4_u4", n_words * n_base * 16)
        else:
            _append("s3_st", n_words * n_base * 4)
            _append("s3_pv", n_words * n_base * 8)

    packed = np.concatenate(chunks, axis=0) if chunks else np.empty((0,), dtype=np.uint8)
    if int(packed.size) != expected:
        raise ValueError(f"Packed payload size {packed.size} != expected {expected}")
    return torch.from_numpy(np.ascontiguousarray(packed))
