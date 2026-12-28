"""Sequential block-wise streaming SRD quantization with error propagation,
multi-GPU parallelism (row-sharded Dense & expert-sharded MoE), block-local
Hutchinson sensitivity (Method B), atomic checkpoints/resume, lazy loading
(with CPU-resident Engram/PLE support), and separate Engram export.

Architecture (Option B — highest accuracy, minimal RAM & disk):
  1. Capture initial decoder-block inputs (``hidden_states`` + ``layer_kwargs``)
     at ``blocks[0]`` via a lightweight catcher pre-hook (``use_cache=False``).
  2. Stream through decoder blocks ``b = 0, 1, ..., L - 1`` one block at a time:
     a. Optionally load only block ``b``'s weights from safetensors shards
        (``lazy_handle``), merging ``*.ngram_embedding.shard_*.weight`` onto CPU
        and respecting ``_no_placement_params`` so huge Engram tables never OOM GPU.
     b. Optionally run Method B block-local Hutchinson backward
        (:func:`capture_block_local_sensitivity`) to obtain per-row ``diag(H_O^local)``
        for every target 2D ``nn.Linear`` and logically split 3D MoE ``Experts``
        (``gate_proj`` / ``up_proj`` / ``down_proj``).
     c. Auto-discover intra-block shared-input ``nn.Linear`` stages and quantize
        each stage with row-sharded multi-GPU :func:`quantize_linear_weight`,
        immediately writing ``q.w_hat`` back for intra-block error propagation.
     d. For 3D fused MoE ``Experts`` modules (e.g. ``Qwen4MoeTextExperts``):
        - Stage MoE-1: collect per-expert ``H_I[e]`` + shared pre-router ``H_shared``
          (shrinkage for cold/zero-hit experts), quantize logically split
          ``gate_proj`` and ``up_proj`` via **expert-sharded multi-GPU**
          (0-ULP bit-exact to 1-GPU in ``math_mode="exact"``), and write
          dequantized ``[w_hat_gate; w_hat_up]`` back into ``gate_up_proj``.
        - Stage MoE-2: collect per-expert ``H_I[e]`` through the quantized
          ``gate``/``up`` activations (cold-expert RTN fallback below
          ``moe_min_down_tokens``), quantize ``down_proj`` via expert-sharded
          multi-GPU, and write ``w_hat_down`` back into ``down_proj``.
     e. Propagate ``hidden_states`` through the fully quantized block ``b`` so
        block ``b + 1`` receives error-propagated activations.
     f. Atomically save block ``b`` packed tensors + metadata to
        ``checkpoint_dir/blocks/block_{b:04d}.{safetensors,json}`` and the
        latest propagated ``hidden_states`` to
        ``checkpoint_dir/state/hidden_after_{b:04d}.pt`` (rolling single snapshot).
  3. Merge block checkpoints + shared codebook + unquantized core weights into
     ``srd_model.safetensors`` + ``srd_config.json`` (and optionally a
     standalone single-file ``engram.safetensors`` for PLE N-gram tables).
"""
from __future__ import annotations

import fnmatch
import gc
import hashlib
import inspect
import json
import os
import time
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from . import ordered_gemm_hip, ordered_sum_hip
from .block_finetune import finetune_decoder_block
from .capture import _same_live_tensor, _tensor_version
from .codec import BLOCK_WEIGHTS, load_or_train_codebook, load_srd_lib, pack_biased_tp_u32
from .config import SRDConfig
from .corpus import Document
from .export import (
    ENGRAM_FILENAME,
    MTP_FILENAME,
    SRD_FORMAT_VERSION,
    VISION_FILENAME,
    _CODEBOOK_BIASED_KEY,
    _CODEBOOK_I8_KEY,
    _pack_stacked_linear_module,
    is_engram_key,
    is_mtp_key,
    is_vision_key,
)
from .hf_model import resolve_model_class
from .metrics import sum64_rows
from .module import SRDExperts, SRDLinear, SRDStackedLinear
from .numeric import fast_mm, fast_sum_rows, is_fast_math, math_dtype, mm64
from .rotation import resolve_hadamard_pair
from .scaling import (
    DeviceQuantContext,
    QuantizedSRDWeight,
    build_device_quant_contexts,
    quantize_linear_weight,
)
from .sensitivity import (
    SensitivityResult,
    capture_block_local_sensitivity,
    capture_streaming_output_sensitivity,
    is_degenerate_sensitivity,
    load_sensitivity,
    resolve_model_tail_modules,
    save_sensitivity,
)

__all__ = [
    "LazyHFModelHandle",
    "MOE_DEFAULT_EXCLUDE_PATTERNS",
    "StreamingResult",
    "export_streaming_checkpoints",
    "find_decoder_blocks",
    "load_lazy_hf_model",
    "quantize_model_streaming",
]

STREAMING_MANIFEST_VERSION = "srd_streaming_v1"

MOE_DEFAULT_EXCLUDE_PATTERNS: Tuple[str, ...] = (
    "*.mlp.gate",
    "*.mlp.gate.*",
    "*.shared_expert_gate",
    "*.shared_expert_gate.*",
    "*hyper_connection*",
    "*.indexer.*",
    "*.linear_attn.in_proj_a",
    "*.linear_attn.in_proj_b",
    "*.ple.*",
    "*embed_tokens*",
    "*lm_head*",
    "*visual*",
    "*mtp*",
)

_BLOCK_LIST_CANDIDATES: Tuple[str, ...] = (
    "model.language_model.layers",
    "language_model.layers",
    "model.layers",
    "transformer.h",
    "layers",
    "blocks",
)


class _CatcherStop(Exception):
    """Internal control-flow signal raised by the block-0 input catcher hook."""


@dataclass
class LazyHFModelHandle:
    """Meta-initialized HF model paired with its safetensors shard weight map."""

    model: nn.Module
    model_dir: Path
    config: Any
    weight_map: Dict[str, str]  # tensor_key -> filename relative to model_dir
    dtype: torch.dtype


@dataclass
class StreamingResult:
    """Summary returned by :func:`quantize_model_streaming`."""

    block_list_path: str
    num_blocks: int
    completed_blocks: List[int]
    resumed_blocks: List[int]
    layer_stats: Dict[str, Dict[str, Any]]
    tp_i8: np.ndarray
    checkpoint_dir: Optional[Path] = None
    export_path: Optional[Path] = None
    engram_export_path: Optional[Path] = None
    mtp_export_path: Optional[Path] = None
    vision_export_path: Optional[Path] = None
    elapsed_s: float = 0.0
    quantized_weights: Dict[str, QuantizedSRDWeight] = field(default_factory=dict)
    block_finetune_stats: Dict[int, Dict[str, Any]] = field(default_factory=dict)


def _get_submodule(root: nn.Module, dotted_name: str) -> nn.Module:
    cur: nn.Module = root
    if not dotted_name:
        return cur
    for part in dotted_name.split("."):
        cur = getattr(cur, part)
    return cur


def _set_submodule(root: nn.Module, dotted_name: str, new_module: nn.Module) -> None:
    parts = dotted_name.split(".")
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], new_module)


def _move_obj(obj: Any, device: torch.device, *, detach: bool = False) -> Any:
    if isinstance(obj, torch.Tensor):
        t = obj.detach() if detach else obj
        return t.to(device)
    if isinstance(obj, tuple):
        return tuple(_move_obj(v, device, detach=detach) for v in obj)
    if isinstance(obj, list):
        return [_move_obj(v, device, detach=detach) for v in obj]
    if isinstance(obj, dict):
        return {k: _move_obj(v, device, detach=detach) for k, v in obj.items()}
    return obj


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _atomic_save_torch(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _atomic_save_safetensors(
    tensors: Dict[str, torch.Tensor], path: Path, metadata: Optional[Dict[str, str]] = None
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    save_file(tensors, str(tmp), metadata=metadata)
    os.replace(tmp, path)


def _atomic_save_npy(arr: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}.npy")
    np.save(tmp, arr)
    os.replace(tmp, path)


def _cfg_resume_hash(cfg: SRDConfig) -> str:
    """Canonical hash of quantization-affecting config fields for resume verification."""
    d = cfg.to_dict()
    for ignored in ("device", "batch_blocks", "export_dir", "verbose"):
        d.pop(ignored, None)
    raw = json.dumps(d, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def find_decoder_blocks(
    model: nn.Module,
    block_list_path: Optional[str] = None,
) -> Tuple[str, nn.ModuleList]:
    """Locate the sequential decoder ``nn.ModuleList`` inside ``model``."""
    if block_list_path is not None:
        mod = _get_submodule(model, block_list_path)
        if not isinstance(mod, nn.ModuleList):
            raise TypeError(f"{block_list_path!r} is {type(mod).__name__}, expected nn.ModuleList")
        return block_list_path, mod

    for candidate in _BLOCK_LIST_CANDIDATES:
        try:
            mod = _get_submodule(model, candidate)
        except AttributeError:
            continue
        if isinstance(mod, nn.ModuleList) and len(mod) > 0:
            return candidate, mod

    raise ValueError(
        f"Could not locate decoder block ModuleList in {type(model).__name__}. "
        f"Tried {_BLOCK_LIST_CANDIDATES}; pass block_list_path=... explicitly."
    )


def _read_safetensors_weight_map(model_dir: Path) -> Dict[str, str]:
    index_path = model_dir / "model.safetensors.index.json"
    if index_path.is_file():
        payload = json.loads(index_path.read_text(encoding="utf-8"))
        wm = payload.get("weight_map")
        if not isinstance(wm, dict) or not wm:
            raise ValueError(f"Invalid weight_map in {index_path}")
        return {str(k): str(v) for k, v in wm.items()}
    single_path = model_dir / "model.safetensors"
    if single_path.is_file():
        with safe_open(str(single_path), framework="pt", device="cpu") as f:
            return {k: "model.safetensors" for k in f.keys()}
    raise FileNotFoundError(
        f"Neither model.safetensors.index.json nor model.safetensors found in {model_dir}"
    )


def _reinit_meta_rotary_buffers(model: nn.Module, root_config: Any) -> None:
    """Re-initialize non-persistent RoPE buffers (e.g. ``inv_freq``) left on ``meta``."""
    text_cfg = getattr(root_config, "text_config", root_config)
    for _name, mod in list(model.named_modules()):
        has_meta_buf = any(
            isinstance(b, torch.Tensor) and b.is_meta for b in mod.buffers(recurse=False)
        )
        if not has_meta_buf:
            continue
        cls = type(mod)
        rebuilt: Optional[nn.Module] = None
        for cfg_cand in (getattr(mod, "config", None), text_cfg, root_config):
            if cfg_cand is None:
                continue
            try:
                rebuilt = cls(config=cfg_cand)
                break
            except Exception:
                try:
                    rebuilt = cls(cfg_cand)
                    break
                except Exception:
                    continue
        if rebuilt is not None:
            for bname, buf in rebuilt.named_buffers(recurse=False):
                if bname in mod._buffers:
                    mod._buffers[bname] = buf.detach().cpu().clone()


def load_lazy_hf_model(
    model_dir: str | Path,
    *,
    dtype: torch.dtype = torch.bfloat16,
    attn_implementation: str = "sdpa",
) -> LazyHFModelHandle:
    """Construct a zero-memory ``meta`` HF model skeleton paired with its safetensors index."""
    from transformers import AutoConfig

    mdir = Path(model_dir)
    weight_map = _read_safetensors_weight_map(mdir)
    config = AutoConfig.from_pretrained(str(mdir), trust_remote_code=True)
    if hasattr(config, "_attn_implementation"):
        config._attn_implementation = attn_implementation
    if hasattr(config, "text_config") and hasattr(config.text_config, "_attn_implementation"):
        config.text_config._attn_implementation = attn_implementation
    model_class, _ = resolve_model_class(config)

    with torch.device("meta"):
        try:
            model = model_class.from_config(
                config, trust_remote_code=True, attn_implementation=attn_implementation
            )
        except TypeError:
            model = model_class.from_config(config, trust_remote_code=True)

    _reinit_meta_rotary_buffers(model, config)
    model.eval()
    return LazyHFModelHandle(
        model=model,
        model_dir=mdir,
        config=config,
        weight_map=weight_map,
        dtype=dtype,
    )


def _get_no_placement_suffixes(root: nn.Module) -> Tuple[str, ...]:
    raw = getattr(root, "_no_placement_params", None)
    suffixes: List[str] = ["ngram_embedding.weight"]
    if raw:
        for item in raw:
            s = str(item)
            if s not in suffixes:
                suffixes.append(s)
    return tuple(suffixes)


def _is_cpu_only_key(key: str, no_placement_suffixes: Sequence[str]) -> bool:
    return any(key.endswith(suf) for suf in no_placement_suffixes)


def _merge_ngram_shards_into_cpu(
    shard_dict: Mapping[int, Tuple[str, str]],
    model_dir: Path,
    *,
    dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    """Pre-allocate a single CPU tensor and copy ``shard_0..M-1`` into it (no 2x RAM spike)."""
    ordered = [shard_dict[i] for i in sorted(shard_dict)]
    file_to_items: Dict[str, List[Tuple[int, str]]] = {}
    for pos, (sf, fk) in enumerate(ordered):
        file_to_items.setdefault(sf, []).append((pos, fk))

    shapes: List[Optional[Tuple[int, ...]]] = [None] * len(ordered)
    for sf, items in file_to_items.items():
        with safe_open(str(model_dir / sf), framework="pt", device="cpu") as f:
            for pos, fk in items:
                sl = f.get_slice(fk)
                shapes[pos] = tuple(int(d) for d in sl.get_shape())
    assert shapes[0] is not None
    cols = int(shapes[0][1])
    offsets: List[int] = []
    total_rows = 0
    for sh in shapes:
        assert sh is not None
        offsets.append(total_rows)
        total_rows += int(sh[0])

    # Determine target dtype from first shard if dtype is None.
    if dtype is None:
        sf0, fk0 = ordered[0]
        with safe_open(str(model_dir / sf0), framework="pt", device="cpu") as f:
            target_dtype = f.get_tensor(fk0).dtype
    else:
        target_dtype = dtype

    merged = torch.empty((total_rows, cols), dtype=target_dtype, device="cpu")
    for sf, items in file_to_items.items():
        with safe_open(str(model_dir / sf), framework="pt", device="cpu") as f:
            for pos, fk in items:
                sh = shapes[pos]
                assert sh is not None
                r0 = offsets[pos]
                r1 = r0 + int(sh[0])
                t = f.get_tensor(fk)
                if t.dtype != target_dtype:
                    t = t.to(dtype=target_dtype)
                merged[r0:r1].copy_(t)
                del t
    return merged


def _load_prefix_from_safetensors(
    root: nn.Module,
    prefix: str,
    model_dir: Path,
    weight_map: Mapping[str, str],
    *,
    device: str | torch.device = "cpu",
    dtype: Optional[torch.dtype] = None,
) -> int:
    """Load only keys matching ``prefix`` (or ``prefix.*``) from safetensors shards into ``root``.

    Automatically merges ``*.ngram_embedding.shard_*.weight`` into a single CPU
    tensor and keeps ``_no_placement_params`` (e.g. Engram lookup tables) on CPU
    even when ``device`` is a GPU.
    """
    target = _get_submodule(root, prefix) if prefix else root
    dot_prefix = f"{prefix}." if prefix else ""
    no_place = _get_no_placement_suffixes(root)

    by_shard: Dict[str, List[Tuple[str, str]]] = {}
    ngram_shards: Dict[str, Dict[int, Tuple[str, str]]] = {}
    for full_key, shard_name in weight_map.items():
        if prefix == "":
            local_key = full_key
        elif full_key == prefix:
            local_key = ""
        elif full_key.startswith(dot_prefix):
            local_key = full_key[len(dot_prefix) :]
        else:
            continue
        if ".ngram_embedding.shard_" in local_key:
            head, tail = local_key.split(".ngram_embedding.shard_", 1)
            idx_str = tail.split(".", 1)[0]
            base_local_key = f"{head}.ngram_embedding.weight"
            ngram_shards.setdefault(base_local_key, {})[int(idx_str)] = (shard_name, full_key)
        else:
            by_shard.setdefault(shard_name, []).append((full_key, local_key))

    if not by_shard and not ngram_shards:
        return 0

    state_to_load: Dict[str, torch.Tensor] = {}
    target_dev = torch.device(device)
    for shard_name, pairs in by_shard.items():
        shard_path = model_dir / shard_name
        with safe_open(str(shard_path), framework="pt", device="cpu") as f:
            for full_key, local_key in pairs:
                t = f.get_tensor(full_key)
                if dtype is not None and t.is_floating_point() and t.dtype != dtype:
                    t = t.to(dtype=dtype)
                if target_dev.type != "cpu" and not _is_cpu_only_key(local_key, no_place):
                    t = t.to(device=target_dev)
                state_to_load[local_key] = t

    for base_local_key, shard_dict in ngram_shards.items():
        state_to_load[base_local_key] = _merge_ngram_shards_into_cpu(
            shard_dict, model_dir, dtype=dtype
        )

    target.load_state_dict(state_to_load, strict=False, assign=True)
    if target_dev.type != "cpu":
        for bname, buf in list(target.named_buffers()):
            if not buf.is_meta and buf.device != target_dev and not _is_cpu_only_key(bname, no_place):
                if "." in bname:
                    p_name, attr = bname.rsplit(".", 1)
                    sub = _get_submodule(target, p_name)
                else:
                    sub = target
                    attr = bname
                sub._buffers[attr] = buf.to(device=target_dev)
    return len(state_to_load)


def _move_block_respecting_no_placement(
    block: nn.Module,
    root: nn.Module,
    target_device: torch.device,
) -> None:
    """Move all parameters/buffers in ``block`` to ``target_device`` except CPU-only Engram tables."""
    no_place = _get_no_placement_suffixes(root)
    for pname, param in block.named_parameters():
        if param.is_meta:
            continue
        dest = torch.device("cpu") if _is_cpu_only_key(pname, no_place) else target_device
        if param.device != dest:
            param.data = param.data.to(device=dest)
    for bname, buf in block.named_buffers():
        if buf.is_meta:
            continue
        dest = torch.device("cpu") if _is_cpu_only_key(bname, no_place) else target_device
        if buf.device != dest:
            buf.data = buf.data.to(device=dest)


def _release_module_to_meta(mod: nn.Module) -> None:
    """Replace parameters on ``mod`` with empty meta tensors to release host RAM."""
    mod.to("meta")


def _release_quantized_linears_to_meta(block_linears: Sequence[Tuple[str, str, nn.Linear]]) -> None:
    """Release only quantized ``nn.Linear`` weights to ``meta`` while keeping non-quantized params."""
    for _full, _local, lin_mod in block_linears:
        lin_mod.to("meta")


def _release_quantized_experts_to_meta(block_experts: Sequence[Tuple[str, str, nn.Module]]) -> None:
    """Release only quantized 3D ``Experts`` modules to ``meta``."""
    for _full, _local, exp_mod in block_experts:
        exp_mod.to("meta")


def _matches_filters(name: str, cfg: SRDConfig) -> bool:
    inc = cfg.include_layers
    exc = cfg.exclude_layers
    if inc is not None and not any(fnmatch.fnmatch(name, pat) for pat in inc):
        return False
    if exc is not None and any(fnmatch.fnmatch(name, pat) for pat in exc):
        return False
    return True


def _select_block_linears(
    block: nn.Module,
    block_prefix: str,
    cfg: SRDConfig,
) -> List[Tuple[str, str, nn.Linear]]:
    """Return ``[(full_name, local_name, linear_mod), ...]`` for target linears in ``block``."""
    out: List[Tuple[str, str, nn.Linear]] = []
    for local_name, mod in block.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        full_name = f"{block_prefix}.{local_name}" if local_name else block_prefix
        if not _matches_filters(full_name, cfg):
            continue
        eff_cfg = cfg.resolve_for_layer(full_name)
        needs_group = eff_cfg.scale_mode == "per_128" or (
            eff_cfg.use_n_banding and any(m == "per_128" for m in eff_cfg.n_band_scale_modes)
        )
        K = int(mod.in_features)
        if K % BLOCK_WEIGHTS != 0:
            continue
        if needs_group and K % int(eff_cfg.group_size) != 0:
            continue
        if eff_cfg.use_hadamard:
            try:
                resolve_hadamard_pair(K, int(mod.out_features), eff_cfg.hadamard_k, eff_cfg.hadamard_n)
            except ValueError:
                continue
        out.append((full_name, local_name, mod))
    return out


def _is_3d_fused_experts_module(mod: nn.Module) -> bool:
    if isinstance(mod, SRDExperts):
        return False
    gu = getattr(mod, "gate_up_proj", None)
    dn = getattr(mod, "down_proj", None)
    act = getattr(mod, "act_fn", None)
    if not (isinstance(gu, torch.Tensor) and isinstance(dn, torch.Tensor) and callable(act)):
        return False
    if gu.ndim != 3 or dn.ndim != 3:
        return False
    E, two_I, H = int(gu.shape[0]), int(gu.shape[1]), int(gu.shape[2])
    E2, H2, I2 = int(dn.shape[0]), int(dn.shape[1]), int(dn.shape[2])
    return E > 0 and E == E2 and H == H2 and two_I == 2 * I2 and I2 > 0


def _infer_act_name(act_fn: Any) -> str:
    cls_name = type(act_fn).__name__.lower()
    fn_name = str(getattr(act_fn, "__name__", "")).lower()
    for cand in (cls_name, fn_name):
        if "silu" in cand or "swish" in cand:
            return "silu"
        if "gelu" in cand and "tanh" in cand:
            return "gelu_pytorch_tanh"
        if "gelu" in cand:
            return "gelu"
        if "relu" in cand:
            return "relu"
    return "silu"


def _select_block_experts(
    block: nn.Module,
    block_prefix: str,
    cfg: SRDConfig,
) -> List[Tuple[str, str, nn.Module]]:
    """Return ``[(full_name, local_name, experts_mod), ...]`` for target 3D fused MoE experts."""
    out: List[Tuple[str, str, nn.Module]] = []
    for local_name, mod in block.named_modules():
        if not _is_3d_fused_experts_module(mod):
            continue
        full_name = f"{block_prefix}.{local_name}" if local_name else block_prefix
        if not _matches_filters(full_name, cfg):
            continue
        I_dim = int(mod.gate_up_proj.shape[1]) // 2
        H_dim = int(mod.gate_up_proj.shape[2])
        if H_dim % BLOCK_WEIGHTS != 0 or I_dim % BLOCK_WEIGHTS != 0:
            continue
        proj_specs = (
            (f"{full_name}.gate_proj", H_dim, I_dim),
            (f"{full_name}.up_proj", H_dim, I_dim),
            (f"{full_name}.down_proj", I_dim, H_dim),
        )
        valid = True
        for p_name, p_k, p_n in proj_specs:
            eff_cfg = cfg.resolve_for_layer(p_name)
            needs_group = eff_cfg.scale_mode == "per_128" or (
                eff_cfg.use_n_banding and any(m == "per_128" for m in eff_cfg.n_band_scale_modes)
            )
            if needs_group and p_k % int(eff_cfg.group_size) != 0:
                valid = False
                break
            if eff_cfg.use_hadamard:
                try:
                    resolve_hadamard_pair(p_k, p_n, eff_cfg.hadamard_k, eff_cfg.hadamard_n)
                except ValueError:
                    valid = False
                    break
        if valid:
            out.append((full_name, local_name, mod))
    return out


def _sanitize_layer_kwargs(kwargs: Mapping[str, Any]) -> Dict[str, Any]:
    """Strip stateful KV/recurrent caches and detach tensors onto CPU."""
    cleaned: Dict[str, Any] = {}
    for k, v in kwargs.items():
        if k in ("cache", "past_key_values", "past_key_value", "cache_position"):
            continue
        if k == "use_cache":
            cleaned[k] = False
            continue
        cleaned[k] = _move_obj(v, torch.device("cpu"), detach=True)
    return cleaned


def _call_block(
    block: nn.Module,
    hidden_states: torch.Tensor,
    layer_kwargs: Mapping[str, Any],
    compute_device: torch.device,
) -> torch.Tensor:
    """Invoke one decoder block on ``compute_device`` and return its output hidden_states."""
    h_dev = hidden_states if hidden_states.device == compute_device else hidden_states.to(compute_device)
    kw_dev = _move_obj(dict(layer_kwargs), compute_device)
    # Handle hybrid attention_mask dicts if present (e.g. linear_attention vs full_attention).
    am = kw_dev.get("attention_mask")
    if isinstance(am, Mapping):
        btype = getattr(block, "block_type", None) or getattr(block, "layer_type", None)
        if btype in am:
            kw_dev["attention_mask"] = am[btype]
    # Only pass use_cache=False if accepted by block.forward (or **kwargs).
    if "use_cache" in kw_dev:
        sig = inspect.signature(block.forward)
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        if not has_var_kw and "use_cache" not in sig.parameters:
            kw_dev.pop("use_cache", None)
    out = block(h_dev, **kw_dev)
    if isinstance(out, (tuple, list)):
        out = out[0]
    if not isinstance(out, torch.Tensor):
        raise TypeError(f"Decoder block returned {type(out).__name__}, expected torch.Tensor")
    return out


def _prepare_calib_batches(
    calib_data: Iterable[Any],
    *,
    max_batches: Optional[int],
    max_tokens: int,
) -> List[Any]:
    batches: List[Any] = []
    seen_tokens = 0
    for idx, batch in enumerate(calib_data):
        if max_batches is not None and idx >= int(max_batches):
            break
        if seen_tokens >= max_tokens:
            break
        if isinstance(batch, Document):
            batches.append({"input_ids": batch.ids})
            seen_tokens += int(batch.tokens)
        elif isinstance(batch, Mapping):
            batches.append(dict(batch))
            ids = batch.get("input_ids")
            if isinstance(ids, torch.Tensor):
                seen_tokens += int(ids.numel())
        elif isinstance(batch, torch.Tensor):
            batches.append(batch)
            if batch.ndim >= 2:
                seen_tokens += int(batch.shape[0] * batch.shape[1])
            else:
                seen_tokens += int(batch.numel())
        else:
            batches.append(batch)
    return batches


def _infer_non_meta_device(mod: nn.Module) -> torch.device:
    for p in mod.parameters():
        if not p.is_meta:
            return p.device
    for b in mod.buffers():
        if not b.is_meta:
            return b.device
    return torch.device("cpu")


def capture_initial_block_inputs(
    model: nn.Module,
    blocks: nn.ModuleList,
    calib_batches: Sequence[Any],
    *,
    block_list_path: str,
    lazy_handle: Optional[LazyHFModelHandle] = None,
) -> Tuple[List[torch.Tensor], List[Dict[str, Any]]]:
    """Capture ``(hidden_states_list, kwargs_list)`` entering ``blocks[0]`` on CPU.

    When ``lazy_handle`` is provided, only the embedding/pre-block modules are
    temporarily loaded onto CPU from safetensors and immediately released back
    to ``meta`` after capturing the initial hidden states.
    """
    loaded_prefixes: List[str] = []
    if lazy_handle is not None:
        parent_prefix = block_list_path.rsplit(".", 1)[0] if "." in block_list_path else ""
        parent_mod = _get_submodule(model, parent_prefix) if parent_prefix else model
        layers_attr = block_list_path.rsplit(".", 1)[-1]
        for child_name, _child_mod in parent_mod.named_children():
            if child_name == layers_attr or child_name == "norm":
                continue
            full_child = f"{parent_prefix}.{child_name}" if parent_prefix else child_name
            n_loaded = _load_prefix_from_safetensors(
                model,
                full_child,
                lazy_handle.model_dir,
                lazy_handle.weight_map,
                device="cpu",
                dtype=lazy_handle.dtype,
            )
            if n_loaded > 0:
                loaded_prefixes.append(full_child)

    hiddens: List[torch.Tensor] = []
    kwargs_list: List[Dict[str, Any]] = []
    caught: List[Tuple[torch.Tensor, Dict[str, Any]]] = []

    def _catcher(_mod: nn.Module, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> None:
        if args and isinstance(args[0], torch.Tensor):
            hs = args[0]
            kw = dict(kwargs)
        elif "hidden_states" in kwargs and isinstance(kwargs["hidden_states"], torch.Tensor):
            hs = kwargs["hidden_states"]
            kw = {k: v for k, v in kwargs.items() if k != "hidden_states"}
        else:
            raise RuntimeError("Catcher hook did not receive hidden_states tensor at blocks[0]")
        caught.append((hs.detach().cpu().contiguous(), _sanitize_layer_kwargs(kw)))
        raise _CatcherStop()

    handle = blocks[0].register_forward_pre_hook(_catcher, with_kwargs=True)
    was_training = model.training
    run_dev = _infer_non_meta_device(model)
    sig = inspect.signature(model.forward)
    accepts_use_cache = "use_cache" in sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )
    try:
        model.eval()
        with torch.no_grad():
            for batch in calib_batches:
                caught.clear()
                moved = _move_obj(batch, run_dev)
                try:
                    if isinstance(moved, Mapping):
                        call_kw = dict(moved)
                        if accepts_use_cache and "use_cache" not in call_kw:
                            call_kw["use_cache"] = False
                        model(**call_kw)
                    elif isinstance(moved, (tuple, list)):
                        if len(moved) > 0 and isinstance(moved[0], Mapping):
                            call_kw = dict(moved[0])
                            if accepts_use_cache and "use_cache" not in call_kw:
                                call_kw["use_cache"] = False
                            model(**call_kw)
                        else:
                            model(*moved)
                    else:
                        if accepts_use_cache:
                            model(moved, use_cache=False)
                        else:
                            model(moved)
                except _CatcherStop:
                    pass
                if not caught:
                    raise RuntimeError("blocks[0] was never reached during initial input capture")
                hiddens.append(caught[0][0])
                kwargs_list.append(caught[0][1])
    finally:
        handle.remove()
        if was_training:
            model.train()
        if lazy_handle is not None:
            for pfx in loaded_prefixes:
                _release_module_to_meta(_get_submodule(model, pfx))
            gc.collect()

    return hiddens, kwargs_list


def discover_block_stages(
    block: nn.Module,
    block_linears: Sequence[Tuple[str, str, nn.Linear]],
    first_hidden: torch.Tensor,
    first_kwargs: Mapping[str, Any],
    compute_device: torch.device,
) -> List[List[Tuple[str, str, nn.Linear]]]:
    """Auto-group ``block_linears`` into sequential shared-input stages via one dry forward."""
    if len(block_linears) <= 1:
        return [list(block_linears)] if block_linears else []

    seen_refs: List[Tuple[torch.Tensor, Optional[int], int]] = []
    stages: List[List[Tuple[str, str, nn.Linear]]] = []
    assigned: set[str] = set()
    handles = []

    def _make_probe(item: Tuple[str, str, nn.Linear]):
        full_name, _local_name, _mod = item

        def _hook(_m: nn.Module, inputs: Tuple[Any, ...]) -> None:
            if full_name in assigned or not inputs or not isinstance(inputs[0], torch.Tensor):
                return
            x = inputs[0].detach()
            matched_stage: Optional[int] = None
            for ref_t, ref_ver, s_idx in seen_refs:
                if _same_live_tensor(x, ref_t, ref_ver):
                    matched_stage = s_idx
                    break
            if matched_stage is None:
                matched_stage = len(stages)
                stages.append([])
                seen_refs.append((x, _tensor_version(x), matched_stage))
            stages[matched_stage].append(item)
            assigned.add(full_name)

        return _hook

    for item in block_linears:
        handles.append(item[2].register_forward_pre_hook(_make_probe(item)))

    try:
        with torch.no_grad():
            _call_block(block, first_hidden, first_kwargs, compute_device)
    finally:
        for h in handles:
            h.remove()
        seen_refs.clear()

    unassigned = [item for item in block_linears if item[0] not in assigned]
    if unassigned:
        stages.append(unassigned)
    return stages


def _collect_stage_calibration(
    block: nn.Module,
    stage_linears: Sequence[Tuple[str, str, nn.Linear]],
    hiddens: Sequence[torch.Tensor],
    kwargs_list: Sequence[Mapping[str, Any]],
    cfg: SRDConfig,
    compute_device: torch.device,
    *,
    need_rms: bool,
    need_hessian: bool,
    need_sample: bool,
    max_sample_rows: int = 512,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    """Collect on-the-fly ``(act_rms, hessian, sample)`` for ``stage_linears`` only."""
    if not stage_linears or not (need_rms or need_hessian or need_sample):
        return {}, {}, {}

    max_tokens = int(cfg.max_calib_tokens)
    fast = is_fast_math(cfg.math_mode)
    fast_dt = math_dtype(cfg.math_mode)

    sq_sums: Dict[str, torch.Tensor] = {
        full: torch.zeros((int(mod.in_features),), dtype=torch.float64)
        for full, _loc, mod in stage_linears
    }
    gram_sums: Dict[str, Optional[torch.Tensor]] = {full: None for full, _loc, _mod in stage_linears}
    sample_bufs: Dict[str, List[torch.Tensor]] = {full: [] for full, _loc, _mod in stage_linears} if need_sample else {}
    sample_counts: Dict[str, int] = {full: 0 for full, _loc, _mod in stage_linears}
    tok_counts: Dict[str, int] = {full: 0 for full, _loc, _mod in stage_linears}
    input_sigs: Dict[str, List[int]] = {full: [] for full, _loc, _mod in stage_linears}

    step_cache: List[Tuple[torch.Tensor, Optional[int], int, int, torch.Tensor, Optional[torch.Tensor]]] = []
    next_cid = [0]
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

            hit: Optional[Tuple[int, torch.Tensor, Optional[torch.Tensor]]] = None
            for idx, (ref_t, ref_ver, ref_take, cid, c_sq, c_gram) in enumerate(step_cache):
                if ref_take == take_rows and _same_live_tensor(x, ref_t, ref_ver):
                    hit = (cid, c_sq, c_gram)
                    if idx != len(step_cache) - 1:
                        step_cache.append(step_cache.pop(idx))
                    break

            if hit is not None:
                cid, batch_sq, batch_gram = hit
            else:
                x_slice = x_2d[:take_rows]
                if fast:
                    x_t = x_slice.to(dtype=fast_dt)
                    batch_sq = fast_sum_rows((x_t * x_t).transpose(0, 1), dtype=torch.float64).cpu()
                    batch_gram = (
                        fast_mm(x_t.transpose(0, 1), x_t).to(device="cpu", dtype=torch.float64)
                        if need_hessian
                        else None
                    )
                else:
                    use_gpu = (
                        x_slice.is_cuda
                        and ordered_sum_hip.is_available(x_slice.device)
                        and (not need_hessian or ordered_gemm_hip.is_available(x_slice.device))
                    )
                    if use_gpu:
                        x_f64_d = x_slice.to(dtype=torch.float64).contiguous()
                        batch_sq = sum64_rows((x_f64_d * x_f64_d).transpose(0, 1).contiguous()).cpu()
                        batch_gram = (
                            mm64(x_f64_d.transpose(0, 1).contiguous(), x_f64_d).cpu()
                            if need_hessian
                            else None
                        )
                    else:
                        x_f64 = x_slice.to(device="cpu", dtype=torch.float64).contiguous()
                        batch_sq = sum64_rows((x_f64 * x_f64).transpose(0, 1).contiguous())
                        batch_gram = (
                            mm64(x_f64.transpose(0, 1).contiguous(), x_f64)
                            if need_hessian
                            else None
                        )
                cid = next_cid[0]
                next_cid[0] += 1
                step_cache.append((x, _tensor_version(x), take_rows, cid, batch_sq, batch_gram))
                if len(step_cache) > 8:
                    step_cache.pop(0)

            sq_sums[layer_name] = sq_sums[layer_name] + batch_sq
            if need_hessian and batch_gram is not None:
                existing_owner = None
                cur_sig_prefix = tuple(input_sigs[layer_name]) + (cid,)
                for other_name, _loc, _m in stage_linears:
                    if other_name == layer_name:
                        continue
                    if tuple(input_sigs[other_name]) == cur_sig_prefix and gram_sums[other_name] is not None:
                        existing_owner = other_name
                        break
                if existing_owner is None:
                    prev_g = gram_sums[layer_name]
                    if prev_g is None:
                        gram_sums[layer_name] = batch_gram.clone()
                    else:
                        prev_g.add_(batch_gram)
            if need_sample and sample_counts[layer_name] < max_sample_rows:
                take_s = min(max_sample_rows - sample_counts[layer_name], take_rows)
                sample_bufs[layer_name].append(
                    x_2d[:take_s].to(device="cpu", dtype=torch.float32).contiguous()
                )
                sample_counts[layer_name] += take_s
            tok_counts[layer_name] += take_rows
            input_sigs[layer_name].append(cid)

        return _pre_hook

    for full, _loc, mod in stage_linears:
        handles.append(mod.register_forward_pre_hook(_make_hook(full, int(mod.in_features))))

    try:
        with torch.no_grad():
            for hs, kw in zip(hiddens, kwargs_list):
                if all(tok_counts[full] >= max_tokens for full, _loc, _m in stage_linears):
                    break
                _call_block(block, hs, kw, compute_device)
                step_cache.clear()
    finally:
        step_cache.clear()
        for h in handles:
            h.remove()

    act_rms_map: Dict[str, torch.Tensor] = {}
    hessian_map: Dict[str, torch.Tensor] = {}
    sample_map: Dict[str, torch.Tensor] = {}
    canonical_h_by_sig: Dict[Tuple[int, ...], torch.Tensor] = {}

    for full, _loc, _mod in stage_linears:
        cnt = tok_counts[full]
        if cnt <= 0:
            continue
        if need_rms:
            act_rms_map[full] = torch.sqrt((sq_sums[full] / float(cnt)).clamp_min(1e-16)).to(dtype=torch.float32)
        if need_hessian:
            sig_key = tuple(input_sigs[full])
            if sig_key in canonical_h_by_sig:
                hessian_map[full] = canonical_h_by_sig[sig_key]
            else:
                g = gram_sums[full]
                if g is not None:
                    if g.is_cuda:
                        denom = torch.tensor(float(cnt), dtype=torch.float64, device=g.device)
                        h = g / denom
                        h_sym = (0.5 * (h + h.transpose(0, 1))).contiguous()
                    else:
                        h = g / float(cnt)
                        h_sym = (0.5 * (h + h.transpose(0, 1))).contiguous()
                    canonical_h_by_sig[sig_key] = h_sym
                    hessian_map[full] = h_sym
                    gram_sums[full] = None
        if need_sample and sample_bufs[full]:
            sample_map[full] = torch.cat(sample_bufs[full], dim=0).contiguous()

    return act_rms_map, hessian_map, sample_map


def _accum_gram_and_sq(
    x_2d: torch.Tensor,
    *,
    fast: bool,
    fast_dt: torch.dtype,
    need_hessian: bool,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Compute ``(sq_sum [K] fp64 CPU, gram [K, K] or None)`` obeying ``math_mode``."""
    if fast:
        x_t = x_2d.to(dtype=fast_dt)
        b_sq = fast_sum_rows((x_t * x_t).transpose(0, 1), dtype=torch.float64).cpu()
        b_gram = fast_mm(x_t.transpose(0, 1), x_t) if need_hessian else None
        return b_sq, b_gram
    use_gpu = (
        x_2d.is_cuda
        and ordered_sum_hip.is_available(x_2d.device)
        and (not need_hessian or ordered_gemm_hip.is_available(x_2d.device))
    )
    if use_gpu:
        x_f64_d = x_2d.to(dtype=torch.float64).contiguous()
        b_sq = sum64_rows((x_f64_d * x_f64_d).transpose(0, 1).contiguous()).cpu()
        b_gram = mm64(x_f64_d.transpose(0, 1).contiguous(), x_f64_d).cpu() if need_hessian else None
        return b_sq, b_gram
    x_f64 = x_2d.to(device="cpu", dtype=torch.float64).contiguous()
    b_sq = sum64_rows((x_f64 * x_f64).transpose(0, 1).contiguous())
    b_gram = mm64(x_f64.transpose(0, 1).contiguous(), x_f64) if need_hessian else None
    return b_sq, b_gram


def _collect_moe_gate_up_calibration(
    block: nn.Module,
    experts_mod: nn.Module,
    hiddens: Sequence[torch.Tensor],
    kwargs_list: Sequence[Mapping[str, Any]],
    cfg: SRDConfig,
    compute_device: torch.device,
    *,
    need_rms: bool,
    need_hessian: bool,
    shrinkage_factor: float = 0.5,
) -> Tuple[List[Optional[torch.Tensor]], List[Optional[torch.Tensor]], np.ndarray]:
    """Collect per-expert ``(act_rms_list, hessian_list, hit_counts)`` for split ``gate`` & ``up``.

    Applies shrinkage toward the shared pre-router input Hessian ``H_shared`` with
    weight ``alpha_e = n_e / (n_e + shrinkage_factor * H)`` so cold or zero-hit
    experts still receive a well-conditioned full-rank Hessian.
    """
    E = int(experts_mod.gate_up_proj.shape[0])
    H = int(experts_mod.gate_up_proj.shape[2])
    if not (need_rms or need_hessian):
        return [None] * E, [None] * E, np.zeros(E, dtype=np.int64)

    max_tokens = int(cfg.max_calib_tokens)
    fast = is_fast_math(cfg.math_mode)
    fast_dt = math_dtype(cfg.math_mode)

    shared_sq = torch.zeros((H,), dtype=torch.float64)
    shared_gram: Optional[torch.Tensor] = (
        torch.zeros((H, H), dtype=fast_dt if fast else torch.float64, device=compute_device if fast else "cpu")
        if need_hessian
        else None
    )
    shared_cnt = 0

    exp_sq = torch.zeros((E, H), dtype=torch.float64)
    exp_gram: Optional[torch.Tensor] = (
        torch.zeros((E, H, H), dtype=fast_dt if fast else torch.float64, device=compute_device if fast else "cpu")
        if need_hessian
        else None
    )
    exp_cnt = np.zeros(E, dtype=np.int64)

    def _pre_hook(_mod: nn.Module, inputs: Tuple[Any, ...]) -> None:
        nonlocal shared_cnt
        if shared_cnt >= max_tokens or len(inputs) < 3:
            return
        x, top_k_index, _top_k_weights = inputs[0], inputs[1], inputs[2]
        x_det = x.detach().reshape(-1, H)
        remaining = max_tokens - shared_cnt
        take = min(int(x_det.shape[0]), remaining)
        if take <= 0:
            return
        x_slice = x_det[:take]
        idx_slice = top_k_index.detach()[:take]

        b_sq, b_gram = _accum_gram_and_sq(x_slice, fast=fast, fast_dt=fast_dt, need_hessian=need_hessian)
        shared_sq.add_(b_sq)
        if shared_gram is not None and b_gram is not None:
            shared_gram.add_(b_gram)
        shared_cnt += take

        mask = F.one_hot(idx_slice, num_classes=E + 1).permute(2, 1, 0)  # [E+1, top_k, take]
        hit = torch.greater(mask.sum(dim=(-1, -2)), 0).nonzero()
        for e_t in hit:
            e = int(e_t[0].item())
            if e >= E:
                continue
            _, tok_idx = torch.where(mask[e])
            xe = x_slice[tok_idx]
            ne = int(xe.shape[0])
            if ne <= 0:
                continue
            e_sq, e_g = _accum_gram_and_sq(xe, fast=fast, fast_dt=fast_dt, need_hessian=need_hessian)
            exp_sq[e].add_(e_sq)
            if exp_gram is not None and e_g is not None:
                exp_gram[e].add_(e_g)
            exp_cnt[e] += ne

    handle = experts_mod.register_forward_pre_hook(_pre_hook)
    try:
        with torch.no_grad():
            for hs, kw in zip(hiddens, kwargs_list):
                if shared_cnt >= max_tokens:
                    break
                _call_block(block, hs, kw, compute_device)
    finally:
        handle.remove()

    rms_list: List[Optional[torch.Tensor]] = [None] * E
    hess_list: List[Optional[torch.Tensor]] = [None] * E
    if shared_cnt <= 0:
        return rms_list, hess_list, exp_cnt

    shared_sq_mean = shared_sq / float(shared_cnt)
    H_shared: Optional[torch.Tensor] = None
    if shared_gram is not None:
        h_s = shared_gram / float(shared_cnt)
        H_shared = (0.5 * (h_s + h_s.transpose(0, 1))).to(dtype=torch.float64 if not fast else fast_dt).contiguous()

    shrink_k = max(0.0, float(shrinkage_factor)) * float(H)
    for e in range(E):
        ne = int(exp_cnt[e])
        if ne <= 0:
            alpha = 0.0
        elif shrink_k <= 0.0:
            alpha = 1.0
        else:
            alpha = float(ne) / (float(ne) + shrink_k)

        if need_rms:
            if ne <= 0:
                sq_eff = shared_sq_mean
            elif alpha >= 1.0:
                sq_eff = exp_sq[e] / float(ne)
            else:
                sq_eff = alpha * (exp_sq[e] / float(ne)) + (1.0 - alpha) * shared_sq_mean
            rms_list[e] = torch.sqrt(sq_eff.clamp_min(1e-16)).to(dtype=torch.float32)

        if need_hessian and exp_gram is not None and H_shared is not None:
            if ne <= 0:
                hess_list[e] = H_shared
            else:
                h_e = exp_gram[e] / float(ne)
                h_e = 0.5 * (h_e + h_e.transpose(0, 1))
                if alpha < 1.0:
                    h_e = alpha * h_e + (1.0 - alpha) * H_shared
                hess_list[e] = h_e.contiguous()

    return rms_list, hess_list, exp_cnt


def _collect_moe_down_calibration(
    block: nn.Module,
    experts_mod: nn.Module,
    hiddens: Sequence[torch.Tensor],
    kwargs_list: Sequence[Mapping[str, Any]],
    cfg: SRDConfig,
    compute_device: torch.device,
    *,
    need_rms: bool,
    need_hessian: bool,
    min_down_tokens: int = 64,
) -> Tuple[List[Optional[torch.Tensor]], List[Optional[torch.Tensor]], np.ndarray]:
    """Collect per-expert ``(act_rms_list, hessian_list, hit_counts)`` for ``down_proj``.

    Runs AFTER quantized ``gate`` and ``up`` weights have been written back into
    ``experts_mod.gate_up_proj`` so ``down_proj`` observes error-propagated
    ``act_fn(gate) * up`` activations. Experts with ``n_e < min_down_tokens``
    fall back to ``hessian=None`` (RTN) to avoid singular rank-deficient LDLQ.
    """
    E = int(experts_mod.down_proj.shape[0])
    I_dim = int(experts_mod.down_proj.shape[2])
    H = int(experts_mod.gate_up_proj.shape[2])
    if not (need_rms or need_hessian):
        return [None] * E, [None] * E, np.zeros(E, dtype=np.int64)

    max_tokens = int(cfg.max_calib_tokens)
    fast = is_fast_math(cfg.math_mode)
    fast_dt = math_dtype(cfg.math_mode)

    seen_tokens = 0
    exp_sq = torch.zeros((E, I_dim), dtype=torch.float64)
    exp_gram: Optional[torch.Tensor] = (
        torch.zeros((E, I_dim, I_dim), dtype=fast_dt if fast else torch.float64, device=compute_device if fast else "cpu")
        if need_hessian
        else None
    )
    exp_cnt = np.zeros(E, dtype=np.int64)

    def _pre_hook(_mod: nn.Module, inputs: Tuple[Any, ...]) -> None:
        nonlocal seen_tokens
        if seen_tokens >= max_tokens or len(inputs) < 3:
            return
        x, top_k_index, _top_k_weights = inputs[0], inputs[1], inputs[2]
        x_det = x.detach().reshape(-1, H)
        remaining = max_tokens - seen_tokens
        take = min(int(x_det.shape[0]), remaining)
        if take <= 0:
            return
        x_slice = x_det[:take]
        idx_slice = top_k_index.detach()[:take]
        seen_tokens += take

        mask = F.one_hot(idx_slice, num_classes=E + 1).permute(2, 1, 0)
        hit = torch.greater(mask.sum(dim=(-1, -2)), 0).nonzero()
        for e_t in hit:
            e = int(e_t[0].item())
            if e >= E:
                continue
            _, tok_idx = torch.where(mask[e])
            cur = x_slice[tok_idx]
            ne = int(cur.shape[0])
            if ne <= 0:
                continue
            g, u = F.linear(cur, experts_mod.gate_up_proj[e]).chunk(2, dim=-1)
            mid = experts_mod.act_fn(g) * u
            e_sq, e_g = _accum_gram_and_sq(mid, fast=fast, fast_dt=fast_dt, need_hessian=need_hessian)
            exp_sq[e].add_(e_sq)
            if exp_gram is not None and e_g is not None:
                exp_gram[e].add_(e_g)
            exp_cnt[e] += ne

    handle = experts_mod.register_forward_pre_hook(_pre_hook)
    try:
        with torch.no_grad():
            for hs, kw in zip(hiddens, kwargs_list):
                if seen_tokens >= max_tokens:
                    break
                _call_block(block, hs, kw, compute_device)
    finally:
        handle.remove()

    rms_list: List[Optional[torch.Tensor]] = [None] * E
    hess_list: List[Optional[torch.Tensor]] = [None] * E
    min_tok = max(1, int(min_down_tokens))

    for e in range(E):
        ne = int(exp_cnt[e])
        if ne <= 0:
            continue
        if need_rms:
            rms_list[e] = torch.sqrt((exp_sq[e] / float(ne)).clamp_min(1e-16)).to(dtype=torch.float32)
        if need_hessian and exp_gram is not None and ne >= min_tok:
            h_e = exp_gram[e] / float(ne)
            h_e = 0.5 * (h_e + h_e.transpose(0, 1))
            hess_list[e] = h_e.contiguous()

    return rms_list, hess_list, exp_cnt


def _quantize_experts_projection_multi_gpu(
    W_3d: torch.Tensor,
    tp_i8: np.ndarray,
    cfg: SRDConfig,
    *,
    full_proj_name: str,
    act_rms_list: Sequence[Optional[torch.Tensor]],
    hessian_list: Sequence[Optional[torch.Tensor]],
    row_sensitivity_2d: Optional[torch.Tensor],
    worker_devices: Sequence[torch.device],
    device_contexts: Mapping[torch.device, DeviceQuantContext],
    lib: Any,
) -> List[QuantizedSRDWeight]:
    """Expert-sharded multi-GPU quantization of ``W_3d [E, N, K]``.

    Partitions experts ``0..E-1`` evenly across ``worker_devices`` so each GPU
    quantizes its shard independently with zero inter-expert synchronization.
    In ``math_mode="exact"``, every expert produces 0-ULP bit-identical output
    to 1-GPU execution.
    """
    E = int(W_3d.shape[0])
    W_cpu = W_3d.detach().to(device="cpu").contiguous()
    results: List[Optional[QuantizedSRDWeight]] = [None] * E

    n_workers = max(1, min(len(worker_devices), E))
    edges = np.linspace(0, E, n_workers + 1, dtype=np.int64)
    shards: List[Tuple[torch.device, int, int]] = []
    for w_idx in range(n_workers):
        e0, e1 = int(edges[w_idx]), int(edges[w_idx + 1])
        if e0 < e1:
            shards.append((worker_devices[w_idx], e0, e1))

    def _run_shard(dev: torch.device, e0: int, e1: int) -> None:
        if dev.type == "cuda":
            torch.cuda.set_device(dev)
        ctx_map = {dev: device_contexts[dev]} if dev in device_contexts else None
        for e in range(e0, e1):
            sens_e: Optional[torch.Tensor] = None
            if row_sensitivity_2d is not None:
                cand = row_sensitivity_2d[e]
                if not is_degenerate_sensitivity(cand):
                    sens_e = cand
            h_e = hessian_list[e]
            if h_e is not None and dev.type == "cuda" and h_e.device != dev:
                h_e = h_e.to(device=dev)
            q_e = quantize_linear_weight(
                W_cpu[e],
                tp_i8,
                cfg,
                act_rms=act_rms_list[e],
                hessian=h_e,
                row_sensitivity=sens_e,
                layer_name=f"{full_proj_name}.e{e}",
                lib=lib,
                worker_devices=[dev],
                device_contexts=ctx_map,
            )
            results[e] = q_e
            if h_e is not None and h_e is not hessian_list[e]:
                del h_e

    if len(shards) == 1:
        _run_shard(*shards[0])
    else:
        with ThreadPoolExecutor(max_workers=len(shards)) as pool:
            futs = [pool.submit(_run_shard, d, e0, e1) for d, e0, e1 in shards]
            for fut in futs:
                fut.result()

    out: List[QuantizedSRDWeight] = []
    for e, r in enumerate(results):
        if r is None:
            raise RuntimeError(f"Missing quantized result for {full_proj_name}.e{e}")
        out.append(r)
    return out


def _pack_quantized_layer_tensors_and_meta(
    name: str,
    q: QuantizedSRDWeight,
    *,
    bias: Optional[torch.Tensor],
    layer_stat: Mapping[str, Any],
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    """Serialize one ``QuantizedSRDWeight`` in exact ``srd_v1`` export schema."""
    tensors: Dict[str, torch.Tensor] = {}
    pay_i32 = torch.from_numpy(np.ascontiguousarray(q.payloads).view(np.int32).copy())
    het_bands = q.band_scales is not None
    scales_t = (
        torch.ones(
            (1,),
            dtype=torch.float16 if np.asarray(q.band_scales[0]).dtype == np.float16 else torch.float32,
        )
        if het_bands and q.band_scales
        else torch.from_numpy(np.ascontiguousarray(q.scales).copy())
    )
    N, K = int(q.w_hat.shape[0]), int(q.w_hat.shape[1])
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
        tensors[f"{name}.inv_row_perm"] = torch.from_numpy(np.ascontiguousarray(q.inv_row_perm, dtype=np.int64).copy())
    if q.act_mu is not None:
        tensors[f"{name}.act_mu"] = torch.from_numpy(np.ascontiguousarray(q.act_mu, dtype=np.float32).copy())
    if q.mean_bias is not None:
        tensors[f"{name}.mean_bias"] = torch.from_numpy(np.ascontiguousarray(q.mean_bias, dtype=np.float32).copy())
    if het_bands and q.band_scales is not None:
        for idx, bs in enumerate(q.band_scales):
            tensors[f"{name}.band_scales_{idx}"] = torch.from_numpy(np.ascontiguousarray(bs).copy())
    has_bias = bias is not None
    if has_bias:
        assert bias is not None
        tensors[f"{name}.bias"] = bias.detach().cpu().contiguous()

    scale_dtype = "fp16" if scales_t.dtype == torch.float16 else "fp32"
    if q.dense_scales is not None and scales_t.numel() == 0:
        scale_dtype = "fp16" if np.asarray(q.dense_scales).dtype == np.float16 else "fp32"

    rot_scale_dtype = scale_dtype
    if q.su is not None:
        rot_scale_dtype = "fp16" if np.asarray(q.su).dtype == np.float16 else "fp32"
    elif q.sv is not None:
        rot_scale_dtype = "fp16" if np.asarray(q.sv).dtype == np.float16 else "fp32"

    meta: Dict[str, Any] = {
        "in_features": K,
        "out_features": N,
        "dmode": int(q.dmode),
        "scale_mode": str(q.scale_mode),
        "scale_dtype": scale_dtype,
        "rot_scale_dtype": rot_scale_dtype,
        "group_size": int(q.group_size),
        "has_s_in": q.s_in is not None,
        "has_bias": has_bias,
        "had_k": int(q.had_k),
        "had_n": int(q.had_n),
        "has_su": q.su is not None,
        "has_sv": q.sv is not None,
        "dense_rows": dense_rows,
        "has_inv_row_perm": q.inv_row_perm is not None,
        "has_act_mu": q.act_mu is not None,
        "has_mean_bias": q.mean_bias is not None,
        "band_meta": q.band_meta,
        "band_align": q.band_align,
        "heterogeneous_bands": het_bands,
        "effective_bpw": float(q.effective_bpw()),
        "mse": float(q.mse),
        "nmse": float(q.nmse),
        "sqnr_db": float(q.sqnr_db),
    }
    meta.update(dict(layer_stat))
    return tensors, meta


def _pack_quantized_experts_tensors_and_meta(
    name: str,
    gate_list: Sequence[QuantizedSRDWeight],
    up_list: Sequence[QuantizedSRDWeight],
    down_list: Sequence[QuantizedSRDWeight],
    tp_biased_u32: np.ndarray,
    *,
    act_name: str,
    expert_stat: Mapping[str, Any],
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any], SRDExperts]:
    """Stack split MoE experts into packed 3D ``SRDExperts`` tensors + metadata."""
    packed_mod = SRDExperts.from_quantized_lists(
        gate_list, up_list, down_list, tp_biased_u32, act_name=act_name
    )
    tensors: Dict[str, torch.Tensor] = {}
    g_t, g_m = _pack_stacked_linear_module(f"{name}.gate_proj", packed_mod.gate_proj)
    u_t, u_m = _pack_stacked_linear_module(f"{name}.up_proj", packed_mod.up_proj)
    d_t, d_m = _pack_stacked_linear_module(f"{name}.down_proj", packed_mod.down_proj)
    tensors.update(g_t)
    tensors.update(u_t)
    tensors.update(d_t)
    meta: Dict[str, Any] = {
        "num_experts": int(packed_mod.num_experts),
        "hidden_dim": int(packed_mod.hidden_dim),
        "intermediate_dim": int(packed_mod.intermediate_dim),
        "act_name": str(act_name),
        "effective_bpw": float(packed_mod.effective_bpw()),
        "gate_proj": g_m,
        "up_proj": u_m,
        "down_proj": d_m,
        "stats": dict(expert_stat),
    }
    return tensors, meta, packed_mod


def _resolve_sensitivity_map(
    cfg: SRDConfig,
    explicit_sensitivity: Optional[SensitivityResult | Mapping[str, torch.Tensor]],
) -> Dict[str, torch.Tensor]:
    if explicit_sensitivity is not None:
        raw = (
            explicit_sensitivity.diag_ho
            if isinstance(explicit_sensitivity, SensitivityResult)
            else explicit_sensitivity
        )
        return {
            str(k): torch.as_tensor(v, dtype=torch.float64).detach().cpu().contiguous()
            for k, v in raw.items()
        }
    if cfg.sensitivity_path is not None:
        res = load_sensitivity(cfg.sensitivity_path)
        return {str(k): v.detach().cpu().contiguous() for k, v in res.diag_ho.items()}
    return {}


def _extract_batch_input_ids(batch: Any) -> Optional[torch.Tensor]:
    if isinstance(batch, Document):
        return batch.ids
    if isinstance(batch, Mapping):
        ids = batch.get("input_ids")
        if isinstance(ids, torch.Tensor):
            return ids
    if isinstance(batch, torch.Tensor) and batch.dtype in (torch.int32, torch.int64):
        return batch
    return None


def _capture_streaming_global_sensitivity_for_model(
    model: nn.Module,
    blocks: nn.ModuleList,
    block_list_path: str,
    cfg: SRDConfig,
    hiddens: Sequence[torch.Tensor],
    kwargs_list: Sequence[Mapping[str, Any]],
    *,
    compute_device: torch.device,
    lazy_handle: Optional[LazyHFModelHandle] = None,
    input_ids_list: Optional[Sequence[Optional[torch.Tensor]]] = None,
    max_tokens: Optional[int] = 16384,
    chunk_batches: int = 8,
    loss_mode: str = "true_fisher",
    seed: int = 2026,
    progress: Optional[Callable[[str], None]] = None,
) -> SensitivityResult:
    """Run block-checkpointed streaming Global True-Fisher sensitivity on ``model``."""
    post_norms, head_entry = resolve_model_tail_modules(model, block_list_path)
    if head_entry is None:
        raise RuntimeError("No lm_head module found for global streaming sensitivity")

    def _select_targets(blk: nn.Module, blk_prefix: str):
        return (
            _select_block_linears(blk, blk_prefix, cfg),
            _select_block_experts(blk, blk_prefix, cfg),
        )

    def _load_block(b_idx: int, blk: nn.Module, target_dev: torch.device) -> Any:
        if lazy_handle is not None:
            _load_prefix_from_safetensors(
                model,
                f"{block_list_path}.{b_idx}",
                lazy_handle.model_dir,
                lazy_handle.weight_map,
                device=target_dev,
                dtype=lazy_handle.dtype,
            )
            return "lazy"
        orig_dev = _infer_non_meta_device(blk)
        if orig_dev != target_dev:
            _move_block_respecting_no_placement(blk, model, target_dev)
        return orig_dev

    def _release_block(_b_idx: int, blk: nn.Module, state: Any) -> None:
        if state == "lazy":
            _release_module_to_meta(blk)
            gc.collect()
        elif isinstance(state, torch.device) and state != compute_device:
            _move_block_respecting_no_placement(blk, model, state)

    def _load_tail(target_dev: torch.device) -> Any:
        if lazy_handle is not None:
            loaded_mods: List[nn.Module] = []
            for pfx, mod in post_norms:
                _load_prefix_from_safetensors(
                    model,
                    pfx,
                    lazy_handle.model_dir,
                    lazy_handle.weight_map,
                    device=target_dev,
                    dtype=lazy_handle.dtype,
                )
                loaded_mods.append(mod)
            head_pfx, head_mod = head_entry
            n_head = _load_prefix_from_safetensors(
                model,
                head_pfx,
                lazy_handle.model_dir,
                lazy_handle.weight_map,
                device=target_dev,
                dtype=lazy_handle.dtype,
            )
            if n_head == 0:
                # Tied embeddings fallback: load embed_tokens.weight into lm_head.weight.
                emb_key = next(
                    (k for k in lazy_handle.weight_map if k.endswith("embed_tokens.weight")),
                    None,
                )
                if emb_key is None:
                    raise RuntimeError(
                        f"Could not load tail head {head_pfx!r} or tied embed_tokens.weight from safetensors"
                    )
                shard_path = lazy_handle.model_dir / lazy_handle.weight_map[emb_key]
                with safe_open(str(shard_path), framework="pt", device="cpu") as f:
                    w = f.get_tensor(emb_key)
                if lazy_handle.dtype is not None and w.is_floating_point() and w.dtype != lazy_handle.dtype:
                    w = w.to(dtype=lazy_handle.dtype)
                head_mod._parameters["weight"] = nn.Parameter(
                    w.to(device=target_dev).contiguous(), requires_grad=False
                )
            loaded_mods.append(head_mod)
            return ("lazy", loaded_mods)

        saved: List[Tuple[nn.Module, torch.device]] = []
        seen: set[int] = set()
        for _pfx, mod in (*post_norms, head_entry):
            if id(mod) in seen:
                continue
            seen.add(id(mod))
            orig_d = _infer_non_meta_device(mod)
            saved.append((mod, orig_d))
            if orig_d != target_dev:
                mod.to(target_dev)
        return ("moved", saved)

    def _release_tail(state: Any) -> None:
        if not isinstance(state, tuple) or len(state) != 2:
            return
        kind, payload = state
        if kind == "lazy":
            for mod in payload:
                _release_module_to_meta(mod)
            gc.collect()
        elif kind == "moved":
            for mod, orig_d in payload:
                if orig_d != compute_device:
                    mod.to(orig_d)

    return capture_streaming_output_sensitivity(
        model,
        blocks,
        block_list_path,
        hiddens,
        kwargs_list,
        _call_block,
        _select_targets,
        device=compute_device,
        load_block_fn=_load_block,
        release_block_fn=_release_block,
        load_tail_fn=_load_tail,
        release_tail_fn=_release_tail,
        input_ids_list=input_ids_list,
        max_tokens=max_tokens,
        chunk_batches=chunk_batches,
        loss_mode=loss_mode,
        seed=seed,
        math_mode=cfg.math_mode,
        progress=progress,
    )


def quantize_model_streaming(
    model: nn.Module,
    cfg: SRDConfig,
    calib_data: Iterable[Any],
    *,
    devices: Optional[Sequence[str | torch.device]] = None,
    checkpoint_dir: Optional[str | Path] = None,
    resume: bool = True,
    export_dir: Optional[str | Path] = None,
    sensitivity: Optional[SensitivityResult | Mapping[str, torch.Tensor]] = None,
    global_sensitivity: Optional[bool] = None,
    global_sensitivity_tokens: Optional[int] = 16384,
    global_sensitivity_chunk_batches: int = 8,
    global_sensitivity_loss_mode: str = "true_fisher",
    global_sensitivity_seed: int = 2026,
    local_sensitivity: bool = False,
    local_sensitivity_tokens: Optional[int] = None,
    local_sensitivity_probes: int = 1,
    local_sensitivity_seed: int = 2026,
    moe_shrinkage_factor: float = 0.5,
    moe_min_down_tokens: int = 64,
    separate_engram: bool = True,
    separate_mtp: bool = True,
    separate_vision: bool = True,
    exclude_mtp: bool = False,
    block_list_path: Optional[str] = None,
    block_propagation: bool = True,
    intra_block_propagation: bool = True,
    release_block_weights: bool = False,
    lazy_handle: Optional[LazyHFModelHandle] = None,
    max_blocks: Optional[int] = None,
    keep_quantized_weights: bool = False,
    progress: Optional[Callable[[str], None]] = None,
) -> StreamingResult:
    """Quantize decoder blocks sequentially with full error propagation and multi-GPU parallelism.

    Supports both Dense 2D ``nn.Linear`` layers (row-sharded multi-GPU) and 3D
    fused MoE ``Experts`` banks (logically split ``gate``/``up``/``down``,
    expert-sharded multi-GPU, shrinkage for cold experts). When ``cfg.use_n_banding``
    is enabled and no explicit sensitivity map or legacy ``local_sensitivity=True``
    is supplied, automatically captures exact block-checkpointed streaming Global
    True-Fisher sensitivity (``global_sensitivity=True`` by default).
    """
    t_all = time.perf_counter()
    log = progress or (lambda msg: print(msg, flush=True) if cfg.verbose else None)

    if devices is not None and len(devices) > 0:
        worker_devices: List[torch.device] = []
        for raw_d in devices:
            d = torch.device(raw_d)
            if d not in worker_devices:
                worker_devices.append(d)
    else:
        worker_devices = [torch.device(cfg.device)]
    compute_device = worker_devices[0]

    b_path, blocks = find_decoder_blocks(model, block_list_path=block_list_path)
    num_blocks = len(blocks)

    ckpt_root = Path(checkpoint_dir) if checkpoint_dir is not None else None
    blocks_dir = ckpt_root / "blocks" if ckpt_root is not None else None
    state_dir = ckpt_root / "state" if ckpt_root is not None else None
    manifest_path = ckpt_root / "manifest.json" if ckpt_root is not None else None
    codebook_ckpt_path = ckpt_root / "codebook.npy" if ckpt_root is not None else None

    cfg_hash = _cfg_resume_hash(cfg)
    completed_blocks: List[int] = []
    resumed_blocks: List[int] = []
    layer_stats: Dict[str, Dict[str, Any]] = {}
    quantized_weights: Dict[str, QuantizedSRDWeight] = {}
    block_finetune_stats: Dict[int, Dict[str, Any]] = {}

    # 1. Load or train shared codebook (reusing checkpoint_dir/codebook.npy on resume).
    effective_cb_path = (
        str(codebook_ckpt_path)
        if (resume and codebook_ckpt_path is not None and codebook_ckpt_path.is_file())
        else cfg.codebook_path
    )
    _, tp_i8 = load_or_train_codebook(
        effective_cb_path,
        cfg.resolved_base_scale(),
        cfg.resolved_sp(),
        seed=cfg.codebook_seed,
        n_samples=cfg.codebook_samples,
        iters=cfg.codebook_iters,
        device=str(compute_device),
    )
    tp_biased_u32 = pack_biased_tp_u32(tp_i8)

    # 2. Check existing checkpoint manifest for safe resume.
    start_block = 0
    if ckpt_root is not None:
        assert blocks_dir is not None and state_dir is not None
        assert manifest_path is not None and codebook_ckpt_path is not None
        blocks_dir.mkdir(parents=True, exist_ok=True)
        state_dir.mkdir(parents=True, exist_ok=True)
        if not codebook_ckpt_path.is_file():
            _atomic_save_npy(np.asarray(tp_i8, dtype=np.int8), codebook_ckpt_path)

        if resume and manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest.get("manifest_version") != STREAMING_MANIFEST_VERSION:
                raise ValueError(f"Unsupported streaming manifest version: {manifest.get('manifest_version')!r}")
            if manifest.get("config_hash") != cfg_hash:
                raise ValueError(
                    "Checkpoint config_hash mismatch on resume. "
                    "Use a fresh checkpoint_dir or pass resume=False."
                )
            if manifest.get("block_list_path") != b_path or int(manifest.get("num_blocks", -1)) != num_blocks:
                raise ValueError("Checkpoint model block structure mismatch on resume.")
            while start_block < num_blocks:
                b_st = blocks_dir / f"block_{start_block:04d}.safetensors"
                b_js = blocks_dir / f"block_{start_block:04d}.json"
                if b_st.is_file() and b_js.is_file():
                    b_meta = json.loads(b_js.read_text(encoding="utf-8"))
                    layer_stats.update(b_meta.get("layer_stats", {}))
                    if "block_finetune" in b_meta:
                        block_finetune_stats[start_block] = b_meta["block_finetune"]
                    completed_blocks.append(start_block)
                    resumed_blocks.append(start_block)
                    start_block += 1
                else:
                    break
            if start_block > 0 and start_block < num_blocks:
                state_file = state_dir / f"hidden_after_{start_block - 1:04d}.pt"
                if not state_file.is_file():
                    raise FileNotFoundError(
                        f"Cannot resume at block {start_block}: missing state snapshot {state_file}"
                    )

    # 3. Pre-build per-GPU LUTs and tp_biased buffers once on main thread.
    lib = load_srd_lib()
    device_contexts = build_device_quant_contexts(tp_i8, cfg, worker_devices, lib=lib)
    sensitivity_map = _resolve_sensitivity_map(cfg, sensitivity) if cfg.use_n_banding else {}

    global_sens_ckpt_path = ckpt_root / "global_sensitivity.pt" if ckpt_root is not None else None
    if global_sensitivity is None:
        use_global_sensitivity = bool(
            cfg.use_n_banding and not local_sensitivity and not sensitivity_map
        )
    else:
        use_global_sensitivity = bool(global_sensitivity and cfg.use_n_banding and not sensitivity_map)

    if use_global_sensitivity and resume and global_sens_ckpt_path is not None and global_sens_ckpt_path.is_file():
        loaded_gs = load_sensitivity(global_sens_ckpt_path)
        sensitivity_map = {str(k): v.detach().cpu().contiguous() for k, v in loaded_gs.diag_ho.items()}
        log(
            f"[streaming] loaded cached global sensitivity ({len(sensitivity_map)} entries, "
            f"{loaded_gs.tokens} tokens) from {global_sens_ckpt_path}"
        )

    need_whitening = bool(
        cfg.use_act_whitening or any(bool(ov.get("use_act_whitening", False)) for ov in cfg.layer_overrides)
    )
    need_rms = bool(cfg.use_s_in or cfg.use_n_banding)
    need_hessian = bool(cfg.use_ldlq)
    need_sample = bool((cfg.use_s_in and cfg.s_in_auto_alpha) or need_whitening)

    # 4. Initialize or restore hidden_states + layer_kwargs entering `start_block`.
    hiddens: List[torch.Tensor] = []
    kwargs_list: List[Dict[str, Any]] = []
    input_ids_list: Optional[List[Optional[torch.Tensor]]] = None
    if start_block < num_blocks:
        if start_block > 0 and state_dir is not None:
            state_file = state_dir / f"hidden_after_{start_block - 1:04d}.pt"
            snap = torch.load(state_file, map_location="cpu", weights_only=False)
            hiddens = list(snap["hiddens"])
            kwargs_list = list(snap["kwargs_list"])
            log(f"[streaming] resumed at block {start_block}/{num_blocks} from {state_file}")
        else:
            calib_batches = _prepare_calib_batches(
                calib_data,
                max_batches=cfg.calib_batches,
                max_tokens=int(cfg.max_calib_tokens),
            )
            if not calib_batches:
                raise ValueError("calib_data produced zero calibration batches")
            input_ids_list = [_extract_batch_input_ids(b) for b in calib_batches]
            t_cap = time.perf_counter()
            hiddens, kwargs_list = capture_initial_block_inputs(
                model,
                blocks,
                calib_batches,
                block_list_path=b_path,
                lazy_handle=lazy_handle,
            )
            log(
                f"[streaming] captured initial inputs for {len(hiddens)} batch(es) "
                f"in {time.perf_counter() - t_cap:.2f}s (devices={[str(d) for d in worker_devices]}, "
                f"math_mode={cfg.math_mode}, global_sens={use_global_sensitivity}, "
                f"local_sens={local_sensitivity}, sens_mode={cfg.n_band_sensitivity_mode}, "
                f"block_prop={block_propagation}, intra_prop={intra_block_propagation})"
            )

        if use_global_sensitivity and not sensitivity_map:
            _, head_entry = resolve_model_tail_modules(model, b_path)
            if head_entry is None:
                if global_sensitivity is True:
                    raise RuntimeError(
                        "global_sensitivity=True was requested, but model has no lm_head module"
                    )
                log(
                    "[streaming] skipping automatic global sensitivity (no lm_head found on model); "
                    "falling back to proxy row sensitivity"
                )
            elif start_block > 0:
                log(
                    f"[streaming] skipping automatic global sensitivity on mid-run resume "
                    f"(start_block={start_block}, missing {global_sens_ckpt_path})"
                )
            else:
                t_gs = time.perf_counter()
                gs_res = _capture_streaming_global_sensitivity_for_model(
                    model,
                    blocks,
                    b_path,
                    cfg,
                    hiddens,
                    kwargs_list,
                    compute_device=compute_device,
                    lazy_handle=lazy_handle,
                    input_ids_list=input_ids_list,
                    max_tokens=global_sensitivity_tokens,
                    chunk_batches=global_sensitivity_chunk_batches,
                    loss_mode=global_sensitivity_loss_mode,
                    seed=global_sensitivity_seed,
                    progress=log,
                )
                sensitivity_map = {str(k): v.detach().cpu().contiguous() for k, v in gs_res.diag_ho.items()}
                if global_sens_ckpt_path is not None:
                    save_sensitivity(gs_res, global_sens_ckpt_path)
                log(
                    f"[streaming] captured streaming global sensitivity ({len(sensitivity_map)} entries, "
                    f"{gs_res.tokens} tokens, mode={gs_res.loss_mode}) in {time.perf_counter() - t_gs:.2f}s"
                )

    end_block = num_blocks if max_blocks is None else min(num_blocks, start_block + int(max_blocks))
    block_times: List[float] = []

    for b_idx in range(start_block, end_block):
        t_blk = time.perf_counter()
        block = blocks[b_idx]
        block_prefix = f"{b_path}.{b_idx}"

        orig_block_dev = _infer_non_meta_device(block) if lazy_handle is None else torch.device("cpu")
        if lazy_handle is not None:
            _load_prefix_from_safetensors(
                model,
                block_prefix,
                lazy_handle.model_dir,
                lazy_handle.weight_map,
                device=compute_device,
                dtype=lazy_handle.dtype,
            )
        elif orig_block_dev != compute_device:
            _move_block_respecting_no_placement(block, model, compute_device)
        block.eval()

        block_linears = _select_block_linears(block, block_prefix, cfg)
        block_experts = _select_block_experts(block, block_prefix, cfg)
        block_packed_tensors: Dict[str, torch.Tensor] = {}
        block_layer_meta: Dict[str, Dict[str, Any]] = {}
        block_experts_meta: Dict[str, Dict[str, Any]] = {}
        block_layer_stats: Dict[str, Dict[str, Any]] = {}
        packed_experts_to_install: List[Tuple[str, SRDExperts]] = []

        # If block_propagation=False, propagate through the UNQUANTIZED block first
        # so the next block still receives exact original-model activations.
        next_hiddens: Optional[List[torch.Tensor]] = None
        if not block_propagation and b_idx + 1 < num_blocks:
            with torch.no_grad():
                next_hiddens = [
                    _call_block(block, hs, kw, compute_device).detach().cpu().contiguous()
                    for hs, kw in zip(hiddens, kwargs_list)
                ]

        # PoC 1: Capture unquantized FP block outputs before stage quantization.
        fp_outputs: Optional[List[torch.Tensor]] = None
        block_q_weights: Dict[str, QuantizedSRDWeight] = {}
        block_orig_weights: Dict[str, torch.Tensor] = {}
        if cfg.use_block_finetune and block_linears:
            if next_hiddens is not None:
                fp_outputs = next_hiddens
            else:
                with torch.no_grad():
                    fp_outputs = [
                        _call_block(block, hs, kw, compute_device).detach().cpu().contiguous()
                        for hs, kw in zip(hiddens, kwargs_list)
                    ]

        # Optional Method B: block-local Hutchinson backward sensitivity for both linears & split experts.
        block_sens: Dict[str, torch.Tensor] = {}
        if cfg.use_n_banding and local_sensitivity and (block_linears or block_experts):
            t_sens = time.perf_counter()
            block_sens = capture_block_local_sensitivity(
                block,
                block_linears,
                block_experts,
                hiddens,
                kwargs_list,
                _call_block,
                device=compute_device,
                block_idx=b_idx,
                max_tokens=local_sensitivity_tokens,
                num_probes=local_sensitivity_probes,
                seed=local_sensitivity_seed,
                math_mode=cfg.math_mode,
            )
            if cfg.verbose:
                log(
                    f"  [b{b_idx:02d}] local sensitivity (Method B): {len(block_sens)} entries "
                    f"in {time.perf_counter() - t_sens:.2f}s"
                )

        # --- Part A: 2D nn.Linear stages (Attention / Shared Expert / Dense MLP) ---
        if block_linears:
            if intra_block_propagation:
                stages = discover_block_stages(block, block_linears, hiddens[0], kwargs_list[0], compute_device)
            else:
                stages = [list(block_linears)]

            for stage_idx, stage in enumerate(stages):
                act_rms_map, hessian_map, sample_map = _collect_stage_calibration(
                    block,
                    stage,
                    hiddens,
                    kwargs_list,
                    cfg,
                    compute_device,
                    need_rms=need_rms,
                    need_hessian=need_hessian,
                    need_sample=need_sample,
                )

                stage_ldl_cache: Dict[Any, Tuple[torch.Tensor, torch.Tensor]] = {}
                try:
                    for full_name, _local_name, lin_mod in stage:
                        t_l = time.perf_counter()
                        N, K = int(lin_mod.out_features), int(lin_mod.in_features)
                        orig_w_dev = lin_mod.weight.device
                        orig_w_dtype = lin_mod.weight.dtype
                        row_sens = sensitivity_map.get(full_name)
                        used_global_sens = False
                        used_local_sens = False
                        if row_sens is not None and not is_degenerate_sensitivity(row_sens) and int(row_sens.numel()) == N:
                            used_global_sens = True
                        else:
                            row_sens = None
                            if full_name in block_sens:
                                cand_s = block_sens[full_name]
                                if int(cand_s.numel()) == N and not is_degenerate_sensitivity(cand_s):
                                    row_sens = cand_s
                                    used_local_sens = True
                                elif cfg.verbose:
                                    log(
                                        f"  [b{b_idx:02d}] degenerate local sensitivity for {full_name} "
                                        f"(constant/non-informative); falling back to proxy row energy"
                                    )

                        if cfg.use_block_finetune:
                            block_orig_weights[full_name] = (
                                lin_mod.weight.detach().to(device="cpu", dtype=torch.float32).contiguous()
                            )
                        q = quantize_linear_weight(
                            lin_mod.weight,
                            tp_i8,
                            cfg,
                            act_rms=act_rms_map.get(full_name),
                            act_sample=sample_map.get(full_name),
                            hessian=hessian_map.get(full_name),
                            row_sensitivity=row_sens,
                            layer_name=full_name,
                            lib=lib,
                            ldl_cache=stage_ldl_cache,
                            worker_devices=worker_devices,
                            device_contexts=device_contexts,
                        )
                        elapsed_l = time.perf_counter() - t_l
                        eff_bpw = q.effective_bpw()

                        eff_cfg = cfg.resolve_for_layer(full_name)
                        dense_n = int(q.dense_q_i8.shape[0]) if q.dense_q_i8 is not None else 0
                        stat = {
                            "shape": [N, K],
                            "scale_mode": q.scale_mode,
                            "use_s_in": bool(q.s_in is not None),
                            "used_act_rms": full_name in act_rms_map,
                            "use_hadamard": bool(q.had_k > 1 or q.had_n > 1),
                            "had_k": int(q.had_k),
                            "had_n": int(q.had_n),
                            "use_ldlq": bool(eff_cfg.use_ldlq and full_name in hessian_map),
                            "math_mode": str(eff_cfg.math_mode),
                            "use_n_banding": bool(eff_cfg.use_n_banding),
                            "n_band_sensitivity_mode": str(eff_cfg.n_band_sensitivity_mode),
                            "used_global_sensitivity": bool(used_global_sens),
                            "used_local_sensitivity": bool(used_local_sens),
                            "dense_rows": dense_n,
                            "dense_frac": float(dense_n) / float(N) if N > 0 else 0.0,
                            "dense_outlier_frac": float(eff_cfg.n_band_dense_outlier_frac) if eff_cfg.use_n_banding else 0.0,
                            "effective_bpw": float(eff_bpw),
                            "mse": float(q.mse),
                            "nmse": float(q.nmse),
                            "sqnr_db": float(q.sqnr_db),
                            "elapsed_s": float(elapsed_l),
                            "stage_idx": int(stage_idx),
                        }
                        block_layer_stats[full_name] = stat
                        layer_stats[full_name] = stat

                        with torch.no_grad():
                            lin_mod.weight.data.copy_(q.w_hat.to(device=orig_w_dev, dtype=orig_w_dtype))

                        if ckpt_root is not None:
                            l_tensors, l_meta = _pack_quantized_layer_tensors_and_meta(
                                full_name, q, bias=lin_mod.bias, layer_stat=stat
                            )
                            block_packed_tensors.update(l_tensors)
                            block_layer_meta[full_name] = l_meta

                        if cfg.use_block_finetune:
                            block_q_weights[full_name] = q
                        if keep_quantized_weights or (
                            cfg.mode == "packed" and not release_block_weights and lazy_handle is None
                        ):
                            quantized_weights[full_name] = q

                        if cfg.verbose:
                            log(
                                f"  [b{b_idx:02d}/s{stage_idx}] {full_name} ({N}x{K}, bpw={eff_bpw:.4f}): "
                                f"SQNR={q.sqnr_db:.2f} dB, NMSE={q.nmse:.6f} ({elapsed_l:.2f}s)"
                            )
                finally:
                    stage_ldl_cache.clear()
                    hessian_map.clear()
                    act_rms_map.clear()
                    sample_map.clear()
                    if compute_device.type == "cuda":
                        torch.cuda.empty_cache()

        # --- Part B: 3D Fused MoE Experts (logically split gate/up -> down, expert-sharded multi-GPU) ---
        for full_exp, local_exp, exp_mod in block_experts:
            t_exp = time.perf_counter()
            E = int(exp_mod.gate_up_proj.shape[0])
            I_dim = int(exp_mod.gate_up_proj.shape[1]) // 2
            H_dim = int(exp_mod.gate_up_proj.shape[2])
            act_name = _infer_act_name(exp_mod.act_fn)
            orig_exp_dev = exp_mod.gate_up_proj.device
            orig_exp_dtype = exp_mod.gate_up_proj.dtype

            # Stage MoE-1: gate_proj [E, I, H] & up_proj [E, I, H]
            t_gu_cal = time.perf_counter()
            gu_rms, gu_hess, gu_hits = _collect_moe_gate_up_calibration(
                block,
                exp_mod,
                hiddens,
                kwargs_list,
                cfg,
                compute_device,
                need_rms=need_rms,
                need_hessian=need_hessian,
                shrinkage_factor=moe_shrinkage_factor,
            )
            t_gu_cal_s = time.perf_counter() - t_gu_cal

            w_gate_3d = exp_mod.gate_up_proj.detach()[:, :I_dim, :].contiguous()
            w_up_3d = exp_mod.gate_up_proj.detach()[:, I_dim:, :].contiguous()
            sens_gate = sensitivity_map.get(f"{full_exp}.gate_proj", block_sens.get(f"{full_exp}.gate_proj"))
            sens_up = sensitivity_map.get(f"{full_exp}.up_proj", block_sens.get(f"{full_exp}.up_proj"))

            t_gu_q = time.perf_counter()
            gate_list = _quantize_experts_projection_multi_gpu(
                w_gate_3d,
                tp_i8,
                cfg,
                full_proj_name=f"{full_exp}.gate_proj",
                act_rms_list=gu_rms,
                hessian_list=gu_hess,
                row_sensitivity_2d=sens_gate,
                worker_devices=worker_devices,
                device_contexts=device_contexts,
                lib=lib,
            )
            up_list = _quantize_experts_projection_multi_gpu(
                w_up_3d,
                tp_i8,
                cfg,
                full_proj_name=f"{full_exp}.up_proj",
                act_rms_list=gu_rms,
                hessian_list=gu_hess,
                row_sensitivity_2d=sens_up,
                worker_devices=worker_devices,
                device_contexts=device_contexts,
                lib=lib,
            )
            t_gu_q_s = time.perf_counter() - t_gu_q
            del gu_rms, gu_hess, w_gate_3d, w_up_3d
            if compute_device.type == "cuda":
                torch.cuda.empty_cache()

            # Write quantized gate & up back into gate_up_proj for intra-block error propagation to down_proj.
            if intra_block_propagation:
                with torch.no_grad():
                    for e in range(E):
                        exp_mod.gate_up_proj.data[e, :I_dim, :].copy_(
                            gate_list[e].w_hat.to(device=orig_exp_dev, dtype=orig_exp_dtype)
                        )
                        exp_mod.gate_up_proj.data[e, I_dim:, :].copy_(
                            up_list[e].w_hat.to(device=orig_exp_dev, dtype=orig_exp_dtype)
                        )

            # Stage MoE-2: down_proj [E, H, I] (sees quantized gate & up activations!)
            t_dn_cal = time.perf_counter()
            dn_rms, dn_hess, dn_hits = _collect_moe_down_calibration(
                block,
                exp_mod,
                hiddens,
                kwargs_list,
                cfg,
                compute_device,
                need_rms=need_rms,
                need_hessian=need_hessian,
                min_down_tokens=moe_min_down_tokens,
            )
            t_dn_cal_s = time.perf_counter() - t_dn_cal

            w_down_3d = exp_mod.down_proj.detach().contiguous()
            sens_down = sensitivity_map.get(f"{full_exp}.down_proj", block_sens.get(f"{full_exp}.down_proj"))

            t_dn_q = time.perf_counter()
            down_list = _quantize_experts_projection_multi_gpu(
                w_down_3d,
                tp_i8,
                cfg,
                full_proj_name=f"{full_exp}.down_proj",
                act_rms_list=dn_rms,
                hessian_list=dn_hess,
                row_sensitivity_2d=sens_down,
                worker_devices=worker_devices,
                device_contexts=device_contexts,
                lib=lib,
            )
            t_dn_q_s = time.perf_counter() - t_dn_q
            del dn_rms, dn_hess, w_down_3d
            if compute_device.type == "cuda":
                torch.cuda.empty_cache()

            # Write quantized weights back (also writes gate_up_proj if intra_block_propagation=False).
            with torch.no_grad():
                if not intra_block_propagation:
                    for e in range(E):
                        exp_mod.gate_up_proj.data[e, :I_dim, :].copy_(
                            gate_list[e].w_hat.to(device=orig_exp_dev, dtype=orig_exp_dtype)
                        )
                        exp_mod.gate_up_proj.data[e, I_dim:, :].copy_(
                            up_list[e].w_hat.to(device=orig_exp_dev, dtype=orig_exp_dtype)
                        )
                for e in range(E):
                    exp_mod.down_proj.data[e].copy_(
                        down_list[e].w_hat.to(device=orig_exp_dev, dtype=orig_exp_dtype)
                    )

            elapsed_exp = time.perf_counter() - t_exp
            all_sqnrs = [float(q.sqnr_db) for q in (*gate_list, *up_list, *down_list)]
            mean_g_sqnr = float(np.mean([q.sqnr_db for q in gate_list]))
            mean_u_sqnr = float(np.mean([q.sqnr_db for q in up_list]))
            mean_d_sqnr = float(np.mean([q.sqnr_db for q in down_list]))
            mean_exp_sqnr = float(np.mean(all_sqnrs))
            exp_stat: Dict[str, Any] = {
                "kind": "moe_experts_split",
                "num_experts": E,
                "hidden_dim": H_dim,
                "intermediate_dim": I_dim,
                "act_name": act_name,
                "math_mode": str(cfg.math_mode),
                "use_hadamard": bool(cfg.use_hadamard),
                "use_ldlq": bool(cfg.use_ldlq),
                "use_n_banding": bool(cfg.use_n_banding),
                "n_band_sensitivity_mode": str(cfg.n_band_sensitivity_mode),
                "used_global_sensitivity": bool(f"{full_exp}.gate_proj" in sensitivity_map),
                "used_local_sensitivity": bool(
                    f"{full_exp}.gate_proj" in block_sens and f"{full_exp}.gate_proj" not in sensitivity_map
                ),
                "sqnr_db": mean_exp_sqnr,
                "gate_sqnr_db": mean_g_sqnr,
                "up_sqnr_db": mean_u_sqnr,
                "down_sqnr_db": mean_d_sqnr,
                "min_sqnr_db": float(np.min(all_sqnrs)),
                "max_sqnr_db": float(np.max(all_sqnrs)),
                "hits_min": int(gu_hits.min()) if gu_hits.size else 0,
                "hits_median": float(np.median(gu_hits)) if gu_hits.size else 0.0,
                "hits_max": int(gu_hits.max()) if gu_hits.size else 0,
                "cold_zero": int((gu_hits == 0).sum()),
                "cold_down_fallback": int((dn_hits < int(moe_min_down_tokens)).sum()),
                "gate_up_calib_s": float(t_gu_cal_s),
                "gate_up_quant_s": float(t_gu_q_s),
                "down_calib_s": float(t_dn_cal_s),
                "down_quant_s": float(t_dn_q_s),
                "elapsed_s": float(elapsed_exp),
            }

            need_packed_exp = ckpt_root is not None or (
                cfg.mode == "packed" and not release_block_weights and lazy_handle is None
            )
            if need_packed_exp:
                e_tensors, e_meta, packed_exp_mod = _pack_quantized_experts_tensors_and_meta(
                    full_exp,
                    gate_list,
                    up_list,
                    down_list,
                    tp_biased_u32,
                    act_name=act_name,
                    expert_stat=exp_stat,
                )
                exp_stat["effective_bpw"] = float(e_meta["effective_bpw"])
                e_meta["stats"]["effective_bpw"] = float(e_meta["effective_bpw"])
                if ckpt_root is not None:
                    block_packed_tensors.update(e_tensors)
                    block_experts_meta[full_exp] = e_meta
                if cfg.mode == "packed" and not release_block_weights and lazy_handle is None:
                    packed_experts_to_install.append((local_exp, packed_exp_mod))
            else:
                exp_stat["effective_bpw"] = float(
                    np.mean([q.effective_bpw() for q in (*gate_list, *up_list, *down_list)])
                )

            block_layer_stats[full_exp] = exp_stat
            layer_stats[full_exp] = exp_stat

            if cfg.verbose:
                log(
                    f"  [b{b_idx:02d}/moe] {full_exp} (E={E}, I={I_dim}, H={H_dim}, "
                    f"bpw={exp_stat['effective_bpw']:.4f}): "
                    f"SQNR gate={mean_g_sqnr:.2f} up={mean_u_sqnr:.2f} down={mean_d_sqnr:.2f} dB "
                    f"(hits med={exp_stat['hits_median']:.0f}, zero={exp_stat['cold_zero']}, "
                    f"dn_rtn={exp_stat['cold_down_fallback']}, {elapsed_exp:.1f}s)"
                )

            del gate_list, up_list, down_list

        # PoC 1: Optional continuous-parameter finetuning against FP block output.
        if cfg.use_block_finetune and fp_outputs is not None and block_q_weights:
            t_ft = time.perf_counter()
            updated_q, ft_diag = finetune_decoder_block(
                block,
                block_linears,
                block_q_weights,
                hiddens,
                kwargs_list,
                fp_outputs,
                cfg,
                compute_device,
                tp_biased_u32=tp_biased_u32,
                call_block_fn=_call_block,
                orig_weights=block_orig_weights,
                lib=lib,
            )
            ft_diag["elapsed_s"] = float(time.perf_counter() - t_ft)
            block_finetune_stats[b_idx] = ft_diag
            if ft_diag.get("accepted", False):
                for full_name, _local_name, lin_mod in block_linears:
                    if full_name not in updated_q:
                        continue
                    q_new = updated_q[full_name]
                    stat = block_layer_stats[full_name]
                    stat["mse"] = float(q_new.mse)
                    stat["nmse"] = float(q_new.nmse)
                    stat["sqnr_db"] = float(q_new.sqnr_db)
                    stat["block_finetuned"] = True
                    block_layer_stats[full_name] = stat
                    layer_stats[full_name] = stat
                    if ckpt_root is not None:
                        l_tensors, l_meta = _pack_quantized_layer_tensors_and_meta(
                            full_name, q_new, bias=lin_mod.bias, layer_stat=stat
                        )
                        block_packed_tensors.update(l_tensors)
                        block_layer_meta[full_name] = l_meta
                    if keep_quantized_weights or (
                        cfg.mode == "packed" and not release_block_weights and lazy_handle is None
                    ):
                        quantized_weights[full_name] = q_new
            if cfg.verbose:
                log(
                    f"  [b{b_idx:02d}/ft] accepted={ft_diag['accepted']} "
                    f"mse={ft_diag['mse_before']:.4e}->{ft_diag['mse_after']:.4e} "
                    f"(gain={ft_diag['gain_db']:+.3f} dB, {ft_diag['elapsed_s']:.1f}s)"
                )
            block_q_weights.clear()
            block_orig_weights.clear()
            if fp_outputs is not next_hiddens:
                del fp_outputs
            fp_outputs = None
            if compute_device.type == "cuda":
                torch.cuda.empty_cache()

        # Propagate hidden_states through the fully quantized block for block b_idx + 1.
        if block_propagation and b_idx + 1 < num_blocks:
            with torch.no_grad():
                next_hiddens = [
                    _call_block(block, hs, kw, compute_device).detach().cpu().contiguous()
                    for hs, kw in zip(hiddens, kwargs_list)
                ]
        if next_hiddens is not None:
            hiddens = next_hiddens

        # Optional packed module replacement in-memory (after propagation via fast w_hat).
        if cfg.mode == "packed" and not release_block_weights and lazy_handle is None:
            for full_name, local_name, lin_mod in block_linears:
                q_mod = (
                    quantized_weights[full_name]
                    if keep_quantized_weights
                    else quantized_weights.pop(full_name)
                )
                packed_mod = SRDLinear.from_quantized(
                    q_mod,
                    tp_biased_u32,
                    bias=lin_mod.bias,
                    use_wmma=cfg.use_wmma,
                ).to(orig_block_dev)
                _set_submodule(block, local_name, packed_mod)
            for local_exp, packed_exp_mod in packed_experts_to_install:
                _set_submodule(block, local_exp, packed_exp_mod.to(orig_block_dev))

        # Release / return block off GPU (immediately frees Layer 1's 41 GB Engram on lazy load!).
        if lazy_handle is not None:
            _release_module_to_meta(block)
            gc.collect()
        elif release_block_weights:
            _release_quantized_linears_to_meta(block_linears)
            _release_quantized_experts_to_meta(block_experts)
            if orig_block_dev != compute_device:
                _move_block_respecting_no_placement(block, model, orig_block_dev)
        elif orig_block_dev != compute_device:
            _move_block_respecting_no_placement(block, model, orig_block_dev)
        if compute_device.type == "cuda":
            torch.cuda.empty_cache()

        # Atomically persist block checkpoint + latest propagated hidden_states snapshot.
        completed_blocks.append(b_idx)
        blk_elapsed = time.perf_counter() - t_blk
        block_times.append(blk_elapsed)

        if ckpt_root is not None:
            assert blocks_dir is not None and state_dir is not None and manifest_path is not None
            b_st_path = blocks_dir / f"block_{b_idx:04d}.safetensors"
            b_js_path = blocks_dir / f"block_{b_idx:04d}.json"
            _atomic_save_safetensors(
                block_packed_tensors,
                b_st_path,
                metadata={"format": SRD_FORMAT_VERSION, "block_index": str(b_idx)},
            )
            block_json_payload: Dict[str, Any] = {
                "block_index": b_idx,
                "block_prefix": block_prefix,
                "quantized_layers": block_layer_meta,
                "layer_stats": block_layer_stats,
                "elapsed_s": blk_elapsed,
            }
            if block_experts_meta:
                block_json_payload["quantized_experts"] = block_experts_meta
            if b_idx in block_finetune_stats:
                block_json_payload["block_finetune"] = block_finetune_stats[b_idx]
            _atomic_write_text(
                b_js_path,
                json.dumps(block_json_payload, indent=2, sort_keys=True) + "\n",
            )
            if b_idx + 1 < num_blocks:
                new_state = state_dir / f"hidden_after_{b_idx:04d}.pt"
                _atomic_save_torch({"hiddens": hiddens, "kwargs_list": kwargs_list}, new_state)
                if b_idx > 0:
                    old_state = state_dir / f"hidden_after_{b_idx - 1:04d}.pt"
                    if old_state.is_file():
                        old_state.unlink()
            elif b_idx > 0:
                old_state = state_dir / f"hidden_after_{b_idx - 1:04d}.pt"
                if old_state.is_file():
                    old_state.unlink()

            _atomic_write_text(
                manifest_path,
                json.dumps(
                    {
                        "manifest_version": STREAMING_MANIFEST_VERSION,
                        "format_version": SRD_FORMAT_VERSION,
                        "config_hash": cfg_hash,
                        "codec": cfg.to_dict(),
                        "block_list_path": b_path,
                        "num_blocks": num_blocks,
                        "completed_blocks": sorted(set(completed_blocks)),
                        "block_propagation": bool(block_propagation),
                        "intra_block_propagation": bool(intra_block_propagation),
                        "global_sensitivity": bool(use_global_sensitivity),
                        "local_sensitivity": bool(local_sensitivity),
                        "devices": [str(d) for d in worker_devices],
                    },
                    indent=2,
                    sort_keys=True,
                )
                + "\n",
            )

        avg_blk = sum(block_times) / float(len(block_times))
        rem_blks = end_block - (b_idx + 1)
        eta_s = avg_blk * rem_blks
        mean_sqnr = (
            sum(s["sqnr_db"] for s in block_layer_stats.values()) / float(len(block_layer_stats))
            if block_layer_stats
            else 0.0
        )
        log(
            f"[streaming] block {b_idx + 1}/{num_blocks} done in {blk_elapsed:.1f}s "
            f"(modules={len(block_layer_stats)}, avg_SQNR={mean_sqnr:.2f} dB, ETA={eta_s / 60.0:.1f}m)"
        )

    export_path: Optional[Path] = None
    engram_export_path: Optional[Path] = None
    mtp_export_path: Optional[Path] = None
    vision_export_path: Optional[Path] = None
    if export_dir is not None and len(set(completed_blocks)) == num_blocks:
        if ckpt_root is None:
            raise ValueError("export_dir in quantize_model_streaming requires checkpoint_dir to be set")
        export_path = export_streaming_checkpoints(
            ckpt_root,
            export_dir,
            model=model if lazy_handle is None else None,
            source_model_dir=lazy_handle.model_dir if lazy_handle is not None else None,
            cfg=cfg,
            separate_engram=separate_engram,
            separate_mtp=separate_mtp,
            separate_vision=separate_vision,
            exclude_mtp=exclude_mtp,
        )
        cand_engram = Path(export_dir) / ENGRAM_FILENAME
        if cand_engram.is_file():
            engram_export_path = cand_engram
        cand_mtp = Path(export_dir) / MTP_FILENAME
        if cand_mtp.is_file():
            mtp_export_path = cand_mtp
        cand_vision = Path(export_dir) / VISION_FILENAME
        if cand_vision.is_file():
            vision_export_path = cand_vision
        extras = []
        if engram_export_path is not None:
            extras.append(f"Engram: {engram_export_path}")
        if mtp_export_path is not None:
            extras.append(f"MTP: {mtp_export_path}")
        if vision_export_path is not None:
            extras.append(f"Vision: {vision_export_path}")
        log(
            f"[streaming] exported merged checkpoint to {export_path}"
            + (f" (+ {', '.join(extras)})" if extras else "")
        )

    return StreamingResult(
        block_list_path=b_path,
        num_blocks=num_blocks,
        completed_blocks=sorted(set(completed_blocks)),
        resumed_blocks=resumed_blocks,
        layer_stats=layer_stats,
        tp_i8=tp_i8,
        checkpoint_dir=ckpt_root,
        export_path=export_path,
        engram_export_path=engram_export_path,
        mtp_export_path=mtp_export_path,
        vision_export_path=vision_export_path,
        elapsed_s=time.perf_counter() - t_all,
        quantized_weights=quantized_weights,
        block_finetune_stats=block_finetune_stats,
    )


def export_streaming_checkpoints(
    checkpoint_dir: str | Path,
    export_dir: str | Path,
    *,
    model: Optional[nn.Module] = None,
    source_model_dir: Optional[str | Path] = None,
    cfg: Optional[SRDConfig] = None,
    separate_engram: bool = True,
    separate_mtp: bool = True,
    separate_vision: bool = True,
    exclude_mtp: bool = False,
) -> Path:
    """Merge per-block streaming checkpoints into ``srd_model.safetensors`` + ``srd_config.json``.

    When ``separate_engram`` / ``separate_mtp`` / ``separate_vision`` are enabled
    and matching unquantized tensors are present in ``source_model_dir`` or
    ``model``, they are written to standalone ``engram.safetensors`` /
    ``mtp.safetensors`` / ``vision.safetensors`` files in ``export_dir`` after
    releasing the model-core tensor dictionary so host RAM never peaks at
    multiple large dictionaries simultaneously. Setting ``exclude_mtp=True``
    omits ``mtp.*`` tensors completely instead of exporting ``mtp.safetensors``.
    """
    ckpt_root = Path(checkpoint_dir)
    manifest = json.loads((ckpt_root / "manifest.json").read_text(encoding="utf-8"))
    num_blocks = int(manifest["num_blocks"])
    completed = sorted(set(int(i) for i in manifest.get("completed_blocks", [])))
    if len(completed) != num_blocks:
        raise ValueError(
            f"Cannot export incomplete streaming checkpoint: {len(completed)}/{num_blocks} blocks done"
        )

    out_dir = Path(export_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tensors: Dict[str, torch.Tensor] = {}
    layer_meta: Dict[str, Dict[str, Any]] = {}
    experts_meta: Dict[str, Dict[str, Any]] = {}
    quantized_prefixes: set[str] = set()

    # 1. Load packed quantized layers & experts from all per-block checkpoints.
    blocks_dir = ckpt_root / "blocks"
    for b_idx in range(num_blocks):
        b_js = json.loads((blocks_dir / f"block_{b_idx:04d}.json").read_text(encoding="utf-8"))
        for lname, lmeta in b_js.get("quantized_layers", {}).items():
            quantized_prefixes.add(lname)
            layer_meta[lname] = lmeta
        for ename, emeta in b_js.get("quantized_experts", {}).items():
            quantized_prefixes.add(ename)
            quantized_prefixes.add(f"{ename}.gate_proj")
            quantized_prefixes.add(f"{ename}.up_proj")
            quantized_prefixes.add(f"{ename}.down_proj")
            experts_meta[ename] = emeta
        b_tensors = load_file(str(blocks_dir / f"block_{b_idx:04d}.safetensors"), device="cpu")
        for k, v in b_tensors.items():
            tensors[k] = v.contiguous()

    # 2. Store shared codebook once.
    tp_i8 = np.load(ckpt_root / "codebook.npy").astype(np.int8)
    tensors[_CODEBOOK_I8_KEY] = torch.from_numpy(np.ascontiguousarray(tp_i8).copy())
    tp_biased_u32 = pack_biased_tp_u32(tp_i8)
    tensors[_CODEBOOK_BIASED_KEY] = torch.from_numpy(tp_biased_u32.view(np.int32).copy())

    # 3. Copy non-quantized core weights (holding Engram / MTP / Vision keys aside for separate export).
    other_keys: List[str] = []
    src_engram_regular: Dict[str, List[str]] = {}
    src_engram_shards: Dict[str, Dict[int, Tuple[str, str]]] = {}
    mem_engram_tensors: Dict[str, torch.Tensor] = {}
    src_mtp_by_shard: Dict[str, List[str]] = {}
    mem_mtp_tensors: Dict[str, torch.Tensor] = {}
    src_vision_by_shard: Dict[str, List[str]] = {}
    mem_vision_tensors: Dict[str, torch.Tensor] = {}

    if source_model_dir is not None:
        src_dir = Path(source_model_dir)
        weight_map = _read_safetensors_weight_map(src_dir)
        by_shard: Dict[str, List[str]] = {}
        for key, shard_name in weight_map.items():
            if exclude_mtp and is_mtp_key(key):
                continue
            owner = key.rsplit(".", 1)[0] if "." in key else ""
            if owner in quantized_prefixes:
                continue
            if separate_engram and is_engram_key(key):
                if ".ngram_embedding.shard_" in key:
                    head, tail = key.split(".ngram_embedding.shard_", 1)
                    idx_str = tail.split(".", 1)[0]
                    base_key = f"{head}.ngram_embedding.weight"
                    src_engram_shards.setdefault(base_key, {})[int(idx_str)] = (shard_name, key)
                else:
                    src_engram_regular.setdefault(shard_name, []).append(key)
                continue
            if separate_mtp and is_mtp_key(key):
                src_mtp_by_shard.setdefault(shard_name, []).append(key)
                continue
            if separate_vision and is_vision_key(key):
                src_vision_by_shard.setdefault(shard_name, []).append(key)
                continue
            if ".ngram_embedding.shard_" in key:
                head, tail = key.split(".ngram_embedding.shard_", 1)
                idx_str = tail.split(".", 1)[0]
                base_key = f"{head}.ngram_embedding.weight"
                src_engram_shards.setdefault(base_key, {})[int(idx_str)] = (shard_name, key)
                continue
            by_shard.setdefault(shard_name, []).append(key)

        for shard_name, keys in sorted(by_shard.items()):
            with safe_open(str(src_dir / shard_name), framework="pt", device="cpu") as f:
                for key in keys:
                    tensors[key] = f.get_tensor(key).contiguous()
                    other_keys.append(key)

        if not separate_engram and src_engram_shards:
            for base_key, shard_dict in src_engram_shards.items():
                tensors[base_key] = _merge_ngram_shards_into_cpu(shard_dict, src_dir, dtype=None)
                other_keys.append(base_key)
    elif model is not None:
        for key, val in model.state_dict().items():
            if val.is_meta:
                continue
            if exclude_mtp and is_mtp_key(key):
                continue
            owner = key.rsplit(".", 1)[0] if "." in key else ""
            if owner in quantized_prefixes:
                continue
            if separate_engram and is_engram_key(key):
                mem_engram_tensors[key] = val.detach().cpu().contiguous()
                continue
            if separate_mtp and is_mtp_key(key):
                mem_mtp_tensors[key] = val.detach().cpu().contiguous()
                continue
            if separate_vision and is_vision_key(key):
                mem_vision_tensors[key] = val.detach().cpu().contiguous()
                continue
            tensors[key] = val.detach().cpu().contiguous()
            other_keys.append(key)

    # 4. Save core model safetensors FIRST, then release its RAM before exporting companion files.
    weights_path = out_dir / "srd_model.safetensors"
    _atomic_save_safetensors(tensors, weights_path, metadata={"format": SRD_FORMAT_VERSION})
    tensors.clear()
    gc.collect()

    # 5. Export standalone single-file `engram.safetensors` if Engram keys exist.
    engram_file: Optional[str] = None
    engram_keys: List[str] = []
    if separate_engram and (src_engram_shards or src_engram_regular or mem_engram_tensors):
        engram_tensors: Dict[str, torch.Tensor] = {}
        if source_model_dir is not None:
            src_dir = Path(source_model_dir)
            for shard_name, keys in sorted(src_engram_regular.items()):
                with safe_open(str(src_dir / shard_name), framework="pt", device="cpu") as f:
                    for key in keys:
                        engram_tensors[key] = f.get_tensor(key).contiguous()
            for base_key, shard_dict in sorted(src_engram_shards.items()):
                engram_tensors[base_key] = _merge_ngram_shards_into_cpu(shard_dict, src_dir, dtype=None)
        else:
            engram_tensors.update(mem_engram_tensors)
            mem_engram_tensors.clear()

        if engram_tensors:
            engram_path = out_dir / ENGRAM_FILENAME
            _atomic_save_safetensors(
                engram_tensors,
                engram_path,
                metadata={"format": SRD_FORMAT_VERSION, "kind": "engram"},
            )
            engram_file = ENGRAM_FILENAME
            engram_keys = sorted(engram_tensors.keys())
            engram_tensors.clear()
            gc.collect()

    # 6. Export standalone unquantized `mtp.safetensors` if MTP keys exist.
    mtp_file: Optional[str] = None
    mtp_keys: List[str] = []
    if separate_mtp and not exclude_mtp and (src_mtp_by_shard or mem_mtp_tensors):
        mtp_tensors: Dict[str, torch.Tensor] = {}
        if source_model_dir is not None:
            src_dir = Path(source_model_dir)
            for shard_name, keys in sorted(src_mtp_by_shard.items()):
                with safe_open(str(src_dir / shard_name), framework="pt", device="cpu") as f:
                    for key in keys:
                        mtp_tensors[key] = f.get_tensor(key).contiguous()
        else:
            mtp_tensors.update(mem_mtp_tensors)
            mem_mtp_tensors.clear()

        if mtp_tensors:
            mtp_path = out_dir / MTP_FILENAME
            _atomic_save_safetensors(
                mtp_tensors,
                mtp_path,
                metadata={"format": SRD_FORMAT_VERSION, "kind": "mtp"},
            )
            mtp_file = MTP_FILENAME
            mtp_keys = sorted(mtp_tensors.keys())
            mtp_tensors.clear()
            gc.collect()

    # 7. Export standalone unquantized `vision.safetensors` if VLM vision keys exist.
    vision_file: Optional[str] = None
    vision_keys: List[str] = []
    if separate_vision and (src_vision_by_shard or mem_vision_tensors):
        vision_tensors: Dict[str, torch.Tensor] = {}
        if source_model_dir is not None:
            src_dir = Path(source_model_dir)
            for shard_name, keys in sorted(src_vision_by_shard.items()):
                with safe_open(str(src_dir / shard_name), framework="pt", device="cpu") as f:
                    for key in keys:
                        vision_tensors[key] = f.get_tensor(key).contiguous()
        else:
            vision_tensors.update(mem_vision_tensors)
            mem_vision_tensors.clear()

        if vision_tensors:
            vision_path = out_dir / VISION_FILENAME
            _atomic_save_safetensors(
                vision_tensors,
                vision_path,
                metadata={"format": SRD_FORMAT_VERSION, "kind": "vision"},
            )
            vision_file = VISION_FILENAME
            vision_keys = sorted(vision_tensors.keys())
            vision_tensors.clear()
            gc.collect()

    codec_dict = cfg.to_dict() if cfg is not None else dict(manifest.get("codec", {}))
    cfg_payload: Dict[str, Any] = {
        "format_version": SRD_FORMAT_VERSION,
        "codec": codec_dict,
        "codebook_size": int(tp_i8.shape[0]),
        "quantized_layers": layer_meta,
        "other_keys": sorted(other_keys),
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

    _atomic_write_text(
        out_dir / "srd_config.json",
        json.dumps(cfg_payload, indent=2, sort_keys=True) + "\n",
    )
    return weights_path
