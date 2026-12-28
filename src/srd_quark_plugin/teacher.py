"""Teacher cache built with a cache-free, single-pass forward.

Supports two verifiable formats:
* ``axioq_teacher_v1`` (``top_k == 0``): full-vocabulary FP32 ``logprobs`` (``[L - 1, V]``),
  compatible with existing evaluation caches;
* ``axioq_teacher_topk_v1`` (``top_k > 0``): compact offline Top-k teacher cache for QAD
  storing ``topk_indices`` (``int32 [L - 1, K]``), ``topk_logprobs`` (``float16 [L - 1, K]``),
  and ``tail_prob`` (``float32 [L - 1]``, computed with ordered FP64 ``sum64_rows``).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

import torch

from .corpus import Document
from .numeric import sum64_rows

TEACHER_FORMAT_V1 = "axioq_teacher_v1"
TEACHER_FORMAT_TOPK_V1 = "axioq_teacher_topk_v1"

__all__ = [
    "TEACHER_FORMAT_TOPK_V1",
    "TEACHER_FORMAT_V1",
    "build_teacher",
    "hash_tensor",
    "input_device",
    "load_teacher",
    "save_teacher",
    "sha256_json",
    "teacher_hash",
]


def sha256_json(payload: Any) -> str:
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def hash_tensor(tensor: torch.Tensor) -> Dict[str, object]:
    payload = tensor.detach().cpu().contiguous()
    if payload.dtype == torch.bfloat16:
        payload = payload.view(torch.int16)
    view = memoryview(payload.numpy())
    return {
        "sha256": hashlib.sha256(view).hexdigest(),
        "dtype": str(tensor.dtype).replace("torch.", ""),
        "shape": list(tensor.shape),
    }


def _is_topk_record(record: Dict[str, object]) -> bool:
    return "topk_indices" in record and "topk_logprobs" in record


def teacher_hash(records: Sequence[Dict[str, object]]) -> str:
    entries: List[Dict[str, object]] = []
    for r in records:
        if _is_topk_record(r):
            entry: Dict[str, object] = {
                "id": r["id"],
                "topk_indices": hash_tensor(r["topk_indices"]),  # type: ignore[arg-type]
                "topk_logprobs": hash_tensor(r["topk_logprobs"]),  # type: ignore[arg-type]
            }
            if "tail_prob" in r and isinstance(r["tail_prob"], torch.Tensor):
                entry["tail_prob"] = hash_tensor(r["tail_prob"])
            entries.append(entry)
        else:
            entries.append({"id": r["id"], **hash_tensor(r["logprobs"])})  # type: ignore[arg-type]
    return sha256_json(entries)


def input_device(model, default: torch.device) -> torch.device:
    """Return the device holding the model's input embeddings (for sharded ``device_map``)."""
    try:
        for name, module in model.named_modules():
            weight = getattr(module, "weight", None)
            if "embed_tokens" in name and isinstance(weight, torch.Tensor):
                if weight.device.type != "meta":
                    return weight.device
    except Exception:
        pass
    return default


def _extract_logits(out: Any) -> torch.Tensor:
    return out.logits if hasattr(out, "logits") else out


def _forward_record(
    model,
    doc: Document,
    device: torch.device,
    logits_dtype: torch.dtype,
    *,
    top_k: int = 0,
) -> Dict[str, object]:
    ids = doc.ids.to(device)
    with torch.inference_mode():
        try:
            out = model(
                input_ids=ids,
                attention_mask=torch.ones_like(ids),
                use_cache=False,
            )
        except TypeError:
            out = model(input_ids=ids)
    logits_raw = _extract_logits(out).detach().cpu()
    del out
    if device.type == "cuda":
        torch.cuda.empty_cache()
    next_logits = logits_raw[:, :-1, :].squeeze(0).to(torch.float32)
    del logits_raw
    logprobs = torch.log_softmax(next_logits, dim=-1).to(torch.float32)
    labels = ids[:, 1:].squeeze(0).cpu()
    if top_k > 0:
        k_eff = min(int(top_k), int(logprobs.shape[-1]))
        top_vals, top_idx = torch.topk(logprobs, k=k_eff, dim=-1, largest=True, sorted=True)
        # Ordered FP64 sum over Top-k probabilities via sum64_rows (AGENTS.md contract).
        topk_prob_sum = sum64_rows(torch.exp(top_vals.to(torch.float64)))
        tail_prob = (1.0 - topk_prob_sum).clamp_min(0.0).to(torch.float32)
        return {
            "id": doc.id,
            "partition": doc.partition,
            "ids": ids.cpu(),
            "labels": labels,
            "topk_indices": top_idx.to(torch.int32).contiguous(),
            "topk_logprobs": top_vals.to(torch.float16).contiguous(),
            "tail_prob": tail_prob.contiguous(),
        }
    return {
        "id": doc.id,
        "partition": doc.partition,
        "ids": ids.cpu(),
        "logprobs": logprobs,
        "labels": labels,
        "logits": next_logits.to(logits_dtype),
    }


def build_teacher(
    model,
    documents: Iterable[Document],
    *,
    device: torch.device,
    logits_dtype: torch.dtype = torch.float16,
    store_logits: bool = True,
    top_k: int = 0,
    parts_dir: Optional[Path] = None,
    progress=None,
) -> Dict[str, object]:
    """Forward every document once and return the verifiable teacher cache payload."""
    if int(top_k) < 0:
        raise ValueError(f"top_k must be >= 0, got {top_k}")
    top_k = int(top_k)
    progress = progress or (lambda message: None)
    documents = list(documents)
    records: List[Dict[str, object]] = []
    if parts_dir is not None:
        parts_dir = Path(parts_dir)
        parts_dir.mkdir(parents=True, exist_ok=True)
    for index, doc in enumerate(documents):
        shard = None if parts_dir is None else parts_dir / f"doc_{index:04d}.pt"
        if shard is not None and shard.is_file():
            record = torch.load(shard, map_location="cpu", weights_only=False)
            records.append(record)
            progress(f"[{index + 1}/{len(documents)}] resume {shard.name}")
            continue
        record = _forward_record(model, doc, device, logits_dtype, top_k=top_k)
        if top_k == 0 and not store_logits:
            record.pop("logits", None)
        if shard is not None:
            torch.save(record, shard)
        records.append(record)
        pos_count = (
            int(record["topk_indices"].shape[0])  # type: ignore[union-attr]
            if top_k > 0
            else int(record["logprobs"].shape[0])  # type: ignore[union-attr]
        )
        progress(
            f"[{index + 1}/{len(documents)}] {doc.partition} positions={pos_count}"
        )
        del record
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if top_k > 0:
        tokens = sum(int(r["topk_indices"].shape[0]) for r in records)  # type: ignore[union-attr]
        return {
            "format": TEACHER_FORMAT_TOPK_V1,
            "documents": records,
            "tokens": tokens,
            "top_k": top_k,
            "has_raw_logits": False,
            "topk_indices_dtype": "int32",
            "topk_logprobs_dtype": "float16",
            "tail_prob_dtype": "float32",
            "decode": "single pass, use_cache=False (bit-repeatable; no KV chunking)",
            "teacher_hash": teacher_hash(records),
        }

    tokens = sum(int(r["logprobs"].shape[0]) for r in records)  # type: ignore[union-attr]
    return {
        "format": TEACHER_FORMAT_V1,
        "documents": records,
        "tokens": tokens,
        "has_raw_logits": bool(store_logits),
        "logits_dtype": "float16" if logits_dtype == torch.float16 else "float32",
        "logprobs_dtype": "float32",
        "decode": "single pass, use_cache=False (bit-repeatable; no KV chunking)",
        "teacher_hash": teacher_hash(records),
    }


def save_teacher(payload: Dict[str, object], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)
    return path


def load_teacher(path: str | Path) -> Dict[str, object]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if "documents" not in payload or "teacher_hash" not in payload:
        raise ValueError(f"{path}: not a teacher cache")
    fmt = payload.get("format")
    if fmt is not None and fmt not in (TEACHER_FORMAT_V1, TEACHER_FORMAT_TOPK_V1):
        raise ValueError(f"{path}: unsupported teacher cache format {fmt!r}")
    docs = payload["documents"]
    if fmt == TEACHER_FORMAT_TOPK_V1 and docs and not _is_topk_record(docs[0]):
        raise ValueError(f"{path}: format is {TEACHER_FORMAT_TOPK_V1!r} but records lack topk_indices/topk_logprobs")
    recomputed = teacher_hash(docs)
    if recomputed != payload["teacher_hash"]:
        raise ValueError(f"{path}: teacher hash mismatch (cache is corrupt or edited)")
    return payload
