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
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

import torch

from .corpus import Document
from .numeric import sum64_rows

TEACHER_FORMAT_V1 = "axioq_teacher_v1"
TEACHER_FORMAT_TOPK_V1 = "axioq_teacher_topk_v1"

__all__ = [
    "TEACHER_FORMAT_TOPK_V1",
    "TEACHER_FORMAT_V1",
    "assemble_teacher_shards",
    "build_teacher",
    "build_teacher_shards",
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


def _record_hash_entry(r: Dict[str, object]) -> Dict[str, object]:
    if _is_topk_record(r):
        entry: Dict[str, object] = {
            "id": r["id"],
            "topk_indices": hash_tensor(r["topk_indices"]),  # type: ignore[arg-type]
            "topk_logprobs": hash_tensor(r["topk_logprobs"]),  # type: ignore[arg-type]
        }
        if "tail_prob" in r and isinstance(r["tail_prob"], torch.Tensor):
            entry["tail_prob"] = hash_tensor(r["tail_prob"])
        return entry
    return {"id": r["id"], **hash_tensor(r["logprobs"])}  # type: ignore[arg-type]


def teacher_hash(records: Sequence[Dict[str, object]]) -> str:
    return sha256_json([_record_hash_entry(r) for r in records])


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
    store_logits: bool = True,
    chunk_rows: int = 256,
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
    ids_cpu = ids.cpu()
    del ids
    labels = ids_cpu[:, 1:].squeeze(0)
    next_raw = logits_raw[:, :-1, :].squeeze(0)
    del logits_raw

    if top_k > 0:
        n_pos = int(next_raw.shape[0])
        k_eff = min(int(top_k), int(next_raw.shape[-1]))
        step = max(1, int(chunk_rows))
        idx_parts: List[torch.Tensor] = []
        val_parts: List[torch.Tensor] = []
        tail_parts: List[torch.Tensor] = []
        for s in range(0, n_pos, step):
            e = min(n_pos, s + step)
            lp_chunk = torch.log_softmax(next_raw[s:e].to(torch.float32), dim=-1).to(torch.float32)
            top_vals, top_idx = torch.topk(lp_chunk, k=k_eff, dim=-1, largest=True, sorted=True)
            del lp_chunk
            # Ordered FP64 sum over Top-k probabilities via sum64_rows (AGENTS.md contract).
            topk_prob_sum = sum64_rows(torch.exp(top_vals.to(torch.float64)))
            tail_parts.append((1.0 - topk_prob_sum).clamp_min(0.0).to(torch.float32))
            idx_parts.append(top_idx.to(torch.int32))
            val_parts.append(top_vals.to(torch.float16))
            del top_vals, top_idx, topk_prob_sum
        del next_raw
        return {
            "id": doc.id,
            "partition": doc.partition,
            "ids": ids_cpu,
            "labels": labels,
            "topk_indices": torch.cat(idx_parts, dim=0).contiguous() if idx_parts else torch.empty((0, k_eff), dtype=torch.int32),
            "topk_logprobs": torch.cat(val_parts, dim=0).contiguous() if val_parts else torch.empty((0, k_eff), dtype=torch.float16),
            "tail_prob": torch.cat(tail_parts, dim=0).contiguous() if tail_parts else torch.empty((0,), dtype=torch.float32),
        }

    next_logits = next_raw.to(torch.float32)
    del next_raw
    logits_saved = next_logits.to(logits_dtype) if store_logits else None
    logprobs = torch.log_softmax(next_logits, dim=-1).to(torch.float32)
    del next_logits
    rec: Dict[str, object] = {
        "id": doc.id,
        "partition": doc.partition,
        "ids": ids_cpu,
        "logprobs": logprobs,
        "labels": labels,
    }
    if logits_saved is not None:
        rec["logits"] = logits_saved
    return rec


def _build_teacher_metadata(
    *,
    tokens: int,
    top_k: int,
    store_logits: bool,
    logits_dtype: torch.dtype,
    hash_digest: str,
) -> Dict[str, object]:
    if top_k > 0:
        return {
            "format": TEACHER_FORMAT_TOPK_V1,
            "tokens": int(tokens),
            "top_k": int(top_k),
            "has_raw_logits": False,
            "topk_indices_dtype": "int32",
            "topk_logprobs_dtype": "float16",
            "tail_prob_dtype": "float32",
            "decode": "single pass, use_cache=False (bit-repeatable; no KV chunking)",
            "teacher_hash": hash_digest,
        }
    return {
        "format": TEACHER_FORMAT_V1,
        "tokens": int(tokens),
        "has_raw_logits": bool(store_logits),
        "logits_dtype": "float16" if logits_dtype == torch.float16 else "float32",
        "logprobs_dtype": "float32",
        "decode": "single pass, use_cache=False (bit-repeatable; no KV chunking)",
        "teacher_hash": hash_digest,
    }


def build_teacher_shards(
    model,
    documents: Iterable[Document],
    *,
    device: torch.device,
    parts_dir: str | Path,
    logits_dtype: torch.dtype = torch.float16,
    store_logits: bool = True,
    top_k: int = 0,
    progress=None,
) -> Dict[str, object]:
    """Forward every document to disk shards without accumulating records in RAM.

    Allows callers (e.g. ``scripts/cache_teacher.py``) to unload the teacher
    model before assembling the final cache with :func:`assemble_teacher_shards`.
    """
    if int(top_k) < 0:
        raise ValueError(f"top_k must be >= 0, got {top_k}")
    top_k = int(top_k)
    progress = progress or (lambda message: None)
    documents = list(documents)
    parts_path = Path(parts_dir)
    parts_path.mkdir(parents=True, exist_ok=True)

    shard_paths: List[str] = []
    hash_entries: List[Dict[str, object]] = []
    tokens = 0
    for index, doc in enumerate(documents):
        shard = parts_path / f"doc_{index:04d}.pt"
        if shard.is_file():
            record = torch.load(shard, map_location="cpu", weights_only=False)
            progress(f"[{index + 1}/{len(documents)}] resume {shard.name}")
        else:
            record = _forward_record(
                model,
                doc,
                device,
                logits_dtype,
                top_k=top_k,
                store_logits=store_logits,
            )
            torch.save(record, shard)
            pos_count = (
                int(record["topk_indices"].shape[0])  # type: ignore[union-attr]
                if top_k > 0
                else int(record["logprobs"].shape[0])  # type: ignore[union-attr]
            )
            progress(
                f"[{index + 1}/{len(documents)}] {doc.partition} positions={pos_count}"
            )
        pos_count = (
            int(record["topk_indices"].shape[0])  # type: ignore[union-attr]
            if _is_topk_record(record)
            else int(record["logprobs"].shape[0])  # type: ignore[union-attr]
        )
        tokens += pos_count
        hash_entries.append(_record_hash_entry(record))
        shard_paths.append(str(shard))
        del record
        if device.type == "cuda":
            torch.cuda.empty_cache()

    meta = _build_teacher_metadata(
        tokens=tokens,
        top_k=top_k,
        store_logits=store_logits,
        logits_dtype=logits_dtype,
        hash_digest=sha256_json(hash_entries),
    )
    meta["shard_paths"] = shard_paths
    meta["num_documents"] = len(shard_paths)
    return meta


def assemble_teacher_shards(
    shard_meta: Mapping[str, Any],
    *,
    extra_meta: Optional[Mapping[str, Any]] = None,
) -> Dict[str, object]:
    """Load shards produced by :func:`build_teacher_shards` into a single teacher payload."""
    shard_paths = shard_meta.get("shard_paths", [])
    records: List[Dict[str, object]] = [
        torch.load(Path(p), map_location="cpu", weights_only=False) for p in shard_paths
    ]
    payload: Dict[str, object] = {
        k: v for k, v in shard_meta.items() if k not in ("shard_paths", "num_documents")
    }
    payload["documents"] = records
    if extra_meta:
        payload.update(extra_meta)
    return payload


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
    if parts_dir is not None:
        meta = build_teacher_shards(
            model,
            documents,
            device=device,
            parts_dir=parts_dir,
            logits_dtype=logits_dtype,
            store_logits=store_logits,
            top_k=top_k,
            progress=progress,
        )
        return assemble_teacher_shards(meta)

    progress = progress or (lambda message: None)
    documents = list(documents)
    records: List[Dict[str, object]] = []
    for index, doc in enumerate(documents):
        record = _forward_record(
            model,
            doc,
            device,
            logits_dtype,
            top_k=top_k,
            store_logits=store_logits,
        )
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

    tokens = (
        sum(int(r["topk_indices"].shape[0]) for r in records)  # type: ignore[union-attr]
        if top_k > 0
        else sum(int(r["logprobs"].shape[0]) for r in records)  # type: ignore[union-attr]
    )
    payload = _build_teacher_metadata(
        tokens=tokens,
        top_k=top_k,
        store_logits=store_logits,
        logits_dtype=logits_dtype,
        hash_digest=teacher_hash(records),
    )
    payload["documents"] = records
    return payload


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
