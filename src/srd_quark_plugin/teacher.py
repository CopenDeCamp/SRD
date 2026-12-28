"""Teacher cache built with a cache-free, single-pass forward.

Compatible with existing ``axioq_teacher_v1`` teacher cache files:
* one forward per document with ``use_cache=False``;
* ``logits[:, :-1]`` next-token logits, ``labels = ids[:, 1:]``;
* ``log_softmax`` computed on CPU in FP32 so teacher and student match bit-for-bit;
* per-document resumable shards and SHA-256 verification over every document's
  ``id`` and ``logprobs``.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

import torch

from .corpus import Document

__all__ = [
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
    data = payload.numpy().tobytes(order="C")
    return {
        "sha256": hashlib.sha256(data).hexdigest(),
        "dtype": str(tensor.dtype).replace("torch.", ""),
        "shape": list(tensor.shape),
    }


def teacher_hash(records: Sequence[Dict[str, object]]) -> str:
    return sha256_json(
        [{"id": r["id"], **hash_tensor(r["logprobs"])} for r in records]
    )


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


def _forward_record(model, doc: Document, device: torch.device, logits_dtype: torch.dtype):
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
    logits = _extract_logits(out).to(torch.float32).cpu()
    next_logits = logits[:, :-1, :].squeeze(0)
    logprobs = torch.log_softmax(next_logits, dim=-1).to(torch.float32)
    return {
        "id": doc.id,
        "partition": doc.partition,
        "ids": ids.cpu(),
        "logprobs": logprobs,
        "labels": ids[:, 1:].squeeze(0).cpu(),
        "logits": next_logits.to(logits_dtype),
    }


def build_teacher(
    model,
    documents: Iterable[Document],
    *,
    device: torch.device,
    logits_dtype: torch.dtype = torch.float16,
    store_logits: bool = True,
    parts_dir: Optional[Path] = None,
    progress=None,
) -> Dict[str, object]:
    """Forward every document once and return the verifiable teacher cache payload."""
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
        record = _forward_record(model, doc, device, logits_dtype)
        if not store_logits:
            record.pop("logits", None)
        if shard is not None:
            torch.save(record, shard)
        records.append(record)
        progress(
            f"[{index + 1}/{len(documents)}] {doc.partition} positions={int(record['logprobs'].shape[0])}"
        )
        del record
        if device.type == "cuda":
            torch.cuda.empty_cache()
    tokens = sum(int(r["logprobs"].shape[0]) for r in records)
    return {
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
    recomputed = teacher_hash(payload["documents"])
    if recomputed != payload["teacher_hash"]:
        raise ValueError(f"{path}: teacher hash mismatch (cache is corrupt or edited)")
    return payload
