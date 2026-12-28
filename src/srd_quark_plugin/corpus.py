"""Corpus reader for calibration / validation / test JSONL splits.

JSONL records carrying an ``input_ids`` field are treated as authoritative so
teacher and student always see identical token sequences. Records without
``input_ids`` are tokenized from ``text`` only when ``tokenizer`` is supplied.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence

import torch

__all__ = ["Document", "file_sha256", "read_corpus", "read_jsonl", "split_hash"]


@dataclass
class Document:
    id: str
    partition: str
    ids: torch.Tensor  # [1, T] int64
    tokens: int


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_jsonl(path: str | Path) -> List[dict]:
    rows = []
    for line_number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
        if not isinstance(row, dict):
            raise ValueError(f"{path}:{line_number}: expected a JSON object")
        rows.append(row)
    return rows


def read_corpus(
    corpus_dir: str | Path,
    partition: str,
    *,
    max_length: int,
    limit: int = 0,
    tokenizer=None,
) -> List[Document]:
    """Read one split, truncate to ``max_length``, and drop sub-2-token rows."""
    corpus_dir = Path(corpus_dir)
    path = corpus_dir / f"{partition}.jsonl"
    if not path.is_file():
        raise FileNotFoundError(f"missing corpus split: {path}")
    if max_length <= 0:
        raise ValueError("max_length must be positive")
    documents: List[Document] = []
    for row in read_jsonl(path):
        if "input_ids" in row:
            ids = torch.tensor(row["input_ids"], dtype=torch.long).reshape(1, -1)
        elif "text" in row and tokenizer is not None:
            encoded = tokenizer(str(row["text"]), add_special_tokens=False, return_tensors="pt")
            ids = encoded["input_ids"].reshape(1, -1)
        else:
            raise ValueError(
                "corpus row has neither input_ids nor (text + tokenizer); refusing to re-tokenize"
            )
        if ids.shape[1] < 2:
            continue
        if ids.shape[1] > max_length:
            ids = ids[:, :max_length]
        documents.append(
            Document(
                id=str(row.get("id", f"{partition}:{len(documents)}")),
                partition=partition,
                ids=ids,
                tokens=int(ids.shape[1]),
            )
        )
        if limit and len(documents) >= limit:
            break
    return documents


def split_hash(documents: Sequence[Document]) -> str:
    """Canonical SHA-256 hash of the exact token sequences a split feeds to the model."""
    digest = hashlib.sha256()
    for doc in documents:
        digest.update(doc.id.encode("utf-8"))
        digest.update(b"\0")
        digest.update(doc.ids.contiguous().numpy().astype("<i8").tobytes())
    return digest.hexdigest()
