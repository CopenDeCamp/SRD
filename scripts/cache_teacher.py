#!/usr/bin/env python3
"""Build a teacher cache with a cache-free, single-pass forward.

The cache is the evaluation reference.  It is built from the corpus JSONL that
already carries authoritative ``input_ids``; documents are truncated to
``--max-length`` (default 2048, the design's standard context) before the
forward, and each document is written to a resumable shard.

Usage::

    python scripts/cache_teacher.py \
        --model models/Qwen/Qwen3.8-27B \
        --corpus datasets/corpus_roles \
        --partitions validation --max-length 2048 \
        --devices 0,1,2 --out stats/teacher/validation_exact.pt
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import sys
import time
from pathlib import Path


def _preparse_devices(argv):
    for index, arg in enumerate(argv):
        if arg == "--devices" and index + 1 < len(argv):
            return argv[index + 1]
        if arg.startswith("--devices="):
            return arg.split("=", 1)[1]
    return os.environ.get("HIP_VISIBLE_DEVICES", "0,1,2")


# An inherited ``HIP_VISIBLE_DEVICES`` wins, and ``ROCR_VISIBLE_DEVICES`` is not
# set: setting both narrows the visible list twice and can leave zero devices
# (measured with ``HIP_VISIBLE_DEVICES=1 ROCR_VISIBLE_DEVICES=1``).
if "HIP_VISIBLE_DEVICES" not in os.environ:
    os.environ["HIP_VISIBLE_DEVICES"] = _preparse_devices(sys.argv[1:])

import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from srd_quark_plugin.corpus import read_corpus, split_hash  # noqa: E402
from srd_quark_plugin.hf_model import load_unquantized_model  # noqa: E402
from srd_quark_plugin.teacher import (  # noqa: E402
    TEACHER_FORMAT_TOPK_V1,
    TEACHER_FORMAT_V1,
    assemble_teacher_shards,
    build_teacher_shards,
    input_device,
    save_teacher,
)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--partitions", nargs="+", default=["validation", "test"])
    parser.add_argument("--out", required=True)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--devices", default="0,1,2")
    parser.add_argument("--max-memory-gib", type=float, default=27.0)
    parser.add_argument("--logits-dtype", default="float16", choices=("float16", "float32"))
    parser.add_argument("--no-logits", action="store_true")
    parser.add_argument("--top-k", type=int, default=0, help="If >0, store compact axioq_teacher_topk_v1 cache")
    args = parser.parse_args(argv)

    documents = []
    for partition in args.partitions:
        part = read_corpus(
            args.corpus,
            partition,
            max_length=args.max_length,
            limit=args.limit,
        )
        print(
            f"{partition}: {len(part)} documents, {sum(d.tokens for d in part)} tokens",
            flush=True,
        )
        documents.extend(part)
    if not documents:
        raise SystemExit("no documents")

    out = Path(args.out)
    parts = out.with_suffix(out.suffix + ".parts")
    if parts.is_dir():
        shutil.rmtree(parts, ignore_errors=True)

    started = time.time()
    model = load_unquantized_model(
        args.model,
        max_memory_gib=args.max_memory_gib,
        log=lambda message: print(message, flush=True),
    )
    load_seconds = time.time() - started

    started = time.time()
    shard_meta = build_teacher_shards(
        model,
        documents,
        # Ask the model where its embedding lives rather than assuming cuda:0:
        # with a sharded model the first layer is not always on visible device 0.
        device=input_device(model, torch.device("cuda:0")),
        parts_dir=parts,
        logits_dtype=torch.float16 if args.logits_dtype == "float16" else torch.float32,
        store_logits=not args.no_logits,
        top_k=args.top_k,
        progress=lambda message: print(message, flush=True),
    )
    eval_seconds = time.time() - started

    # Unload the teacher model before assembling shards into host RAM and saving.
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    payload = assemble_teacher_shards(
        shard_meta,
        extra_meta={
            "format": TEACHER_FORMAT_TOPK_V1 if args.top_k > 0 else TEACHER_FORMAT_V1,
            "model": str(Path(args.model).resolve()),
            "partitions": list(args.partitions),
            "max_length": args.max_length,
            "split_hash": split_hash(documents),
            "load_seconds": round(load_seconds, 1),
            "forward_seconds": round(eval_seconds, 1),
        },
    )
    save_teacher(payload, out)
    summary = {
        "out": str(out),
        "format": payload["format"],
        "top_k": int(args.top_k),
        "documents": len(payload["documents"]),
        "tokens": payload["tokens"],
        "file_gib": round(out.stat().st_size / 2**30, 2),
        "teacher_hash": payload["teacher_hash"],
        "split_hash": payload["split_hash"],
        "load_seconds": payload["load_seconds"],
        "forward_seconds": payload["forward_seconds"],
    }
    del payload
    gc.collect()
    shutil.rmtree(parts, ignore_errors=True)

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
