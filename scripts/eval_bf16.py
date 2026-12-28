#!/usr/bin/env python3
"""Evaluate the unquantised BF16 model against a teacher cache.

This is the BF16 control point: the same model that produced the teacher, run
again, must give ``KLD == 0`` and ``Top1 == 1``.  If it does not, the teacher
cache or the correction path is wrong and no quantisation number is meaningful.

Usage::

    python scripts/eval_bf16.py \
        --model models/Qwen/Qwen3.8-27B \
        --teacher stats/teacher/validation_exact.pt \
        --devices 0,1,2 --out outputs/eval/bf16_validation.json
"""

from __future__ import annotations

import argparse
import json
import os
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


if "HIP_VISIBLE_DEVICES" not in os.environ:
    os.environ["HIP_VISIBLE_DEVICES"] = _preparse_devices(sys.argv[1:])

import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from srd_quark_plugin.evaluate import evaluate_model  # noqa: E402
from srd_quark_plugin.hf_model import load_unquantized_model  # noqa: E402
from srd_quark_plugin.teacher import input_device, load_teacher  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--teacher", required=True)
    parser.add_argument("--out", default=None)
    parser.add_argument("--label", default="bf16")
    parser.add_argument("--devices", default="0,1,2")
    parser.add_argument("--max-memory-gib", type=float, default=27.0)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args(argv)

    payload = load_teacher(args.teacher)
    documents = payload["documents"]
    if args.limit:
        documents = documents[: args.limit]

    started = time.time()
    model = load_unquantized_model(
        args.model,
        max_memory_gib=args.max_memory_gib,
        log=lambda message: print(message, flush=True),
    )
    load_seconds = time.time() - started

    started = time.time()
    metrics = evaluate_model(
        model,
        documents,
        device=input_device(model, torch.device("cuda:0")),
        max_length=payload.get("max_length"),
        progress=lambda message: print(message, flush=True),
    )
    eval_seconds = time.time() - started

    result = {
        "format": "axioq_eval_v1",
        "label": args.label,
        "model": str(Path(args.model).resolve()),
        "teacher": str(Path(args.teacher).resolve()),
        "teacher_hash": payload["teacher_hash"],
        "teacher_split_hash": payload.get("split_hash"),
        "tokens": metrics["tokens"],
        "load_seconds": round(load_seconds, 1),
        "eval_seconds": round(eval_seconds, 1),
        "metrics": {k: v for k, v in metrics.items() if k != "per_document"},
        "per_document": metrics["per_document"],
    }
    print(json.dumps({k: v for k, v in result.items() if k != "per_document"}, indent=2))
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
