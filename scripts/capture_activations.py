#!/usr/bin/env python3
"""Capture real Linear input activations from the BF16 model.

Writes per-tensor streaming statistics and a bounded sample of activation rows
for SRD ``s_in`` calibration and offline diagnostics.

Usage::

    python scripts/capture_activations.py \
        --model models/Qwen/Qwen3.8-27B \
        --corpus datasets/corpus_roles --partition validation \
        --max-length 512 --limit 4 --max-rows 128 \
        --devices 0,1,2 --out stats/capture/validation_512.pt
"""

from __future__ import annotations

import argparse
import json
import os
import sys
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

from srd_quark_plugin.capture import capture_activations, save_capture  # noqa: E402
from srd_quark_plugin.corpus import read_corpus  # noqa: E402
from srd_quark_plugin.hf_model import load_unquantized_model  # noqa: E402
from srd_quark_plugin.teacher import input_device  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--partition", default="validation")
    parser.add_argument("--out", required=True)
    parser.add_argument("--names", nargs="+", required=True)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--limit", type=int, default=4)
    parser.add_argument("--max-rows", type=int, default=128)
    parser.add_argument("--devices", default="0,1,2")
    parser.add_argument("--max-memory-gib", type=float, default=27.0)
    args = parser.parse_args(argv)

    documents = read_corpus(
        args.corpus, args.partition, max_length=args.max_length, limit=args.limit
    )
    print(
        f"{args.partition}: {len(documents)} documents, "
        f"{sum(d.tokens for d in documents)} tokens",
        flush=True,
    )
    model = load_unquantized_model(
        args.model,
        max_memory_gib=args.max_memory_gib,
        log=lambda message: print(message, flush=True),
    )
    result = capture_activations(
        model,
        documents,
        args.names,
        device=input_device(model, torch.device("cuda:0")),
        max_rows=args.max_rows,
        max_length=args.max_length,
        progress=lambda message: print(message, flush=True),
    )
    out = save_capture(result, args.out)
    print(
        json.dumps(
            {
                "out": str(out),
                "tensors": len(result.tensors),
                "tokens": result.tokens,
                "capture_hash": result.hash(),
                "sample_rows": int(next(iter(result.tensors.values()))["sample"].shape[0]),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
