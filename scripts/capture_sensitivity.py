#!/usr/bin/env python3
"""Capture per-output-channel sensitivity diag(H_O) via true Fisher (lightweight YAQA).

Writes deterministic ordered-FP64 ``diag_ho[N]`` per target ``nn.Linear`` layer
for Phase 3 N-direction banding (``SRDConfig(use_n_banding=True, sensitivity_path=...)``).

Usage::

    python scripts/capture_sensitivity.py \
        --model models/Qwen/Qwen3.8-27B \
        --corpus datasets/corpus_roles --partition validation \
        --max-length 512 --limit 4 \
        --names model.layers.0.self_attn.q_proj model.layers.0.mlp.down_proj \
        --devices 2,3 --out stats/sensitivity/validation_512.pt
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
    return os.environ.get("HIP_VISIBLE_DEVICES", "2,3")


if "HIP_VISIBLE_DEVICES" not in os.environ:
    os.environ["HIP_VISIBLE_DEVICES"] = _preparse_devices(sys.argv[1:])

import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from srd_quark_plugin.corpus import read_corpus  # noqa: E402
from srd_quark_plugin.hf_model import load_unquantized_model  # noqa: E402
from srd_quark_plugin.sensitivity import capture_output_sensitivity, save_sensitivity  # noqa: E402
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
    parser.add_argument("--loss-mode", choices=("true_fisher", "ce"), default="true_fisher")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--devices", default="2,3")
    parser.add_argument("--max-memory-gib", type=float, default=27.0)
    args = parser.parse_args(argv)

    documents = read_corpus(
        args.corpus, args.partition, max_length=args.max_length, limit=args.limit
    )
    print(
        f"{args.partition}: {len(documents)} documents, "
        f"{sum(d.tokens for d in documents)} tokens (loss_mode={args.loss_mode})",
        flush=True,
    )
    model = load_unquantized_model(
        args.model,
        max_memory_gib=args.max_memory_gib,
        log=lambda message: print(message, flush=True),
    )
    result = capture_output_sensitivity(
        model,
        documents,
        args.names,
        device=input_device(model, torch.device("cuda:0")),
        max_length=args.max_length,
        loss_mode=args.loss_mode,
        seed=args.seed,
        progress=lambda message: print(message, flush=True),
    )
    out = save_sensitivity(result, args.out)
    print(
        json.dumps(
            {
                "out": str(out),
                "layers": len(result.diag_ho),
                "tokens": result.tokens,
                "loss_mode": result.loss_mode,
                "seed": result.seed,
                "sensitivity_hash": result.hash(),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
