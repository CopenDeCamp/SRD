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
from srd_quark_plugin.sensitivity import (  # noqa: E402
    capture_output_sensitivity,
    capture_streaming_output_sensitivity,
    save_sensitivity,
)
from srd_quark_plugin.streaming import (  # noqa: E402
    _call_block,
    capture_initial_block_inputs,
    find_decoder_blocks,
)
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
    parser.add_argument("--tail-chunk-size", type=int, default=256)
    parser.add_argument(
        "--streaming",
        action="store_true",
        help="Use block-checkpointed streaming backward (bounds GPU VRAM to 1 block at a time)",
    )
    parser.add_argument("--chunk-batches", type=int, default=4)
    args = parser.parse_args(argv)

    documents = read_corpus(
        args.corpus, args.partition, max_length=args.max_length, limit=args.limit
    )
    print(
        f"{args.partition}: {len(documents)} documents, "
        f"{sum(d.tokens for d in documents)} tokens (loss_mode={args.loss_mode}, streaming={args.streaming})",
        flush=True,
    )
    if args.streaming:
        from transformers import AutoModelForCausalLM

        model = AutoModelForCausalLM.from_pretrained(
            args.model,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            trust_remote_code=True,
        ).eval()
        dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        b_path, blocks = find_decoder_blocks(model)
        name_set = set(args.names)
        calib_batches = [
            {"input_ids": d.ids[:, : args.max_length] if int(d.ids.shape[1]) > args.max_length else d.ids}
            for d in documents
        ]
        hiddens, kwargs_list = capture_initial_block_inputs(
            model, blocks, calib_batches, block_list_path=b_path
        )

        def _select_targets(blk, prefix):
            linears = []
            for loc_name, mod in blk.named_modules():
                if not loc_name or not isinstance(mod, torch.nn.Linear):
                    continue
                full = f"{prefix}.{loc_name}"
                if full in name_set:
                    linears.append((full, loc_name, mod))
            return linears, []

        result = capture_streaming_output_sensitivity(
            model,
            blocks,
            b_path,
            hiddens,
            kwargs_list,
            _call_block,
            _select_targets,
            device=dev,
            input_ids_list=[b["input_ids"] for b in calib_batches],
            doc_ids=[d.id for d in documents],
            chunk_batches=args.chunk_batches,
            tail_chunk_size=args.tail_chunk_size,
            loss_mode=args.loss_mode,
            seed=args.seed,
            progress=lambda message: print(message, flush=True),
        )
    else:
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
            tail_chunk_size=args.tail_chunk_size,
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
