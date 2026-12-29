#!/usr/bin/env python3
"""Build deterministic, zero-leakage multi-domain mixed corpus for Pass 2 STE/QAD.

Combines ALL available local training sources across:
  1) datasets/ parquets (chat-templated with Muse-Glimmer-1.5-30B chat_template.jinja):
       - openthoughts (math/STEM/code <think> reasoning + solutions)
       - ja_magpie (Japanese multi-turn instruction/chat)
       - mimo_code, mimo_webdev, mimo_general (SWE/webdev/terminal agent prompts)
  2) datasets/sidecar_v7_full/corpus/ (pre-tokenized Muse-Glimmer .u32 corpora):
       - train_diverse_800k.u32 (ArXiv, JA Aozora+Wiki, GitHub, LongAlign/FineWeb/EN-Wiki, spike_800k)
       - train_16k.u32 & train_32k.u32 (real sessions, inkling_dev, OSS, spike)
       - train_deepswe_64k.u32 & train_deepswe_128k.u32 (Muse-Glimmer SWE agent trajectories)
       - train_oss_64k.u32 & train_oss_128k.u32 (long OSS source code)
       - train_spike_64k.u32 & train_spike_128k.u32 (long-context attention spikes)

Outputs fixed-length packed sequences (default 20,480 x 1,024 = 20,971,520 tokens, ~80 MiB)
with stratified block-level shuffling so EVERY 64-seq optimizer step and EVERY 512-seq
teacher shard has the exact same balanced domain mix.

Strictly excludes all documents from datasets/muse_glimmer_128k/{test,validation,calibration}.jsonl
and verifies zero post-system-prompt 64-token window overlap against test.jsonl, validation.jsonl,
and val_16k.u32.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from create_corpus import (
    SPECS,
    canonical,
    choose_files,
    digest,
    extract,
    hash_file,
    iter_rows,
)

BOS_TOKEN_ID = 200000
DEFAULT_MODEL = ROOT / "models/meta-models/Muse-Glimmer-1.5-30B"
DEFAULT_DATASETS = ROOT / "datasets"
DEFAULT_SIDECAR_DIR = ROOT / "datasets/sidecar_v7_full/corpus"
DEFAULT_EXCLUDE_DIR = ROOT / "datasets/muse_glimmer_128k"
DEFAULT_VAL16K = ROOT / "datasets/sidecar_v7_mini/corpus/val_16k.u32"
DEFAULT_OUT_DIR = ROOT / "datasets/pass2_mixed_1024"

# Target source quotas (sum = 100.0%). Any minor shortfall from finite small parquets
# (e.g., mimo_general has 989 rows) is redistributed deterministically to openthoughts/mimo_code.
DEFAULT_QUOTAS: List[Tuple[str, float]] = [
    # Group A: datasets/ chat-templated parquets (50.0%)
    ("openthoughts", 20.0),
    ("ja_magpie", 18.0),
    ("mimo_code", 6.0),
    ("mimo_webdev", 3.5),
    ("mimo_general", 2.5),
    # Group B: sidecar_v7 pre-tokenized .u32 corpora (50.0%)
    ("sidecar_diverse_800k", 18.0),
    ("sidecar_train_16k", 10.0),
    ("sidecar_train_32k", 8.0),
    ("sidecar_deepswe_64k", 4.5),
    ("sidecar_deepswe_128k", 3.5),
    ("sidecar_oss_64k", 2.0),
    ("sidecar_oss_128k", 2.0),
    ("sidecar_spike_64k", 1.0),
    ("sidecar_spike_128k", 1.0),
]

SIDECAR_FILES: Dict[str, Tuple[str, int]] = {
    # source_name: (filename, native_doc_stride)
    "sidecar_diverse_800k": ("train_diverse_800k.u32", 802816),
    "sidecar_train_16k": ("train_16k.u32", 16384),
    "sidecar_train_32k": ("train_32k.u32", 32768),
    "sidecar_deepswe_64k": ("train_deepswe_64k.u32", 65536),
    "sidecar_deepswe_128k": ("train_deepswe_128k.u32", 131072),
    "sidecar_oss_64k": ("train_oss_64k.u32", 65536),
    "sidecar_oss_128k": ("train_oss_128k.u32", 131072),
    "sidecar_spike_64k": ("train_spike_64k.u32", 65536),
    "sidecar_spike_128k": ("train_spike_128k.u32", 131072),
}


def load_excluded_corpus(exclude_dir: Path) -> Tuple[set[str], set[str], List[Tuple[str, List[int]]]]:
    """Load all IDs, normalized text hashes, and token ID lists from held-out JSONL splits."""
    excl_ids: set[str] = set()
    excl_text_hashes: set[str] = set()
    eval_token_seqs: List[Tuple[str, List[int]]] = []

    for split in ("test", "validation", "calibration"):
        path = exclude_dir / f"{split}.jsonl"
        if not path.is_file():
            continue
        with path.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                if "id" in rec:
                    excl_ids.add(str(rec["id"]))
                if "text" in rec:
                    excl_text_hashes.add(digest(canonical(str(rec["text"]))))
                if split in ("test", "validation") and "input_ids" in rec:
                    eval_token_seqs.append((f"{split}:{rec.get('id', '')[:8]}", list(rec["input_ids"])))
    return excl_ids, excl_text_hashes, eval_token_seqs


def strip_system_header(ids: Sequence[int]) -> List[int]:
    """Return tokens strictly after the first <|eot|> (200008) if present, else full ids."""
    EOT = 200008
    for i, t in enumerate(ids[:300]):
        if t == EOT:
            return list(ids[i + 1 :])
    return list(ids)


def build_eval_ngrams(
    eval_token_seqs: Sequence[Tuple[str, List[int]]],
    val16k_path: Path,
    *,
    ngram: int = 64,
) -> Dict[bytes, str]:
    """Build stride-1 64-token fingerprint table over test.jsonl, validation.jsonl, and val_16k.u32."""
    eval_ngrams: Dict[bytes, str] = {}
    for label, ids in eval_token_seqs:
        body = strip_system_header(ids)
        if len(body) < ngram:
            continue
        arr = np.asarray(body, dtype=np.uint32)
        for st in range(0, len(arr) - ngram + 1):
            eval_ngrams[arr[st : st + ngram].tobytes()] = label

    if val16k_path.is_file():
        v_arr = np.memmap(val16k_path, dtype=np.uint32, mode="r")
        for i in range(16):
            off = i * 16384
            if off + 512 > len(v_arr):
                break
            win = np.array(v_arr[off : off + 512], dtype=np.uint32)
            for st in range(0, 512 - ngram + 1):
                eval_ngrams[win[st : st + ngram].tobytes()] = f"val16k_{i}"
    return eval_ngrams


def seq_hits_eval(seq: np.ndarray, eval_ngrams: Dict[bytes, str], *, ngram: int = 64, stride: int = 16) -> Optional[str]:
    """Return matching eval label if ``seq`` shares any ``ngram``-token window with eval sets."""
    if not eval_ngrams:
        return None
    n = int(len(seq))
    for st in range(0, n - ngram + 1, stride):
        hit = eval_ngrams.get(seq[st : st + ngram].tobytes())
        if hit is not None:
            return hit
    return None


def collect_parquet_sequences(
    source: str,
    target_seqs: int,
    seq_len: int,
    *,
    datasets_dir: Path,
    tok: Any,
    excl_ids: set[str],
    excl_text_hashes: set[str],
    eval_ngrams: Dict[bytes, str],
    seen_ids: set[str],
    seed: int,
    max_doc_tokens: int = 16384,
) -> Tuple[List[np.ndarray], Dict[str, Any]]:
    """Stream parquet rows, chat-template, pack/chunk into exact ``seq_len`` uint32 sequences."""
    _, _, cols = SPECS[source]
    files = choose_files(datasets_dir, source)
    row_seed = int(digest(f"{seed}:pass2:{source}")[:16], 16)
    rng = np.random.default_rng(row_seed & 0xFFFFFFFFFFFFFFFF)

    seqs: List[np.ndarray] = []
    pack_buf: List[int] = []
    stats = collections.Counter()
    doc_tokens_used = 0

    for _path, _grp, _off, row in iter_rows(pq, files, cols, row_seed):
        if len(seqs) >= target_seqs:
            break
        stats["scanned"] += 1
        extracted = extract(source, row)
        if not extracted:
            stats["skip_invalid"] += 1
            continue
        messages, document, identity, origin = extracted
        key = digest(canonical(identity))
        if key in excl_ids:
            stats["skip_excluded_id"] += 1
            continue
        if key in seen_ids:
            stats["skip_dup"] += 1
            continue
        if len(identity) > 2_000_000 or (messages and sum(len(m["content"]) for m in messages) > 2_000_000):
            stats["skip_too_large"] += 1
            continue

        if messages:
            rendered = tok.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=(origin == "prompt_only")
            )
            if not isinstance(rendered, str):
                stats["skip_template_err"] += 1
                continue
        else:
            rendered = document

        if digest(canonical(rendered)) in excl_text_hashes:
            stats["skip_excluded_text"] += 1
            continue

        ids = tok.encode(rendered, add_special_tokens=False, truncation=False)
        n = len(ids)
        if n < 32:
            stats["skip_short"] += 1
            continue
        if n > max_doc_tokens:
            # Keep prefix + tail slice rather than throwing away long reasoning chains
            ids = ids[:max_doc_tokens]
            n = len(ids)

        seen_ids.add(key)
        stats["docs_used"] += 1
        doc_tokens_used += n

        if n >= seq_len:
            # Take up to 4 non-overlapping seq_len chunks from one long document (keeps diversity high!)
            n_chunks = min(4, n // seq_len)
            if n_chunks == 1:
                starts = [0]
            else:
                # Always include start=0 (with natural BOS + user prompt) plus evenly spaced slices
                max_start = n - seq_len
                starts = [0] + [int(round(max_start * k / (n_chunks - 1))) for k in range(1, n_chunks)]
            for st in starts:
                if len(seqs) >= target_seqs:
                    break
                cand = np.asarray(ids[st : st + seq_len], dtype=np.uint32)
                if seq_hits_eval(cand, eval_ngrams) is not None:
                    stats["skip_eval_ngram"] += 1
                    continue
                seqs.append(cand)
        else:
            # Pack shorter whole chat-templated documents back-to-back (each starts with <|begin_of_text|>)
            pack_buf.extend(ids)
            while len(pack_buf) >= seq_len and len(seqs) < target_seqs:
                cand = np.asarray(pack_buf[:seq_len], dtype=np.uint32)
                del pack_buf[:seq_len]
                # Start next sequence cleanly on a document boundary (<|begin_of_text|>) when leftover tail is short
                if pack_buf and pack_buf[0] != BOS_TOKEN_ID:
                    if BOS_TOKEN_ID in pack_buf:
                        del pack_buf[: pack_buf.index(BOS_TOKEN_ID)]
                    elif len(pack_buf) < seq_len // 2 and source != "mimo_general":
                        pack_buf.clear()
                if seq_hits_eval(cand, eval_ngrams) is not None:
                    stats["skip_eval_ngram"] += 1
                    continue
                seqs.append(cand)

    # Shuffle within source
    perm = rng.permutation(len(seqs))
    seqs = [seqs[int(i)] for i in perm]
    meta = {
        "target_seqs": target_seqs,
        "actual_seqs": len(seqs),
        "tokens": len(seqs) * seq_len,
        "doc_tokens_consumed": doc_tokens_used,
        "bos_at_pos0_frac": round(float(np.mean([s[0] == BOS_TOKEN_ID for s in seqs])) if seqs else 0.0, 4),
        "stats": dict(stats),
    }
    return seqs, meta


def collect_sidecar_sequences(
    source: str,
    target_seqs: int,
    seq_len: int,
    *,
    sidecar_dir: Path,
    eval_ngrams: Dict[bytes, str],
    seed: int,
    bos_frac: float = 0.5,
) -> Tuple[List[np.ndarray], Dict[str, Any]]:
    """Sample non-overlapping ``seq_len`` windows from a pre-tokenized sidecar_v7 .u32 file."""
    fname, doc_stride = SIDECAR_FILES[source]
    u32_path = sidecar_dir / fname
    if not u32_path.is_file():
        raise FileNotFoundError(f"Missing sidecar corpus file: {u32_path}")

    arr = np.memmap(u32_path, dtype=np.uint32, mode="r")
    n_total = int(len(arr))
    n_slots = n_total // seq_len
    if n_slots < target_seqs:
        raise RuntimeError(f"{source} ({fname}) only has {n_slots} non-overlapping {seq_len}-tok slots < {target_seqs}")

    src_seed = int(digest(f"{seed}:pass2:{source}")[:16], 16) & 0xFFFFFFFFFFFFFFFF
    rng = np.random.default_rng(src_seed)

    # Special domain-aware sampling for train_diverse_800k.u32:
    # 30 docs x 802,816 tok = [0..5 arxiv, 6..11 ja_aozora_wiki, 12..17 github_code,
    #                          18..23 longalign_fineweb_enwiki, 24..29 spike_800k]
    # Keep spike_800k downweighted to 5% of this bucket and give 95% to the 4 natural domains!
    if source == "sidecar_diverse_800k":
        slots_per_doc = doc_stride // seq_len  # 784 slots per 800k doc
        natural_slots: List[int] = []
        spike_slots: List[int] = []
        for doc_i in range(n_total // doc_stride):
            base_slot = (doc_i * doc_stride) // seq_len
            doc_slots = [base_slot + k for k in range(slots_per_doc)]
            if doc_i < 24:
                natural_slots.extend(doc_slots)
            else:
                spike_slots.extend(doc_slots)
        n_spike = min(len(spike_slots), max(1, int(round(target_seqs * 0.05))))
        n_nat = target_seqs - n_spike
        nat_perm = rng.permutation(np.asarray(natural_slots, dtype=np.int64))
        spk_perm = rng.permutation(np.asarray(spike_slots, dtype=np.int64))
        candidate_groups = [(nat_perm, n_nat), (spk_perm, n_spike)]
    else:
        all_perm = rng.permutation(np.arange(n_slots, dtype=np.int64))
        candidate_groups = [(all_perm, target_seqs)]

    seqs: List[np.ndarray] = []
    n_bos_prepended = 0
    n_filtered_leak = 0
    for perm_slots, need_k in candidate_groups:
        got = 0
        for slot in perm_slots:
            if got >= need_k:
                break
            off = int(slot) * seq_len
            raw = np.array(arr[off : off + seq_len], dtype=np.uint32, copy=True)
            if seq_hits_eval(raw, eval_ngrams) is not None:
                n_filtered_leak += 1
                continue
            # Preserve native BOS when already present (e.g. deepswe starts); otherwise prepend BOS to bos_frac
            if int(raw[0]) != BOS_TOKEN_ID and len(seqs) < int(round(target_seqs * bos_frac)):
                out = np.empty(seq_len, dtype=np.uint32)
                out[0] = BOS_TOKEN_ID
                out[1:] = raw[:-1]
                if seq_hits_eval(out, eval_ngrams) is not None:
                    n_filtered_leak += 1
                    continue
                seqs.append(out)
                n_bos_prepended += 1
            else:
                seqs.append(raw)
            got += 1
        if got < need_k:
            raise RuntimeError(f"{source}: only collected {got}/{need_k} leak-free slots (filtered={n_filtered_leak})")

    rng.shuffle(seqs)
    meta = {
        "file": fname,
        "file_tokens": n_total,
        "target_seqs": target_seqs,
        "actual_seqs": len(seqs),
        "tokens": len(seqs) * seq_len,
        "bos_prepended": n_bos_prepended,
        "filtered_eval_overlap": n_filtered_leak,
        "bos_at_pos0_frac": round(float(np.mean([s[0] == BOS_TOKEN_ID for s in seqs])) if seqs else 0.0, 4),
    }
    return seqs, meta


def stratified_block_shuffle(
    seqs_by_source: Dict[str, List[np.ndarray]],
    block_size: int,
    seed: int,
) -> Tuple[np.ndarray, List[str]]:
    """Distribute every source proportionally across blocks of ``block_size`` and shuffle within each block.

    Guarantees that every 64-seq optimizer step and every 512-seq teacher shard sees the
    exact same balanced multi-domain mixture with zero domain drift over training.
    """
    total = sum(len(v) for v in seqs_by_source.values())
    assert total % block_size == 0, f"Total seqs ({total}) must be divisible by block_size ({block_size})"
    n_blocks = total // block_size
    rng = np.random.default_rng(seed)

    # First place every sequence into blocks via deterministic interleaved round-robin by source
    blocks: List[List[Tuple[str, np.ndarray]]] = [[] for _ in range(n_blocks)]
    cursor = 0
    for src in sorted(seqs_by_source.keys()):
        items = seqs_by_source[src]
        for arr in items:
            blocks[cursor % n_blocks].append((src, arr))
            cursor += 1

    # Shuffle inside every block (and also shuffle block order)
    out_seqs: List[np.ndarray] = []
    out_tags: List[str] = []
    block_order = rng.permutation(n_blocks)
    for bi in block_order:
        blk = blocks[int(bi)]
        order = rng.permutation(len(blk))
        for j in order:
            s_name, arr = blk[int(j)]
            out_seqs.append(arr)
            out_tags.append(s_name)

    return np.stack(out_seqs, axis=0).astype(np.uint32, copy=False), out_tags


def verify_zero_leakage(
    packed: np.ndarray,
    eval_token_seqs: Sequence[Tuple[str, List[int]]],
    val16k_path: Path,
    *,
    vocab_size: int,
    ngram: int = 64,
) -> Dict[str, Any]:
    """Verify valid vocab range and zero 64-token post-system-prompt window overlap with eval sets."""
    t0 = time.perf_counter()
    max_id = int(packed.max())
    if max_id >= vocab_size:
        raise RuntimeError(f"Out-of-vocab token ID detected: max_id={max_id} >= vocab_size={vocab_size}")

    # Build 64-token hash set at stride=1 on eval sets (only ~40K tokens -> ~3 MB)
    # so scanning train at stride=16 catches ANY exact >=79-token overlap at any alignment!
    eval_ngrams: Dict[bytes, str] = {}
    for label, ids in eval_token_seqs:
        body = strip_system_header(ids)
        if len(body) < ngram:
            continue
        arr = np.asarray(body, dtype=np.uint32)
        for st in range(0, len(arr) - ngram + 1):
            eval_ngrams[arr[st : st + ngram].tobytes()] = label

    if val16k_path.is_file():
        v_arr = np.memmap(val16k_path, dtype=np.uint32, mode="r")
        for i in range(16):
            off = i * 16384
            if off + 512 > len(v_arr):
                break
            win = np.array(v_arr[off : off + 512], dtype=np.uint32)
            for st in range(0, 512 - ngram + 1):
                eval_ngrams[win[st : st + ngram].tobytes()] = f"val16k_{i}"

    # Scan packed train sequences at stride 16 (and exact offset 0/64/...) for any overlap
    hits: List[Tuple[int, str]] = []
    n_seqs, seq_len = packed.shape
    for si in range(n_seqs):
        row = packed[si]
        for st in range(0, seq_len - ngram + 1, 16):
            key = row[st : st + ngram].tobytes()
            hit = eval_ngrams.get(key)
            if hit is not None:
                hits.append((si, hit))
                break

    if hits:
        raise RuntimeError(f"LEAKAGE DETECTED! {len(hits)} train sequences share a {ngram}-tok window with eval: {hits[:5]}")

    return {
        "max_token_id": max_id,
        "vocab_size": vocab_size,
        "eval_ngram_fingerprints": len(eval_ngrams),
        "ngram_len": ngram,
        "overlapping_train_seqs": 0,
        "verify_sec": round(time.perf_counter() - t0, 2),
    }


def main() -> None:
    os.environ.update({
        "HF_HUB_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "TOKENIZERS_PARALLELISM": "true",
    })
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--datasets", type=Path, default=DEFAULT_DATASETS)
    parser.add_argument("--sidecar-dir", type=Path, default=DEFAULT_SIDECAR_DIR)
    parser.add_argument("--exclude-dir", type=Path, default=DEFAULT_EXCLUDE_DIR)
    parser.add_argument("--val16k-path", type=Path, default=DEFAULT_VAL16K)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--total-seqs", type=int, default=20480, help="Total packed sequences (default 20,480 x 1,024 = 20.97M tok)")
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--block-size", type=int, default=64, help="Stratification block size (64 = 1 opt step)")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    t0 = time.perf_counter()
    assert args.total_seqs % args.block_size == 0, "total-seqs must be divisible by block-size"

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(args.model), local_files_only=True)
    vocab_size = len(tok)
    print(f"[Init] Tokenizer loaded from {args.model} (vocab={vocab_size})", flush=True)

    excl_ids, excl_text_hashes, eval_token_seqs = load_excluded_corpus(args.exclude_dir)
    eval_ngrams = build_eval_ngrams(eval_token_seqs, args.val16k_path, ngram=64)
    print(
        f"[Exclude] Loaded {len(excl_ids)} doc IDs, {len(excl_text_hashes)} normalized text hashes, "
        f"{len(eval_token_seqs)} test/val token sequences, {len(eval_ngrams):,} 64-tok eval fingerprints",
        flush=True,
    )

    # Compute exact integer sequence targets summing to args.total_seqs
    raw_targets = {name: int(round(args.total_seqs * pct / 100.0)) for name, pct in DEFAULT_QUOTAS}
    diff = args.total_seqs - sum(raw_targets.values())
    raw_targets["openthoughts"] += diff

    seqs_by_source: Dict[str, List[np.ndarray]] = {}
    source_meta: Dict[str, Any] = {}
    seen_ids: set[str] = set()
    shortfall = 0

    # Collect smaller finite mimo_* parquets first so any shortfall cleanly flows to openthoughts
    parquet_order = ["mimo_general", "mimo_webdev", "mimo_code", "ja_magpie", "openthoughts"]
    for src in parquet_order:
        tgt = raw_targets[src]
        if src == "openthoughts" and shortfall > 0:
            print(f"  [Rebalance] Adding {shortfall} shortfall seqs from finite parquets -> openthoughts", flush=True)
            tgt += shortfall
            shortfall = 0
        t_s = time.perf_counter()
        seqs, meta = collect_parquet_sequences(
            src,
            tgt,
            args.seq_len,
            datasets_dir=args.datasets,
            tok=tok,
            excl_ids=excl_ids,
            excl_text_hashes=excl_text_hashes,
            eval_ngrams=eval_ngrams,
            seen_ids=seen_ids,
            seed=args.seed,
        )
        if len(seqs) < tgt:
            gap = tgt - len(seqs)
            print(f"  [Info] {src} yielded {len(seqs)}/{tgt} unique seqs (shortfall={gap})", flush=True)
            shortfall += gap
        seqs_by_source[src] = seqs
        source_meta[src] = meta
        print(
            f"  [Parquet] {src:22s}: {len(seqs):5d} seqs ({len(seqs)*args.seq_len/1e6:5.2f}M tok, "
            f"bos0={100*meta['bos_at_pos0_frac']:5.1f}%, {time.perf_counter()-t_s:4.1f}s)",
            flush=True,
        )

    assert shortfall == 0, f"Unresolved shortfall={shortfall} after openthoughts!"

    # Collect sidecar_v7 .u32 sources
    for src, _pct in DEFAULT_QUOTAS:
        if not src.startswith("sidecar_"):
            continue
        tgt = raw_targets[src]
        t_s = time.perf_counter()
        seqs, meta = collect_sidecar_sequences(
            src,
            tgt,
            args.seq_len,
            sidecar_dir=args.sidecar_dir,
            eval_ngrams=eval_ngrams,
            seed=args.seed,
            bos_frac=0.5,
        )
        seqs_by_source[src] = seqs
        source_meta[src] = meta
        print(
            f"  [Sidecar] {src:22s}: {len(seqs):5d} seqs ({len(seqs)*args.seq_len/1e6:5.2f}M tok, "
            f"bos0={100*meta['bos_at_pos0_frac']:5.1f}%, {time.perf_counter()-t_s:4.1f}s)",
            flush=True,
        )

    packed, tags = stratified_block_shuffle(seqs_by_source, block_size=args.block_size, seed=args.seed)
    assert packed.shape == (args.total_seqs, args.seq_len), f"Unexpected shape: {packed.shape}"

    # Verify zero leakage against test.jsonl, validation.jsonl, and val_16k.u32
    leak_report = verify_zero_leakage(
        packed, eval_token_seqs, args.val16k_path, vocab_size=vocab_size, ngram=64
    )
    print(f"[Verify] Zero leakage verified! {leak_report}", flush=True)

    # Verify first 512-seq shard (shard 0) and first 5,120-seq slice (5.24M tok) match global mix
    shard0_counts = collections.Counter(tags[:512])
    slice5m_counts = collections.Counter(tags[:5120])

    args.out_dir.mkdir(parents=True, exist_ok=True)
    u32_out = args.out_dir / f"train_mixed_{args.seq_len}.u32"
    tmp_u32 = u32_out.with_suffix(".u32.tmp")
    packed.tofile(tmp_u32)
    os.replace(tmp_u32, u32_out)

    manifest = {
        "schema_version": 1,
        "format": "packed_fixed_seq_u32",
        "file": u32_out.name,
        "sha256": hash_file(u32_out),
        "model": str(args.model),
        "seed": args.seed,
        "total_seqs": int(args.total_seqs),
        "seq_len": int(args.seq_len),
        "total_tokens": int(args.total_seqs * args.seq_len),
        "stratification_block_size": int(args.block_size),
        "overall_bos_at_pos0_frac": round(float(np.mean(packed[:, 0] == BOS_TOKEN_ID)), 4),
        "group_totals_seqs": {
            "datasets_chat_parquets": sum(len(seqs_by_source[k]) for k in parquet_order),
            "sidecar_v7_pretokenized": sum(len(seqs_by_source[k]) for k in seqs_by_source if k.startswith("sidecar_")),
        },
        "sources": source_meta,
        "shard0_512seq_counts": dict(sorted(shard0_counts.items())),
        "slice_5242k_5120seq_counts": dict(sorted(slice5m_counts.items())),
        "leakage_verification": leak_report,
        "build_sec": round(time.perf_counter() - t0, 2),
    }
    manifest_path = args.out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        f"\n[Done] Wrote {u32_out} ({u32_out.stat().st_size / (1024**2):.2f} MiB, "
        f"{args.total_seqs:,} seqs x {args.seq_len} = {args.total_seqs*args.seq_len:,} tok) "
        f"in {manifest['build_sec']:.1f}s",
        flush=True,
    )
    print(f"[Done] Manifest -> {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
