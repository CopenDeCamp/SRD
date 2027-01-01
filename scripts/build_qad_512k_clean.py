#!/usr/bin/env python3
"""Build a clean, balanced 512K-token QAD corpus (512 seqs x 1,024 tok = 524,288 tok)
with ZERO sidecar_v7 contamination and ZERO 16-token n-gram overlap against:
  - Tier 1: scan_neutral_dev_teachers.pt (6 domains x 2 seqs)
  - Tier 2: ood_select_teachers.pt & ood_select_v2_teachers.pt (6 domains x 16 seqs)
  - Tier 3: ood_final_teachers.pt (4 domains x 16 seqs — holdout)
  - PTQ   : datasets/exl3_standard_512k/exl3_standard_512k.u32

4 Balanced Domains (1:1:1:1 interleaved across every 4 seqs -> balanced per 128k eval window):
  1. ja_magpie       (25%, 128 seqs): local datasets/ja-magpie (Japanese multi-turn QA)
  2. openhermes_100k (25%, 128 seqs): HuggingFaceTB/smoltalk openhermes-100k (General EN / knowledge / chat)
  3. numina_cot_100k (25%, 128 seqs): HuggingFaceTB/smoltalk numina-cot-100k (Math / STEM CoT, de-duped vs OOD)
  4. clean_code      (25%, 128 seqs): 64 seqs HuggingFaceTB/smoltalk self-oss-instruct
                                      + 64 seqs local datasets/openthoughts (Python CoT)

Run on CPU only to build the corpus (.u32 + manifest.json):
  HIP_VISIBLE_DEVICES="" CUDA_VISIBLE_DEVICES="" PYTHONPATH=src python -u scripts/build_qad_512k_clean.py

Optionally pass --build-teachers on 4x R9700 to precompute BF16 top-64 teacher shards:
  HIP_VISIBLE_DEVICES=0,1,2,3 PYTORCH_HIP_ALLOC_CONF=max_split_size_mb:256 \
  PYTHONPATH=src python -u scripts/build_qad_512k_clean.py --build-teachers
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Set, Tuple

import numpy as np
import pyarrow.parquet as pq
import torch
import transformers
from huggingface_hub import hf_hub_download

ROOT = Path("/home/zen/work/SRD")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

MODEL_PATH = ROOT / "models/meta-models/Muse-Glimmer-1.5-30B"
OOD_CACHE_DIR = ROOT / "research/results/ood_eval_cache"
EXL3_CAL_U32 = ROOT / "datasets/exl3_standard_512k/exl3_standard_512k.u32"

OUT_CORPUS_DIR = ROOT / "datasets/qad_512k_clean"
OUT_CORPUS_U32 = OUT_CORPUS_DIR / "qad_512k.u32"
OUT_MANIFEST = OUT_CORPUS_DIR / "manifest.json"
OUT_TEACHER_DIR = ROOT / "research/results/qad_512k_clean_teachers"

SEQ_LEN = 1024
NGRAM_N = 16
SEED = 20260512


def _extract_ngrams(ids: List[int], n: int = NGRAM_N) -> Set[bytes]:
    if len(ids) < n:
        return set()
    arr = np.asarray(ids, dtype=np.uint32)
    # Strided view of shape (len - n + 1, n)
    out: Set[bytes] = set()
    for i in range(0, len(arr) - n + 1, 4):
        out.add(arr[i : i + n].tobytes())
    return out


def _has_ngram_overlap(ids: List[int], forbidden: Set[bytes], n: int = NGRAM_N) -> bool:
    if len(ids) < n or not forbidden:
        return False
    arr = np.asarray(ids, dtype=np.uint32)
    for i in range(0, len(arr) - n + 1):
        if arr[i : i + n].tobytes() in forbidden:
            return True
    return False


def collect_forbidden_ood_ngrams(tokenizer: Any) -> Tuple[Set[bytes], Dict[str, int]]:
    """Collect 16-token n-grams from all OOD tiers (1, 2, 3) and PTQ calibration corpus."""
    forbidden: Set[bytes] = set()
    stats: Dict[str, int] = {}

    def _add_seq(seq_ids: List[int]) -> None:
        arr = np.asarray(seq_ids, dtype=np.uint32)
        if len(arr) < NGRAM_N:
            return
        # Dense stride=1 indexing so any candidate sequence overlapping at ANY offset is caught
        for i in range(0, len(arr) - NGRAM_N + 1):
            forbidden.add(arr[i : i + NGRAM_N].tobytes())

    # 1) Load cached OOD teacher files if present
    pt_files = [
        OOD_CACHE_DIR / "scan_neutral_dev_teachers.pt",
        OOD_CACHE_DIR / "ood_select_teachers.pt",
        OOD_CACHE_DIR / "ood_select_v2_teachers.pt",
        OOD_CACHE_DIR / "ood_final_teachers.pt",
    ]
    loaded_v2 = False
    for p in pt_files:
        if not p.is_file():
            continue
        doc = torch.load(p, map_location="cpu", weights_only=False, mmap=True)
        n_seqs = 0
        for dom, items in doc.get("domains", {}).items():
            for it in items:
                tok_t = it["ids"] if "ids" in it else it["input_ids"]
                ids = tok_t.reshape(-1).tolist()
                _add_seq(ids)
                n_seqs += 1
        stats[p.name] = n_seqs
        if p.name == "ood_select_v2_teachers.pt":
            loaded_v2 = True
        del doc
        gc.collect()

    # 2) If ood_select_v2_teachers.pt isn't saved yet, build its exact 6-domain sequences directly on CPU
    if not loaded_v2:
        from build_ood_select_v2_and_eval import build_disjoint_6domain_corpora
        sel_dom, scn_dom = build_disjoint_6domain_corpora(tokenizer, n_select=16, n_scan=2)
        n_sel = 0
        for dom, seqs in sel_dom.items():
            for s in seqs:
                _add_seq(s.reshape(-1).tolist())
                n_sel += 1
        n_scn = 0
        for dom, seqs in scn_dom.items():
            for s in seqs:
                _add_seq(s.reshape(-1).tolist())
                n_scn += 1
        stats["ood_select_v2_live"] = n_sel
        stats["scan_neutral_dev_live"] = n_scn

    # 3) Also index PTQ corpus (exl3_standard_512k.u32) so QAD has zero overlap with PTQ cal too
    if EXL3_CAL_U32.is_file():
        arr = np.memmap(EXL3_CAL_U32, dtype=np.uint32, mode="r").reshape(-1, SEQ_LEN)
        for i in range(arr.shape[0]):
            _add_seq(arr[i].tolist())
        stats["exl3_standard_512k.u32"] = int(arr.shape[0])

    return forbidden, stats


def format_chat_messages(msgs: List[Dict[str, Any]], *, role_key: str = "role", content_key: str = "content") -> str:
    parts: List[str] = []
    for m in msgs:
        role = str(m.get(role_key, "")).strip().lower()
        content = str(m.get(content_key, "")).strip()
        if not content:
            continue
        if role in ("human", "user"):
            parts.append(f"user: {content}")
        elif role in ("gpt", "assistant"):
            parts.append(f"assistant: {content}")
        elif role == "system":
            parts.append(f"system: {content}")
    return "\n".join(parts) + "\n" if parts else ""


def pack_clean_docs_to_seqs(
    tokenizer: Any,
    docs: Iterable[str],
    n_target: int,
    forbidden: Set[bytes],
    *,
    seq_len: int = SEQ_LEN,
    bos_id: int,
    eos_id: int,
    max_doc_toks: int = 2048,
) -> Tuple[List[List[int]], Dict[str, int]]:
    seqs: List[List[int]] = []
    buf: List[int] = []
    scanned = 0
    used = 0
    skipped_overlap = 0
    skipped_short = 0

    for text in docs:
        scanned += 1
        if not text or len(text) < 80:
            skipped_short += 1
            continue
        if "\ufffd" in text:
            continue
        ids = tokenizer.encode(text, add_special_tokens=False)
        if len(ids) < 32:
            skipped_short += 1
            continue
        if len(ids) > max_doc_toks:
            ids = ids[:max_doc_toks]
        if _has_ngram_overlap(ids, forbidden):
            skipped_overlap += 1
            continue

        used += 1
        doc_ids = [bos_id] + ids + [eos_id]
        buf.extend(doc_ids)
        while len(buf) >= seq_len and len(seqs) < n_target:
            cand = buf[:seq_len]
            buf = buf[seq_len:]
            if _has_ngram_overlap(cand, forbidden):
                skipped_overlap += 1
                continue
            seqs.append(cand)
        if len(seqs) >= n_target:
            break

    if len(seqs) < n_target:
        raise RuntimeError(f"Only packed {len(seqs)}/{n_target} clean sequences (scanned={scanned}, overlap={skipped_overlap})")
    return seqs, {
        "scanned": scanned,
        "docs_used": used,
        "skipped_overlap": skipped_overlap,
        "skipped_short": skipped_short,
        "seqs": len(seqs),
        "tokens": len(seqs) * seq_len,
    }


def build_corpus(tokenizer: Any) -> Dict[str, Any]:
    t0 = time.perf_counter()
    bos_id = int(tokenizer.bos_token_id)
    eos_id = int(tokenizer.eos_token_id)
    rng = random.Random(SEED)

    print("[1/4] Indexing 16-token forbidden n-grams from OOD Tier 1/2/3 & exl3_standard_512k...", flush=True)
    forbidden, forbid_stats = collect_forbidden_ood_ngrams(tokenizer)
    print(f"  Indexed {len(forbidden):,} unique 16-token n-grams from {forbid_stats}", flush=True)

    # Bucket 1: ja-magpie (128 seqs = 131,072 tok)
    print("\n[2/4] Packing 4 balanced domains (128 seqs each = 512 seqs = 524,288 tok)...", flush=True)
    t_ja = pq.read_table(ROOT / "datasets/ja-magpie/default/train/0000.parquet", columns=["conversations"])
    ja_convs = t_ja["conversations"].to_pylist()
    # Skip first 10k rows (used in legacy qad_1m/pass2) and sample deterministically from [15000:45000]
    ja_idx = list(range(15000, min(45000, len(ja_convs))))
    rng.shuffle(ja_idx)
    ja_docs = (format_chat_messages(ja_convs[i], role_key="role", content_key="content") for i in ja_idx)
    ja_seqs, ja_st = pack_clean_docs_to_seqs(tokenizer, ja_docs, 128, forbidden, bos_id=bos_id, eos_id=eos_id)
    print(f"  [1/4 ja_magpie      ] {ja_st}", flush=True)
    del t_ja, ja_convs

    # Bucket 2: HuggingFaceTB/smoltalk openhermes-100k (128 seqs = 131,072 tok)
    p_oh = hf_hub_download("HuggingFaceTB/smoltalk", "data/openhermes-100k/train-00000-of-00001.parquet", repo_type="dataset")
    t_oh = pq.read_table(p_oh, columns=["messages"])
    oh_msgs = t_oh["messages"].to_pylist()
    oh_idx = list(range(len(oh_msgs)))
    rng.shuffle(oh_idx)
    oh_docs = (format_chat_messages(oh_msgs[i], role_key="role", content_key="content") for i in oh_idx)
    oh_seqs, oh_st = pack_clean_docs_to_seqs(tokenizer, oh_docs, 128, forbidden, bos_id=bos_id, eos_id=eos_id)
    print(f"  [2/4 openhermes_100k] {oh_st}", flush=True)
    del t_oh, oh_msgs

    # Bucket 3: HuggingFaceTB/smoltalk numina-cot-100k (128 seqs = 131,072 tok, de-duped vs GSM8K/MATH/MMLU)
    p_nm = hf_hub_download("HuggingFaceTB/smoltalk", "data/numina-cot-100k/train-00000-of-00001.parquet", repo_type="dataset")
    t_nm = pq.read_table(p_nm, columns=["messages"])
    nm_msgs = t_nm["messages"].to_pylist()
    nm_idx = list(range(len(nm_msgs)))
    rng.shuffle(nm_idx)
    nm_docs = (format_chat_messages(nm_msgs[i], role_key="role", content_key="content") for i in nm_idx)
    nm_seqs, nm_st = pack_clean_docs_to_seqs(tokenizer, nm_docs, 128, forbidden, bos_id=bos_id, eos_id=eos_id)
    print(f"  [3/4 numina_cot_100k] {nm_st}", flush=True)
    del t_nm, nm_msgs

    # Bucket 4a: HuggingFaceTB/smoltalk self-oss-instruct (64 seqs)
    p_oss = hf_hub_download("HuggingFaceTB/smoltalk", "data/self-oss-instruct/train-00000-of-00001.parquet", repo_type="dataset")
    t_oss = pq.read_table(p_oss, columns=["messages"])
    oss_msgs = t_oss["messages"].to_pylist()
    oss_idx = list(range(len(oss_msgs)))
    rng.shuffle(oss_idx)
    oss_docs = (format_chat_messages(oss_msgs[i], role_key="role", content_key="content") for i in oss_idx)
    oss_seqs, oss_st = pack_clean_docs_to_seqs(tokenizer, oss_docs, 64, forbidden, bos_id=bos_id, eos_id=eos_id)
    print(f"  [4a  self_oss_code  ] {oss_st}", flush=True)
    del t_oss, oss_msgs

    # Bucket 4b: local openthoughts Python CoT (64 seqs)
    t_ot = pq.read_table(ROOT / "datasets/openthoughts/data/train-00000-of-00006.parquet", columns=["conversations"])
    ot_convs = t_ot["conversations"].to_pylist()
    ot_idx = list(range(len(ot_convs)))
    rng.shuffle(ot_idx)
    ot_docs = (format_chat_messages(ot_convs[i], role_key="from", content_key="value") for i in ot_idx)
    ot_seqs, ot_st = pack_clean_docs_to_seqs(tokenizer, ot_docs, 64, forbidden, bos_id=bos_id, eos_id=eos_id)
    print(f"  [4b  openthoughts_py] {ot_st}", flush=True)
    del t_ot, ot_convs

    # Interleave 1:1:1:1 across every 4 seqs (code bucket alternates self-oss & openthoughts)
    code_seqs: List[List[int]] = []
    for i in range(64):
        code_seqs.append(oss_seqs[i])
        code_seqs.append(ot_seqs[i])

    all_seqs: List[List[int]] = []
    for i in range(128):
        all_seqs.append(ja_seqs[i])
        all_seqs.append(oh_seqs[i])
        all_seqs.append(nm_seqs[i])
        all_seqs.append(code_seqs[i])

    # Final full verification pass: 0 overlapping sequences, 0 OOB IDs, 0 replacement chars
    print("\n[3/4] Final strict verification pass on all 512 sequences...", flush=True)
    arr = np.asarray(all_seqs, dtype=np.uint32)
    assert arr.shape == (512, SEQ_LEN), f"Unexpected shape {arr.shape}"
    assert int(arr.max()) < len(tokenizer), f"OOB token ID {int(arr.max())} >= {len(tokenizer)}"
    overlap_hits = sum(1 for i in range(arr.shape[0]) if _has_ngram_overlap(arr[i].tolist(), forbidden))
    assert overlap_hits == 0, f"Found {overlap_hits} sequences with 16-token overlap!"

    OUT_CORPUS_DIR.mkdir(parents=True, exist_ok=True)
    arr.tofile(OUT_CORPUS_U32)
    sha256 = hashlib.sha256(OUT_CORPUS_U32.read_bytes()).hexdigest()

    manifest = {
        "format": "packed_fixed_seq_u32",
        "file": OUT_CORPUS_U32.name,
        "sha256": sha256,
        "model": str(MODEL_PATH),
        "seed": SEED,
        "total_seqs": 512,
        "seq_len": SEQ_LEN,
        "total_tokens": 512 * SEQ_LEN,
        "interleave": "1:1:1:1 (ja_magpie, openhermes_100k, numina_cot_100k, clean_code[self_oss/openthoughts])",
        "sidecar_v7_fraction": 0.0,
        "ngram_dedup_n": NGRAM_N,
        "verified_overlap_hits": overlap_hits,
        "forbidden_sources": forbid_stats,
        "sources": {
            "ja_magpie": ja_st,
            "openhermes_100k": oh_st,
            "numina_cot_100k": nm_st,
            "self_oss_instruct": oss_st,
            "openthoughts_py": ot_st,
        },
        "recommended_qad_flags": {
            "teacher_shards": str(OUT_TEACHER_DIR.relative_to(ROOT)),
            "qad_steps": 16,
            "eval_every": 4,
            "note": "16 steps x 32 seqs/step = 512 seqs (524,288 tok); evaluates ood_select_v2 every 128k tok with --qad-early-stop",
        },
    }
    OUT_MANIFEST.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  Saved {OUT_CORPUS_U32} ({OUT_CORPUS_U32.stat().st_size:,} B, sha256={sha256[:16]}...) in {time.perf_counter()-t0:.1f}s", flush=True)
    return manifest


def build_teachers() -> None:
    from eval_ood_head_to_head import make_dmap
    from pass1_muse_glimmer_hybrid import precompute_teacher_topk_batched

    assert OUT_CORPUS_U32.is_file(), f"Corpus missing: {OUT_CORPUS_U32}"
    shard0 = OUT_TEACHER_DIR / "teacher_shard_0000_0512.pt"
    if shard0.is_file():
        print(f"[4/4] Teacher shard already exists: {shard0}", flush=True)
        return

    n_gpus = min(4, torch.cuda.device_count())
    assert n_gpus == 4, f"Expected 4 discrete GPUs, got {n_gpus}"
    cfg_hf = transformers.AutoConfig.from_pretrained(str(MODEL_PATH))
    dmap = make_dmap(int(cfg_hf.text_config.num_hidden_layers))

    print("[4/4] Loading BF16 Muse-Glimmer-1.5-30B to precompute 512K clean QAD teacher shard...", flush=True)
    model = transformers.AutoModelForImageTextToText.from_pretrained(
        str(MODEL_PATH), dtype=torch.bfloat16, device_map=dmap, low_cpu_mem_usage=True,
    )
    model.eval()
    if hasattr(model.model, "vision_tower"):
        model.model.vision_tower = None
        model.model.vision_adapter = None
        model.model.vision_projection = None
        gc.collect()
        torch.cuda.empty_cache()

    arr = np.memmap(OUT_CORPUS_U32, dtype=np.uint32, mode="r").reshape(512, SEQ_LEN)
    seqs = [torch.from_numpy(np.array(arr[i], dtype=np.int64, copy=True)) for i in range(512)]
    with torch.no_grad():
        precompute_teacher_topk_batched(
            model,
            seqs,
            batch_size=2,
            top_k=64,
            shard_dir=OUT_TEACHER_DIR,
            shard_size=512,
        )
    print(f"  Saved 512K clean QAD teacher shard -> {OUT_TEACHER_DIR}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Build clean 512K QAD corpus (zero sidecar_v7, zero OOD overlap)")
    ap.add_argument("--build-teachers", action="store_true", help="Also precompute BF16 top-64 teacher shard on 4x R9700")
    ap.add_argument("--force-corpus", action="store_true", help="Rebuild .u32 corpus even if it already exists")
    args = ap.parse_args()

    if args.force_corpus or not OUT_CORPUS_U32.is_file():
        tokenizer = transformers.AutoTokenizer.from_pretrained(str(MODEL_PATH))
        build_corpus(tokenizer)
    else:
        print(f"Clean 512K corpus already exists: {OUT_CORPUS_U32}", flush=True)

    if args.build_teachers:
        build_teachers()


if __name__ == "__main__":
    main()
