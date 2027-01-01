#!/usr/bin/env python3
"""Build strictly separated OOD teacher caches + Step 5 1M QAD teacher shards,
and record EXL3-INT8-4bpw baseline scores on both OOD splits.

Outputs:
  1. research/results/ood_eval_cache/ood_select_teachers.pt
       Selection / Early-Stopping ONLY (8 seqs/domain x 4 = 8,192 Full-Vocab tok):
         wikitext2_val, gsm8k_dev, mbpp_val, dolly_ja_val (rows 0..499)
  2. research/results/ood_eval_cache/ood_final_teachers.pt
       STRICT HOLDOUT (16 seqs/domain x 4 = 16,384 Full-Vocab tok, NEVER used for tuning):
         wikitext2_test, gsm8k_test, humaneval_test, dolly_ja_test (rows 600..1599)
  3. research/results/qad_1m_sidecar_jaqa_teachers/teacher_shard_*.pt
       1,024 seqs x 1,024 tok = 1,048,576 tok (50% sidecar_v7 + 50% ja-magpie QA ONLY)
  4. research/results/ood_eval_cache/exl3_baseline_ood.json
       EXL3-INT8-4bpw (Real A8 + W4A16) reference on ood_select & ood_final.
"""
from __future__ import annotations

import gc
import json
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pyarrow.parquet as pq
import torch
import transformers
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask

ROOT = Path("/home/zen/work/SRD")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from srdt.numeric import sum64, sum64_rows
from srdt.rotation import sylvester_hadamard
from step3_muse_glimmer_scan import apply_muse_lm_head, logsoftmax64_rows, set_submodule
from pass1_muse_glimmer_hybrid import precompute_teacher_topk_batched
from eval_exl3_int8_4bpw import ALL_MODS, EXL3_MODEL_DIR, EXL3INT8Linear, decode_exl3_int8_gpu
from eval_ood_head_to_head import (
    MODEL_PATH,
    SEQ_LEN,
    TAIL_TOKS,
    collect_bf16_teachers,
    make_dmap,
    pack_texts_to_seqs,
)
from quantize_muse_srdt_418 import atomic_torch_save, evaluate_ood_teachers_multigpu

OOD_CACHE_DIR = ROOT / "research/results/ood_eval_cache"
QAD_TEACHER_DIR = ROOT / "research/results/qad_1m_sidecar_jaqa_teachers"
QAD_CORPUS_U32 = ROOT / "datasets/qad_1m_sidecar_jaqa/qad_1m.u32"


def build_select_domains(tokenizer: Any, n_seqs: int = 8) -> Dict[str, List[torch.Tensor]]:
    out: Dict[str, List[torch.Tensor]] = {}

    # 1. WikiText-2 Raw Validation
    p_wt = hf_hub_download("Salesforce/wikitext", "wikitext-2-raw-v1/validation-00000-of-00001.parquet", repo_type="dataset")
    wt_texts = [t for t in pq.read_table(p_wt)["text"].to_pylist() if t and t.strip()]
    wt_joined = ["\n".join(wt_texts[i:i + 40]) for i in range(0, len(wt_texts), 40)]
    out["wikitext2_val"] = pack_texts_to_seqs(tokenizer, wt_joined, n_seqs, SEQ_LEN)

    # 2. GSM8K Train (first 250 rows -> strictly disjoint from test!)
    p_gsm = hf_hub_download("openai/gsm8k", "main/train-00000-of-00001.parquet", repo_type="dataset")
    t_gsm = pq.read_table(p_gsm)
    qs = t_gsm["question"].to_pylist()[:250]
    ans = t_gsm["answer"].to_pylist()[:250]
    gsm_texts = [f"Question: {q}\nAnswer: {a}\n" for q, a in zip(qs, ans)]
    out["gsm8k_dev"] = pack_texts_to_seqs(tokenizer, gsm_texts, n_seqs, SEQ_LEN)

    # 3. MBPP Validation (+ train fallback if needed; strictly separate from HumanEval!)
    mbpp_texts: List[str] = []
    for fname in ("full/validation-00000-of-00001.parquet", "full/train-00000-of-00001.parquet"):
        p_mb = hf_hub_download("google-research-datasets/mbpp", fname, repo_type="dataset")
        t_mb = pq.read_table(p_mb)
        for txt, code in zip(t_mb["text"].to_pylist(), t_mb["code"].to_pylist()):
            mbpp_texts.append(f"# {txt}\n{code}\n")
    out["mbpp_val"] = pack_texts_to_seqs(tokenizer, mbpp_texts, n_seqs, SEQ_LEN)

    # 4. Japanese Dolly-15k Validation slice (rows 0..499)
    p_ja = hf_hub_download("kunishou/databricks-dolly-15k-ja", "databricks-dolly-15k-ja.json", repo_type="dataset")
    ja_rows = json.loads(Path(p_ja).read_text(encoding="utf-8"))
    ja_texts = []
    for r in ja_rows[:500]:
        ctx = r.get("input", "")
        if ctx:
            ja_texts.append(f"指示: {r.get('instruction', '')}\n文脈: {ctx}\n回答: {r.get('output', '')}\n")
        else:
            ja_texts.append(f"指示: {r.get('instruction', '')}\n回答: {r.get('output', '')}\n")
    out["dolly_ja_val"] = pack_texts_to_seqs(tokenizer, ja_texts, n_seqs, SEQ_LEN)

    return out


def build_final_domains(tokenizer: Any, n_seqs: int = 16) -> Dict[str, List[torch.Tensor]]:
    out: Dict[str, List[torch.Tensor]] = {}

    # 1. WikiText-2 Raw Test
    p_wt = hf_hub_download("Salesforce/wikitext", "wikitext-2-raw-v1/test-00000-of-00001.parquet", repo_type="dataset")
    wt_texts = [t for t in pq.read_table(p_wt)["text"].to_pylist() if t and t.strip()]
    wt_joined = ["\n".join(wt_texts[i:i + 40]) for i in range(0, len(wt_texts), 40)]
    out["wikitext2_test"] = pack_texts_to_seqs(tokenizer, wt_joined, n_seqs, SEQ_LEN)

    # 2. GSM8K Test
    p_gsm = hf_hub_download("openai/gsm8k", "main/test-00000-of-00001.parquet", repo_type="dataset")
    t_gsm = pq.read_table(p_gsm)
    gsm_texts = [f"Question: {q}\nAnswer: {a}\n" for q, a in zip(t_gsm["question"].to_pylist(), t_gsm["answer"].to_pylist())]
    out["gsm8k_test"] = pack_texts_to_seqs(tokenizer, gsm_texts, n_seqs, SEQ_LEN)

    # 3. HumanEval Test
    p_he = hf_hub_download("openai/openai_humaneval", "openai_humaneval/test-00000-of-00001.parquet", repo_type="dataset")
    t_he = pq.read_table(p_he)
    he_texts = [f"{pr}{sol}\n" for pr, sol in zip(t_he["prompt"].to_pylist(), t_he["canonical_solution"].to_pylist())]
    out["humaneval_test"] = pack_texts_to_seqs(tokenizer, he_texts, n_seqs, SEQ_LEN)

    # 4. Japanese Dolly-15k Test slice (rows 600..1599 -> strictly disjoint from rows 0..499!)
    p_ja = hf_hub_download("kunishou/databricks-dolly-15k-ja", "databricks-dolly-15k-ja.json", repo_type="dataset")
    ja_rows = json.loads(Path(p_ja).read_text(encoding="utf-8"))
    ja_texts = []
    for r in ja_rows[600:1600]:
        ctx = r.get("input", "")
        if ctx:
            ja_texts.append(f"指示: {r.get('instruction', '')}\n文脈: {ctx}\n回答: {r.get('output', '')}\n")
        else:
            ja_texts.append(f"指示: {r.get('instruction', '')}\n回答: {r.get('output', '')}\n")
    out["dolly_ja_test"] = pack_texts_to_seqs(tokenizer, ja_texts, n_seqs, SEQ_LEN)

    return out


def load_exl3_into_model(model: torch.nn.Module, dmap: Dict[str, int], n_layers: int, n_gpus: int) -> List[EXL3INT8Linear]:
    wm: Dict[str, str] = json.loads((EXL3_MODEL_DIR / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    lm = model.model.language_model
    H128_by_dev = {g: sylvester_hadamard(128).to(device=f"cuda:{g}", dtype=torch.float32) for g in range(n_gpus)}
    exl3_mods: List[EXL3INT8Linear] = []

    def _decode_layer_gpu(gpu_id: int, layers_for_gpu: List[int]) -> List[EXL3INT8Linear]:
        dev = torch.device(f"cuda:{gpu_id}")
        H128 = H128_by_dev[gpu_id]
        local_mods: List[EXL3INT8Linear] = []
        handles: Dict[str, Any] = {}
        try:
            def _get(k: str) -> torch.Tensor:
                fn = wm[k]
                h = handles.get(fn)
                if h is None:
                    h = safe_open(str(EXL3_MODEL_DIR / fn), framework="pt", device="cpu")
                    handles[fn] = h
                return h.get_tensor(k)

            with torch.cuda.device(dev):
                for li in layers_for_gpu:
                    layer = lm.layers[li]
                    for m_name in ALL_MODS:
                        pref = f"model.language_model.layers.{li}.{m_name}"
                        tr = _get(f"{pref}.trellis")
                        suh = _get(f"{pref}.suh")
                        svh = _get(f"{pref}.svh")
                        mult = int(_get(f"{pref}.mul1").item())
                        q_i8 = decode_exl3_int8_gpu(tr, dev, mult=mult)
                        mod = EXL3INT8Linear(q_i8, suh, svh, H128, dev, use_a8=True)
                        set_submodule(layer, m_name, mod)
                        local_mods.append(mod)
                    torch.cuda.empty_cache()
        finally:
            handles.clear()
        return local_mods

    layers_by_gpu: Dict[int, List[int]] = {g: [] for g in range(n_gpus)}
    for li in range(n_layers):
        layers_by_gpu[int(dmap[f"model.language_model.layers.{li}"])].append(li)

    with ThreadPoolExecutor(max_workers=n_gpus) as pool:
        futs = [pool.submit(_decode_layer_gpu, g, layers_by_gpu[g]) for g in range(n_gpus)]
        for f in futs:
            exl3_mods.extend(f.result())
    return exl3_mods


def main() -> None:
    t0 = time.perf_counter()
    OOD_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    QAD_TEACHER_DIR.mkdir(parents=True, exist_ok=True)

    n_gpus = min(4, torch.cuda.device_count())
    assert n_gpus == 4, f"Expected 4 discrete GPUs, got {n_gpus}"
    for g in range(n_gpus):
        torch.cuda.set_per_process_memory_fraction(0.88, device=g)

    sel_path = OOD_CACHE_DIR / "ood_select_teachers.pt"
    fin_path = OOD_CACHE_DIR / "ood_final_teachers.pt"
    exl3_ref_path = OOD_CACHE_DIR / "exl3_baseline_ood.json"

    tokenizer = transformers.AutoTokenizer.from_pretrained(str(MODEL_PATH))
    cfg_hf = transformers.AutoConfig.from_pretrained(str(MODEL_PATH))
    n_layers = int(cfg_hf.text_config.num_hidden_layers)
    dmap = make_dmap(n_layers)

    print("[1/4] Loading BF16 Muse-Glimmer-1.5-30B on 4x R9700...", flush=True)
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

    lm = model.model.language_model
    tcfg = lm.config
    with torch.no_grad():
        dummy_ids = torch.zeros((1, SEQ_LEN), dtype=torch.long, device="cuda:0")
        dummy_emb = lm.embed_tokens(dummy_ids)
        pids = torch.arange(SEQ_LEN, device="cuda:0").unsqueeze(0)
        mkw = {"config": tcfg, "inputs_embeds": dummy_emb, "attention_mask": None, "cache": None, "position_ids": pids}
        masks_cpu = {
            "full_attention": create_causal_mask(**mkw),
            "sliding_attention": create_sliding_window_causal_mask(**mkw),
        }
        masks_cpu = {k: (v.detach().cpu() if v is not None else None) for k, v in masks_cpu.items()}
        pe = lm.rotary_emb(dummy_emb, pids)
        pe_cpu = (pe[0].detach().cpu(), pe[1].detach().cpu())
        pids_cpu = pids.detach().cpu()
        del dummy_ids, dummy_emb, pids, pe
        torch.cuda.empty_cache()

    meta_by_dev = {}
    for g in range(n_gpus):
        dev = torch.device(f"cuda:{g}")
        meta_by_dev[g] = {
            "pos_ids": pids_cpu.to(dev),
            "pos_emb": (pe_cpu[0].to(dev), pe_cpu[1].to(dev)),
            "masks": {k: (v.to(dev) if v is not None else None) for k, v in masks_cpu.items()},
        }

    # [2/4] Build ood_select_teachers.pt & ood_final_teachers.pt
    if not sel_path.is_file():
        print("\n[2a/4] Building Selection OOD teachers (ood_select_teachers.pt)...", flush=True)
        sel_domains = build_select_domains(tokenizer, n_seqs=8)
        sel_teachers, sel_bf16 = collect_bf16_teachers(model, dmap, sel_domains, meta_by_dev)
        sel_doc = {
            "split": "ood_select",
            "seq_len": SEQ_LEN,
            "tail_toks": TAIL_TOKS,
            "bf16_stats": sel_bf16,
            "domains": sel_teachers,
        }
        atomic_torch_save(sel_doc, sel_path)
        print(f"  Saved {sel_path} ({sel_path.stat().st_size / 1e9:.2f} GB)", flush=True)
    else:
        print(f"\n[2a/4] Loading existing {sel_path.name}", flush=True)
        sel_doc = torch.load(sel_path, map_location="cpu", weights_only=False)

    if not fin_path.is_file():
        print("\n[2b/4] Building Final Holdout OOD teachers (ood_final_teachers.pt)...", flush=True)
        fin_domains = build_final_domains(tokenizer, n_seqs=16)
        fin_teachers, fin_bf16 = collect_bf16_teachers(model, dmap, fin_domains, meta_by_dev)
        fin_doc = {
            "split": "ood_final",
            "seq_len": SEQ_LEN,
            "tail_toks": TAIL_TOKS,
            "bf16_stats": fin_bf16,
            "domains": fin_teachers,
        }
        atomic_torch_save(fin_doc, fin_path)
        print(f"  Saved {fin_path} ({fin_path.stat().st_size / 1e9:.2f} GB)", flush=True)
    else:
        print(f"\n[2b/4] Loading existing {fin_path.name}", flush=True)
        fin_doc = torch.load(fin_path, map_location="cpu", weights_only=False)

    del meta_by_dev
    torch.cuda.empty_cache()

    # [3/4] Precompute Step 5 QAD 1M-token teacher shards (sidecar_v7 + ja-magpie ONLY)
    if (QAD_TEACHER_DIR / "teacher_shard_0000_0512.pt").is_file() and (QAD_TEACHER_DIR / "teacher_shard_0512_1024.pt").is_file():
        print("\n[3/4] Step 5 1M-token QAD teacher shards already exist -> skipping.", flush=True)
    else:
        print("\n[3/4] Precomputing Step 5 1M-token QAD teacher shards (sidecar_v7 + ja-magpie QA ONLY)...", flush=True)
        qad_manifest = json.loads((QAD_CORPUS_U32.parent / "manifest.json").read_text())
        n_qad = int(qad_manifest["total_seqs"])
        qad_len = int(qad_manifest["seq_len"])
        arr_qad = np.memmap(QAD_CORPUS_U32, dtype=np.uint32, mode="r").reshape(n_qad, qad_len)
        qad_seqs = [torch.from_numpy(np.array(arr_qad[i], dtype=np.int64, copy=True)) for i in range(n_qad)]
        with torch.no_grad():
            precompute_teacher_topk_batched(
                model,
                qad_seqs,
                batch_size=2,
                top_k=64,
                shard_dir=QAD_TEACHER_DIR,
                shard_size=512,
            )
        del qad_seqs
        gc.collect()
        torch.cuda.empty_cache()

    # [4/4] Evaluate EXL3-INT8-4bpw (Real A8 & W4A16) on ood_select & ood_final
    if not exl3_ref_path.is_file():
        print("\n[4/4] Decoding EXL3-INT8-4bpw on 4x R9700 & recording OOD reference...", flush=True)
        exl3_mods = load_exl3_into_model(model, dmap, n_layers, n_gpus)
        gc.collect()
        for g in range(n_gpus):
            with torch.cuda.device(g):
                torch.cuda.empty_cache()

        exl3_sel_a8 = evaluate_ood_teachers_multigpu(model, dmap, sel_doc, compute_full_ppl=True)
        exl3_fin_a8 = evaluate_ood_teachers_multigpu(model, dmap, fin_doc, compute_full_ppl=True)
        for m in exl3_mods:
            m.use_a8 = False
        exl3_sel_a16 = evaluate_ood_teachers_multigpu(model, dmap, sel_doc, compute_full_ppl=True)
        exl3_fin_a16 = evaluate_ood_teachers_multigpu(model, dmap, fin_doc, compute_full_ppl=True)

        ref_doc = {
            "exl3_model": str(EXL3_MODEL_DIR),
            "bf16_ood_select": sel_doc["bf16_stats"],
            "bf16_ood_final": fin_doc["bf16_stats"],
            "exl3_real_a8_ood_select": exl3_sel_a8,
            "exl3_w4a16_ood_select": exl3_sel_a16,
            "exl3_real_a8_ood_final": exl3_fin_a8,
            "exl3_w4a16_ood_final": exl3_fin_a16,
        }
        exl3_ref_path.write_text(json.dumps(ref_doc, indent=2), encoding="utf-8")
        ov_sel = exl3_sel_a8["overall_4domain"]
        print(
            f"  [EXL3-INT8-4bpw Real A8] ood_select: KLD={ov_sel['kld']:.5f} Top1={100*ov_sel['top1']:5.2f}% "
            f"Top5={100*ov_sel['top5']:5.2f}% fullPPL={ov_sel['ppl_full']:.3f}",
            flush=True,
        )
        print(f"  (Holdout ood_final reference recorded privately in {exl3_ref_path.name} — locked until final eval!)", flush=True)

    print(f"\nAll OOD caches & QAD teacher shards ready in {(time.perf_counter()-t0)/60:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
