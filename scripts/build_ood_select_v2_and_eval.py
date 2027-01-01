#!/usr/bin/env python3
"""Build strictly disjoint, balanced 6-domain Selection OOD v2 & Layer-Scan Neutral Dev teacher caches,
then benchmark EXL3-INT8-4bpw (Real A8 & W4A16) + saved SRDT checkpoints on ood_select_v2.

Strict 3-Tier Disjointness Contract (ZERO overlap across all 3 tiers & ZERO overlap with QAD sidecar_v7/ja-magpie):
  Tier 1 (Layer Scan Dev) : research/results/ood_eval_cache/scan_neutral_dev_teachers.pt
                            6 domains x 2 seqs x 1024 tok (3,072 Full-Vocab tail tok)
  Tier 2 (Selection/QAD)  : research/results/ood_eval_cache/ood_select_v2_teachers.pt
                            6 domains x 16 seqs x 1024 tok (24,576 Full-Vocab tail tok, 97,824 full-PPL tok)
  Tier 3 (Final Holdout)  : research/results/ood_eval_cache/ood_final_teachers.pt (NEVER READ OR TOUCHED!)

6 Balanced Domains (1/3 Japanese [QA + Native Prose], 1/3 Math & STEM Reasoning, 1/3 English Prose & Code):
  1. wikitext2_val   : Salesforce/wikitext validation split (seqs[0:16] -> select_v2, seqs[16:18] -> scan_dev)
  2. mmlu_stem_val   : TIGER-Lab/MMLU-Pro validation CoT + MATH-lighteval train across 6 STEM/math fields
  3. gsm8k_dev       : openai/gsm8k train[0:600] -> select_v2, train[2000:2300] -> scan_dev
  4. code_mbpp_val   : google-research-datasets/mbpp validation + train (seqs[0:16] -> select_v2, seqs[16:18] -> scan_dev)
  5. dolly_ja_val    : databricks-dolly-15k-ja rows[0:580]+rows[1700:2600] -> select_v2, rows[4000:4600] -> scan_dev
                       (strictly skipping [580:1700) to maintain wide guard band around ood_final rows[600:1600]!)
  6. wiki_ja_native  : wikimedia/wikipedia 20231101.ja native non-translated Japanese encyclopedic articles
"""
from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pyarrow.parquet as pq
import torch
import transformers
from huggingface_hub import hf_hub_download
from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask

ROOT = Path("/home/zen/work/SRD")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from srdt.rotation import sylvester_hadamard
from step3_muse_glimmer_scan import set_submodule
from eval_ood_head_to_head import (
    MODEL_PATH,
    SEQ_LEN,
    TAIL_TOKS,
    collect_bf16_teachers,
    make_dmap,
    pack_texts_to_seqs,
)
from build_v2_eval_and_qad_teachers import load_exl3_into_model
from quantize_muse_srdt_418 import (
    ALL_STREAM_MODS,
    SRDTFrozenQADLinear,
    atomic_torch_save,
    evaluate_ood_teachers_multigpu,
)

OOD_CACHE_DIR = ROOT / "research/results/ood_eval_cache"
SELECT_V2_PATH = OOD_CACHE_DIR / "ood_select_v2_teachers.pt"
SCAN_DEV_PATH = OOD_CACHE_DIR / "scan_neutral_dev_teachers.pt"
EXL3_V2_JSON = OOD_CACHE_DIR / "exl3_baseline_ood_v2.json"
ABLATION_V2_JSON = OOD_CACHE_DIR / "ablation_ood_select_v2_summary.json"


def build_disjoint_6domain_corpora(
    tokenizer: Any,
    n_select: int = 16,
    n_scan: int = 2,
) -> Tuple[Dict[str, List[torch.Tensor]], Dict[str, List[torch.Tensor]]]:
    sel: Dict[str, List[torch.Tensor]] = {}
    scn: Dict[str, List[torch.Tensor]] = {}
    tot_need = n_select + n_scan

    # 1. wikitext2_val (strictly validation split ONLY; zero test split!)
    p_wt = hf_hub_download("Salesforce/wikitext", "wikitext-2-raw-v1/validation-00000-of-00001.parquet", repo_type="dataset")
    wt_texts = [t for t in pq.read_table(p_wt)["text"].to_pylist() if t and t.strip()]
    wt_joined = ["\n".join(wt_texts[i : i + 30]) for i in range(0, len(wt_texts), 30)]
    wt_seqs = pack_texts_to_seqs(tokenizer, wt_joined, tot_need, SEQ_LEN)
    sel["wikitext2_val"] = wt_seqs[:n_select]
    scn["wikitext2_val"] = wt_seqs[n_select:tot_need]

    # 2. mmlu_stem_val (MMLU-Pro validation CoT + MATH-lighteval train across 6 STEM fields)
    stem_texts: List[str] = []
    p_mmlu = hf_hub_download("TIGER-Lab/MMLU-Pro", "data/validation-00000-of-00001.parquet", repo_type="dataset")
    t_mmlu = pq.read_table(p_mmlu)
    for cat, q, opts, cot in zip(
        t_mmlu["category"].to_pylist(),
        t_mmlu["question"].to_pylist(),
        t_mmlu["options"].to_pylist(),
        t_mmlu["cot_content"].to_pylist(),
    ):
        opt_s = "\n".join(f"({chr(65 + idx)}) {o}" for idx, o in enumerate(opts or []))
        stem_texts.append(f"Field: {cat}\nQuestion: {q}\n{opt_s}\nStep-by-step analysis:\n{cot}\n")

    math_splits = [
        "algebra",
        "counting_and_probability",
        "geometry",
        "intermediate_algebra",
        "number_theory",
        "prealgebra",
    ]
    math_tables = []
    for sp in math_splits:
        pm = hf_hub_download("DigitalLearningGmbH/MATH-lighteval", f"{sp}/train-00000-of-00001.parquet", repo_type="dataset")
        tm = pq.read_table(pm)
        math_tables.append(list(zip(tm["type"].to_pylist(), tm["level"].to_pylist(), tm["problem"].to_pylist(), tm["solution"].to_pylist())))
    for idx in range(60):
        for rows_sp in math_tables:
            if idx < len(rows_sp):
                tp, lv, pr, sol = rows_sp[idx]
                stem_texts.append(f"Subject: {tp} ({lv})\nProblem: {pr}\nSolution:\n{sol}\n")
    stem_seqs = pack_texts_to_seqs(tokenizer, stem_texts, tot_need, SEQ_LEN)
    sel["mmlu_stem_val"] = stem_seqs[:n_select]
    scn["mmlu_stem_val"] = stem_seqs[n_select:tot_need]

    # 3. gsm8k_dev (strictly train split ONLY; [0:600] vs [2000:2400])
    p_gsm = hf_hub_download("openai/gsm8k", "main/train-00000-of-00001.parquet", repo_type="dataset")
    t_gsm = pq.read_table(p_gsm)
    qs_all = t_gsm["question"].to_pylist()
    as_all = t_gsm["answer"].to_pylist()
    gsm_sel_txt = [f"Question: {q}\nAnswer: {a}\n" for q, a in zip(qs_all[:600], as_all[:600])]
    gsm_scn_txt = [f"Question: {q}\nAnswer: {a}\n" for q, a in zip(qs_all[2000:2400], as_all[2000:2400])]
    sel["gsm8k_dev"] = pack_texts_to_seqs(tokenizer, gsm_sel_txt, n_select, SEQ_LEN)
    scn["gsm8k_dev"] = pack_texts_to_seqs(tokenizer, gsm_scn_txt, n_scan, SEQ_LEN)

    # 4. code_mbpp_val (MBPP validation + train + test fallback; zero HumanEval!)
    code_texts: List[str] = []
    for fname in (
        "full/validation-00000-of-00001.parquet",
        "full/train-00000-of-00001.parquet",
        "full/test-00000-of-00001.parquet",
    ):
        p_mb = hf_hub_download("google-research-datasets/mbpp", fname, repo_type="dataset")
        t_mb = pq.read_table(p_mb)
        for txt, code, tests in zip(
            t_mb["text"].to_pylist(),
            t_mb["code"].to_pylist(),
            t_mb["test_list"].to_pylist(),
        ):
            t_asserts = "\n".join(tests[:3]) if tests else ""
            code_texts.append(f"# {txt}\n{code}\n{t_asserts}\n")
    code_seqs = pack_texts_to_seqs(tokenizer, code_texts, tot_need, SEQ_LEN)
    sel["code_mbpp_val"] = code_seqs[:n_select]
    scn["code_mbpp_val"] = code_seqs[n_select:tot_need]

    # 5. dolly_ja_val (strictly disjoint from ood_final rows[600:1600]!)
    p_ja = hf_hub_download("kunishou/databricks-dolly-15k-ja", "databricks-dolly-15k-ja.json", repo_type="dataset")
    ja_rows = json.loads(Path(p_ja).read_text(encoding="utf-8"))

    def _fmt_dolly(rows_slice: List[Dict[str, Any]]) -> List[str]:
        out_l = []
        for r in rows_slice:
            ctx = r.get("input", "")
            if ctx:
                out_l.append(f"指示: {r.get('instruction', '')}\n文脈: {ctx}\n回答: {r.get('output', '')}\n")
            else:
                out_l.append(f"指示: {r.get('instruction', '')}\n回答: {r.get('output', '')}\n")
        return out_l

    dolly_sel_rows = ja_rows[:580] + ja_rows[1700:2800]  # Guard band [580:1700) around ood_final [600:1600)!
    dolly_scn_rows = ja_rows[4000:4800]
    sel["dolly_ja_val"] = pack_texts_to_seqs(tokenizer, _fmt_dolly(dolly_sel_rows), n_select, SEQ_LEN)
    scn["dolly_ja_val"] = pack_texts_to_seqs(tokenizer, _fmt_dolly(dolly_scn_rows), n_scan, SEQ_LEN)

    # 6. wiki_ja_native (wikimedia/wikipedia 20231101.ja native Japanese articles, strided across 92k articles)
    p_jw = hf_hub_download("wikimedia/wikipedia", "20231101.ja/train-00000-of-00015.parquet", repo_type="dataset")
    t_jw = pq.read_table(p_jw, columns=["title", "text"])
    jw_titles = t_jw["title"].to_pylist()
    jw_texts = t_jw["text"].to_pylist()
    rich_ja: List[str] = []
    for idx in range(0, len(jw_texts), 19):
        tx = jw_texts[idx]
        if tx and len(tx) >= 1200:
            rich_ja.append(f"【{jw_titles[idx]}】\n{tx[:3200]}\n")
            if len(rich_ja) >= 400:
                break
    sel["wiki_ja_native"] = pack_texts_to_seqs(tokenizer, rich_ja[:220], n_select, SEQ_LEN)
    scn["wiki_ja_native"] = pack_texts_to_seqs(tokenizer, rich_ja[260:380], n_scan, SEQ_LEN)

    for k in sel:
        print(
            f"  [6-domain] {k:<16s}: select_v2={len(sel[k])} seqs ({len(sel[k])*TAIL_TOKS} tail tok) | "
            f"scan_dev={len(scn[k])} seqs ({len(scn[k])*TAIL_TOKS} tail tok)",
            flush=True,
        )
    return sel, scn


def main() -> None:
    t0 = time.perf_counter()
    OOD_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    n_gpus = min(4, torch.cuda.device_count())
    assert n_gpus == 4, f"Expected 4 discrete GPUs, got {n_gpus}"
    for g in range(n_gpus):
        torch.cuda.set_per_process_memory_fraction(0.88, device=g)

    tokenizer = transformers.AutoTokenizer.from_pretrained(str(MODEL_PATH))
    cfg_hf = transformers.AutoConfig.from_pretrained(str(MODEL_PATH))
    n_layers = int(cfg_hf.text_config.num_hidden_layers)
    dmap = make_dmap(n_layers)

    print("[1/4] Tokenizing disjoint 6-domain Selection OOD v2 (96 seqs) & Scan Dev (12 seqs)...", flush=True)
    sel_domains, scn_domains = build_disjoint_6domain_corpora(tokenizer, n_select=16, n_scan=2)

    print("\n[2/4] Loading BF16 Muse-Glimmer-1.5-30B on 4x R9700...", flush=True)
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

    if not SCAN_DEV_PATH.is_file():
        print("\n[2a/4] Computing BF16 teachers for scan_neutral_dev_teachers.pt (12 seqs)...", flush=True)
        scn_teachers, scn_bf16 = collect_bf16_teachers(model, dmap, scn_domains, meta_by_dev)
        atomic_torch_save(
            {"split": "scan_neutral_dev", "seq_len": SEQ_LEN, "tail_toks": TAIL_TOKS, "bf16_stats": scn_bf16, "domains": scn_teachers},
            SCAN_DEV_PATH,
        )
        del scn_teachers
        gc.collect()
    else:
        print(f"\n[2a/4] {SCAN_DEV_PATH.name} already exists.", flush=True)

    if not SELECT_V2_PATH.is_file():
        print("\n[2b/4] Computing BF16 teachers for ood_select_v2_teachers.pt (96 seqs = 24,576 tail tok)...", flush=True)
        sel_teachers, sel_bf16 = collect_bf16_teachers(model, dmap, sel_domains, meta_by_dev)
        sel_doc = {
            "split": "ood_select_v2",
            "seq_len": SEQ_LEN,
            "tail_toks": TAIL_TOKS,
            "bf16_stats": sel_bf16,
            "domains": sel_teachers,
        }
        atomic_torch_save(sel_doc, SELECT_V2_PATH)
        print(f"  Saved {SELECT_V2_PATH} ({SELECT_V2_PATH.stat().st_size / 1e9:.2f} GB)", flush=True)
    else:
        print(f"\n[2b/4] Loading existing {SELECT_V2_PATH.name}...", flush=True)
        sel_doc = torch.load(SELECT_V2_PATH, map_location="cpu", weights_only=False)

    del meta_by_dev
    torch.cuda.empty_cache()

    # [3/4] Evaluate saved SRDT checkpoints on ood_select_v2 BEFORE swapping EXL3!
    H128_by_dev = {g: sylvester_hadamard(128).to(device=f"cuda:{g}", dtype=torch.float32) for g in range(n_gpus)}
    H32_by_dev = {g: sylvester_hadamard(32).to(device=f"cuda:{g}", dtype=torch.float32) for g in range(n_gpus)}

    srdt_runs = [
        ("v2_r4", ROOT / "research/results/srdt_v2_exl3_128k_r4"),
        ("v31_none", ROOT / "research/results/srdt_v31_ablate_none_128k"),
        ("v31_condA_weight_only", ROOT / "research/results/srdt_v31_ablate_condA_weight_only_128k"),
        ("v31_condB_floor_macaq", ROOT / "research/results/srdt_v31_ablate_condB_floor_macaq_128k"),
        ("v31_condC_sv_only", ROOT / "research/results/srdt_v31_ablate_condC_sv_only_128k"),
        ("v31_condBC_floor_macaq_sv", ROOT / "research/results/srdt_v31_ablate_condBC_floor_macaq_sv_128k"),
    ]
    ablation_summary: Dict[str, Any] = {"bf16_stats": sel_doc["bf16_stats"], "runs": {}}
    print("\n[3/4] Evaluating all saved SRDT 128k checkpoints (PerToken A8 _int_mm) on ood_select_v2...", flush=True)
    for tag, rdir in srdt_runs:
        if not (rdir / "layers" / "layer_51.pt").is_file():
            continue
        for li in range(n_layers):
            lg = int(dmap[f"model.language_model.layers.{li}"])
            ldev = torch.device(f"cuda:{lg}")
            lrec = torch.load(rdir / "layers" / f"layer_{li:02d}.pt", map_location="cpu", weights_only=False)
            for _, m_name in ALL_STREAM_MODS:
                md = lrec["modules"][m_name]
                qmod = SRDTFrozenQADLinear(
                    md["K"], md["N"], md["w_hat_i8"], md["row_scales"],
                    md["mu"], md["su_fp16"], md["sv"], md["mean_bias"], md["inv_perm"],
                    H128_by_dev[lg], H32_by_dev[lg], ldev,
                    use_whitening=not bool(md.get("no_whitening", True)),
                )
                set_submodule(lm.layers[li], m_name, qmod)
            del lrec
        torch.cuda.empty_cache()
        res = evaluate_ood_teachers_multigpu(model, dmap, sel_doc, compute_full_ppl=True)
        ablation_summary["runs"][tag] = res
        ov = res["overall_4domain"]
        d_str = " | ".join(
            f"{dn[:7]}={res[dn]['kld']:.5f}({100*res[dn]['top1']:.1f}%)"
            for dn in sel_doc["domains"].keys()
        )
        print(
            f"  [{tag:<26s}] overall KLD={ov['kld']:.5f} Top1={100*ov['top1']:5.2f}% fullPPL={ov['ppl_full']:.4f} || {d_str}",
            flush=True,
        )

    # [4/4] Benchmark EXL3-INT8-4bpw (Real A8 & W4A16) on ood_select_v2
    print("\n[4/4] Benchmarking EXL3-INT8-4bpw (Real A8 & W4A16) on ood_select_v2...", flush=True)
    exl3_mods = load_exl3_into_model(model, dmap, n_layers, n_gpus)
    exl3_a8 = evaluate_ood_teachers_multigpu(model, dmap, sel_doc, compute_full_ppl=True)
    for m in exl3_mods:
        m.use_a8 = False
    exl3_a16 = evaluate_ood_teachers_multigpu(model, dmap, sel_doc, compute_full_ppl=True)

    for tag, res in [("EXL3-4.18 (Real A8)", exl3_a8), ("EXL3-4.18 (W4A16)", exl3_a16)]:
        ov = res["overall_4domain"]
        d_str = " | ".join(
            f"{dn[:7]}={res[dn]['kld']:.5f}({100*res[dn]['top1']:.1f}%)"
            for dn in sel_doc["domains"].keys()
        )
        print(
            f"  [{tag:<26s}] overall KLD={ov['kld']:.5f} Top1={100*ov['top1']:5.2f}% fullPPL={ov['ppl_full']:.4f} || {d_str}",
            flush=True,
        )

    exl3_out = {
        "split": "ood_select_v2",
        "bf16_ood_select_v2": sel_doc["bf16_stats"],
        "exl3_real_a8_ood_select_v2": exl3_a8,
        "exl3_w4a16_ood_select_v2": exl3_a16,
    }
    EXL3_V2_JSON.write_text(json.dumps(exl3_out, indent=2), encoding="utf-8")
    ablation_summary["exl3_real_a8"] = exl3_a8
    ablation_summary["exl3_w4a16"] = exl3_a16
    ABLATION_V2_JSON.write_text(json.dumps(ablation_summary, indent=2), encoding="utf-8")
    print(f"\nAll done in {(time.perf_counter()-t0)/60:.1f} min -> {ABLATION_V2_JSON}", flush=True)


if __name__ == "__main__":
    main()
