#!/usr/bin/env python3
"""Unbiased 4-Domain OOD Head-to-Head Evaluation (Ordered FP64 sum64, Full-Vocab V=202,048):
  BF16 Baseline vs EXL3-INT8-4bpw (Real A8 & W4A16) vs MuseGlimmer-1.5-SRDT-4.18bpw (Real A8, 1M PTQ).

4 completely neutral OOD domains (ZERO overlap with sidecar_v7, ja-magpie, openthoughts, or mimo-rl):
  1. wikitext2_en   : Salesforce/wikitext (wikitext-2-raw-v1 test split, English Wikipedia prose)
  2. gsm8k_math     : openai/gsm8k (main test split, math reasoning + solutions)
  3. humaneval_code : openai/openai_humaneval (test split, Python prompts + canonical solutions)
  4. dolly_ja       : kunishou/databricks-dolly-15k-ja (Japanese QA / reading comprehension)

Per domain: 16 sequences x 1,024 tokens -> exact Full-Vocab KLD / Top-1 / Top-5 / PPL on the
last 256 predicted positions per sequence (4,096 tokens/domain = 16,384 exact Full-Vocab tokens total),
plus full-sequence 65,280-token PPL.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import transformers
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask

ROOT = Path("/home/zen/work/SRD")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

from srdt.numeric import sum64, sum64_rows
from srdt.rotation import sylvester_hadamard
from step3_muse_glimmer_scan import apply_muse_lm_head, logsoftmax64_rows, set_submodule
from eval_exl3_int8_4bpw import ALL_MODS, EXL3_MODEL_DIR, EXL3INT8Linear, decode_exl3_int8_gpu
from quantize_muse_srdt_418 import SRDTFrozenQADLinear

MODEL_PATH = ROOT / "models/meta-models/Muse-Glimmer-1.5-30B"
SRDT_DIR = ROOT / "research/results/MuseGlimmer-1.5-SRDT-4.18bpw"
OUT_JSON = SRDT_DIR / "ood_head_to_head.json"

N_SEQS_PER_DOMAIN = 16
SEQ_LEN = 1024
TAIL_TOKS = 256  # 16 x 256 = 4,096 exact Full-Vocab tokens per domain (16,384 total)


def pack_texts_to_seqs(tokenizer: Any, texts: List[str], n_seqs: int, seq_len: int) -> List[torch.Tensor]:
    bos = tokenizer.bos_token_id
    eos = tokenizer.eos_token_id
    buf: List[int] = []
    seqs: List[torch.Tensor] = []
    for txt in texts:
        if not txt or not txt.strip():
            continue
        ids = tokenizer.encode(txt, add_special_tokens=False)
        if not ids:
            continue
        if bos is not None:
            buf.append(int(bos))
        buf.extend(ids)
        if eos is not None:
            buf.append(int(eos))
        while len(buf) >= seq_len and len(seqs) < n_seqs:
            seqs.append(torch.tensor(buf[:seq_len], dtype=torch.long))
            buf = buf[seq_len:]
        if len(seqs) >= n_seqs:
            break
    assert len(seqs) == n_seqs, f"Only built {len(seqs)}/{n_seqs} sequences"
    return seqs


def build_ood_datasets(tokenizer: Any) -> Dict[str, List[torch.Tensor]]:
    print("[OOD] Downloading & tokenizing 4 neutral OOD domains...", flush=True)
    out: Dict[str, List[torch.Tensor]] = {}

    # 1. WikiText-2 Raw Test
    p_wt = hf_hub_download("Salesforce/wikitext", "wikitext-2-raw-v1/test-00000-of-00001.parquet", repo_type="dataset")
    wt_texts = [t for t in pq.read_table(p_wt)["text"].to_pylist() if t and t.strip()]
    # Join paragraphs cleanly into document blocks
    wt_joined = ["\n".join(wt_texts[i:i + 40]) for i in range(0, len(wt_texts), 40)]
    out["wikitext2_en"] = pack_texts_to_seqs(tokenizer, wt_joined, N_SEQS_PER_DOMAIN, SEQ_LEN)

    # 2. GSM8K Test
    p_gsm = hf_hub_download("openai/gsm8k", "main/test-00000-of-00001.parquet", repo_type="dataset")
    t_gsm = pq.read_table(p_gsm)
    gsm_texts = [f"Question: {q}\nAnswer: {a}\n" for q, a in zip(t_gsm["question"].to_pylist(), t_gsm["answer"].to_pylist())]
    out["gsm8k_math"] = pack_texts_to_seqs(tokenizer, gsm_texts, N_SEQS_PER_DOMAIN, SEQ_LEN)

    # 3. HumanEval
    p_he = hf_hub_download("openai/openai_humaneval", "openai_humaneval/test-00000-of-00001.parquet", repo_type="dataset")
    t_he = pq.read_table(p_he)
    he_texts = [f"{pr}{sol}\n" for pr, sol in zip(t_he["prompt"].to_pylist(), t_he["canonical_solution"].to_pylist())]
    out["humaneval_code"] = pack_texts_to_seqs(tokenizer, he_texts, N_SEQS_PER_DOMAIN, SEQ_LEN)

    # 4. Japanese Dolly-15k
    p_ja = hf_hub_download("kunishou/databricks-dolly-15k-ja", "databricks-dolly-15k-ja.json", repo_type="dataset")
    ja_rows = json.loads(Path(p_ja).read_text(encoding="utf-8"))
    ja_texts = []
    for r in ja_rows[:600]:
        ctx = r.get("input", "")
        if ctx:
            ja_texts.append(f"指示: {r.get('instruction', '')}\n文脈: {ctx}\n回答: {r.get('output', '')}\n")
        else:
            ja_texts.append(f"指示: {r.get('instruction', '')}\n回答: {r.get('output', '')}\n")
    out["dolly_ja"] = pack_texts_to_seqs(tokenizer, ja_texts, N_SEQS_PER_DOMAIN, SEQ_LEN)

    for k, v in out.items():
        print(f"  {k:<16s}: {len(v)} seqs x {SEQ_LEN} tok (tail full-vocab eval: {len(v)*TAIL_TOKS} tok)", flush=True)
    return out


def make_dmap(n_layers: int) -> Dict[str, int]:
    dmap: Dict[str, int] = {
        "model.language_model.embed_tokens": 0,
        "model.language_model.rotary_emb": 0,
        "model.language_model.norm": 3,
        "lm_head": 3,
        "model.vision_tower": 0,
        "model.vision_adapter": 0,
        "model.vision_projection": 0,
    }
    _splits = [12, 26, 40, n_layers]
    for i in range(n_layers):
        g = 0
        while i >= _splits[g]:
            g += 1
        dmap[f"model.language_model.layers.{i}"] = g
    return dmap


@torch.no_grad()
def forward_hidden_multigpu(
    model: nn.Module,
    dmap: Dict[str, int],
    ids_cpu: torch.Tensor,  # [1, T]
    meta_by_dev: Dict[int, Dict[str, Any]],
) -> torch.Tensor:
    lm = model.model.language_model
    tcfg = lm.config
    n_layers = int(tcfg.num_hidden_layers)
    h = lm.embed_tokens(ids_cpu.to("cuda:0"))
    cur_g = 0
    for li in range(n_layers):
        lg = int(dmap[f"model.language_model.layers.{li}"])
        if lg != cur_g:
            h = h.to(f"cuda:{lg}")
            cur_g = lg
        mg = meta_by_dev[lg]
        m_in = mg["masks"][tcfg.layer_types[li]]
        pe_in = mg["pos_emb"] if tcfg.layer_rope_theta[li] else None
        h = lm.layers[li](h, attention_mask=m_in, position_embeddings=pe_in, position_ids=mg["pos_ids"], cache=None)
    return h


@torch.no_grad()
def collect_bf16_teachers(
    model: nn.Module,
    dmap: Dict[str, int],
    domains: Dict[str, List[torch.Tensor]],
    meta_by_dev: Dict[int, Dict[str, Any]],
) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, Dict[str, float]]]:
    teachers: Dict[str, List[Dict[str, Any]]] = {}
    bf16_stats: Dict[str, Dict[str, float]] = {}
    for dname, seqs in domains.items():
        t_list = []
        nll_tail_parts: List[float] = []
        nll_full_parts: List[float] = []
        cnt_tail = 0
        cnt_full = 0
        for seq in seqs:
            ids = seq.unsqueeze(0)
            h = forward_hidden_multigpu(model, dmap, ids, meta_by_dev)  # [1, T, D] on cuda:3
            # Full-sequence NLL (positions 4..T-2 predicting 5..T-1) in chunks of 256
            for p0 in range(4, SEQ_LEN - 1, 256):
                p1 = min(SEQ_LEN - 1, p0 + 256)
                logits_c = apply_muse_lm_head(model, h[:, p0:p1, :])[0]  # [c, V]
                lp_c = logsoftmax64_rows(logits_c)
                tgts_c = seq[p0 + 1:p1 + 1].to(lp_c.device)
                nll_c = -lp_c.gather(1, tgts_c[:, None]).squeeze(1)
                nll_full_parts.append(sum64(nll_c))
                cnt_full += int(tgts_c.numel())
                del logits_c, lp_c, nll_c

            # Tail 256 positions (SEQ_LEN - 1 - TAIL_TOKS .. SEQ_LEN - 2) for exact Full-Vocab KLD
            tp0 = SEQ_LEN - 1 - TAIL_TOKS
            tp1 = SEQ_LEN - 1
            logits_t = apply_muse_lm_head(model, h[:, tp0:tp1, :])[0]  # [256, V]
            lp_t = logsoftmax64_rows(logits_t)
            p_t = torch.exp(lp_t)
            top1_t = lp_t.argmax(dim=-1).cpu()
            tgts_t = seq[tp0 + 1:tp1 + 1].to(lp_t.device)
            nll_t = -lp_t.gather(1, tgts_t[:, None]).squeeze(1)
            nll_tail_parts.append(sum64(nll_t))
            cnt_tail += int(tgts_t.numel())
            # Store teacher_lp & teacher_p as fp32 on CPU (256 x 202048 x 4B = 207 MB? No, compute H(p) once + store fp16 p_t?
            # Even better: store BF16/FP32 teacher_logits? Actually we have 111 GB RAM:
            # 64 seqs x 256 x 202048 x 2B (fp16) = 6.6 GB! Wait: fp16 overflows log-probs? No, store logits in bf16?
            # Wait: 64 seqs x 256 x 202048 x 4B (fp32 logits) = 13.2 GB — 100% EXACT and fits easily in 111 GB RAM!)
            t_list.append({
                "ids": ids,
                "targets_tail": tgts_t.cpu(),
                "teacher_logits_f32": logits_t.detach().to(torch.float32).cpu(),
                "teacher_top1": top1_t,
            })
            del h, logits_t, lp_t, p_t, nll_t
        teachers[dname] = t_list
        mean_nll_tail = sum64(torch.tensor(nll_tail_parts, dtype=torch.float64)) / float(cnt_tail)
        mean_nll_full = sum64(torch.tensor(nll_full_parts, dtype=torch.float64)) / float(cnt_full)
        bf16_stats[dname] = {
            "count_tail": cnt_tail,
            "count_full": cnt_full,
            "ppl_tail": math.exp(mean_nll_tail),
            "ppl_full": math.exp(mean_nll_full),
        }
        print(f"  [BF16 Teacher] {dname:<16s}: tail_PPL={bf16_stats[dname]['ppl_tail']:.3f} | full_PPL={bf16_stats[dname]['ppl_full']:.3f}", flush=True)
    return teachers, bf16_stats


@torch.no_grad()
def evaluate_model_on_ood(
    label: str,
    model: nn.Module,
    dmap: Dict[str, int],
    teachers: Dict[str, List[Dict[str, Any]]],
    meta_by_dev: Dict[int, Dict[str, Any]],
) -> Dict[str, Dict[str, float]]:
    results: Dict[str, Dict[str, float]] = {}
    all_kl: List[float] = []
    all_nll_tail: List[float] = []
    all_nll_full: List[float] = []
    tot_tail = 0
    tot_full = 0
    tot_top1 = 0
    tot_top5 = 0

    for dname, t_list in teachers.items():
        kl_parts: List[float] = []
        nll_tail_parts: List[float] = []
        nll_full_parts: List[float] = []
        cnt_tail = 0
        cnt_full = 0
        hit1 = 0
        hit5 = 0
        tp0 = SEQ_LEN - 1 - TAIL_TOKS
        tp1 = SEQ_LEN - 1

        for it in t_list:
            seq = it["ids"][0]
            h = forward_hidden_multigpu(model, dmap, it["ids"], meta_by_dev)

            # Full-sequence NLL (exact ordered FP64)
            for p0 in range(4, SEQ_LEN - 1, 256):
                p1 = min(SEQ_LEN - 1, p0 + 256)
                logits_c = apply_muse_lm_head(model, h[:, p0:p1, :])[0]
                lp_c = logsoftmax64_rows(logits_c)
                tgts_c = seq[p0 + 1:p1 + 1].to(lp_c.device)
                nll_c = -lp_c.gather(1, tgts_c[:, None]).squeeze(1)
                nll_full_parts.append(sum64(nll_c))
                cnt_full += int(tgts_c.numel())
                del logits_c, lp_c, nll_c

            # Tail 256 exact Full-Vocab KLD / Top-1 / Top-5 / PPL
            s_logits = apply_muse_lm_head(model, h[:, tp0:tp1, :])[0]
            s_lp = logsoftmax64_rows(s_logits)
            t_lp = logsoftmax64_rows(it["teacher_logits_f32"].to(s_lp.device))
            t_p = torch.exp(t_lp)

            kl_row = sum64_rows(t_p * (t_lp - s_lp))
            kl_parts.append(sum64(kl_row))

            tgts_t = it["targets_tail"].to(s_lp.device)
            nll_t = -s_lp.gather(1, tgts_t[:, None]).squeeze(1)
            nll_tail_parts.append(sum64(nll_t))

            t_top1 = it["teacher_top1"].to(s_lp.device)
            s_top5 = s_lp.topk(5, dim=-1).indices
            hit1 += int((s_top5[:, 0] == t_top1).sum().item())
            hit5 += int((s_top5 == t_top1[:, None]).any(dim=-1).sum().item())
            cnt_tail += int(tgts_t.numel())

            del h, s_logits, s_lp, t_lp, t_p, kl_row, nll_t, s_top5

        kld_d = sum64(torch.tensor(kl_parts, dtype=torch.float64)) / float(cnt_tail)
        nll_td = sum64(torch.tensor(nll_tail_parts, dtype=torch.float64)) / float(cnt_tail)
        nll_fd = sum64(torch.tensor(nll_full_parts, dtype=torch.float64)) / float(cnt_full)
        results[dname] = {
            "count_tail": cnt_tail,
            "count_full": cnt_full,
            "kld": kld_d,
            "top1": float(hit1) / float(cnt_tail),
            "top5": float(hit5) / float(cnt_tail),
            "ppl_tail": math.exp(nll_td),
            "ppl_full": math.exp(nll_fd),
        }
        all_kl.extend(kl_parts)
        all_nll_tail.extend(nll_tail_parts)
        all_nll_full.extend(nll_full_parts)
        tot_tail += cnt_tail
        tot_full += cnt_full
        tot_top1 += hit1
        tot_top5 += hit5
        print(
            f"  [{label:<18s}] {dname:<15s}: KLD={kld_d:.5f} Top1={100*results[dname]['top1']:5.2f}% "
            f"Top5={100*results[dname]['top5']:5.2f}% tailPPL={results[dname]['ppl_tail']:.3f} fullPPL={results[dname]['ppl_full']:.3f}",
            flush=True,
        )

    ov_kld = sum64(torch.tensor(all_kl, dtype=torch.float64)) / float(tot_tail)
    ov_nll_t = sum64(torch.tensor(all_nll_tail, dtype=torch.float64)) / float(tot_tail)
    ov_nll_f = sum64(torch.tensor(all_nll_full, dtype=torch.float64)) / float(tot_full)
    results["overall_4domain"] = {
        "count_tail": tot_tail,
        "count_full": tot_full,
        "kld": ov_kld,
        "top1": float(tot_top1) / float(tot_tail),
        "top5": float(tot_top5) / float(tot_tail),
        "ppl_tail": math.exp(ov_nll_t),
        "ppl_full": math.exp(ov_nll_f),
    }
    print(
        f"  [{label:<18s}] {'OVERALL (16.4k)':<15s}: KLD={ov_kld:.5f} Top1={100*results['overall_4domain']['top1']:5.2f}% "
        f"Top5={100*results['overall_4domain']['top5']:5.2f}% tailPPL={results['overall_4domain']['ppl_tail']:.3f} "
        f"fullPPL={results['overall_4domain']['ppl_full']:.3f}",
        flush=True,
    )
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description="Unbiased 4-Domain OOD Head-to-Head Evaluation (PerToken A8, FP64 sum64)")
    ap.add_argument("--srdt-dir", type=str, default=str(SRDT_DIR), help="SRD-Trellis run directory containing layers/ (and optional qad_best_params.pt)")
    ap.add_argument("--ood-teachers", type=str, default="", help="Optional cached OOD teachers .pt (e.g. ood_final_teachers.pt) to skip BF16 teacher recompute")
    ap.add_argument("--out-json", type=str, default="", help="Output JSON path (defaults to <srdt-dir>/ood_head_to_head.json)")
    ap.add_argument("--skip-exl3", action="store_true", help="Skip EXL3 decoding/eval if comparing strictly against cached EXL3 metrics")
    args = ap.parse_args()

    srdt_dir = Path(args.srdt_dir)
    out_json = Path(args.out_json) if args.out_json else (srdt_dir / "ood_head_to_head.json")

    t0 = time.perf_counter()
    n_gpus = min(4, torch.cuda.device_count())
    assert n_gpus == 4, f"Expected 4 discrete GPUs, got {n_gpus}"

    cfg_hf = transformers.AutoConfig.from_pretrained(str(MODEL_PATH))
    n_layers = int(cfg_hf.text_config.num_hidden_layers)
    dmap = make_dmap(n_layers)

    print("\n[1/4] Loading BF16 Muse-Glimmer-1.5-30B skeleton on 4 GPUs...", flush=True)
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

    if args.ood_teachers:
        print(f"  Loading cached OOD teachers from {args.ood_teachers}...", flush=True)
        ood_doc = torch.load(args.ood_teachers, map_location="cpu", weights_only=False)
        teachers = ood_doc["domains"]
        bf16_stats = ood_doc.get("bf16_stats", {})
    else:
        tokenizer = transformers.AutoTokenizer.from_pretrained(str(MODEL_PATH))
        domains = build_ood_datasets(tokenizer)
        teachers, bf16_stats = collect_bf16_teachers(model, dmap, domains, meta_by_dev)

    # Snapshot original BF16 norm weights so EXL3 evaluation after QAD norm updates uses clean BF16 norms!
    orig_norm_weights: Dict[str, torch.Tensor] = {}
    for name, mod in lm.named_modules():
        if "norm" in name.lower() and hasattr(mod, "weight") and isinstance(mod.weight, nn.Parameter):
            orig_norm_weights[name] = mod.weight.detach().cpu().clone()

    H128_by_dev = {g: sylvester_hadamard(128).to(device=f"cuda:{g}", dtype=torch.float32) for g in range(n_gpus)}
    H32_by_dev = {g: sylvester_hadamard(32).to(device=f"cuda:{g}", dtype=torch.float32) for g in range(n_gpus)}

    # [2/4] Load SRD-Trellis checkpoint (plus qad_best_params.pt if present) directly into model layers
    print(f"\n[2/4] Loading SRD-Trellis ({srdt_dir.name}) & evaluating PerToken A8 on 4 OOD domains...", flush=True)
    qad_mods: Dict[Tuple[int, str], SRDTFrozenQADLinear] = {}
    for li in range(n_layers):
        lg = int(dmap[f"model.language_model.layers.{li}"])
        ldev = torch.device(f"cuda:{lg}")
        lrec = torch.load(srdt_dir / "layers" / f"layer_{li:02d}.pt", map_location="cpu", weights_only=False)
        for m_name in ALL_MODS:
            md = lrec["modules"][m_name]
            qmod = SRDTFrozenQADLinear(
                md["K"], md["N"], md["w_hat_i8"], md["row_scales"],
                md["mu"], md["su_fp16"], md["sv"], md["mean_bias"], md["inv_perm"],
                H128_by_dev[lg], H32_by_dev[lg], ldev,
                use_whitening=not bool(md.get("no_whitening", True)),
                two_pass_h128=bool(md.get("two_pass_h128", False)),
            )
            set_submodule(lm.layers[li], m_name, qmod)
            qad_mods[(li, m_name)] = qmod
        del lrec

    qad_best_path = srdt_dir / "qad_best_params.pt"
    applied_qad_step = 0
    if qad_best_path.is_file():
        best_doc = torch.load(qad_best_path, map_location="cpu", weights_only=False)
        applied_qad_step = int(best_doc.get("step", 0))
        with torch.no_grad():
            for key, st_m in best_doc.get("qad_params", {}).items():
                qm = qad_mods[key]
                qm.row_scale_delta.copy_(st_m["row_scale_delta"].to(qm.dev))
                qm.sv_delta.copy_(st_m["sv_delta"].to(qm.dev))
                if qm.use_whitening:
                    qm.su_delta.copy_(st_m["su_delta"].to(qm.dev))
                    qm.mean_bias.copy_(st_m["mean_bias"].to(qm.dev))
            norm_w_map = best_doc.get("norm_weights", {})
            for name, mod in lm.named_modules():
                if name in norm_w_map and hasattr(mod, "weight"):
                    mod.weight.data.copy_(norm_w_map[name].to(device=mod.weight.device, dtype=mod.weight.dtype))
        print(f"  [SRDT] Loaded & applied qad_best_params.pt (best step={applied_qad_step})", flush=True)
    del qad_mods
    for g in range(n_gpus):
        with torch.cuda.device(g):
            torch.cuda.empty_cache()

    srdt_res = evaluate_model_on_ood("SRDT (PerTok A8)", model, dmap, teachers, meta_by_dev)

    # Restore original BF16 norm weights before EXL3 evaluation!
    with torch.no_grad():
        for name, mod in lm.named_modules():
            if name in orig_norm_weights and hasattr(mod, "weight"):
                mod.weight.data.copy_(orig_norm_weights[name].to(device=mod.weight.device, dtype=mod.weight.dtype))
    del orig_norm_weights

    exl3_a8_res = None
    exl3_a16_res = None
    if not args.skip_exl3:
        # [3/4] Swap in EXL3-INT8-4bpw (Real A8) on 4 GPUs in parallel
        print("\n[3/4] Decoding EXL3-INT8-4bpw & evaluating Real A8 on 4 OOD domains...", flush=True)
        wm = json.loads((EXL3_MODEL_DIR / "model.safetensors.index.json").read_text())["weight_map"]
        exl3_mods: List[EXL3INT8Linear] = []

        def _load_exl3_gpu(gpu_id: int, layer_ids: List[int]) -> List[EXL3INT8Linear]:
            dev = torch.device(f"cuda:{gpu_id}")
            H128 = H128_by_dev[gpu_id]
            loc: List[EXL3INT8Linear] = []
            handles: Dict[str, Any] = {}
            try:
                def _get(k: str) -> torch.Tensor:
                    fn = wm[k]
                    h = handles.get(fn)
                    if h is None:
                        h = safe_open(EXL3_MODEL_DIR / fn, framework="pt", device="cpu")
                        handles[fn] = h
                    return h.get_tensor(k)

                with torch.cuda.device(dev):
                    for li in layer_ids:
                        for m_name in ALL_MODS:
                            pref = f"model.language_model.layers.{li}.{m_name}"
                            tr = _get(f"{pref}.trellis")
                            suh = _get(f"{pref}.suh")
                            svh = _get(f"{pref}.svh")
                            mult = int(_get(f"{pref}.mul1").item())
                            q_i8 = decode_exl3_int8_gpu(tr, dev, mult=mult)
                            emod = EXL3INT8Linear(q_i8, suh, svh, H128, dev, use_a8=True)
                            set_submodule(lm.layers[li], m_name, emod)
                            loc.append(emod)
                        torch.cuda.empty_cache()
            finally:
                handles.clear()
            return loc

        layers_by_gpu: Dict[int, List[int]] = {g: [] for g in range(n_gpus)}
        for li in range(n_layers):
            layers_by_gpu[dmap[f"model.language_model.layers.{li}"]].append(li)
        with ThreadPoolExecutor(max_workers=4) as pool:
            for fut in [pool.submit(_load_exl3_gpu, g, layers_by_gpu[g]) for g in range(n_gpus)]:
                exl3_mods.extend(fut.result())

        exl3_a8_res = evaluate_model_on_ood("EXL3-4.18 (A8)", model, dmap, teachers, meta_by_dev)

        # [4/4] EXL3-INT8-4bpw W4A16 reference
        print("\n[4/4] Evaluating EXL3-INT8-4bpw W4A16 (reference) on 4 OOD domains...", flush=True)
        for em in exl3_mods:
            em.use_a8 = False
        exl3_a16_res = evaluate_model_on_ood("EXL3-4.18 (A16)", model, dmap, teachers, meta_by_dev)

    out: Dict[str, Any] = {
        "srdt_dir": str(srdt_dir),
        "applied_qad_step": applied_qad_step,
        "a8_mode_srdt": "per_token",
        "n_seqs_per_domain": N_SEQS_PER_DOMAIN,
        "seq_len": SEQ_LEN,
        "tail_tokens_per_seq": TAIL_TOKS,
        "bf16": bf16_stats,
        "srdt_real_a8": srdt_res,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    if exl3_a8_res is not None:
        out["exl3_418_real_a8"] = exl3_a8_res
    if exl3_a16_res is not None:
        out["exl3_418_w4a16"] = exl3_a16_res
    out_json.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out_json} ({out['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
