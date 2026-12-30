#!/usr/bin/env python3
"""Full-Layer SRD-Trellis Sensitivity Scanner & Dynamic Bit Allocator CLI.

Two modes:
  1) ``--from-scan <step3_scan.json> [--meta-json <pass1_report.json>]``:
     Instantly generates optimal per-module x 3-band allocation JSON plans
     for one or more target bitrates (e.g., ``--target-bpws 3.20,3.80,3.95,4.18``).
  2) ``--scan-model <hf_model_dir> --eval-cache <eval_teachers.pt>``:
     Runs a fast W4A8 single-module perturbation sensitivity scan across ALL
     decoder layers (including head/tail layers L00..L03, L50..L51!) to measure
     exact per-module ``delta_kld`` under rotated W4A8 noise, then emits the
     full-layer sensitivity JSON + optimal bit allocation plans.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from srdt.allocator import (
    ModuleSensitivity,
    allocate_srdt_bits,
    load_sensitivities_from_scan,
)
from srdt.numeric import sum64, sum64_rows


def print_plan_summary(plan: Dict[str, Any]) -> None:
    print(
        f"  target={plan['target_bpw']:.2f} bpw -> actual={plan['actual_bpw']:.4f} bpw | "
        f"proxy_loss={plan['proxy_loss']:.5f} | params={plan['total_params']/1e9:.3f}B",
        flush=True,
    )
    shares = ", ".join(f"{k}:{100*v:.1f}%({plan['tier_counts'][k]})" for k, v in sorted(plan["tier_param_share"].items()))
    print(f"    tiers: {shares}", flush=True)


@torch.no_grad()
def _quantize_h128_srdt4b_surrogate(
    w_bf16: torch.Tensor,
    H128: torch.Tensor,
    su_sign: torch.Tensor,
    *,
    step_sigma: float = 0.228,   # Uniform step 0.228 sigma -> exact 23.60 dB on N(0,1) matching srdt4b!
    clip_q: float = 17.0,        # 17 * 0.228 = 3.88 sigma -> matches srdt4b Tp+dither max range (~3.9 sigma)!
) -> tuple[torch.Tensor, float, float]:
    """Fast (~5ms) H128-rotated 4b quantization surrogate capturing real per-layer outliers & kurtosis.

    Returns ``(w_q_bf16, w_sqnr_db, rot_kurtosis)``.
    """
    N, K = int(w_bf16.shape[0]), int(w_bf16.shape[1])
    dev = w_bf16.device
    w_f = w_bf16.to(torch.float32)
    # Right Hadamard-128 rotation with random sign flip (matches SRD-Trellis Phase 1!)
    w_rot = torch.nn.functional.linear((w_f * su_sign.unsqueeze(0)).reshape(N, K // 128, 128), H128).reshape(N, K)
    rms = torch.sqrt(sum64_rows(w_rot.to(torch.float64) ** 2) / float(K)).to(dev, torch.float32).clamp_min(1e-8)
    # Kurtosis of row-normalized rotated weights (Gaussian = 3.0)
    z = w_rot / rms.unsqueeze(1)
    kurt = float(sum64((z.double() ** 4).reshape(-1)) / float(N * K))

    s_row = (rms * step_sigma).clamp_min(1e-7)
    w_rot_q = torch.round(w_rot / s_row.unsqueeze(1)).clamp(-clip_q, clip_q) * s_row.unsqueeze(1)

    sig = sum64(w_rot.double().pow(2))
    err = sum64((w_rot.double() - w_rot_q.double()).pow(2))
    w_sqnr = 10.0 * math.log10(max(sig, 1e-30) / max(err, 1e-30))

    # Inverse H128 (H128 is symmetric orthonormal) + sign unflip
    w_q = torch.nn.functional.linear(w_rot_q.reshape(N, K // 128, 128), H128).reshape(N, K) * su_sign.unsqueeze(0)
    return w_q.to(w_bf16.dtype), w_sqnr, kurt


@torch.no_grad()
def scan_all_layers_w4a8(
    model_path: str,
    eval_cache_path: str,
    *,
    max_eval_docs: int = 8,
) -> List[Dict[str, Any]]:
    """Measure exact per-module delta_kld across ALL layers (L00..L51) with prefix hidden-state caching.

    Uses H128-rotated srdt4b-calibrated quantization (23.6 dB on N(0,1), +-3.88 sigma clip)
    so BOTH layer output sensitivity AND real weight outlier/kurtosis difficulty are captured!
    """
    import transformers
    from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask
    from pass2_ste_50pct_raw_i4 import apply_muse_lm_head, eval_logits_ordered
    from srdt.rotation import make_sign_vector, sylvester_hadamard

    cfg_hf = transformers.AutoConfig.from_pretrained(model_path)
    tcfg = getattr(cfg_hf, "text_config", cfg_hf)
    n_layers = int(tcfg.num_hidden_layers)
    # Restrict to discrete R9700 GPUs (avoid accidental placement onto an integrated GPU at high device index)
    n_gpus = min(4, max(1, torch.cuda.device_count()))
    layers_per_gpu = max(1, math.ceil(n_layers / n_gpus))
    dmap: Dict[str, int] = {}
    is_vlm = hasattr(cfg_hf, "text_config")
    if is_vlm:
        dmap["model.language_model.embed_tokens"] = 0
        dmap["model.language_model.rotary_emb"] = 0
        dmap["model.language_model.norm"] = n_gpus - 1
        dmap["lm_head"] = n_gpus - 1
        dmap["model.vision_tower"] = 0
        dmap["model.vision_adapter"] = 0
        dmap["model.vision_projection"] = 0
        prefix = "model.language_model.layers"
    else:
        dmap["model.embed_tokens"] = 0
        dmap["model.rotary_emb"] = 0
        dmap["model.norm"] = n_gpus - 1
        dmap["lm_head"] = n_gpus - 1
        prefix = "model.layers"
    for i in range(n_layers):
        dmap[f"{prefix}.{i}"] = min(n_gpus - 1, i // layers_per_gpu)

    cls = transformers.AutoModelForImageTextToText if is_vlm else transformers.AutoModelForCausalLM
    model = cls.from_pretrained(model_path, dtype=torch.bfloat16, device_map=dmap, low_cpu_mem_usage=True)
    model.eval()
    lm = model.model.language_model if is_vlm else model.model
    layers = lm.layers
    layer_types = getattr(tcfg, "layer_types", ["full_attention"] * n_layers)
    layer_ropes = getattr(tcfg, "layer_rope_theta", [1.0] * n_layers)

    eval_cache = torch.load(eval_cache_path, map_location="cpu", weights_only=False, mmap=True)
    test_cached = eval_cache["test_cached"][:max_eval_docs]
    last_dev = torch.device(f"cuda:{n_gpus - 1}")

    # Precompute per-doc embeddings, masks, rotary embeddings on CPU (moved to GPU lazily per device)
    doc_states = []
    for it in test_cached:
        ids_d = it["ids"].to("cuda:0")
        T = int(it["T"])
        tp = int(it["tail_pos"])
        emb = lm.embed_tokens(ids_d)
        pos_ids = torch.arange(T, device=emb.device).unsqueeze(0)
        mkw = {"config": tcfg, "inputs_embeds": emb, "attention_mask": None, "cache": None, "position_ids": pos_ids}
        masks_cpu = {
            "full_attention": create_causal_mask(**mkw),
            "sliding_attention": create_sliding_window_causal_mask(**mkw),
        }
        masks_cpu = {k: (v.detach().cpu() if v is not None else None) for k, v in masks_cpu.items()}
        pe = lm.rotary_emb(emb, pos_ids)
        doc_states.append({
            "h": emb.detach().cpu(),
            "T": T,
            "tp": tp,
            "pos_ids_by_dev": {g: pos_ids.detach().to(f"cuda:{g}") for g in range(n_gpus)},
            "pe_by_dev": {g: (pe[0].detach().to(f"cuda:{g}"), pe[1].detach().to(f"cuda:{g}")) for g in range(n_gpus)},
            "masks_by_dev": {
                g: {k: (v.to(f"cuda:{g}") if v is not None else None) for k, v in masks_cpu.items()}
                for g in range(n_gpus)
            },
            "it": it,
        })

    def eval_from_layer(start_layer: int) -> Dict[str, float]:
        kl_parts: List[float] = []
        nll_parts: List[float] = []
        tot_cnt = 0
        tot_top1 = 0
        for ds in doc_states:
            g0 = int(dmap[f"{prefix}.{start_layer}"])
            h = ds["h"].to(f"cuda:{g0}")
            cur_g = g0
            for li in range(start_layer, n_layers):
                lg = int(dmap[f"{prefix}.{li}"])
                if lg != cur_g:
                    h = h.to(f"cuda:{lg}")
                    cur_g = lg
                m_in = ds["masks_by_dev"][lg][layer_types[li]]
                pe_in = ds["pe_by_dev"][lg] if layer_ropes[li] else None
                h = layers[li](h, attention_mask=m_in, position_embeddings=pe_in, position_ids=ds["pos_ids_by_dev"][lg], cache=None)
            logits_full = apply_muse_lm_head(model, h.to(last_dev))[0]
            T, tp = ds["T"], ds["tp"]
            logits = logits_full[T - tp - 1 : T - 1, :]
            it = ds["it"]
            m = eval_logits_ordered(logits, it["teacher_lp"], it["teacher_p"], it["teacher_top1"], it["targets"])
            kl_parts.append(m["kl_sum"])
            nll_parts.append(m["nll_sum"])
            tot_cnt += m["count"]
            tot_top1 += m["top1_hits"]
        return {
            "kld": sum64(torch.tensor(kl_parts, dtype=torch.float64)) / float(tot_cnt),
            "top1": tot_top1 / float(tot_cnt),
            "count": tot_cnt,
        }

    base_m = eval_from_layer(0)
    base_kld = float(base_m["kld"])
    print(f"[scan] BF16 baseline ({len(doc_states)} docs, {base_m['count']} tok): kld={base_kld:.6f}, top1={100*base_m['top1']:.2f}%", flush=True)

    H128_by_dev = {g: sylvester_hadamard(128).to(device=f"cuda:{g}", dtype=torch.float32) for g in range(n_gpus)}
    results: List[Dict[str, Any]] = []
    t0 = time.perf_counter()

    for l_idx in range(n_layers):
        t_l0 = time.perf_counter()
        layer = layers[l_idx]
        lg = int(dmap[f"{prefix}.{l_idx}"])
        ltype = str(layer_types[l_idx])
        H128_d = H128_by_dev[lg]

        for sub_name, mod in layer.named_modules():
            if not isinstance(mod, nn.Linear):
                continue
            w_orig = mod.weight.data.clone()
            K = int(w_orig.shape[1])
            su_sign = make_sign_vector(K, 2026, f"L{l_idx}.{sub_name}:u").to(device=w_orig.device, dtype=torch.float32)
            w_q, w_sqnr, kurt = _quantize_h128_srdt4b_surrogate(w_orig, H128_d, su_sign)
            mod.weight.data.copy_(w_q)
            m_pert = eval_from_layer(l_idx)
            mod.weight.data.copy_(w_orig)
            del w_orig, w_q, su_sign

            dkld = max(float(m_pert["kld"]) - base_kld, 1e-9)
            n_params = int(mod.weight.numel())
            full_name = f"{prefix}.{l_idx}.{sub_name}"
            rec = {
                "name": full_name,
                "layer": l_idx,
                "module": sub_name,
                "layer_type": ltype,
                "params": n_params,
                "delta_kld": dkld,
                "top1": float(m_pert["top1"]),
                "w_sqnr_db": round(w_sqnr, 3),
                "rot_kurtosis": round(kurt, 3),
            }
            results.append(rec)

        # Advance prefix hidden states through exact BF16 layer l_idx!
        for ds in doc_states:
            h_in = ds["h"].to(f"cuda:{lg}")
            m_in = ds["masks_by_dev"][lg][ltype]
            pe_in = ds["pe_by_dev"][lg] if layer_ropes[l_idx] else None
            ds["h"] = layer(h_in, attention_mask=m_in, position_embeddings=pe_in, position_ids=ds["pos_ids_by_dev"][lg], cache=None).detach().cpu()

        layer_recs = results[-8:]
        hard = max(layer_recs, key=lambda r: r["delta_kld"])
        print(
            f"  [L{l_idx:02d}/{n_layers-1:02d} {ltype:<17s}] {time.perf_counter()-t_l0:5.1f}s | "
            f"sum_dKLD={sum(r['delta_kld'] for r in layer_recs):.5f} | "
            f"hardest={hard['module']} (dKLD={hard['delta_kld']:.5f}, W={hard['w_sqnr_db']:.1f}dB, k={hard['rot_kurtosis']:.2f})",
            flush=True,
        )

    print(f"[scan] Completed all {len(results)} modules across {n_layers} layers in {(time.perf_counter()-t0)/60:.1f} min", flush=True)
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description="SRD-Trellis full-layer difficulty scanner & dynamic bit allocator")
    ap.add_argument("--from-scan", type=str, default=None, help="Existing scan JSON (e.g. step3_muse_glimmer_30b_scan.json)")
    ap.add_argument("--meta-json", type=str, default=None, help="Optional pass1_report.json for protected layer metadata")
    ap.add_argument("--scan-model", type=str, default=None, help="HF model dir for fresh full-layer W4A8 scan")
    ap.add_argument("--eval-cache", type=str, default=None, help="eval_teachers.pt for --scan-model")
    ap.add_argument("--max-eval-docs", type=int, default=8)
    ap.add_argument("--target-bpws", type=str, default="3.20,3.80,3.95,4.00,4.18")
    ap.add_argument("--protect-kv-dense", action="store_true")
    ap.add_argument("--out-dir", type=str, required=True)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.scan_model:
        if not args.eval_cache:
            ap.error("--eval-cache is required with --scan-model")
        sys.path.insert(0, str(ROOT / "scripts"))
        raw_recs = scan_all_layers_w4a8(args.scan_model, args.eval_cache, max_eval_docs=args.max_eval_docs)
        scan_out = out_dir / "srdt_full_layer_scan.json"
        scan_out.write_text(
            json.dumps(
                {
                    "model": args.scan_model,
                    "n_modules": len(raw_recs),
                    "per_module_ranked": sorted(raw_recs, key=lambda x: -x["delta_kld"]),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"Saved full-layer scan -> {scan_out}", flush=True)
        mods = [
            ModuleSensitivity(
                name=r["name"], layer=r["layer"], module=r["module"],
                params=r["params"], sensitivity=r["delta_kld"],
                layer_type=r["layer_type"], protected=False,
            )
            for r in raw_recs
        ]
    elif args.from_scan:
        mods = load_sensitivities_from_scan(args.from_scan, module_meta_json_path=args.meta_json)
    else:
        ap.error("Specify either --from-scan or --scan-model")

    bpws = [float(x.strip()) for x in args.target_bpws.split(",") if x.strip()]
    print(f"\n=== SRD-Trellis Dynamic Bit Allocation ({len(mods)} modules) ===", flush=True)
    for bpw in bpws:
        plan = allocate_srdt_bits(mods, target_bpw=bpw, protect_kv_dense=args.protect_kv_dense)
        print_plan_summary(plan)
        p_out = out_dir / f"srdt_plan_{bpw:.2f}bpw.json"
        p_out.write_text(json.dumps(plan, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
