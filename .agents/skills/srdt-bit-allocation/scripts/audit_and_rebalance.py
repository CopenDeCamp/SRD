#!/usr/bin/env python3
"""SRD-Trellis PTQ Report Auditor & Budget-Neutral Plan Rebalancer.

Implements the empirical v1 -> v2 -> v3 audit rules:
  1. Flag & rescue outlier o_proj bottlenecks (H < 29 dB, W < 22 dB, or high-dKLD H < 30 dB) -> dense_i8.
  2. Flag & rescue final-layer (L_last) 3b MLPs -> srdt4b_1d.
  3. Flag & eliminate Dense-0% srdt3b -> srdt4b_1d.
  4. Flag & lift near-output (L_last-3..L_last-1) 3b up_proj -> srdt4b_1d and upgrade remaining
     srdt3b_1d15m -> srdt3b_2d20m (Stage-1b optimal 2% Dense + 20% 4b).
  5. Fund upgrades from safe donors using BOTH local H-OutSQNR AND global delta_kld
     (protecting global Top-10 delta_kld modules and high-dKLD early q_proj/attn.gate_proj!).

All floating-point bitrate aggregations strictly use ``srdt.numeric.sum64``.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import torch
from srdt.numeric import sum64

TIERS: Dict[str, Dict[str, Any]] = {
    "dense_i8":     {"tier": "dense_i8",     "family": "dense", "dense_frac": 1.0,  "mid_frac": 0.0,  "eff_bpw": 8.00},
    "srdt5b_2d":    {"tier": "srdt5b_2d",    "family": "4b",    "dense_frac": 0.02, "mid_frac": 0.98, "eff_bpw": 5.06},
    "srdt5b":       {"tier": "srdt5b",       "family": "4b",    "dense_frac": 0.00, "mid_frac": 1.00, "eff_bpw": 5.00},
    "srdt4b_1d20m": {"tier": "srdt4b_1d20m", "family": "4b",    "dense_frac": 0.01, "mid_frac": 0.20, "eff_bpw": 4.24},
    "srdt4b_1d12m": {"tier": "srdt4b_1d12m", "family": "4b",    "dense_frac": 0.01, "mid_frac": 0.12, "eff_bpw": 4.16},
    "srdt4b_1d":    {"tier": "srdt4b_1d",    "family": "4b",    "dense_frac": 0.01, "mid_frac": 0.00, "eff_bpw": 4.04},
    "srdt4b":       {"tier": "srdt4b",       "family": "4b",    "dense_frac": 0.00, "mid_frac": 0.00, "eff_bpw": 4.00},
    "srdt3b_2d20m": {"tier": "srdt3b_2d20m", "family": "3b",    "dense_frac": 0.02, "mid_frac": 0.20, "eff_bpw": 3.30},
    "srdt3b_1d15m": {"tier": "srdt3b_1d15m", "family": "3b",    "dense_frac": 0.01, "mid_frac": 0.15, "eff_bpw": 3.20},
    "srdt3b":       {"tier": "srdt3b",       "family": "3b",    "dense_frac": 0.00, "mid_frac": 0.00, "eff_bpw": 3.00},
}


def compute_plan_bpw(mods: Dict[str, Dict[str, Any]], assignments: Dict[str, Dict[str, Any]]) -> float:
    tot_p = sum(int(v["params"]) for v in mods.values())
    bits_vec = torch.tensor(
        [float(mods[k]["params"]) * float(TIERS[assignments[k]["tier"]]["eff_bpw"]) for k in mods],
        dtype=torch.float64,
    )
    return sum64(bits_vec) / float(tot_p)


def load_scan_map(scan_path: Path) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, int]]:
    scan = json.loads(scan_path.read_text(encoding="utf-8"))
    ranked = scan["per_module_ranked"]
    s_map = {m["name"]: m for m in ranked}
    rank_map = {m["name"]: idx + 1 for idx, m in enumerate(ranked)}
    return s_map, rank_map


def audit_report(
    report: Dict[str, Any],
    s_map: Dict[str, Dict[str, Any]],
    rank_map: Dict[str, int],
    *,
    no_3b: bool = False,
) -> Dict[str, Any]:
    mods: Dict[str, Dict[str, Any]] = report["modules"]
    max_layer = max(int(v["layer"]) for v in mods.values())
    tot_p = sum(int(v["params"]) for v in mods.values())

    bad_o_proj = []
    sub5b_o_proj = []
    final_3b_mlp = []
    dense0_3b = []
    late_3b_up = []
    rem_1d_3b = []
    protected_underinvest = []
    weak_4b_mlp = []
    donor_mlps = []
    donor_qg = []
    donor_4b_1d = []
    donor_4b_mid = []

    for k, v in mods.items():
        l = int(v["layer"])
        m = str(v["module"])
        t = str(v["tier"])
        h = float(v["h_sqnr_db"])
        w = float(v["w_sqnr_db"])
        dk = float(s_map[k]["delta_kld"]) if k in s_map else 0.0
        rk = int(rank_map.get(k, 9999))

        # 1) Outlier o_proj -> dense_i8 (NEVER downgrade o_proj below srdt5b_2d!)
        if m == "self_attn.o_proj" and t != "dense_i8":
            if h < 29.0 or (w < 22.0 and h < 30.0) or (h < 30.0 and dk >= 0.0025):
                bad_o_proj.append((h, dk, rk, k, v))
            elif t not in ("srdt5b_2d", "dense_i8"):
                sub5b_o_proj.append((h, dk, rk, k, v))

        # 2) Final layer 3b MLP (or any 3b MLP in --no-3b mode)
        if l == max_layer and m.startswith("mlp.") and v["family"] == "3b":
            final_3b_mlp.append((h, dk, rk, k, v))

        # 3) Dense-0% 3b (or ANY 3b in --no-3b mode)
        if t == "srdt3b" or (no_3b and v["family"] == "3b"):
            dense0_3b.append((h, dk, rk, k, v))

        # 4) Near-output (L_last-3..L_last-1) 3b up_proj
        if not no_3b and (max_layer - 3) <= l <= (max_layer - 1) and m == "mlp.up_proj" and v["family"] == "3b":
            late_3b_up.append((h, dk, rk, k, v))

        # 5) Remaining 1% Dense 3b
        if not no_3b and t == "srdt3b_1d15m":
            rem_1d_3b.append((h, dk, rk, k, v))

        # 6) Global Top-10 dKLD dropped too low
        if rk <= 10 and t in ("srdt4b_1d", "srdt4b") and m.startswith("mlp."):
            protected_underinvest.append((rk, dk, h, k, v))

        # 6b) Pure 4b+ mode: rescue weak Dense-0% srdt4b / low-H 4b MLPs (especially final layer or H < 29 dB)
        if no_3b and m.startswith("mlp."):
            if t == "srdt4b" and (h < 29.0 or w < 22.8 or l == max_layer or rk <= 80):
                weak_4b_mlp.append((h, -dk, rk, k, v))
            elif t == "srdt4b_1d" and h < 27.5 and rk <= 120:
                weak_4b_mlp.append((h, -dk, rk, k, v))

        # 7) Safe donor pools (strictly excluding global Top-10 dKLD & never downgrading o_proj below 5b!)
        if t in ("srdt5b_2d", "srdt5b") and m.startswith("mlp.") and h >= 36.0 and rk > 10:
            donor_mlps.append((dk, -h, rk, k, v))
        if t in ("srdt5b_2d", "srdt5b") and m in ("self_attn.q_proj", "self_attn.gate_proj") and h >= 37.0 and dk <= 0.0020:
            donor_qg.append((dk, -h, rk, k, v))
        if no_3b and t in ("srdt4b_1d20m", "srdt4b_1d12m") and m != "self_attn.o_proj" and h >= 35.0 and rk > 20:
            donor_4b_mid.append((dk, -h, rk, k, v))
        if no_3b and t == "srdt4b_1d" and m.startswith("mlp.") and h >= 33.0 and rk > 80 and l < max_layer:
            donor_4b_1d.append((dk, -h, rk, k, v))

    bad_o_proj.sort()
    sub5b_o_proj.sort()
    final_3b_mlp.sort()
    dense0_3b.sort()
    late_3b_up.sort()
    rem_1d_3b.sort()
    protected_underinvest.sort()
    weak_4b_mlp.sort()
    donor_mlps.sort()
    donor_qg.sort()
    donor_4b_mid.sort()
    donor_4b_1d.sort()

    print(
        f"=== SRD-Trellis PTQ Audit (no_3b={no_3b}): actual_bpw={report['actual_bpw']:.4f} | "
        f"mean W={report['mean_w_sqnr_db']:.2f} dB | mean H={report['mean_h_sqnr_db']:.2f} dB ==="
    )
    if "ptq_ood_select" in report:
        ov = report["ptq_ood_select"]["overall_4domain"]
        print(
            f"  ood_select: KLD={ov['kld']:.5f} Top1={100*ov['top1']:5.2f}% "
            f"Top5={100*ov['top5']:5.2f}% fullPPL={ov.get('ppl_full', 0.0):.3f}"
        )
    if "ptq_test" in report and "ptq_val16k" in report:
        pt, pv = report["ptq_test"], report["ptq_val16k"]
        print(f"  test  : KLD={pt['kld']:.5f} Top1={100*pt['top1']:5.2f}% Top5={100*pt['top5']:5.2f}% PPL={pt['ppl']:.3f}")
        print(f"  val16k: KLD={pv['kld']:.5f} Top1={100*pv['top1']:5.2f}% Top5={100*pv['top5']:5.2f}% PPL={pv['ppl']:.3f}")

    print(f"\n[1] Outlier o_proj candidates -> dense_i8 ({len(bad_o_proj)}):")
    for h, dk, rk, k, v in bad_o_proj:
        cost = v["params"] * (8.00 - v["eff_bpw"]) / tot_p
        print(f"  L{v['layer']:02d} o_proj tier={v['tier']:<12s} W={v['w_sqnr_db']:5.2f} H={h:5.2f} dKLD={dk:.5f} (rank#{rk}) cost=+{cost:.4f}bpw")

    if sub5b_o_proj:
        print(f"\n[1b] Sub-5b o_proj candidates -> srdt5b_2d ({len(sub5b_o_proj)}):")
        for h, dk, rk, k, v in sub5b_o_proj:
            cost = v["params"] * (5.06 - v["eff_bpw"]) / tot_p
            print(f"  L{v['layer']:02d} o_proj tier={v['tier']:<12s} W={v['w_sqnr_db']:5.2f} H={h:5.2f} dKLD={dk:.5f} (rank#{rk}) cost=+{cost:.4f}bpw")

    print(f"\n[2] Final-layer L{max_layer:02d} 3b MLPs -> srdt4b_1d ({len(final_3b_mlp)}):")
    for h, dk, rk, k, v in final_3b_mlp:
        print(f"  L{v['layer']:02d} {v['module']:<15s} tier={v['tier']:<12s} H={h:5.2f} dKLD={dk:.5f}")

    print(f"\n[3] Dense-0% / Disallowed 3b -> srdt4b_1d ({len(dense0_3b)}):")
    for h, dk, rk, k, v in dense0_3b[:12]:
        print(f"  L{v['layer']:02d} {v['module']:<15s} H={h:5.2f} dKLD={dk:.5f}")

    if not no_3b:
        print(f"\n[4] Near-output L{max_layer-3:02d}..L{max_layer-1:02d} 3b up_proj -> srdt4b_1d ({len(late_3b_up)}):")
        for h, dk, rk, k, v in late_3b_up:
            print(f"  L{v['layer']:02d} {v['module']:<15s} tier={v['tier']:<12s} H={h:5.2f} dKLD={dk:.5f}")

        print(f"\n[5] Remaining 1%-Dense srdt3b_1d15m -> srdt3b_2d20m ({len(rem_1d_3b)}):")
        for h, dk, rk, k, v in rem_1d_3b:
            print(f"  L{v['layer']:02d} {v['module']:<15s} H={h:5.2f} dKLD={dk:.5f}")

    print(f"\n[6] Global Top-10 dKLD MLPs below 4b_1d20m ({len(protected_underinvest)}):")
    for rk, dk, h, k, v in protected_underinvest:
        print(f"  rank#{rk:02d} L{v['layer']:02d} {v['module']:<15s} tier={v['tier']:<12s} H={h:5.2f} dKLD={dk:.5f}")

    if no_3b:
        print(f"\n[6b] Pure-4b+ Weak 4b MLPs -> +1 tier ({len(weak_4b_mlp)}):")
        for h, neg_dk, rk, k, v in weak_4b_mlp[:16]:
            print(f"  L{v['layer']:02d} {v['module']:<15s} tier={v['tier']:<12s} W={v['w_sqnr_db']:5.2f} H={h:5.2f} dKLD={-neg_dk:.5f} (rank#{rk})")

    print(
        f"\n[Donors] Safe 5b MLPs: {len(donor_mlps)} | Safe low-dKLD 5b q/gate: {len(donor_qg)}"
        + (f" | Safe 4b_mid: {len(donor_4b_mid)} | Safe 4b_1d MLPs: {len(donor_4b_1d)}" if no_3b else "")
    )
    return {
        "bad_o_proj": bad_o_proj,
        "sub5b_o_proj": sub5b_o_proj,
        "final_3b_mlp": final_3b_mlp,
        "dense0_3b": dense0_3b,
        "late_3b_up": late_3b_up,
        "rem_1d_3b": rem_1d_3b,
        "protected_underinvest": protected_underinvest,
        "weak_4b_mlp": weak_4b_mlp,
        "donor_mlps": donor_mlps,
        "donor_qg": donor_qg,
        "donor_4b_mid": donor_4b_mid,
        "donor_4b_1d": donor_4b_1d,
    }


def build_rebalanced_plan(
    plan: Dict[str, Any],
    report: Dict[str, Any],
    findings: Dict[str, Any],
    target_bpw: float,
    *,
    no_3b: bool = False,
) -> Tuple[Dict[str, Any], List[Tuple[str, str, str, str]]]:
    mods = report["modules"]
    new_plan = copy.deepcopy(plan)
    asg = new_plan["assignments"]
    changes: List[Tuple[str, str, str, str]] = []

    def _set(k: str, new_t: str, reason: str) -> None:
        old_t = asg[k]["tier"]
        if old_t == new_t:
            return
        t = TIERS[new_t]
        asg[k]["tier"] = t["tier"]
        asg[k]["family"] = t["family"]
        asg[k]["dense_frac"] = t["dense_frac"]
        asg[k]["mid_frac"] = t["mid_frac"]
        asg[k]["eff_bpw"] = t["eff_bpw"]
        changes.append((k, old_t, new_t, reason))

    # Apply priority rescues
    for _, _, _, k, _ in findings["bad_o_proj"]:
        _set(k, "dense_i8", "rescue outlier o_proj")
    for _, _, _, k, _ in findings["sub5b_o_proj"]:
        _set(k, "srdt5b_2d", "restore sub-5b o_proj to srdt5b_2d")
    for _, _, _, k, _ in findings["final_3b_mlp"]:
        _set(k, "srdt4b_1d", "rescue final-layer 3b MLP")
    for _, _, _, k, _ in findings["dense0_3b"]:
        _set(k, "srdt4b_1d", "eliminate Dense-0% / disallowed 3b")
    for _, _, _, k, _ in findings["late_3b_up"]:
        _set(k, "srdt4b_1d", "lift near-output 3b up_proj")
    for _, _, _, k, _ in findings["rem_1d_3b"]:
        if asg[k]["tier"] == "srdt3b_1d15m":
            _set(k, "srdt3b_2d20m", "upgrade 1%-Dense 3b to Stage-1b optimal 2%D+20%4b")
    for _, _, _, k, _ in findings["protected_underinvest"]:
        _set(k, "srdt4b_1d20m", "boost Top-10 global-dKLD MLP")
    if no_3b:
        for h, neg_dk, rk, k, v in findings["weak_4b_mlp"]:
            old_t = asg[k]["tier"]
            if old_t == "srdt4b":
                _set(k, "srdt4b_1d", f"promote weak Dense-0% 4b MLP (H={h:.1f}dB, rank#{rk})")
            elif old_t == "srdt4b_1d":
                _set(k, "srdt4b_1d20m", f"promote weak 4b_1d MLP (H={h:.1f}dB, rank#{rk})")

    # Trim safe donors (lowest global dKLD first) until actual_bpw <= target_bpw
    cur_bpw = compute_plan_bpw(mods, asg)
    if cur_bpw > target_bpw:
        # Pool 1: safe overspent 5b MLPs (H >= 48 -> 4b_1d; H >= 36 -> 4b_1d20m)
        for dk, neg_h, rk, k, v in findings["donor_mlps"]:
            if cur_bpw <= target_bpw:
                break
            h = -neg_h
            dst = "srdt4b_1d" if (h >= 48.0 and v["module"] == "mlp.down_proj") else "srdt4b_1d20m"
            _set(k, dst, f"safe 5b MLP donor (rank#{rk}, H={h:.1f}dB, dKLD={dk:.5f})")
            cur_bpw = compute_plan_bpw(mods, asg)

        # Pool 2: low-dKLD 5b q_proj / attn.gate_proj -> srdt4b_1d20m (or 4b_1d if very low dKLD in no_3b)
        for dk, neg_h, rk, k, v in findings["donor_qg"]:
            if cur_bpw <= target_bpw:
                break
            dst = "srdt4b_1d" if (no_3b and dk <= 0.0010 and -neg_h >= 38.5) else "srdt4b_1d20m"
            _set(k, dst, f"low-dKLD q/gate donor (dKLD={dk:.5f}, H={-neg_h:.1f}dB)")
            cur_bpw = compute_plan_bpw(mods, asg)

        # Pool 3 (no_3b): overspent 4b_1d20m/12m (non-o_proj) -> srdt4b_1d
        if no_3b and cur_bpw > target_bpw:
            for dk, neg_h, rk, k, v in findings["donor_4b_mid"]:
                if cur_bpw <= target_bpw:
                    break
                _set(k, "srdt4b_1d", f"overspent 4b_mid donor (rank#{rk}, H={-neg_h:.1f}dB)")
                cur_bpw = compute_plan_bpw(mods, asg)

        # Pool 4 (no_3b): safe overspent 4b_1d MLPs (H >= 33 dB, rank > 80) -> srdt4b (pure 4b)
        if no_3b and cur_bpw > target_bpw:
            for dk, neg_h, rk, k, v in findings["donor_4b_1d"]:
                if cur_bpw <= target_bpw:
                    break
                _set(k, "srdt4b", f"safe 4b_1d MLP donor -> pure 4b (rank#{rk}, H={-neg_h:.1f}dB)")
                cur_bpw = compute_plan_bpw(mods, asg)

    new_plan["actual_bpw"] = round(cur_bpw, 4)
    new_plan["no_3b"] = bool(no_3b)
    new_plan["changes_from_prev"] = len(changes)
    return new_plan, changes


def main() -> None:
    ap = argparse.ArgumentParser(description="Audit SRD-Trellis PTQ report and optionally generate a rebalanced plan.")
    ap.add_argument("--report", type=str, required=True, help="Path to srdt_*_report.json")
    ap.add_argument("--scan", type=str, required=True, help="Path to srdt_full_layer_scan.json")
    ap.add_argument("--plan", type=str, default="", help="Input plan JSON (required when --out-plan is set)")
    ap.add_argument("--target-bpw", type=float, default=0.0, help="Target max bpw (defaults to report actual_bpw)")
    ap.add_argument("--no-3b", action="store_true", help="Pure 4b+ mode: forbid all 3b tiers and never downgrade o_proj below 5b")
    ap.add_argument("--out-plan", type=str, default="", help="If set, write rebalanced plan JSON here")
    args = ap.parse_args()

    report = json.loads(Path(args.report).read_text(encoding="utf-8"))
    s_map, rank_map = load_scan_map(Path(args.scan))
    findings = audit_report(report, s_map, rank_map, no_3b=bool(args.no_3b))

    if args.out_plan:
        assert args.plan, "--plan is required when --out-plan is set"
        plan = json.loads(Path(args.plan).read_text(encoding="utf-8"))
        tgt = float(args.target_bpw) if args.target_bpw > 0 else float(report["actual_bpw"])
        new_plan, changes = build_rebalanced_plan(plan, report, findings, tgt, no_3b=bool(args.no_3b))
        out_p = Path(args.out_plan)
        out_p.write_text(json.dumps(new_plan, indent=2), encoding="utf-8")
        changed_layers = sorted({int(report["modules"][c[0]]["layer"]) for c in changes})
        print(f"\n[Rebalanced] Saved {out_p} | expected_bpw={new_plan['actual_bpw']:.4f} (target={tgt:.4f})")
        print(f"  Changed modules: {len(changes)} / {len(report['modules'])} across {len(changed_layers)} layers: {changed_layers}")
        for k, o, n, r in changes:
            v = report["modules"][k]
            print(f"    L{v['layer']:02d} {v['module']:<20s}: {o:<12s} -> {n:<12s} ({r})")


if __name__ == "__main__":
    main()
