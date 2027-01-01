"""Dynamic per-module x 3-band Lagrangian bit allocator for SRD-Trellis.

Solves marginal-gain bit allocation (``max -dLoss / dBits``) across all linear
modules of a Transformer / MoE model given per-module sensitivity profiles
(e.g., ``delta_kld`` from a single-module sensitivity scan or Fisher-weighted
Hessian output MSE) and a target average bitrate ``target_bpw``.

All floating-point totals use ``numeric.sum64`` (AGENTS.md compliant).
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from .numeric import sum64


@dataclass(frozen=True)
class SRDTTierSpec:
    """One discrete quantization configuration assignable to a linear module."""

    name: str
    family: str           # "3b", "4b", or "dense"
    dense_frac: float
    mid_frac: float
    eff_bpw: float
    rel_err: float        # Empirical H-OutMSE multiplier relative to pure srdt4b = 1.0


# Empirical H-OutMSE multipliers anchored to real Muse-Glimmer-1.5-30B (v3.1 + sv_row_balance):
#   With H32 sv_row_balance, 1%-2% Dense rows only gain +0.06..+0.17 dB (removed from Pareto hull),
#   while 24b-Mealy srdt5b (0% Dense) gains +5.87 dB over srdt4b -> rel_err = 10^(-5.87/10) = 0.259!
#   srdt3b base  (25.06 dB) -> 3.960
#   srdt3b 3band (26.20 dB) -> 3.048
#   srdt4b base  (0.00 dB)  -> 1.000
#   srdt4b 1%D   (+0.06 dB) -> 0.986
#   srdt4b 1D+12%5b (+0.49) -> 0.893
#   srdt4b 1D+20%5b (+0.78) -> 0.835
#   srdt5b       (+5.87 dB) -> 0.259
#   srdt5b 2%D   (+6.04 dB) -> 0.249
#   dense INT8   (+16.7 dB) -> 0.021
DEFAULT_SRDT_TIERS: Tuple[SRDTTierSpec, ...] = (
    SRDTTierSpec("srdt3b",          "3b",    0.00, 0.00, 3.00, 3.960),
    SRDTTierSpec("srdt3b_1d15m",    "3b",    0.01, 0.15, 3.20, 3.236),
    SRDTTierSpec("srdt3b_2d20m",    "3b",    0.02, 0.20, 3.30, 3.048),
    SRDTTierSpec("srdt4b",          "4b",    0.00, 0.00, 4.00, 1.000),
    SRDTTierSpec("srdt4b_1d",       "4b",    0.01, 0.00, 4.04, 0.986),
    SRDTTierSpec("srdt4b_1d12m",    "4b",    0.01, 0.12, 4.16, 0.893),
    SRDTTierSpec("srdt4b_1d20m",    "4b",    0.01, 0.20, 4.24, 0.835),
    SRDTTierSpec("srdt5b",          "4b",    0.00, 1.00, 5.00, 0.259),
    SRDTTierSpec("srdt5b_2d",       "4b",    0.02, 0.98, 5.06, 0.249),
    SRDTTierSpec("dense_i8",        "dense", 1.00, 0.00, 8.00, 0.021),
)


@dataclass
class ModuleSensitivity:
    name: str
    layer: int
    module: str
    params: int
    sensitivity: float    # Positive weight proportional to dKLD at baseline 4b error (rel_err=1.0)
    layer_type: str = ""
    protected: bool = False


def _upper_convex_hull_tiers(tiers: Sequence[SRDTTierSpec]) -> List[SRDTTierSpec]:
    """Keep only Pareto-optimal convex-hull tiers (monotonically decreasing marginal gain)."""
    ordered = sorted(tiers, key=lambda t: (t.eff_bpw, t.rel_err))
    # First filter strictly decreasing rel_err
    pareto: List[SRDTTierSpec] = []
    for t in ordered:
        if not pareto or t.rel_err < pareto[-1].rel_err - 1e-12:
            if pareto and abs(t.eff_bpw - pareto[-1].eff_bpw) < 1e-12:
                pareto[-1] = t
            else:
                pareto.append(t)
    # Lower hull of (eff_bpw, rel_err) so marginal gain -(de/db) is strictly decreasing
    hull: List[SRDTTierSpec] = []
    for t in pareto:
        while len(hull) >= 2:
            a, b = hull[-2], hull[-1]
            slope_ab = (a.rel_err - b.rel_err) / max(b.eff_bpw - a.eff_bpw, 1e-12)
            slope_bc = (b.rel_err - t.rel_err) / max(t.eff_bpw - b.eff_bpw, 1e-12)
            if slope_bc >= slope_ab - 1e-12:
                hull.pop()
            else:
                break
        hull.append(t)
    return hull


def allocate_srdt_bits(
    modules: Sequence[ModuleSensitivity],
    target_bpw: float,
    *,
    tiers: Sequence[SRDTTierSpec] = DEFAULT_SRDT_TIERS,
    min_bpw_by_module: Optional[Dict[str, float]] = None,
    protect_kv_dense: bool = False,
    protected_min_bpw: float = 4.00,
    no_3b: bool = False,
) -> Dict[str, Any]:
    """Allocate per-module SRD-Trellis tiers maximizing KLD reduction under ``target_bpw``.

    Uses exact marginal-gain greedy over the convex hull of ``tiers`` (provably
    optimal at Lagrangian breakpoints). All summary sums use ``numeric.sum64``.
    """
    if not modules:
        raise ValueError("modules must be non-empty")
    cand_tiers = [t for t in tiers if t.family != "3b"] if no_3b else list(tiers)
    hull = _upper_convex_hull_tiers(cand_tiers)
    if not hull:
        raise ValueError("tiers produced an empty convex hull")

    min_map = dict(min_bpw_by_module or {})
    if no_3b and "self_attn.o_proj" not in min_map:
        min_map["self_attn.o_proj"] = 5.00
    total_params = sum(int(m.params) for m in modules)
    budget_bits = float(target_bpw) * float(total_params)

    # Initialize each module at its lowest allowed tier index
    idx_cur: List[int] = []
    for m in modules:
        req = min_map.get(m.module, 0.0)
        if m.protected:
            req = max(req, protected_min_bpw)
        if protect_kv_dense and (m.module.endswith("k_proj") or m.module.endswith("v_proj")):
            req = max(req, 8.0)
        chosen = 0
        for ti, t in enumerate(hull):
            if t.eff_bpw >= req - 1e-9:
                chosen = ti
                break
        else:
            chosen = len(hull) - 1
        idx_cur.append(chosen)

    cur_bits = sum64(torch.tensor([float(m.params) * hull[idx_cur[i]].eff_bpw for i, m in enumerate(modules)], dtype=torch.float64))

    # Marginal-gain greedy upgrades along the convex hull
    while True:
        best_i = -1
        best_gain = -1.0
        for i, m in enumerate(modules):
            ti = idx_cur[i]
            if ti + 1 >= len(hull):
                continue
            t0, t1 = hull[ti], hull[ti + 1]
            db = float(m.params) * (t1.eff_bpw - t0.eff_bpw)
            if cur_bits + db > budget_bits + 1e-6:
                continue
            dl = float(m.sensitivity) * (t0.rel_err - t1.rel_err)
            gain = dl / max(db, 1e-12)
            if gain > best_gain:
                best_gain = gain
                best_i = i
        if best_i < 0:
            break
        ti = idx_cur[best_i]
        cur_bits += float(modules[best_i].params) * (hull[ti + 1].eff_bpw - hull[ti].eff_bpw)
        idx_cur[best_i] = ti + 1

    # Summarize with exact sum64
    losses = torch.tensor(
        [float(m.sensitivity) * hull[idx_cur[i]].rel_err for i, m in enumerate(modules)],
        dtype=torch.float64,
    )
    bits_vec = torch.tensor(
        [float(m.params) * hull[idx_cur[i]].eff_bpw for i, m in enumerate(modules)],
        dtype=torch.float64,
    )
    total_loss = sum64(losses)
    total_bits = sum64(bits_vec)
    avg_bpw = total_bits / float(total_params)

    tier_param_share: Dict[str, float] = {}
    tier_counts: Dict[str, int] = {}
    assignments: Dict[str, Dict[str, Any]] = {}
    for i, m in enumerate(modules):
        t = hull[idx_cur[i]]
        tier_counts[t.name] = tier_counts.get(t.name, 0) + 1
        tier_param_share[t.name] = tier_param_share.get(t.name, 0.0) + float(m.params) / float(total_params)
        assignments[m.name] = {
            "layer": m.layer,
            "module": m.module,
            "params": m.params,
            "sensitivity": m.sensitivity,
            "tier": t.name,
            "family": t.family,
            "dense_frac": t.dense_frac,
            "mid_frac": t.mid_frac,
            "eff_bpw": t.eff_bpw,
        }

    return {
        "target_bpw": float(target_bpw),
        "actual_bpw": round(avg_bpw, 5),
        "no_3b": bool(no_3b),
        "total_params": total_params,
        "proxy_loss": round(total_loss, 6),
        "tier_counts": tier_counts,
        "tier_param_share": {k: round(v, 5) for k, v in tier_param_share.items()},
        "hull_tiers": [asdict(t) for t in hull],
        "assignments": assignments,
    }


def load_sensitivities_from_scan(
    scan_json_path: str | Path,
    *,
    module_meta_json_path: Optional[str | Path] = None,
    protected_mult: float = 1.5,
) -> List[ModuleSensitivity]:
    """Build ``ModuleSensitivity`` list from a step3-style scan JSON (plus optional pass1 meta)."""
    d = json.loads(Path(scan_json_path).read_text(encoding="utf-8"))
    ranked = d.get("per_module_ranked", [])
    scan_map: Dict[Tuple[int, str], Dict[str, Any]] = {(int(r["layer"]), str(r["module"])): r for r in ranked}
    max_dens_by_mod: Dict[str, float] = {}
    for r in ranked:
        m = str(r["module"])
        dens = float(r["delta_kld"]) / max(float(r["params"]), 1.0)
        if dens > max_dens_by_mod.get(m, 0.0):
            max_dens_by_mod[m] = dens

    out: List[ModuleSensitivity] = []
    if module_meta_json_path is not None:
        meta_doc = json.loads(Path(module_meta_json_path).read_text(encoding="utf-8"))
        meta = meta_doc.get("module_quant_meta", meta_doc)
        for full_name, v in sorted(meta.items()):
            l, m, p = int(v["layer"]), str(v["module"]), int(v["params"])
            if (l, m) in scan_map:
                r = scan_map[(l, m)]
                out.append(
                    ModuleSensitivity(
                        name=full_name,
                        layer=l,
                        module=m,
                        params=p,
                        sensitivity=max(float(r["delta_kld"]), 1e-12),
                        layer_type=str(r.get("layer_type", "")),
                        protected=False,
                    )
                )
            else:
                est = max(protected_mult * max_dens_by_mod.get(m, 1e-11) * float(p), 1e-12)
                out.append(
                    ModuleSensitivity(
                        name=full_name,
                        layer=l,
                        module=m,
                        params=p,
                        sensitivity=est,
                        layer_type="protected",
                        protected=True,
                    )
                )
    else:
        for r in ranked:
            l, m, p = int(r["layer"]), str(r["module"]), int(r["params"])
            out.append(
                ModuleSensitivity(
                    name=f"model.language_model.layers.{l}.{m}",
                    layer=l,
                    module=m,
                    params=p,
                    sensitivity=max(float(r["delta_kld"]), 1e-12),
                    layer_type=str(r.get("layer_type", "")),
                    protected=False,
                )
            )
    return out
