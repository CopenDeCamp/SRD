---
name: srdt-bit-allocation
description: >-
  End-to-end SRD-Trellis dynamic bit-allocation, PTQ report auditing, incremental
  module-level re-quantization (4 rounds on ExLlamaV3 128k x 4), and 1M-token
  sidecar_v7 + Japanese QA QAD with 128k OOD early stopping. Activate when the
  user asks to quantize a model with SRD-Trellis, optimize or audit bit allocation
  across layers, rebalance a quantization plan, or rebuild a production PTQ checkpoint.
---

# SRD-Trellis Dynamic Bit-Allocation & Anti-Overfitting Audit Workflow (v2)

Use this runbook whenever quantizing a model with `src/srdt/` or refining a per-module 3-band bit-allocation plan (`dense_i8`, `srdt5b_2d`, `srdt4b_1d20m`, `srdt4b_1d12m`, `srdt4b_1d`, `srdt4b`).

Detailed design rationale and Muse-Glimmer-1.5-30B empirical logs live in [docs/weight/srd_process.md](../../../docs/weight/srd_process.md).

## Hard Format, Anti-Overfitting, Hardware & Numeric Rules

1. **NO A-side activation mean subtraction (`mu` / `mean_bias`) or `√σ` whitening (`d_eff`)**: always pass `--no-whitening`. A-side whitening overfits to the calibration activation distribution and degrades neutral OOD KLD; use pure sign rotation `su ∈ {-1, +1}` + `H128/H32` + `E[X^T X]` Hessian.
2. **Pure 4-bit+ vs 4-bit+ (`--no-3b`) at `4.18 bpw`**: do not mix `SRDT-3b` layers when targeting `4.0–4.2 bpw`; use `srdt4b`+ (`srdt4b`, `srdt4b_1d`, `srdt4b_1d12m`, `srdt4b_1d20m`, `srdt5b_2d`, `dense_i8`) and **never downgrade `self_attn.o_proj` below `srdt5b_2d`**.
3. **Strict OOD Separation**:
   - **Selection OOD (`ood_select_teachers.pt`)**: `wikitext2_val`, `gsm8k_dev`, `mbpp_val`, `dolly_ja_val` — used ONLY for Step 3 rebalance selection and Step 5 QAD early stopping (**Primary metric: Full-Vocab KLD, Secondary metric: Top-1**).
   - **Final Holdout OOD (`ood_final_teachers.pt`)**: `wikitext2_test`, `gsm8k_test`, `humaneval_test`, `dolly_ja_test` — **NEVER touched during PTQ/rebalance/QAD**; evaluated once after quantization is 100% finalized.
4. **Always exclude integrated GPU 4 on 4×R9700 hosts**: pass `HIP_VISIBLE_DEVICES=0,1,2,3` and `PYTORCH_HIP_ALLOC_CONF=max_split_size_mb:256` with `12/14/14/12` layer sharding.
5. **Ordered FP64 contract (`AGENTS.md`)**: use `srdt.numeric.sum64` / `sum64_rows` for every floating-point metric or bitrate aggregation. Never touch `docs/design/quant_math_reference.py`.

---

## 5-Step Procedure (v2 Anti-Overfitting Spec)

### Step 1: Full-Layer W4A8 Sensitivity Scan

Measure per-module `delta_kld`, `w_sqnr_db`, and `rot_kurtosis` across every linear module in the text stack:

```bash
HIP_VISIBLE_DEVICES=0,1,2,3 PYTHONPATH=src python scripts/scan_srdt_allocate.py \
  --scan-model --model <MODEL_DIR> \
  --out-dir <SCAN_DIR>
```

### Step 2: Initial Pure-4b+ Dynamic Allocation Plan (`v1`)

Generate the 2-level Lagrangian plan for the target bitrate (e.g., `4.18 bpw`) with `0` `3b` layers (`no_3b=True`, `no_whitening=True`), ensuring `v_proj / k_proj` are predominantly `dense_i8`, `o_proj >= srdt5b_2d`, and all MLPs are `srdt4b` or higher.

### Step 3: ExLlamaV3-Matched `128k × 4` Split PTQ & 4-Round OOD-Guided Rebalance

Match ExLlamaV3's exact `512k`-token calibration corpus (`datasets/exl3_standard_512k/exl3_standard_512k.u32`) to eliminate corpus bias, split into **4 blocks of `128k` tokens (`--cal-offset 0 / 128 / 256 / 384`, `--cal-seqs 128`)**, and run **4 rebalance rounds (`r0 → r1 → r2 → r3 → r4`)**:

```bash
# Example Round k on Block k (offset = (k % 4) * 128, 128k tokens)
HIP_VISIBLE_DEVICES=0,1,2,3 PYTORCH_HIP_ALLOC_CONF=max_split_size_mb:256 \
PYTHONPATH=src python -u scripts/quantize_muse_srdt_418.py \
  --plan-json <SCAN_DIR>/srdt_plan_no3b_v<k>.json \
  --out-dir <RUN_DIR_RK> \
  --corpus-path datasets/exl3_standard_512k/exl3_standard_512k.u32 \
  --cal-offset <OFFSET> --cal-seqs 128 --cal-batch-size 4 \
  --propagate-quant --no-whitening --skip-qad --skip-legacy-eval \
  --eval-ood-teachers research/results/ood_eval_cache/ood_select_teachers.pt
```

After **every round**, audit and rebalance using `--no-3b`:

```bash
PYTHONPATH=src python .agents/skills/srdt-bit-allocation/scripts/audit_and_rebalance.py \
  --report <RUN_DIR_RK>/srdt_418_report.json \
  --scan <SCAN_DIR>/srdt_full_layer_scan.json \
  --plan <SCAN_DIR>/srdt_plan_no3b_v<k>.json \
  --target-bpw <TARGET_BPW> --no-3b \
  --out-plan <SCAN_DIR>/srdt_plan_no3b_v<k+1>.json
```

#### Audit & Selection Rules
1. **Rescue outlier `o_proj` bottlenecks (`dense_i8`)**: `h_sqnr_db < 29.0`, or `w_sqnr_db < 22.0`, or (`h_sqnr_db < 30.0` & `delta_kld >= 0.0025`). **Never downgrade `o_proj` below `srdt5b_2d`**.
2. **Promote weak `Dense-0%` `srdt4b` MLPs** (especially `L_last` or `H < 29.0 dB`) → `srdt4b_1d` / `srdt4b_1d20m`.
3. **Protect Global Top-10 `delta_kld` modules**; fund upgrades from safe `rank > 10` overspent `5b` MLPs, low-`dKLD` `5b` `q/gate`, or safe high-`H` (`>= 33 dB`, `rank > 80`) `4b_1d → srdt4b` MLPs.
4. **Selection Gate**: select the best plan `v_best` across all rounds strictly by **`ood_select` Full-Vocab KLD (primary) + Top-1 (secondary)** (never touch `ood_final`).

### Step 4: Full `512k` ExLlamaV3 Production PTQ Bake (`v_best`)

Bake `v_best` cleanly from scratch on the **full `512k`-token ExLlamaV3 corpus** (`--cal-offset 0 --cal-seqs 512 --propagate-quant --no-whitening`) so PTQ calibration matches `EXL3-INT8-4bpw` 1:1:

```bash
HIP_VISIBLE_DEVICES=0,1,2,3 PYTORCH_HIP_ALLOC_CONF=max_split_size_mb:256 \
PYTHONPATH=src python -u scripts/quantize_muse_srdt_418.py \
  --plan-json <SCAN_DIR>/srdt_plan_no3b_v_best.json \
  --out-dir <PROD_DIR> \
  --corpus-path datasets/exl3_standard_512k/exl3_standard_512k.u32 \
  --cal-offset 0 --cal-seqs 512 --cal-batch-size 4 \
  --propagate-quant --no-whitening --skip-qad --skip-legacy-eval \
  --eval-ood-teachers research/results/ood_eval_cache/ood_select_teachers.pt
```

### Step 5: `1M`-Token `sidecar_v7 + ja-QA` QAD with `128k` OOD Early Stopping & Final Holdout Eval

Run Phase 3 QAD (payloads 100% frozen; only `row_scale_delta`, `sv_delta`, and `RMSNorm` trainable — NO `su_delta` or `mean_bias`) on **1M tokens (`1,048,576 tok`)** of `sidecar_v7 + Japanese QA` ONLY (`research/results/qad_1m_sidecar_jaqa_teachers/`), checking `ood_select` every **`128k` tokens (`--eval-every 4`)** with **`--qad-early-stop`**:

```bash
HIP_VISIBLE_DEVICES=0,1,2,3 PYTORCH_HIP_ALLOC_CONF=max_split_size_mb:256 \
PYTHONPATH=src python -u scripts/quantize_muse_srdt_418.py \
  --plan-json <SCAN_DIR>/srdt_plan_no3b_v_best.json \
  --out-dir <PROD_DIR> \
  --propagate-quant --no-whitening --skip-legacy-eval \
  --teacher-shards research/results/qad_1m_sidecar_jaqa_teachers \
  --qad-steps 32 --eval-every 4 --qad-early-stop \
  --eval-ood-teachers research/results/ood_eval_cache/ood_select_teachers.pt
```

- If `ood_select` KLD begins worsening (overfitting), QAD **immediately stops** and retains the best checkpoint (including Step 0 pure PTQ if QAD never improves `ood_select`).
- **Final Unbiased Gate**: only after quantization is 100% complete, evaluate the final model vs `EXL3-INT8-4bpw` on the untouched **`ood_final_teachers.pt`** holdout set.
