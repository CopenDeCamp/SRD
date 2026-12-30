---
name: srdt-bit-allocation
description: >-
  End-to-end SRD-Trellis dynamic bit-allocation, PTQ report auditing, incremental
  module-level re-quantization (v1 -> v2 -> v3), and 1M-token production PTQ +
  optional lightweight 1F1B QAD workflow. Activate when the user asks to quantize
  a model with SRD-Trellis, optimize or audit bit allocation across layers,
  rebalance a quantization plan, or rebuild a production PTQ checkpoint.
---

# SRD-Trellis Dynamic Bit-Allocation & Iterative Audit Workflow

Use this runbook whenever quantizing a model with `src/srdt/` or refining a per-module 3-band bit-allocation plan (`dense_i8`, `srdt5b_2d`, `srdt4b_1d20m`, `srdt4b_1d12m`, `srdt4b_1d`, `srdt3b_2d20m`, `srdt3b_1d15m`).

Detailed design rationale and Muse-Glimmer-1.5-30B empirical logs live in [docs/weight/srd_process.md](../../../docs/weight/srd_process.md).

## Hard Hardware & Numeric Rules

1. **Always exclude integrated GPU 4 on 4×R9700 hosts**: pass `HIP_VISIBLE_DEVICES=0,1,2,3` (never let ROCm touch `cuda:4`).
2. **Always set `PYTORCH_HIP_ALLOC_CONF=max_split_size_mb:256`** and keep `12/14/14/12` layer sharding (extra VRAM headroom on GPU 0 for `embed_tokens` and GPU 3 for `lm_head`).
3. **Ordered FP64 contract (`AGENTS.md`)**: use `srdt.numeric.sum64` / `sum64_rows` for every floating-point metric or bitrate aggregation. Never use `Tensor.sum()` / `.mean()` for float reductions.
4. **Never touch `docs/design/quant_math_reference.py`**.

---

## 5-Step Procedure

### Step 1: Full-Layer W4A8 Sensitivity Scan

Measure per-module `delta_kld`, `w_sqnr_db`, and `rot_kurtosis` across every linear module in the text stack:

```bash
HIP_VISIBLE_DEVICES=0,1,2,3 PYTHONPATH=src python scripts/scan_srdt_allocate.py \
  --scan-model --model <MODEL_DIR> \
  --out-dir <SCAN_DIR>
```

Verify `<SCAN_DIR>/srdt_full_layer_scan.json` covers 100% of text linear modules (`n_modules == n_layers * mods_per_layer`).

### Step 2: Initial Dynamic Allocation Plan (`v1`)

Generate the 2-level Lagrangian plan for the target bitrate (e.g., `4.18 bpw`):

```bash
PYTHONPATH=src python scripts/scan_srdt_allocate.py \
  --scan-json <SCAN_DIR>/srdt_full_layer_scan.json \
  --target-bpw <TARGET_BPW> \
  --out-plan <SCAN_DIR>/srdt_plan_v1.json
```

**Pre-flight sanity check on `v1` before burning GPU time**:
- `v_proj` / `k_proj` (tiny KV projections) should be predominantly `dense_i8`.
- Note any `Dense 0%` `srdt3b` assignments, final-layer (`L_last`) `3b` MLPs, or high-kurtosis `o_proj` (`rot_kurtosis >= 3.5`) — Step 3 audit will verify them on real full-model activations.

### Step 3: Fast Pre-PTQ Calibration (`131,072 tokens`) + Real A8 E2E Audit

Run the initial full-layer pre-PTQ with **`131,072 tokens` (`--cal-seqs 128 --cal-batch-size 4`)** and `--skip-qad`:

```bash
HIP_VISIBLE_DEVICES=0,1,2,3 PYTORCH_HIP_ALLOC_CONF=max_split_size_mb:256 \
PYTHONPATH=src python -u scripts/quantize_muse_srdt_418.py \
  --plan-json <SCAN_DIR>/srdt_plan_v1.json \
  --out-dir <RUN_DIR_V1> \
  --cal-seqs 128 --cal-batch-size 4 --propagate-quant --skip-qad
```

**Why `131,072 tokens` (not `16,384`)**:
- `16,384 tokens` is barely equal to `mlp.down_proj`'s input dimension (`K = 15,360` / `19,968`), causing ~6 dB Hessian overfitting and distorted per-module difficulty profiles.
- `131,072 tokens` (`128 × 1,024`, 2 full stratified 64-seq blocks, `N/D ≈ 6.6–8.5×`) yields a full-rank Hessian whose per-module H-OutSQNR / difficulty profile closely tracks 512k–1M runs at ~1/8 the capture overhead.

After Step 3 completes, run the audit script to diagnose bottlenecks and safe donor pools:

```bash
PYTHONPATH=src python .agents/skills/srdt-bit-allocation/scripts/audit_and_rebalance.py \
  --report <RUN_DIR_V1>/srdt_418_report.json \
  --scan <SCAN_DIR>/srdt_full_layer_scan.json
```

#### Audit Rules (Verified on Muse-Glimmer-1.5-30B `v1 -> v2 -> v3`)

Apply these rules in priority order while keeping `actual_bpw <= target_bpw`:

1. **Rescue outlier `o_proj` bottlenecks (`dense_i8`)**:
   - Any `self_attn.o_proj` with `h_sqnr_db < 29.0`, OR `w_sqnr_db < 22.0`, OR (`h_sqnr_db < 30.0` AND top-tier `delta_kld >= 0.0025`).
   - Cost is tiny (`~0.0032 bpw` per `o_proj` on 30B) for `+15 to +22 dB` gain.
2. **Protect final-layer (`L_last`) and near-output (`L_last-3..L_last`) MLPs**:
   - Never leave `L_last` MLPs in `3b`; promote `L_last` MLP (`gate/up/down`) to at least `srdt4b_1d`.
   - Lift late `L_last-3..L_last-1` `mlp.up_proj` out of `3b` (`< 24 dB`) to `srdt4b_1d` as budget permits.
3. **Eliminate `Dense 0%` `srdt3b` and upgrade remaining `3b` to `srdt3b_2d20m`**:
   - Promote all `srdt3b` (`3.00 bpw`, `Dense 0%`) to `srdt4b_1d` (or at minimum `srdt3b_2d20m`).
   - Upgrade remaining `srdt3b_1d15m` (`1% Dense`) to Stage-1b optimal **`srdt3b_2d20m`** (`2% Dense + 20% 4b = 3.30 bpw`) to suppress long-context (`val16k`) outlier variance.
4. **Select Donors Using BOTH Local `H-OutSQNR` AND Global `delta_kld` (CRITICAL TRAP)**:
   - **Never cut donors by local `H-OutSQNR` alone!** Early layers (`L00–L05`) can show `H-OutSQNR = 45–55 dB` locally yet rank #1 in global `delta_kld` because perturbations amplify across 50 downstream layers and long-context KV states (`val16k`).
   - **Protect Top-10 global `delta_kld` modules** (never drop them below `srdt4b_1d20m` / `srdt5b_2d`).
   - **Never cut high-`delta_kld` early `self_attn.q_proj` / `gate_proj`** (`dKLD >= 0.0020` has ~25× higher KLD/bit sensitivity than late MLPs).
   - **Safe Donor Pools**:
     - Overspent `srdt5b_2d` MLPs with `H-OutSQNR >= 36 dB` AND NOT in global Top-10 `dKLD` → `srdt4b_1d20m` (`4.24`) or `srdt4b_1d12m` (`4.16`) or `srdt4b_1d` (`4.04` only if `H >= 48 dB` and not #1 `dKLD`).
     - Low-`dKLD` mid/late `srdt5b_2d` `self_attn.q_proj` / `gate_proj` (`dKLD <= 0.0015`, `H >= 37.5 dB`) → `srdt4b_1d20m` (`4.24`).

### Step 4: Incremental Diff Re-Quantization (`v2` / `v3`)

Generate the rebalanced plan (`--out-plan`) using [scripts/audit_and_rebalance.py](./scripts/audit_and_rebalance.py) (or inspect & adjust its proposed swaps):

```bash
PYTHONPATH=src python .agents/skills/srdt-bit-allocation/scripts/audit_and_rebalance.py \
  --report <RUN_DIR_V1>/srdt_418_report.json \
  --scan <SCAN_DIR>/srdt_full_layer_scan.json \
  --plan <SCAN_DIR>/srdt_plan_v1.json \
  --target-bpw <TARGET_BPW> \
  --out-plan <SCAN_DIR>/srdt_plan_v2.json
```

Re-quantize **only changed modules** by passing `--reuse-layers-dir <RUN_DIR_V1>/layers` (unchanged layers are symlinked in 0s; unchanged streams skip Gram/LDL):

```bash
HIP_VISIBLE_DEVICES=0,1,2,3 PYTORCH_HIP_ALLOC_CONF=max_split_size_mb:256 \
PYTHONPATH=src python -u scripts/quantize_muse_srdt_418.py \
  --plan-json <SCAN_DIR>/srdt_plan_v2.json \
  --out-dir <RUN_DIR_V2> \
  --reuse-layers-dir <RUN_DIR_V1>/layers \
  --cal-seqs 128 --cal-batch-size 4 --skip-qad
```

*Note*: Keep `--propagate-quant` off during fast module-level diff swaps if reusing unchanged layers from the same calibration base; validate that BOTH `test` AND `val16k` Real A8 KLD / Top-1 / PPL improve (or stay within noise on one while dropping significantly on the other) at `actual_bpw <= target_bpw`. Repeat once (`v2 -> v3`) if a second audit reveals remaining `<29 dB` `o_proj` or `1% Dense` `3b` drag on `val16k`. Stop iterating once gains saturate (< 1–2% KLD).

### Step 5: Final Production `1M`-Token PTQ (+ Optional Lightweight 1F1B QAD)

Once the allocation plan (`v_final`) is locked, rebuild all layers from scratch with **`1,048,576 tokens` (`--cal-seqs 1024 --cal-batch-size 4`) + EXL3-style quantized Real-A8 inter-layer error propagation (`--propagate-quant`)**:

```bash
HIP_VISIBLE_DEVICES=0,1,2,3 PYTORCH_HIP_ALLOC_CONF=max_split_size_mb:256 \
PYTHONPATH=src python -u scripts/quantize_muse_srdt_418.py \
  --plan-json <SCAN_DIR>/srdt_plan_v_final.json \
  --out-dir <RUN_DIR_PROD_1M> \
  --cal-seqs 1024 --cal-batch-size 4 --propagate-quant --skip-qad
```

**Verification Gate**:
- Compare `<RUN_DIR_PROD_1M>/srdt_418_report.json` against BF16 and any reference baseline (e.g., `scripts/eval_exl3_int8_4bpw.py`) on identical `eval_teachers.pt` (`test` & `val16k`, ordered FP64 `sum64`).
- If further KLD reduction is desired (zero inference overhead, payloads 100% frozen), re-run the same command **without `--skip-qad`** (`--qad-steps 64 --eval-every 16`) — it automatically loads all 52 cached quantized layers from `<RUN_DIR_PROD_1M>/layers/` in ~15 seconds and runs Phase 3 4-GPU 1F1B QAD directly.
