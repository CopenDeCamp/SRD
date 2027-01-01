---
name: srdt-bit-allocation
description: >-
  End-to-end SRD-Trellis v3.2 dynamic bit-allocation, PTQ report auditing,
  incremental module-level re-quantization (128k x 4 on ExLlamaV3 + ood_select_v2),
  2-pass H128 orthogonal A8 balancing, clean 512K QAD with OOD early stopping,
  srdt_v3 export, and shelf verification. Activate when the user asks to quantize
  a model with SRD-Trellis, optimize or audit bit allocation across layers,
  rebalance a quantization plan, or rebuild a production PTQ checkpoint.
---

# SRD-Trellis v3.2 Dynamic Bit-Allocation & Production Quantization Workflow

Use this model-agnostic runbook whenever quantizing a model with `src/srdt/` (`srdt_v3` format, codec `srdt_v3.2`) or refining a per-module 3-band bit-allocation plan (`dense_i8`, `srdt5b_2d`, `srdt5b`, `srdt4b_1d20m`, `srdt4b_1d12m`, `srdt4b_1d`, `srdt4b`).

Detailed specification, process rationale, and verified Muse-Glimmer-1.5-30B results live in [docs/weight/srd_spec.md](../../../docs/weight/srd_spec.md), [docs/weight/srd_process.md](../../../docs/weight/srd_process.md), and [docs/weight/srd_benchmark.md](../../../docs/weight/srd_benchmark.md).

## Hard Format, Anti-Overfitting, Hardware & Numeric Rules

1. **Pure Orthogonal Balancing ONLY — NO Input Diagonal Scaling (`--no-whitening --balance-mode none`)**:
   - **Output side (`--sv-row-balance`)**: normalize intra-`H32` 32-row block RMS into `sv_fp16` (clip `[0.25, 4.0]`). Completely free lunch with zero activation-side penalty.
   - **Input side (`--two-pass-h128 od`)**: apply 1-Launch FP16 LDS orthogonal **2-pass `H128`** (`H128 -> transpose(B, 128) -> H128`) on `o_proj` and `down_proj` ONLY (non-RMSNorm-preceded streams with inter-block / inter-head spikes; `q/k/v/gate` and `mlp.gate/up` stay 1-pass `H128`). Zero weight distortion, 100% data-free, preserves strict **Per-Token A8** (`amax / 127.0f`, no Per-K128 group metadata).
   - **Never** use A-side mean subtraction (`mu`/`mean_bias`), `sqrt(sigma)` whitening, or MACaQ diagonal scaling on `su` (diagonal scaling shifts distortion onto 4b/5b weights — e.g. `-2 to -3 dB` on `o_proj` — and risks OOD spike amplification).
2. **SRD-Trellis v3.1/v3.2 Codec (`srdt_v3`) & Pure 4-bit+ at `4.0–4.2 bpw` (`--no-3b`)**:
   - Single shared nested 16 KiB `Tp[4096]` across `3b`/`4b`/`5b`, `2-mul24` Fast Byte-SWAR (`lane_salt ^ k_salt`), `srdt4b` 16b-Moore (`KB=1`), `srdt5b` 24b-Mealy (`KB=4` for fast sweeps, `KB=16` for production).
   - At `4.0–4.2 bpw`, use `--no-3b` (`srdt4b` through `dense_i8`), **never downgrade `self_attn.o_proj` below `srdt5b`**, **never strip `self_attn.gate_proj` from `5b` down to `4b`** (causes severe multilingual/JA degradation), and keep `1% Dense` (`srdt4b_1d`) on early residual-writing `down_proj` layers (`L00..L15`).
3. **Strict OOD Separation (6-Domain Selection vs Untouched 4-Domain Holdout)**:
   - **Selection OOD (`ood_select_v2_teachers.pt`)**: 6 balanced neutral domains (`wikitext2_val`, `mmlu_stem_val`, `gsm8k_dev`, `code_mbpp_val`, `dolly_ja_val`, `wiki_ja_native`, 4,096 tail tok/domain = 24.6k tail / 97.8k full tok) — used ONLY for rebalance selection and QAD early stopping (**Primary: Full-Vocab KLD, Secondary: Top-1 & fullPPL**).
   - **Final Holdout OOD (`ood_final_teachers.pt`)**: 4 completely disjoint test splits (`wikitext2_test`, `gsm8k_test`, `humaneval_test`, `dolly_ja_test`) — **NEVER touched during scan/rebalance/PTQ/QAD**; evaluated once after exportable weights are finalized.
   - **Clean QAD Corpus (`0% sidecar_v7`)**: use neutral multi-domain QAD teachers (`datasets/qad_512k_clean/`, e.g. EN prose + STEM + Math + Code + JA) strictly disjoint from both `ood_select_v2` and `ood_final`.
4. **4× R9700 Host Rules & Ordered FP64 (`AGENTS.md`)**:
   - Exclude integrated GPU 4: `HIP_VISIBLE_DEVICES=0,1,2,3 PYTORCH_HIP_ALLOC_CONF=max_split_size_mb:256`.
   - Use `srdt.numeric.sum64` / `sum64_rows` for all float reductions; never edit `docs/design/quant_math_reference.py`; run pytest without `-q`/`-v` (`PYTHONPATH=src python -m pytest -p no:cacheprovider`).

---

## 6-Step Model-Agnostic Production Procedure

### Step 1: Neutral Multi-Domain Full-Layer W4A8 Sensitivity Scan

Run 1-module W4A8 sensitivity scan on neutral dev teachers (`scan_neutral_dev_teachers.pt`, disjoint from `ood_final`) to measure per-module `delta_kld`, `w_sqnr_db`, and `rot_kurtosis`:

```bash
HIP_VISIBLE_DEVICES=0,1,2,3 PYTHONPATH=src python scripts/scan_srdt_allocate.py \
  --scan-model --model <MODEL_DIR> \
  --out-dir <SCAN_DIR>
```

### Step 2: Initial Pure-4b+ Dynamic Allocation Plan (`v1`)

Generate the 2-level Lagrangian plan (`src/srdt/allocator.py` with empirical `v3.1/v3.2 + sv_row_balance` rate-distortion curve) at target bitrate (e.g., `<= 4.175 bpw`, `--no-3b`), ensuring tiny `k_proj`/`v_proj` are `dense_i8`, `o_proj >= srdt5b`, and early residual `down_proj` retains `1% Dense`.

### Step 3: `128k × 4` OOD-Guided Rebalance Rounds (`KB=4` Fast Sweep)

Split `datasets/exl3_standard_512k/exl3_standard_512k.u32` into 4 blocks (`--cal-offset 0 / 128 / 256 / 384`, `--cal-seqs 128`) and run up to 4 rebalance rounds (`r0..r3`) with `--kb-5b 4 --sv-row-balance --two-pass-h128 od --no-whitening --balance-mode none --propagate-quant --skip-qad`:

```bash
HIP_VISIBLE_DEVICES=0,1,2,3 PYTORCH_HIP_ALLOC_CONF=max_split_size_mb:256 \
PYTHONPATH=src python -u scripts/quantize_muse_srdt_418.py \
  --plan-json <SCAN_DIR>/srdt_plan_no3b_v<k>.json \
  --out-dir <RUN_DIR_RK> \
  --corpus-path datasets/exl3_standard_512k/exl3_standard_512k.u32 \
  --cal-offset <OFFSET> --cal-seqs 128 --cal-batch-size 4 \
  --propagate-quant --no-whitening --balance-mode none --sv-row-balance \
  --two-pass-h128 od --kb-5b 4 --skip-qad --skip-legacy-eval \
  --eval-ood-teachers research/results/ood_eval_cache/ood_select_v2_teachers.pt
```

Audit and generate the next candidate plan via `.agents/skills/srdt-bit-allocation/scripts/audit_and_rebalance.py --no-3b`:

```bash
PYTHONPATH=src python .agents/skills/srdt-bit-allocation/scripts/audit_and_rebalance.py \
  --report <RUN_DIR_RK>/srdt_418_report.json \
  --scan <SCAN_DIR>/srdt_full_layer_scan.json \
  --plan <SCAN_DIR>/srdt_plan_no3b_v<k>.json \
  --target-bpw <TARGET_BPW> --no-3b \
  --out-plan <SCAN_DIR>/srdt_plan_no3b_v<k+1>.json
```

#### Audit & Plan Selection Rules
1. **Rescue outlier `o_proj` bottlenecks (`dense_i8`)**: `h_sqnr_db < 29.0`, or (`w_sqnr_db < 22.0` & `h_sqnr_db < 30.0`), or (`h_sqnr_db < 30.0` & `delta_kld >= 0.0025`). Keep inter-block outlier `o_proj` at `srdt5b_2d` and all other `o_proj >= srdt5b`.
2. **Protect `self_attn.gate_proj` & early `down_proj`**: do NOT strip `self_attn.gate_proj` from `5b` to `4b`, and retain `1% Dense` (`srdt4b_1d`) on early residual-writing `down_proj` layers.
3. **Selection Gate**: pick `v_best` strictly by **`ood_select_v2` 6-domain Full-Vocab KLD (primary) + Top-1 / fullPPL (secondary)**.

### Step 4: Full `512k` Production PTQ Bake (`KB=16`, `--two-pass-h128 od`)

Bake `v_best` cleanly on the full `512k` ExLlamaV3 corpus (`--cal-offset 0 --cal-seqs 512 --kb-5b 16`). If upgrading an existing `v3.1` 512k bake to `v3.2`, pass `--reuse-layers-dir <V31_DIR>/layers` to reuse all 6/8 unchanged modules per layer and selectively re-quantize only `o_proj` + `down_proj`:

```bash
HIP_VISIBLE_DEVICES=0,1,2,3 PYTORCH_HIP_ALLOC_CONF=max_split_size_mb:256 \
PYTHONPATH=src python -u scripts/quantize_muse_srdt_418.py \
  --plan-json <SCAN_DIR>/srdt_plan_no3b_v_best.json \
  --out-dir <PROD_DIR> \
  --corpus-path datasets/exl3_standard_512k/exl3_standard_512k.u32 \
  --cal-offset 0 --cal-seqs 512 --cal-batch-size 4 \
  --propagate-quant --no-whitening --balance-mode none --sv-row-balance \
  --two-pass-h128 od --kb-5b 16 --skip-qad --skip-legacy-eval \
  --eval-ood-teachers research/results/ood_eval_cache/ood_select_v2_teachers.pt
```

### Step 5: Clean 512K QAD (Gentle LR + `ood_select_v2` Early Stop)

Run Phase 3 QAD (payloads & `su` 100% frozen; only `row_scale_delta`, `sv_delta`, and `RMSNorm` trainable) on clean neutral 512K teachers (`research/results/qad_512k_clean_teachers/`, `0% sidecar_v7`). Because `v3.2` PTQ already sits very close to optimal (`KLD < 0.011`), **always use `--qad-lr-scale 0.35`** (`lr = 1.05e-4` for scales, `5.25e-5` for norms, 2-step warmup) with `--eval-every 4 --qad-early-stop`:

```bash
HIP_VISIBLE_DEVICES=0,1,2,3 PYTORCH_HIP_ALLOC_CONF=max_split_size_mb:256 \
PYTHONPATH=src python -u scripts/quantize_muse_srdt_418.py \
  --plan-json <SCAN_DIR>/srdt_plan_no3b_v_best.json \
  --out-dir <PROD_DIR> \
  --corpus-path datasets/exl3_standard_512k/exl3_standard_512k.u32 \
  --cal-seqs 512 --cal-batch-size 4 \
  --propagate-quant --no-whitening --balance-mode none --sv-row-balance \
  --two-pass-h128 od --kb-5b 16 --skip-legacy-eval \
  --teacher-shards research/results/qad_512k_clean_teachers \
  --qad-steps 16 --qad-lr-scale 0.35 --eval-every 4 --qad-early-stop \
  --eval-ood-teachers research/results/ood_eval_cache/ood_select_v2_teachers.pt
```

### Step 6: `srdt_v3` Export, `shelf` Verification & One-Shot `ood_final` Gate

1. **Export to `shelf`-ready `srdt_v3` safetensors** (folds QAD `row_scale_delta`/`sv_delta`/`RMSNorm` at zero overhead and runs bit-exact CPU decode verification):
   ```bash
   PYTHONPATH=src python -u scripts/export_srdt_v3_muse.py \
     --run-dir <PROD_DIR> \
     --out-dir models/srdt/<EXPORT_NAME>
   ```
2. **Verify & benchmark on `shelf` (`feat/srd_quant`)**:
   ```bash
   cd ~/work/shelf
   ./build/tests/test_srd_codec
   HIP_VISIBLE_DEVICES=0 ./build/tests/test_srd_linear
   HIP_VISIBLE_DEVICES=0 ./build/shelf-bench tg --model-dir <EXPORT_DIR> --device 0 --kv-cache-dtype bf16 --context 128 --tokens 64 --warmup 4
   HIP_VISIBLE_DEVICES=0 ./build/shelf-bench pp --model-dir <EXPORT_DIR> --device 0 --kv-cache-dtype bf16 --prompt-tokens 512 --runs 3 --warmup 1
   ```
3. **One-Shot Final Unbiased Holdout Gate (`ood_final_teachers.pt`)**:
   ```bash
   HIP_VISIBLE_DEVICES=0,1,2,3 PYTORCH_HIP_ALLOC_CONF=max_split_size_mb:256 \
   PYTHONPATH=src python -u scripts/eval_ood_head_to_head.py \
     --srdt-dir <PROD_DIR> \
     --ood-teachers research/results/ood_eval_cache/ood_final_teachers.pt \
     --out-json <PROD_DIR>/ood_final_head_to_head.json --skip-exl3
   ```

---

## Companion Procedure: DFlash2 Block Drafter Quantization (`~4.74 bpw` High-Acceptance Tier)

When quantizing a **DFlash2 speculative block drafter** (e.g., `Muse-Glimmer-1.5-30B-assistant`, `block_size=16`), **never** use ultra-low bitrates (`2.5–3.0 bpw`): DFlash2 drafts all 16 tokens in a single `M=16` `wmma_kcoop` pass (`<15%` of round latency), so preserving `100%` of BF16 block acceptance is worth far more than shaving 0.7 GiB off a 1.67 GiB checkpoint.

- **Standard High-Acceptance Tier Assignment (`~4.74 bpw`)**:
  - `fc` (5-tap fusion) & `{attention,mlp}_conv.kernel_projection`: `srdt5b_2d` (1-pass `H128`)
  - `self_attn.{k_proj,v_proj}`: `dense_i8`; `self_attn.q_proj`: `srdt5b` (all 3 share pure-sign `su` for 1-launch `wmma_kcoop_multi`)
  - `self_attn.o_proj`: `srdt5b_2d` + `h128_2pass`
  - `mlp.{gate_proj,up_proj}`: `srdt4b_1d50m` (shared pure-sign `su`, `dense_shards=2`); `mlp.down_proj`: `srdt4b_1d50m` + `h128_2pass`
- **One-Command 4-GPU PTQ + 46/46 CPU Bit-Exact `srdt_v3` Export**:
  ```bash
  HIP_VISIBLE_DEVICES=0,1,2,3 PYTORCH_HIP_ALLOC_CONF=max_split_size_mb:256 \
  PYTHONPATH=src python -u scripts/quantize_dflash2_srdt_v3.py \
    --draft-model <BF16_DRAFTER_DIR> \
    --target-model <BF16_TARGET_DIR> \
    --cal-seqs 128 --kb-5b 8 --mlp-tier srdt4b_1d50m \
    --work-dir <WORK_DIR> \
    --out-dir models/srdt/<EXPORT_DRAFTER_NAME>
  ```
- **Verify on `shelf` (`>= 1,024` generated tokens under `flock /tmp/r9700.lock`)**:
  ```bash
  flock /tmp/r9700.lock env HIP_VISIBLE_DEVICES=0 ~/work/shelf/build/shelf-compute \
    --model-dir models/srdt/<EXPORT_TARGET_NAME> \
    --dflash2-model-dir models/srdt/<EXPORT_DRAFTER_NAME> \
    --input-ids-file <PROMPT_PSKTOK> \
    --max-new-tokens 1024 --max-seq-len 4096 --temperature 0 --device 0
  ```
