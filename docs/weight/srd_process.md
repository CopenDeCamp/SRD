# SRD / SRD-Trellis 重み量子化手順書（v3.2 標準：純直交 A8・動的配分・クリーン QAD）

本書は、[srd_spec.md](./srd_spec.md)（`SRD-Trellis v3.2` / `srdt_v3`）に基づく実モデル（`Muse-Glimmer-1.5-30B`・汎用 Dense / MoE モデル）の標準量子化フロー（中立 6 ドメインスキャン・`128k × 4` リバランス・`512k KB=16` 本番 PTQ・クリーン 512K QAD・`srdt_v3` エクスポート・`shelf` 実機検証・未接触 `ood_final` 最終判定）をまとめた手順書である。

定型実行用のエージェントスキルは [`.agents/skills/srdt-bit-allocation/SKILL.md`](../../.agents/skills/srdt-bit-allocation/SKILL.md) に整備済みである。

- **コア仕様書**: [srd_spec.md](./srd_spec.md)
- **計測記録**: [srd_benchmark.md](./srd_benchmark.md)
- **残作業・ロードマップ**: [srd_todo.md](./srd_todo.md)

---

## 1. 過学習防止・OOD 分離・純直交前処理規約（v3.2 標準）

### 1.1 OOD 評価の厳格な 3 分離
1. **スキャン用（`scan_neutral_dev_teachers.pt`）**：6 ドメイン中立開発セット（全層 1-module W4A8 感度スキャン専用）。
2. **選択・早期終了用（`ood_select_v2_teachers.pt`）**：偏りを排除した **6 ドメイン**（`wikitext2_val`, `mmlu_stem_val`, `gsm8k_dev`, `code_mbpp_val`, `dolly_ja_val`, `wiki_ja_native`、各 4,096 tail tok = 計 24,576 tail / 97,824 full tok）。リバランス選定・QAD 早期終了にのみ使用（**主指標：Full-Vocab KLD、補助指標：Top-1・fullPPL**）。
3. **最終判定用ホールドアウト（`ood_final_teachers.pt`）**：`wikitext2_test`, `gsm8k_test`, `humaneval_test`, `dolly_ja_test`（各 4,096 tail tok = 計 16,384 tail / 65,536 full tok）。**量子化・QAD 完了まで一切参照禁止**。最終 1 発比較専用。

### 1.2 純直交バランシング（v3.2：`--no-whitening --balance-mode none --sv-row-balance --two-pass-h128 od`）
- **A 側平均引き（`mu`/`mean_bias`）・白色化・MACaQ は全面禁止**：入力側対角スケーリングは 4b/5b 重みへ歪みを押し付け、未知 OOD でスパイク増幅リスクを生むため使用しない（`su ∈ {-1, +1}` の純符号のみ）。
- **出力側 `sv_row_balance`**：左側 `H32` 回転前に 32 行ブロック内の行 RMS 比を `sv_fp16`（`[0.25, 4.0]`）へ逃がす（副作用ゼロ）。
- **入力側 `h128_2pass`（`o_proj` + `down_proj` 限定）**：RMSNorm を直前に持たない `o_proj`（ヘッド間偏り）と `down_proj`（SwiGLU 単一スパイク）に 1-Launch FP16 LDS 2 段 `H128` 回転を適用し、W 歪みゼロ・完全データフリーのまま Per-Token A8 誤差を大幅に圧縮する（`q/k/v/gate`, `mlp.gate/up` は 1-pass `H128` 維持）。

---

## 2. 6 ステップ本番構築フロー（他モデル共通）

### Step 1：中立 6 ドメイン全層 W4A8 難易度スキャン
```bash
HIP_VISIBLE_DEVICES=0,1,2,3 PYTHONPATH=src python scripts/scan_srdt_allocate.py \
  --scan-model --model <MODEL_DIR> \
  --out-dir <SCAN_DIR>
```

### Step 2：初回動的ビット配分計画（`v1`, `--no-3b`）
`src/srdt/allocator.py`（`v3.1/v3.2 + sv_row_balance` 実測レート歪み曲線：`srdt5b: 0.259`, `srdt4b_1d: 0.986`, `min_bpw[o_proj]=5.00`）で目標 bpw（例：`<= 4.175 bpw`）の初回配分を生成する。
- 極小 `k_proj / v_proj`（全体の `0.70%`）はほぼ全層 `dense_i8`。
- `4.0〜4.2 bpw` 帯では `--no-3b` で純 4-bit+ 構成とする。

### Step 3：`128k × 4` OOD ガイド付きリバランス反復（`KB=4` 高速探索）
ExLlamaV3 同一コーパス `datasets/exl3_standard_512k/exl3_standard_512k.u32` を 4 分割（`--cal-offset 0/128/256/384`, `--cal-seqs 128`）し、`--kb-5b 4` で高速に最大 4 ラウンド監査・再配分を行う：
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
監査・再配分コマンド（[`.agents/skills/srdt-bit-allocation/scripts/audit_and_rebalance.py`](../../.agents/skills/srdt-bit-allocation/scripts/audit_and_rebalance.py)）：
```bash
PYTHONPATH=src python .agents/skills/srdt-bit-allocation/scripts/audit_and_rebalance.py \
  --report <RUN_DIR_RK>/srdt_418_report.json \
  --scan <SCAN_DIR>/srdt_full_layer_scan.json \
  --plan <SCAN_DIR>/srdt_plan_no3b_v<k>.json \
  --target-bpw 4.175 --no-3b \
  --out-plan <SCAN_DIR>/srdt_plan_no3b_v<k+1>.json
```
- **確定した配分教訓**：
  1. ブロック間外れ値を持つ異常 `o_proj`（例：`L30/L39/L26/L32/L43/L44` 等）は `dense_i8` または `srdt5b_2d` で保護し、`o_proj` は絶対に `srdt5b` 未満へ落とさない。
  2. **`self_attn.gate_proj` を `5b` から `4b` へ削らない**（日本語 OOD が顕著に悪化する）。
  3. **前半の残差書き戻し `down_proj`（`L00..L15`）は `1% Dense`（`srdt4b_1d` 以上）を維持**し、上位 1% 巨大活性チャネルを保護する。
  4. 最終採用プラン `v_best` は **`ood_select_v2` の 6 ドメイン KLD（主指標）＋ Top-1 / fullPPL（補助指標）** で決定する（`Muse-Glimmer-1.5-30B` では `no3b_v5` = `4.1749 bpw` が全 5 候補中 1 位）。

### Step 4：全 `512k` ExLlamaV3 本番 PTQ 焼き上げ（`KB=16`, `--two-pass-h128 od`）
確定プラン `v_best` を全 `512k` トークン（`--cal-seqs 512`）・`--kb-5b 16`・`--propagate-quant` で焼き上げる（既存 v3.1 `512k` 焼きから v3.2 へアップグレードする場合は `--reuse-layers-dir <V31_DIR>/layers` で `o_proj / down_proj` 以外の 6/8 モジュールをそのまま再利用可能）：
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
`Muse-Glimmer-1.5-30B` 実測では、この **純 PTQ（QAD ゼロ）の時点で `ood_select_v2` KLD `0.01080`** を達成し、`EXL3-INT8`（`0.01092`）のみならず `EXL3-W4A16`（`0.01084`）をも上回った。

### Step 5：クリーン 512K QAD（`0% sidecar_v7`・低学習率 `--qad-lr-scale 0.35`・OOD 早期終了）
ペイロードおよび `su` を 100% 凍結したまま、推論オーバーヘッド 0 の連続パラメータ（`row_scale_delta` / `sv_delta` / `RMSNorm` = テキスト全パラメータの `0.031%`）のみを、クリーン 512K 中立教師シャード（`research/results/qad_512k_clean_teachers/`）で軽量 1F1B 微調整する（所要約 28 分）：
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
- **重要ポイント**：`v3.2` PTQ は既に低 KLD 領域（`0.01080`）にあるため、デフォルト `lr=3e-4` では Step 1–4 でオーバーシュートしやすい。**`--qad-lr-scale 0.35`**（`lr=1.05e-4` / norm `5.25e-5` + 2-step ウォームアップ）＋ `--eval-every 4 --qad-early-stop` により、`0.01080 → 0.01071 (Step 4/8) → 0.01045 (Step 12, *BEST*)` と滑らかに収束し、Step 16 で過適合検知・自動ロールバックされた。

### Step 6：`srdt_v3` エクスポート・`shelf` 検証・未接触 `ood_final` 最終判定
1. **`srdt_v3` チェックポイント生成**（QAD パラメータ畳み込み＋代表 3 層 24 モジュールの 0-ULP CPU 復号検証＋Vision 分離出力）：
   ```bash
   PYTHONPATH=src python -u scripts/export_srdt_v3_muse.py \
     --run-dir research/results/MuseGlimmer-1.5-SRDT-v3.2-4.175bpw \
     --out-dir models/srdt/Muse-Glimmer-1.5-30B-SRDT-v3.2-4.175bpw
   ```
2. **`shelf`（`feat/srd_quant`）テスト＆R9700 実機ベンチ**：
   ```bash
   cd ~/work/shelf
   ./build/tests/test_srd_codec
   HIP_VISIBLE_DEVICES=0 ./build/tests/test_srd_linear
   HIP_VISIBLE_DEVICES=0 ./build/shelf-bench tg --model-dir /home/zen/work/SRD/models/srdt/Muse-Glimmer-1.5-30B-SRDT-v3.2-4.175bpw --device 0 --kv-cache-dtype bf16 --context 128 --tokens 64 --warmup 4
   HIP_VISIBLE_DEVICES=0 ./build/shelf-bench pp --model-dir /home/zen/work/SRD/models/srdt/Muse-Glimmer-1.5-30B-SRDT-v3.2-4.175bpw --device 0 --kv-cache-dtype bf16 --prompt-tokens 512 --runs 3 --warmup 1
   ```
3. **未接触ホールドアウト `ood_final` 一発検証**：
   ```bash
   HIP_VISIBLE_DEVICES=0,1,2,3 PYTORCH_HIP_ALLOC_CONF=max_split_size_mb:256 \
   PYTHONPATH=src python -u scripts/eval_ood_head_to_head.py \
     --srdt-dir research/results/MuseGlimmer-1.5-SRDT-v3.2-4.175bpw \
     --ood-teachers research/results/ood_eval_cache/ood_final_teachers.pt \
     --out-json research/results/MuseGlimmer-1.5-SRDT-v3.2-4.175bpw/ood_final_head_to_head.json --skip-exl3
   ```

---

## 3. 3-Band N-banding と TP 分割規約（Plan A / Row-Parallel）

- **Column-Parallel（`q / k / v / gate / up`）**：`dense_shards = TP`（Muse-30B `mlp.gate_proj / up_proj` は `dense_shards = 2`）でシャード独立ソートし、エクスポート時に `compute_srdt_v3_band_perm` で 32 行 `H32` ブロック単位のまま `[den | mid | base]` 連続配置へ並べ替える（`H32` と 0-ULP 可換）。
- **Row-Parallel（`o_proj / down_proj`）**：`Wave32 32×32` タイルは K 軸 32 列ごとに独立するため、1-pass `H128` 時は任意 `K_shard % 128 == 0`（または `64`）で 1:1 分割可能。`h128_2pass` は現行 `TP=1` 全 `K` 混合が既定（70B+ `TP=2` 時は `K_shard` 内閉包モードで運用）。

---

## 4. DFlash2 Block Drafter の `SRDT-v3.2` 量子化手順（`~4.74 bpw` 高受理構成）

DFlash2 Drafter（例：`Muse-Glimmer-1.5-30B-assistant`、5 層・2.77B）は `block_size = 16` トークンを **単一 `M=16` パス（1-Step `wmma_kcoop`）** で一括ドラフトするため、1 ラウンド時間に占める Drafter 比率は約 10〜15% に過ぎず、一方で受理長 $\tau$ のわずかな低下は `40 ms/round` の 30B Target Verify 回数を直撃する。したがって **`2.5 bpw` 等の極低ビット化は厳禁** であり、BF16 受理率を 100% 維持する **`~4.74 bpw` 純直交 `SRDT-v3.2` 構成** を標準とする：

- **標準ティア配分**：`fc` (`K=33,280`) および `{attention,mlp}_conv.kernel_projection` = `srdt5b_2d`、`k_proj / v_proj` = `dense_i8`、`q_proj` = `srdt5b`、`o_proj` = `srdt5b_2d + h128_2pass`、`mlp.{gate,up,down}_proj` = `srdt4b_1d50m`（`down_proj` のみ `+ h128_2pass`）。
- **融合用純符号 `su` 共有**：各層の `{q_proj, k_proj, v_proj}` および `{mlp.gate_proj, mlp.up_proj}` で `su_tag` を共有し、`shelf` `DFlash2Executor` の `wmma_kcoop_multi` 1 起動融合を有効化する。
- **ワンコマンド量子化・46/46 CPU 0-ULP 検証エクスポート**（[`scripts/quantize_dflash2_srdt_v3.py`](../../scripts/quantize_dflash2_srdt_v3.py)）：
  ```bash
  HIP_VISIBLE_DEVICES=0,1,2,3 PYTORCH_HIP_ALLOC_CONF=max_split_size_mb:256 \
  PYTHONPATH=src python -u scripts/quantize_dflash2_srdt_v3.py \
    --draft-model models/meta-models/Muse-Glimmer-1.5-30B-assistant \
    --target-model models/meta-models/Muse-Glimmer-1.5-30B \
    --cal-seqs 128 --kb-5b 8 --mlp-tier srdt4b_1d50m \
    --work-dir research/results/MuseGlimmer-1.5-assistant-SRDT-v3.2 \
    --out-dir models/srdt/Muse-Glimmer-1.5-30B-assistant-SRDT-v3.2-4.74bpw
  ```
