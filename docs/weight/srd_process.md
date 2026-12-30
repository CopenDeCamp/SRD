# SRD / SRD-Trellis 重み量子化手順書（A8 統一・動的ビット配分・3-Band 構築フロー）

本書は、[srd_spec.md](./srd_spec.md)（`src/srdt/`）に基づく実モデル（`Muse-Glimmer-1.5-30B`・125B MoE 等）の **`SRD-Trellis`（`srdt3b / srdt4b / srdt5b-A` + `Dense INT8`、A8 統一 W3A8/W4A8/W5A8）** 量子化手順（マルチドメインキャリブレーション・全層難易度スキャン・2 階層ラグランジュ動的ビット配分・3-Band N-banding / TP 分割・任意軽量 QAD）をまとめた手順書である。

- **コア仕様書**: [srd_spec.md](./srd_spec.md)
- **計測記録**: [srd_benchmark.md](./srd_benchmark.md)
- **残作業・ロードマップ**: [srd_todo.md](./srd_todo.md)

---

## 1. 対象モデル構成・マルチドメインキャリブレーション・前処理手順

### 1.1 対象モデル構成例（`Muse-Glimmer-1.5-30B`）と非量子化分離
- **アーキテクチャ**：`MuseGlimmerForConditionalGeneration`（テキスト部 52 層 Dense Transformer：`sliding_attention` × 39 + `full_attention` × 13 の 3:1 構成、`sliding_window = 2048` ＋ Vision エンコーダ 50 層）。
- **テキスト部次元（TP=1 / TP=2 ともに `(had_k=128, had_n=32)` 厳密割り切り可能）**：
  - `hidden_size = 6656`（`= 52 × 128`、TP=2 時 `3328 = 26 × 128`）
  - `intermediate_size = 19968`（`= 156 × 128`、TP=2 時 `9984 = 78 × 128`）
  - `q_proj` / `self_attn.gate_proj`: `6656 → 4096`（32 heads × `head_dim=128`）、`k_proj / v_proj`: `6656 → 256`（2 KV heads × 128、TP=2 時 `128 = 4 × 32`、全 52 層合計で Text 全体の **わずか `0.70%` / 177M**）、`o_proj`: `4096 → 6656`
  - `tie_word_embeddings = false`、`vocab_size = 202048`、`final_logit_softcapping = 20.0`
- **非量子化・分離対象**：`embed_tokens`、`lm_head`、および VLM の Vision 部（50 層・`vision.safetensors` へ分離出力）は非量子化で保持し、テキスト部 52 層 × 8 線形射影 = 416 Linear（25.164B params）を量子化対象とする。

### 1.2 マルチドメインキャリブレーション規約（v2・過学習防止・OOD 分離仕様）
旧 Pass 1（`16K tok`）では `down_proj` のランク不足（`+6 dB` 過学習）が生じ、さらに旧 `sidecar_v7` 1M PTQ＋A 側白色化構成では `sidecar_v7` 隣接評価（`val16k`）に過適合して中立 OOD 4 領域で `EXL3-INT8-4bpw` に逆転された。v2 標準フローでは以下を厳守する：

- **OOD 評価の完全分離**：
  - **選択用 OOD（`ood_select_teachers.pt`）**：`wikitext2_val / gsm8k_dev / mbpp_val / dolly_ja_val`（Step 3 リバランス選択・Step 5 QAD 早期終了専用。**主指標：Full-Vocab KLD、補助指標：Top-1**）。
  - **最終評価用 OOD（`ood_final_teachers.pt`）**：`wikitext2_test / gsm8k_test / humaneval_test / dolly_ja_test`（**量子化完了まで一切参照禁止**。最終比較専用）。
- **Step 3（PTQ キャリブレーション＝ExLlamaV3 同一 `512k` コーパス・`128k × 4` 分割＆4 回リバランス）**：
  - [`datasets/exl3_standard_512k/exl3_standard_512k.u32`](../../datasets/exl3_standard_512k/manifest.json)（ExLlamaV3 `standard_cal_data` と完全同一の `512 × 1024 = 524,288 tok`）を使用し、コーパス差によるバイアスを完全排除する。
  - `128k × 4` ブロック（`--cal-offset 0 / 128 / 256 / 384`, `--cal-seqs 128`）に分割して **4 回リバランス** を実施し、各回で **`ood_select`（KLD 主指標＋Top-1 補助）** を測定して最良プラン `v_best` を選択する。
  - 確定した `v_best` を **全 `512k` ExLlamaV3 コーパス（`--cal-offset 0 --cal-seqs 512 --propagate-quant --no-whitening`）** で焼き上げる。
- **Step 5（1M トークン QAD＝`sidecar_v7 + 日本語 QA` 専用＆`128k` OOD 早期終了）**：
  - [`datasets/qad_1m_sidecar_jaqa/qad_1m.u32`](../../datasets/qad_1m_sidecar_jaqa/manifest.json)（ExLlamaV3 と別系統の `sidecar_v7` 50% ＋ 日本語 QA `ja-magpie` 50% のみ、`1,048,576 tok`）で軽量 1F1B QAD を実行する。
  - **`128k` トークン毎（`--eval-every 4`）** に **`ood_select`（KLD 主指標＋Top-1 補助）** を監視し、**過適合が始まった時点で即座に QAD を中断（`--qad-early-stop`）** し、最良チェックポイント（PTQ Step 0 含む）で量子化完了とする。

### 1.3 活性化統計取得・共通前処理（v2：A 側平均引き・白色化の廃止）・ブロック LDLQ 手順
順序固定 FP64（`sum64` / `sum64_rows`）規約のもとで各ストリームの 2 次モーメント $H_I = \mathbb{E}[X^\top X]$ を集計する。**v2 フォーマット仕様では、キャリブレーション分布へ過適合しやすい A 側統計依存の前処理（平均引き $\mu / \mathrm{mean\_bias}$ および $\sqrt{\sigma}$ 白色化 $D$）を全面廃止（`--no-whitening`）** し、**全ティア（`Dense INT8 / srdt5b-A / srdt4b`）共通** で以下のみを適用する：

1. **純粋符号回転のみ（`mu = 0`, `mean_bias = 0`, `d_eff = 1`）**：`su[k] ∈ {-1, +1}`（決定論的符号ベクトル）、重み前処理なし（$W_{\mathrm{pre}} = W$）、入力側スケーリング・バイアス補正ゼロ。
2. **両側ブロック Hadamard 回転 `(had_k = 128, had_n = 32)`**：`K_shard = 320` 等の TP 分割時は `had_k = 64` へフォールバック。
3. **A8 活性量子化ポリシー**：FWHT128 通過後は純粋 `amax / 127.0f` を既定とする（$\alpha^* \approx 4.4\sigma > \text{amax}\approx 3.0\sigma$ のため RMS クリッピングは不要）。
4. **純 4-bit+ プリセット（`4.18 bpw` 帯での `SRDT-3b` 廃止）**：`4.0〜4.2 bpw` 帯では `SRDT-3b` 層を 0 にし、`srdt4b / srdt4b_1d / srdt4b_1d12m / srdt4b_1d20m / srdt5b_2d / dense_i8` のみの純 4-bit+ 対決構成とする（`self_attn.o_proj` は常に `srdt5b_2d` 以上を維持）。
5. **ブロック LDLQ（`N` 方向 Wave32 `32×32` タイル＋32 列 Block-LDLQ）**：
   - 回転済み入力 Hessian $H_{\mathrm{rot}}$ の 32 列ブロック LDL 分解を行い（同一入力ストリーム間でキャッシュ共有）、逆順 32 列ブロック単位で誤差伝播しつつ各 `32×32` タイルを `N`（出力行）方向に `v = 16` トレリス量子化する。
   - ※低ビット Mode A で K 方向タイルを使う場合のみ `16×16` タイル（`T = 256`）＋16 列 LDLQ＋`b_seed = 5` を用いる。

---

## 2. 全層 `W4A8` 難易度スキャン＆2 階層ラグランジュ動的ビット配分手順

層・モジュール間には **最大 265 倍（`v_proj` vs 後半 `gate/up` は約 400 倍）** の感度密度差（`dKLD / 100M params`）が存在するため、固定的な先入観ルールではなく **全層実測スキャン＋動的最適配分** を標準手順とする。

### 2.1 全層スキャンと配分生成コマンド
```bash
# 1. 全 52 層・全 416 モジュール W4A8 難易度スキャン（前方 hidden-state キャッシュ、約 17 分）
HIP_VISIBLE_DEVICES=0,1,2,3 PYTHONPATH=src python scripts/scan_srdt_allocate.py \
  --scan-model --model models/meta-models/Muse-Glimmer-1.5-30B \
  --out-dir research/results/srdt_muse_30b_scan

# 2. 目標平均 bpw（例: 3.95 / 4.00 / 4.18 bpw）に対する 2 階層ラグランジュ最適配分計画を生成
PYTHONPATH=src python scripts/scan_srdt_allocate.py \
  --scan-json research/results/srdt_muse_30b_scan/srdt_full_layer_scan.json \
  --target-bpw 4.18 --out-plan research/results/srdt_muse_30b_scan/srdt_plan_4.18bpw.json
```

### 2.2 全 52 層スキャンで確定した配分原則（`Muse-Glimmer-1.5-30B` 実測）
1. **1-module スキャンでは前半 `L00–L11` が最難関・末尾 `L50–L51` は低感度だが、全層同時 PTQ では末尾近傍の `3b` 集中を必ず監査救済する**：
   - 単一モジュール `dKLD` は前半 `L00–L11` が **`0.0247〜0.0295`**（最難関 `L08 = 0.02950`）で、`L51 = 0.00336`・`L50 = 0.00376` と単調減衰する。しかし全層同時 PTQ では `lm_head` 直前の `L51` MLP が丸ごと `3b` に落ちたり、`Dense 0%` の素 `srdt3b` が連続すると Top-1 / KLD が顕著に悪化するため、Step 3 の監査ルールで `L_last` MLP と `Dense 0%` `3b` を必ず引き上げる。
2. **回転後外れ値ワースト Top-10 は 10/10 すべて `self_attn.o_proj`**：
   - `L43 (22.69 dB) / L44 (23.61 dB) / L37 (25.45 dB) / L38 / L46 / L34 / L35 / L19` 等の `o_proj` は `2% Dense` の `srdt5b_2d` でも外れ値行を取りこぼす。パラメータ数が `27.3M`（全体の `0.11%`）と軽いため、実測 `H < 29 dB` または `W < 22 dB` の `o_proj` は迷わず `dense_i8` へ昇格させる（1 層 `+0.0032 bpw` で `+15〜+22 dB` 改善）。
3. **極小 `v_proj / k_proj`（全体 `0.70%`）のほぼ全層 `Dense INT8` 化**：
   - `v_proj`（52/52 層）と `k_proj`（48/52 層）を `Dense INT8 (8.0 bpw)` にしても全体増分は `+0.028 bpw` に留まり、投資効率が圧倒的。

### 2.3 実測 PTQ 監査→モジュール単位差分リクオンタイズ反復プロトコル（v1 → v2 → v3）
初回ラグランジュ配分（v1）だけでは「A8 活性化ノイズ床の飽和」「高尖度 `o_proj` の 5b 崩れ」「出力直前 3b 連続壁」を取り切れないため、エージェント用 Skill（[`.agents/skills/srdt-bit-allocation/SKILL.md`](../../.agents/skills/srdt-bit-allocation/SKILL.md)＋[`audit_and_rebalance.py`](../../.agents/skills/srdt-bit-allocation/scripts/audit_and_rebalance.py)）により以下を標準ループとする：

1. **高速プレ PTQ（`131,072 tok`）＋ 実 A8 フル語彙 E2E 評価**：`scripts/quantize_muse_srdt_418.py --cal-seqs 128 --propagate-quant --skip-qad` で v1 レポートを取得。
2. **監査・再配分（4 原則）**：
   - **① ワースト `o_proj` 救済**：`H < 29.0 dB` / `W < 22.0 dB` / （`H < 30.0 dB` かつ高 `dKLD`）の `o_proj` を `dense_i8` 昇格。
   - **② 最終層 MLP・`Dense 0%` `3b` 全廃・残存 `3b` の `2% Dense` 化**：`L_last` MLP と `srdt3b`（`Dense 0%`）を `srdt4b_1d` へ昇格。末尾近傍の `up_proj` も `4b_1d` へ戻し、残存 `3b` はすべて Stage 1b 最適の **`srdt3b_2d20m`**（`2% Dense + 20% 4b = 3.30 bpw`）へ引き上げる（`val16k` 長文 KLD の揺れを抑制）。
   - **③ ドナー選別は「ローカル `H-OutSQNR` × グローバル `dKLD`」の 2 軸必須**：ローカル `H` が `48〜55 dB` と高くても、`L01.mlp.down_proj`（全層 `dKLD` 1 位）のような前半最上位層や高感度前半 `q_proj`（`dKLD ≥ 0.0020`）を削ると 50 層伝播＋長文 KV 文脈（`val16k`）が悪化する。**グローバル Top-10 `dKLD` は保護**し、`rank > 10` の過剰 `5b` MLP や低感度 `q/gate`（`dKLD ≤ 0.0015`, `H ≥ 37.5 dB`）からビットを捻出する。
3. **モジュール単位の差分リクオンタイズ反復ループ（2〜3 回：`v1 → v2 → v3 [→ v4]`）**：Step 3 と同一条件（`--cal-seqs 128 --cal-batch-size 4 --propagate-quant`）のまま `--reuse-layers-dir` で変更モジュールだけを ~20 分で焼き直し（未変更層はシンボリックリンク＋約 4 秒/層で量子化済み出力を伝播）、同 bpw で `test` / `val16k` 実 A8 E2E を比較する。監査 6 項目が 0 件、または `test` / `val16k` の KLD 改善が `< 1〜2%` で飽和した時点で最終プランを確定し、Step 5（1M 本番 PTQ）へ進む。
4. **実測実績（`Muse-Glimmer-1.5-30B`・16k プレ PTQ 段階での改善幅）**：
   - **v1 (`4.1793 bpw`)**: `test KLD 0.04722 (Top1 93.93%)` / `val16k KLD 0.02834 (Top1 93.58%, PPL 7.038)`
   - **v2 (`4.1771 bpw`)**: `test KLD 0.04110 (-13.0%, Top1 94.42%)` / `val16k KLD 0.02879 (Top1 94.04%, PPL 7.020)`
   - **v3 (`4.1771 bpw`)**: **`test KLD 0.03966 (-16.0%, Top1 94.42%, Top5 99.79%)` / `val16k KLD 0.02527 (-10.8% vs v1 / -12.2% vs v2, Top1 94.29%, PPL 7.004)`**
   - 同条件の `EXL3-INT8-4bpw`（`4.1761 bpw`, 512k tok 逐次伝播 PTQ）は Real A8 で `test 0.03404 (Top1 94.97%)` / `val16k 0.02611 (Top1 95.04%)`。v3 は 16k プレ PTQ 段階ですでに `val16k KLD` を逆転しており、Step 5 の **1M トークン＋逐次伝播 PTQ** で `test` / Top-1 も含めた完全逆転を狙う。

---

## 3. 3-Band N-banding および TP シャード対応（Plan A / Row-Parallel）手順

### 3.1 3-Band N-banding 運用方針
出力行感度 $\mathrm{diag}(H_O)$ の上位行を以下の 3 帯域へ連続配置する（`had_n = 32` アライメント、`Col-parallel` 時は `32 × TP` アライメント）：

1. **Band 0（Dense INT8 保護帯・上位 `1〜2%`）**：
   - 実測により、`L00.down_proj`（Top 1% にエネルギー `89.1%` 集中）・`L03.o_proj`（`71.9%` 集中）の巨大スパイクも **先頭 `1% Dense` でほぼ全量捕獲** でき、2% 目以降の `Dense` 増量は限界効率が `< 1.0 dB/bpw` へ急落する（旧 `15% Dense` 保護枠は過剰保護として廃止）。
   - ボトルネック層のみ最大 `2%`（極端な例外的層で最大 `4%`）、極小 `k_proj / v_proj` は `100% Dense INT8` を推奨。
2. **Band 1（中位 `+1 bpw` トレリス帯・次点 `15〜24%`）**：
   - **4b 帯主力（`v2-4.24b-3band`）**：**`1% Dense + 20% srdt5b-A + 79% srdt4b`（`4.239 bpw`）**。`srdt4b` と同一の 16 KiB `Tp[4096]`（`s=0.0320, sp=0.96`）を完全共有し、追加 LDS `0 B`。高精度層は **`2% Dense + 24% srdt5b-A + 74% srdt4b`（`4.317 bpw`）**。
   - **3b 帯主力（`v2-3.3b-3band`）**：**`2% Dense + 20% srdt4b + 78% srdt3b`（`3.297 bpw`）**、タイト容量枠は **`1% Dense + 15% srdt4b + 84% srdt3b`（`3.198 bpw`）**。
   - **2b 帯（125B MoE 向け）**：`v2-2.6b-3band`（`1% INT8 + 15–20% srdt3b + 80% Mode A`）または `v2-2.0b-3band`。
3. **Band 2（ベーストレリス帯・残余 `74〜84%`）**：`srdt4b` / `srdt3b` / Mode A。

### 3.2 Column-Parallel 層の TP シャード対応（Plan A / `dense_shards = TP`）
Column-parallel 層（`q / k / v / gate / up`）で TP 分割時に `Dense INT8` 行や中位帯が rank 0 へ偏るのを防ぐため、**Plan A** を適用する：
1. 出力行を `S = TP`（TP=2 なら `2`）シャードへ事前分割し、各シャード内で独立に `had_n` 倍数の 3-Band（`Dense / 中位 / ベース`）を構成する。
2. `hadamard_rms_scale = False` とし、入力側 `su_whitened`（および $\mu, \sigma$）を全シャード間で完全一致させる。
3. 同一入力を共有する層・シャード間で `H_I` の 32 列ブロック LDL キャッシュを再利用する。

### 3.3 Row-Parallel 層の TP シャード対応（$K$ 分割：`o_proj`, `down_proj` 等）
1. `k_local = K // TP` を割り切る最大 `had_k`（`128` または `64`、例：`K=640, TP=2 → k_local=320 → had_k=64`）を選択する。
2. Wave32 `32×32` タイル（`N` 方向トレリス）は `K` 方向 32 列ごとに独立するため、任意 `k_local % 32 == 0` でトレリス分断ゼロ。
3. 出力側 `had_n`・`sv`・`inv_row_perm`・`mean_bias` は AllReduce 後に 1 回だけ適用する（数学的に厳密一致）。

---

## 4. 本番フル量子化＆任意 Phase 4（軽量ポスト量子化 QAD）

### 4.1 4-GPU 本番量子化実行（Stage 4 / Step 5）
- 確定した動的配分計画（例：`srdt_plan_4.18bpw_v3.json`）に従い、4×R9700 並列で全 416 モジュールを **`1,048,576 tok`＋`--propagate-quant`** で最終焼き上げする（各層 `layers/layer_XX.pt` へアトミック保存・自動レジューム対応、1 層約 `175s` → 30B フル 1M 本番 PTQ 約 **2.5 時間**）。
- 量子化後、既存の `eval_teachers.pt`（`test.jsonl` / `val_16k`, `mmap=True`）および Full-Vocab KLD / Top-1 / Top-5 / PPL（順序固定 FP64 `sum64`）で BF16・`EXL3-INT8-4bpw`（`scripts/eval_exl3_int8_4bpw.py`）と直接比較検証する。

### 4.2 任意 Phase 4：軽量ポスト量子化 QAD（`src/srdt/pipeline_qad.py`）
- PTQ 単体で十分高精度な場合（`4.0〜4.18 bpw` 帯等）はスキップ可。
- 低ビット帯（`2.5〜3.3 bpw` 等）でさらに KLD を詰めたい場合のみ、トレリスビット列 `stream_t` を完全凍結したまま連続パラメータ（`row_scales` / `dense_scales` / `sv` / `mean_bias` / `RMSNorm`）のみを 4-GPU 1F1B（`Blockwise8BitAdamW` + マルチドメイン教師 `teacher_shards_train_mixed_1024/`）で軽量微調整する（`W_dense` 凍結・BOS 整合・先頭 4 トークン loss マスクを厳守）。
