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

### 1.2 マルチドメインキャリブレーション規約（偏り・ランク不足の防止）
旧 Pass 1（`16K tok = 64 × 256`・チャット 100%・BOS 100%）では `down_proj` の入力次元 `K = 19,968` に対してランク不足かつドメイン／BOS 偏りが生じていた。本番 PTQ では以下を標準とする：

- **使用コーパス**：[`datasets/pass2_mixed_1024/train_mixed_1024.u32`](../../datasets/pass2_mixed_1024/manifest.json)（64 seq ブロック単位で全 14 ソースを厳密層化：チャット・推論・日本語・コード 50% ＋ 汎用長文・DeepSWE・OSS・スパイク 50%、BOS 比率 `55%`、評価セットと 64-gram リーク `0 件`）。
- **推奨トークン量**：**`262,144〜524,288 tok`**（`256〜512 seqs × 1,024 tok`、52 層 forward 所要約 5〜10 分）。`down_proj`（`K = 19,968`）の **`13〜26 倍`** となり入力 Hessian $H_I$ がフルランク・低分散で収束する。長文 RoPE 位置（`pos > 1024`）も重視する場合は `datasets/sidecar_v7_full/corpus/` の `4,096 tok` スライスを数本追加する。

### 1.3 活性化統計取得・共通前処理・ブロック LDLQ 手順
順序固定 FP64（`sum64` / `sum64_rows`）規約のもとで各ストリームの $\mu, \sigma, H_I, \mathrm{diag}(H_O)$ を集計し、**全ティア（`Dense INT8 / srdt5b-A / srdt4b / srdt3b`）共通** で以下を適用する：

1. **平均引き ($\mu$)**：入力側から $\mu$ を引き、補正バイアス $\mathrm{mean\_bias} = \mu^\top W$ をオフライン事前計算する。
2. **死んだチャネル保護付き $\sqrt{\sigma}$ 白色化**：
   $$\sigma_{\mathrm{med}} = \max\bigl(\mathrm{median}(\sigma),\ 10^{-4}\bigr), \quad \sigma_{\mathrm{floor}} = \max\bigl(0.05 \cdot \sigma_{\mathrm{med}},\ 10^{-4}\bigr), \quad d_k = \sqrt{\frac{\max(\sigma_k,\ \sigma_{\mathrm{floor}})}{\sigma_{\mathrm{med}}}}$$
   - `hadamard_rms_scale = False` の純粋符号 `su[k] ∈ {-1, +1}` へ `su_whitened[k] = su[k] / d_k` を合成して格納型（FP16 / FP32）へ丸め、**丸め後の実効値の逆数**を重み側（$D W$）へ吸収する。
3. **両側ブロック Hadamard 回転 `(had_k = 128, had_n = 32)`**：`K_shard = 320` 等の TP 分割時は `had_k = 64` へフォールバック。
4. **A8 活性量子化ポリシー**：FWHT128 通過後は純粋 `amax / 127.0f` を既定とする（$\alpha^* \approx 4.4\sigma > \text{amax}\approx 3.0\sigma$ のため RMS クリッピングは不要）。
5. **ブロック LDLQ（`N` 方向 Wave32 `32×32` タイル＋32 列 Block-LDLQ）**：
   - 白色化・回転済み入力 Hessian $H_{\mathrm{rot}}$ の 32 列ブロック LDL 分解を行い（同一入力ストリーム間でキャッシュ共有）、逆順 32 列ブロック単位で誤差伝播しつつ各 `32×32` タイルを `N`（出力行）方向に `v = 16` トレリス量子化する。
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
1. **「末尾 2 層保護」は誤り — 実際は前半 `L00–L11` が最難関・末尾 `L50–L51` が最易層**：
   - 層合計 `dKLD` は前半 `L00–L11` が **`0.0247〜0.0295`**（最難関 `L08 = 0.02950`）である一方、`L12 → L51` で単調減衰し、**`L51 = 0.00336`・`L50 = 0.00376`（前半の約 1/8）**。末尾保護は固定枠にせず動的配分に委ねる。
2. **回転後外れ値ワースト Top-10 は 10/10 すべて `self_attn.o_proj`**：
   - 前半高感度＋外れ値二重苦の `L02 / L06 / L08 o_proj` 等は `Dense INT8` または `srdt5b-A`（`2% Dense` 付き）へ優先配分する。
3. **極小 `v_proj / k_proj`（全体 `0.70%`）のほぼ全層 `Dense INT8` 化＋後半 MLP 3b 回収**：
   - `v_proj`（52/52 層）と `k_proj`（48/52 層）を `Dense INT8 (8.0 bpw)` にしても全体増分は `+0.028 bpw` に留まり、投資効率が圧倒的。
   - 一方、後半 `L36–L51` の `mlp.gate_proj / up_proj`（効率 `1/400`）を `srdt3b` / `srdt3b_1d15m` へ落としてビットを回収し、前半 `L00–L11` の激戦 MLP（`srdt5b-A`）や `o_proj` へ再投資する。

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

### 4.1 4-GPU 本番量子化実行（Stage 4）
- 動的配分計画（例：`srdt_plan_3.95bpw.json` / `srdt_plan_4.18bpw.json`）に従い、4×R9700 並列で全 416 モジュールを量子化する（`v = 16` 固定、`srdt4b: 2.42 Mw/s`、`srdt5b-A: 1.37 Mw/s`、`srdt3b: 2.55 Mw/s` → 30B フル量子化 **`≤ 60 分`**）。
- 量子化後、既存の `eval_teachers.pt`（`test.jsonl` / `val_16k`, `mmap=True`）および Full-Vocab KLD / Pass@1 で BF16・`EXL3-INT8-4bpw` と直接比較検証する。

### 4.2 任意 Phase 4：軽量ポスト量子化 QAD（`src/srdt/pipeline_qad.py`）
- PTQ 単体で十分高精度な場合（`4.0〜4.18 bpw` 帯等）はスキップ可。
- 低ビット帯（`2.5〜3.3 bpw` 等）でさらに KLD を詰めたい場合のみ、トレリスビット列 `stream_t` を完全凍結したまま連続パラメータ（`row_scales` / `dense_scales` / `sv` / `mean_bias` / `RMSNorm`）のみを 4-GPU 1F1B（`Blockwise8BitAdamW` + マルチドメイン教師 `teacher_shards_train_mixed_1024/`）で軽量微調整する（`W_dense` 凍結・BOS 整合・先頭 4 トークン loss マスクを厳守）。
