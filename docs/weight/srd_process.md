# SRD 重み量子化手順書（ハイブリッド W4A4 / W8A8・2-Pass 構築フロー）

本書は、[srd_spec.md](./srd_spec.md) および [srd_w4a4_spec.md](./srd_w4a4_spec.md) に基づく実モデル（`Muse-Glimmer-1.5-30B` 等）のハイブリッド重み量子化手順（前処理・層別スキャン・N-banding / Plan A・Pass 1 軽量 QAD・Pass 2 フルパラメータ STE）をまとめた手順書である。

- **関連仕様書**: [srd_spec.md](./srd_spec.md)（SRD 4-bit コア仕様） / [srd_w4a4_spec.md](./srd_w4a4_spec.md)（W4A4 ハイブリッド拡張仕様）
- **計測記録**: [srd_benchmark.md](./srd_benchmark.md)
- **残作業・分岐ゲート**: [srd_todo.md](./srd_todo.md)

---

## 1. 事前準備・対象モデル構成・前処理手順

### 1.1 対象モデル構成例（`Muse-Glimmer-1.5-30B`）と非量子化分離
- **アーキテクチャ**：`MuseGlimmerForConditionalGeneration`（テキスト部 52 層 Dense Transformer：`sliding_attention` × 39 + `full_attention` × 13 の 3:1 構成、`sliding_window = 2048` ＋ Vision エンコーダ 50 層）。
- **テキスト部次元（TP=1 / TP=2 ともに `(had_k=128, had_n=32)` 厳密割り切り可能）**：
  - `hidden_size = 6656`（`= 52 × 128`、TP=2 時 `3328 = 26 × 128`）
  - `intermediate_size = 19968`（`= 156 × 128`、TP=2 時 `9984 = 78 × 128`）
  - `q_proj` / `self_attn.gate_proj`: `6656 → 4096`（32 heads × `head_dim=128`）、`k_proj / v_proj`: `6656 → 256`（2 KV heads × 128、TP=2 時 `128 = 4 × 32`）、`o_proj`: `4096 → 6656`
  - `tie_word_embeddings = false`、`vocab_size = 202048`、`final_logit_softcapping = 20.0`
- **非量子化・分離対象**：`embed_tokens`、`lm_head`、および VLM の Vision 部（50 層・`vision.safetensors` へ分離出力）は非量子化で保持し、テキスト部 52 層 × 8 線形射影 = 416 Linear を量子化対象とする。

### 1.2 活性化統計取得と前処理・LDLQ 適用手順
キャリブレーションデータから各ストリームの活性化平均 $\mu$、標準偏差 $\sigma$、入力 Hessian $H_I$、出力感度 $\mathrm{diag}(H_O)$ を順序固定 FP64（`sum64` / `sum64_rows`）規約のもとで取得し、**`Raw-INT4`・`SRD-3b`・`SRD-4b`・`Dense INT8` の全層で共通の以下パイプライン**を適用する：

1. **平均引き ($\mu$)**：入力側から $\mu$ を引き、補正バイアス $\mathrm{mean\_bias} = \mu^\top W$ をオフライン事前計算する。
2. **死んだチャネル保護付き $\sqrt{\sigma}$ 白色化**：
   $$\sigma_{\mathrm{med}} = \max\bigl(\mathrm{median}(\sigma),\ 10^{-4}\bigr), \quad \sigma_{\mathrm{floor}} = \max\bigl(0.05 \cdot \sigma_{\mathrm{med}},\ 10^{-4}\bigr), \quad d_k = \sqrt{\frac{\max(\sigma_k,\ \sigma_{\mathrm{floor}})}{\sigma_{\mathrm{med}}}}$$
   - `hadamard_rms_scale = False` の純粋符号 `su[k] ∈ {-1, +1}` に合成して `su_whitened[k] = su[k] / d_k` を格納型（FP16 / FP32）へ丸め、**丸め後の実効値の逆数**を重み側（$D W$）へ吸収する。
3. **両側ブロック Hadamard 回転 `(had_k = 128, had_n = 32)`**：割り切れない次元は `had_k = 64`, `had_n = 16` または `1` へフォールバック。
4. **32 列ブロック LDLQ**：白色化・回転済み入力 Hessian $H_{\mathrm{rot}}$ の 32 列ブロック LDL 分解を行い、逆順 32 列ブロック単位で量子化誤差を伝播する（同一入力ストリームを共有する層・シャード間で $H_I$ のブロック LDL キャッシュを再利用）。

---

## 2. N-banding 帯分割および TP シャード対応（Plan A）手順

### 2.1 3 帯 N-banding ポリシーとアライメント規則

出力行感度 $\mathrm{diag}(H_O)$ の高い上位行から順に、以下の帯へ割り当てる：

1. **Dense INT8 (`W8A8`) 保護帯**：
   - **`Raw-INT4`（主力 W4A4）層**：**`4%` 固定**（`4.171 bpw` / 理論 WMMA `1.92×`、パレート最適点）。
   - **`SRD-3b`（Decode 特化オプション）層**：`8%`（Pass 1）→ ボトルネック層のみ `10%`。
   - **`SRD-4b`（W8A8 保護）層**：**`2%`**（Pass 1）→ ボトルネック層（LOO 上位の `o_proj` 等）のみ **`4%`**、先頭・超高感度層は **`15%`** → 足を引っ張る層のみ **`25%`**（`5.00 bpw`、極小 `k/v` で致命的な場合のみ最大 `100%` 可）。
2. **`SRD-4b` / `SRD-3b` 残余 SRD 行の 2 帯分割**：
   - 上位 **20%** を `quality` 帯、残り **80%** を `balanced` 帯（`1 : 4`、`fast` 不使用、`n_band_srd_row_order = "orig"`）。
   - `Raw-INT4` 層は残余 96% 全行が均一な生 signed `i4`（探索・帯分割不要）。
3. **アライメント規則**：最小単位 `a = had_n`（既定 `32`、回転なし時は `16`）。`dense_rows` および各帯幅は必ず `a * dense_shards` の倍数に丸める。

### 2.2 Column-Parallel 層の TP シャード対応（Plan A / `dense_shards = 2`）

Column-parallel 層（`q/k/v`, `gate/up` 等）を TP=2 で出力行分割した際に `dense_rows` が rank 0 へ偏るのを防ぐため、**Plan A** を標準手順とする：

1. **シャード別独立 N-banding**：出力行を `S = dense_shards`（Column-parallel は `2`、Row-parallel の `o_proj` / `down_proj` は `1`）シャードへ事前分割し、各シャード内で独立に `dense_per_shard` 行（`had_n` 倍数）の Dense INT8 を確保する。
2. **シャード間 `su` 完全一致**：`hadamard_rms_scale = False` とし、入力側回転ベクトル `su`（および $\mu, \sigma$）を全シャード間で完全に一致させる。
3. **連結と置換**：`weight_payload`, `scales`, `dense_q_i8`, `dense_scales`, `sv` はシャード順に `axis=0` で連結し、`inv_row_perm` は各シャードの局所置換へ `s * shard_n` を加算して連結する（TP=1 / TP=2 両対応）。
4. **H1 ブロック LDL キャッシュ共有**：同一入力を共有するシャード間で `H1` のブロック LDL 分解を再利用し、Cholesky 計算を 2 倍高速化する。

### 2.3 Row-Parallel 層の TP シャード対応（$K$ 分割：`o_proj`, `down_proj` 等）

1. **シャード内 `had_k` 閉包**：`k_local = K // tp_size` がシャード境界で分断されないよう、量子化時の `had_k` は `k_local` を割り切る最大幅で決定する（例：`K=640, TP=2 → k_local=320 → had_k=64`）。
2. **AllReduce 後の 1 回逆回転**：出力側 `had_n`・`sv`・`inv_row_perm` は線形変換のため、各 Rank の部分和を AllReduce した後に 1 回だけ適用しても数学的に厳密一致する（`mean_bias`・`bias` も AllReduce 後に 1 回のみ加算）。

---

## 3. 層別感度スキャンと割り当て手順（Step 3）

Transformer の層感度は **先頭数層とド末尾 1〜2 層が高く、中盤〜後半が低い「U 字型」** になる特性を利用し、[`scripts/step3_muse_glimmer_scan.py`](../../scripts/step3_muse_glimmer_scan.py) で全対象モジュールの単層 $\Delta\text{KL}_\ell$ を実測する。

### 割当原則（FLOP 効率基準）
1. **$\Delta\text{KL}_\ell / \text{params}_\ell$ 昇順での割当**：素の $\Delta\text{KL}_\ell$ 昇順では極小の `k_proj`/`v_proj`（`1.7 M`）が KL 予算を浪費する一方、`mlp.gate_proj` / `mlp.up_proj` / `mlp.down_proj`（各 `132.9 M`）は FLOP あたり KL コストが約 36〜44 倍優れる。
2. **保護枠の固定**：先頭 4 層（`--protect-head 4`）、前半高感度層（L4〜13）、末尾 2 層（`--protect-tail 2`）、および Attention 全体は **`SRD-4b (W8A8)`** 保護に固定する。
3. **W4A4 対象選定**：中盤〜後半（Layers 14〜49）の MLP（`gate/up_proj` 優先＋穏やかな `down_proj`）を $\Delta\text{KL}_\ell / \text{params}_\ell$ 昇順に W4A4 ティアへ割り当てる（地雷 `down_proj` 等のワースト群は `SRD-4b` 保護へ残す）。

---

## 4. 2-Pass 量子化・蒸留構築手順

50% W4A4 では PTQ 天井（`W16A4` 単体でも `test Top-1 = 92.65〜93.73%`）を超えるため、**Pass 1（軽量ベースライン構築＋ボトルネック特定）→ Pass 2（50.2% `Raw-INT4` フルパラメータ STE）** の 2 段階で構築する。

### 4.1 Pass 1：軽量ベースライン構築＆ボトルネック診断

- **実行スクリプト**：[`scripts/pass1_muse_glimmer_hybrid.py`](../../scripts/pass1_muse_glimmer_hybrid.py)
- **目的**：容量・速度寄りの初期設定で E2E を通し、全 52 層の LOO 診断でボトルネック層・地雷 `down_proj` を実測特定するとともに、保護側 321 モジュールの `SRD-4b` PTQ 成果物（`pass1_ptq_state.pt`）と先頭 2,048 シーケンスの Teacher Top-64 シャードを生成する。
- **量子化後チューニング（軽量 QAD）**：SRD コード完全凍結・**`W_dense` 凍結**・**BOS 整合**のもと、連続パラメータ（`srd_scales` / `dense_scales` / `sv` / `su_whitened` / `mean_bias` / `clip_ratio_a4` / `RMSNorm`）のみを 4-GPU 1F1B で調整する。

| テキスト層範囲 | Attention (`q, k, v, o, gate`) | MLP (`gate, up, down`) | 備考 |
| :--- | :--- | :--- | :--- |
| **Layers 0〜3**<br>（先頭 4 層） | **SRD-4b**（W8A8）固定<br>・ベース **`2%`** Dense（`4.08 bpw`）<br>・前半重要層（`o_proj` / FullAttn）：**`15%`** Dense（`4.60 bpw`） | **SRD-4b**（W8A8）固定<br>・`gate/up_proj`：**`2%`** Dense<br>・`down_proj`：**`15%`** Dense（`4.60 bpw`） | 固定保護枠（`--protect-head 4`）。 |
| **Layers 4〜13**<br>（前半 10 層） | **SRD-4b**（W8A8）保護<br>・ベース **`2%`** Dense<br>・前半の超高感度 FullAttn：**`15%`** Dense | **SRD-4b**（W8A8）保護<br>・ベース **`2%`** Dense<br>・超高感度層（`L5/L6/L9/L13`）：**`15%`** Dense | 高感度領域のため W4A4 不適用。 |
| **Layers 14〜49**<br>（中〜後半 36 層） | **SRD-4b**（W8A8）保護<br>・ベース **`2%`** Dense（`4.08 bpw`）<br>・超高感度層（`L19 o_proj` 等）：**`15%`** Dense | **W4A4 適用対象**（Pass 1 ベースラインは `SRD-3b` **`8%`** Dense、`25〜35%` 適用）<br>・`gate/up_proj` 優先、穏やかな `down_proj` を $\Delta\text{KL}/\text{params}$ 昇順に割当 | Plan A：Col-parallel `dense_shards=2`、Row-parallel `1`。全体目安 `~3.92 bpw`（30% 時）。 |
| **Layers 50〜51**<br>（末尾 2 層） | **SRD-4b**（W8A8）固定<br>・ベース **`2%`** Dense（出力射影は `8%`） | **SRD-4b**（W8A8）固定<br>・ベース **`2%`** Dense（`down_proj` は `8%`） | 固定保護枠（`--protect-tail 2`）。 |

### 4.2 Pass 2：50.2% `Raw-INT4` ＋ 95 mods 限定フルパラメータ STE QAD

- **実行スクリプト**：[`scripts/pass2_ste_50pct_raw_i4.py`](../../scripts/pass2_ste_50pct_raw_i4.py)
- **対象構成（全体 `~4.19 bpw`）**：
  - **`Raw-INT4 per-ch + 4% Dense`（95 mods = 50.2%）**：`L14〜49` MLP の $\Delta\text{KL}/\text{params}$ 最良 95 モジュール（地雷 `down_proj` 6 本を含むワースト 13 本は除外）。
  - **凍結 `SRD-4b`（321 mods = 49.8%）**：Pass 1 の `pass1_ptq_state.pt` を再利用（`SRD4BFrozenQADLinear` により FP32 事前平均引き＋`sv_delta` / `mean_bias` のみ微調整）。
- **初期化とゼロ・ウォームスタート劣化**：
  - 95 mods を §1.2 の前処理＋32 列ブロック LDLQ 後の連続調整済み回転重み `W_rot_adj` で初期化し、Step 0 が厳密 LDLQ PTQ と一致する状態から開始する。
- **4-GPU 1F1B 学習手順（4 × R9700 / 128 GB VRAM）**：
  1. **VRAM 均等分割 `dmap`**：95 mods の `W_rot`（`12.63 B` BF16）と 321 mods の凍結 `SRD-4b` を 4 GPU へ均等配置し、[`pipeline_qad.py`](../../src/srd_quark_plugin/pipeline_qad.py) の 1F1B パイプライン＋チャンク化 `lm_head` Forward-KL backward（`sum64_rows` 正規化 `tail_p`）で実行する。
  2. **オプティマイザ**：第一候補は [`Blockwise8BitAdamW`](../../src/srd_quark_plugin/optim8bit.py)（8-bit 状態 CPU オフロード・確率的 BF16 丸め、`--lr-weight 5.0e-6`、ウォームアップ `min(10, max(4, steps // 6))`）、VRAM 圧迫時は `MemoryEfficientAdafactor` へフォールバック。
  3. **厳密 LSQ/STE 勾配**：`_QuantLinearSTEFn` により `W_rot`・`i4_scale_delta`・`dense_scale_delta` へ解析的 FP32 LSQ/STE 勾配（非クリップ領域 $q - u$）を伝播し、動的 `amax` も `.detach()` せず `su_delta` 連鎖律を保持する。
  4. **BOS 整合と大バッチ**：学習シーケンスの 50% に `<bos>` を整合付与し、先頭 4 トークンを loss マスク、実効バッチ **`64K tok/step`**（`64 seq × 1024 tok`）で学習する。
- **本番パック書き出し（再量子化ギャップ `0.000`）**：
  - STE 学習対象グリッド（signed `i4 [-8, +7]` / Dense `i8 [-127, +127]` / FP16 スケール）が本番カーネル入力と完全一致するため、`--save-final-payload` で再探索・仕上げ QAD なしにそのまま本番ペイロードへ書き出す。

*Pass 2 先行チェックの 3 分岐ゲートおよび以降の残作業は [srd_todo.md](./srd_todo.md) を参照。*
