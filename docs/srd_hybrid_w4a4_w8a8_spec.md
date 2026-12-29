# SRD Hybrid Quantization Blueprint (v2.4 — Raw `INT4` W4A4 + `SRD-4b` W8A8 & Full-Parameter STE): Partial W4A4 (`Raw-INT4`) + W8A8 (`SRD-4b`) for RDNA 4 (`gfx1201`)

## 1. 背景と設計方針

従来の 4 bpw クラス **W4A8（`v_wmma_i32_16x16x16_iu8`）** 実測 A/B ベンチマークから、以下のハードウェア物理壁が明確になった。

* **小バッチ（Decode `M=1..16`）**：4 bpw の GDDR6 帯域律速となり、EXL3-INT8（`6.000 inst/w`）と SRD-4b（`2.125 inst/w`）の復号差がメモリ待ちの裏に隠れる。
* **超大バッチ（Prefill `8192×2`）**：`MT` タイルでの `B` 再利用により両者とも `iu8` WMMA の演算天井に張り付き、E2E 差は ~2% に収束する。
* **品質基準**：PTQ のみの 4-bit 量子化で実運用 **Top-1 一致率 ~95%**（`FP8 K128N128` で ~97%）を達成しており、主力モデルではこの品質ラインを大きく割り込めない。

この壁を破りつつ 95% 級の品質を死守するため、本仕様では **「`gfx1201` の `v_wmma_i32_16x16x32_iu4`（`iu8` 比 2 倍理論 TOPS）を、誤差蓄積の少ない中盤〜後半層に部分適用するハイブリッド構成」** を **`models/meta-models/Muse-Glimmer-1.5-30B`** 向けに設計・実装する。

### 対象モデル構成（`Muse-Glimmer-1.5-30B`）

* **アーキテクチャ**：`MuseGlimmerForConditionalGeneration`（テキスト部 52 層 Dense Transformer ＋ Vision エンコーダ 50 層）
* **テキスト部次元（全射影が TP=1 / TP=2 ともに `(had_k=128, had_n=32)` 厳密割り切り可能）**：
  * `num_hidden_layers = 52`（`sliding_attention` × 39 ＋ `full_attention` × 13 の 3:1 構成、`sliding_window = 2048`）
  * `hidden_size = 6656`（`= 52 × 128`、TP=2 時 `3328 = 26 × 128`）
  * `intermediate_size = 19968`（`= 156 × 128`、TP=2 時 `9984 = 78 × 128`）
  * `q_proj` / `self_attn.gate_proj`: `6656 → 4096`（32 heads × `head_dim=128`）、`k_proj / v_proj`: `6656 → 256`（2 KV heads × 128、TP=2 時 `128 = 4 × 32`）、`o_proj`: `4096 → 6656`
  * `tie_word_embeddings = false`、`vocab_size = 202048`、`final_logit_softcapping = 20.0`
* **非量子化・分離対象**：`embed_tokens`、`lm_head`、および Vision 部（50 層・`vision.safetensors` へ分離出力）は非量子化で保持する。

### ティア構成（現行スコープ・v2.4 確定版）

| ティア | 格納形式 | WMMA 実行 | N-band 保護 (`W8A8` Dense INT8) | 実効ペイロード bpw (メタ込目安) | 理論 WMMA 比 (`iu8`=1×) | 適用対象・ステータス |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **Raw-INT4** *(主力 W4A4)* | **生 signed `i4` `[-8, +7]` 直接格納** (`4.000 bpw`, `per-ch` FP16 スケール) | **W4A4** (`iu4`) | **4%（パレート最適点）** | **4.169 bpw** (`4.171`) | **1.92×** *(復号命令 0・LDS 0 B)* | **新主力（v2.4 採用）**：中盤〜後半 MLP（`L14〜49` 最良 95 mods = 50.2%）。`SRD-3b 8%` 比で PTQ KLD **`-24%`** かつ **STE 再量子化ギャップ `0.000`**。`4%` 以上の bpw 投資（`8%` / `K=128`）は W4A4 の 16 段階＋A4 天井で飽和するため `4%` で打ち止め |
| **SRD-4b** *(主力保護層)* | 4.000 bpw SRD → `i8` *(256 段階 VQ)* | **W8A8** (`iu8`) | **2%（Pass 1）→ ボトルネック層のみ 4%**<br>*(先頭・超高感度層は `15%` → ボトルネックのみ `25%`)* | **4.08〜4.17 bpw** (~4.19)<br>*(25% 昇格層は 5.00 bpw)* | **1.00×** | **保護層（実装済）**：先頭 4 層、前半高感度層、末尾 2 層、Attention 全体、地雷 `down_proj`（`L14〜25` 等の 13 mods）。同じ `~4.17 bpw` で 256 段階 INT8＋A8 の高精度を担う |
| **SRD-3b** *(Decode 特化オプション)* | 3.000 bpw SRD → **`i8`（`W3A8` 推奨）**<br>*(※`i4` W4A4 併用は非推奨)* | **W3A8** (`iu8`) | 6〜8% (`3.30〜3.40 bpw`) | 3.30〜3.40 bpw (~3.32〜3.42) | 1.00× *(Decode 帯域 +22%)* | **Decode 帯域特化オプション**：3-bit 重み誤差に `A4` 誤差を重ねると二重劣化で崩壊が酷いため（50% 実測：`W3A16` `0.0833` → `W3A4` `0.1067`）、**3-bit VQ を使う場合は活性化は `A8`（`iu8` WMMA・6-bit ディザ `i8` 復元）を必須**とする |
| **SRD-2.5b** | 2.500 bpw SRD → `i4` | W4A4 (`iu4`) | 12% 検証済 | 3.16 bpw (~3.18) | 1.79× | **凍結維持（PoC 検証済）**：PTQ 主力は不採用（Draft / 超低ビット実験候補） |

> **3 ティアの明確な役割分担（v2.4 原則）**：
> - **Prefill 加速（`A4` / `iu4` 2× WMMA）**：`A4` の誤差床が厳しいため、W 側は 3-bit 化せず **`Raw-INT4 per-ch + 4% Dense`（`4.171 bpw / 1.92×`）** に限定する。
> - **高精度保護（`A8` / `iu8` WMMA）**：同帯域で 256 段階 INT8 復元できる **`SRD-4b`（`4.08〜4.17 bpw`）**。
> - **Decode 帯域圧縮（3-bit VQ）**：`SRD-3b` を使う場合は **`A4` と絶対に併用せず、`A8`（`W3A8` / `iu8` WMMA・6-bit ディザ `i8` 復元）** で運用する。

---

## 2. 活性化前処理・両側 Hadamard 回転パイプライン

W4A4（スカラ INT4 × INT4）で `iu4` WMMA の 2 倍速を殺さず精度を成立させるには、**`K` 方向で `i32` アキュムレータのまま長く積み上げられる粒度（per-token / 粗いブロック）** で活性化を INT4 化しつつ、重みの行・列両方向の分布を均一化する必要がある。

以下の前処理＋両側回転 **`(had_k = 128, had_n = 32)`**（割り切れない次元は `had_k = 64`, `had_n = 16` または `1` にフォールバック）を、**`SRD-3b`（W4A4）・`SRD-4b`（W8A8 / W4A8）・`Dense INT8` 保護帯のすべてに共通適用**する：

$$Y = \Bigl((X - \mathbf{1}\mu^\top) D^{-1} H_K^\top \cdot (H_K D W H_N)\Bigr) H_N^\top + \mathbf{1}(\mu^\top W)$$

1. **平均引き ($\mu$ 減算)**：チャネルごとの DC オフセットを除去し、4 bit レンジをフル活用する。補正項 $\mu^\top W$ はオフラインで事前計算し、epilogue にバイアス加算するだけ（追加 GEMM ゼロ）。
2. **$\sqrt{\sigma}$ 白色化 ($D = \mathrm{diag}(d)$) と死んだチャネルの下限クランプ**：平均引き後の活性化チャネル標準偏差 $\sigma_k$ からチャネル間の分散の偏りを平準化しつつ、逆数 $D$ を重み側へ無劣化吸収（実効的な重要チャネル保護として機能）する。
   - **死んだチャネルの暴走防止（必須）**：キャリブレーション上でほぼ 0 の低分散チャネル（$\sigma_k \approx 0$）が未知トークンで発火した際、$1/\sqrt{\sigma_k}$ による極端な増幅が `had_k = 128` FWHT で 128 次元へ拡散して `A4`（`[-7, +7]`）の per-token スケールを破壊するのを防ぐため、中央値基準の下限クランプと無次元化を適用する：
     $$\sigma_{\mathrm{med}} = \max\bigl(\mathrm{median}(\sigma),\ 10^{-4}\bigr), \quad \sigma_{\mathrm{floor}} = \max\bigl(0.05 \cdot \sigma_{\mathrm{med}},\ 10^{-4}\bigr)$$
     $$d_k = \sqrt{\frac{\max(\sigma_k,\ \sigma_{\mathrm{floor}})}{\sigma_{\mathrm{med}}}}$$
   - **符号回転との融合・保存精度一致**：`hadamard_rms_scale = False` の純粋符号 `su[k] ∈ {-1, +1}` に合成して `su_whitened[k] = su[k] / d_k` とし、オンラインでは `(x[k] - mu[k]) * su_whitened[k]` の FMA 1 命令で平均引き＋白色化＋符号回転を完了させる。オフラインの重み吸収 $D W$ には、`su_whitened` を格納型（FP16 / FP32）へ丸めた**後の実効値**の逆数を用いる。なお $\mu, \sigma$ は入力 $X$ 側の統計量であるため、Plan A（`dense_shards = 2`）でも全 TP シャード間で完全に一致する。
3. **入力側オンライン `had_k = 128` FWHT ($H_K^\top$)**：突発的な Massive Activation を 128 要素ブロック内で均等拡散する。Wave32 の `shfl_xor` でメモリ往復なしに畳み込む。
4. **出力側レジスタ融合 `had_n = 32` 逆回転 ($H_N^\top$, `had_n_mode = 3`)**：重み行方向の統計も均一化しつつ、epilogue 内で隣接 2 タイル（32 行）をペア処理し、Wave32 全 32 レーンの `__shfl_xor (1, 2, 4, 8, 16)` ＋ `1/sqrt(32)` ＋ `sv` ＋ `mean_bias` ＋ `row_perm` をレジスタ完結で実行する。**回転用 LDS は `0 B`、グローバル `tmp_accum_scratch` 往復もゼロ**。

### 合成データ検証結果（`M=512, K=2048, N=512`）

| 方式（前処理・スケール粒度） | 純粋 `N(0,1)` | 外れ値 Ch＋平均＋スパイク (ACのみ) | SwiGLU `down_proj` 想定 |
| :--- | :---: | :---: | :---: |
| **W4A8** EXL3-INT8 + A8 (`FWHT` のみ) | 23.37 dB | 23.21 dB (21.39 dB) | 23.46 dB |
| **W4A8** EXL3-INT8 + A8 (`平均+√σ+FWHT`) | 23.41 dB | 29.07 dB (27.25 dB) | 27.22 dB |
| **W4A4** 前処理なし (per-tok/per-ch) | 14.42 dB | 5.84 dB (4.03 dB) | 7.65 dB |
| **W4A4** `平均+√σ` のみ (per-tok/per-ch) | 14.44 dB | 9.29 dB | 10.33 dB |
| **W4A4** `平均+√σ+FWHT` (per-tok, 最適clip) | 15.74 dB | **21.01 dB** (19.19 dB) | **19.17 dB** |
| **W4A4** `平均+√σ+FWHT` (`group K=128`, 最適clip) | 16.28 dB | **22.18 dB** (20.37 dB) | **20.45 dB** |

---

## 3. Tier 1: `Raw-INT4`（4.000 bpw 生 signed `i4` W4A4 主力）および `SRD-3b`（3.000 bpw Decode 特化オプション）

### 3.0 主力 W4A4：`Raw-INT4`（`per-channel` + 4% Dense INT8、`4.17 bpw`、復号命令 0）

* **格納形式とタイル配置**：§2 の平均引き＋$\sqrt{\sigma}$ 白色化＋両側 Hadamard 回転 `(had_k=128, had_n=32)`＋Plan A（`dense_shards = 2` for `gate/up`, `1` for `down`）＋32 列ブロック LDLQ を適用した回転済み重みを、そのまま **2 の補数 signed `i4 ∈ [-8, +7]`（`4.000 bpw`、32 重み = `4 × uint32 = 16 B`、16×32 タイル = `256 B`）** として直接格納する。
* **スケール・N-band 構成**：
  * **重みスケール**：行単位 `per-channel` FP16 `scale_W[n]`（`+0.002 bpw`）。K ループ内での重みスケール乗算は不要（epilogue で 1 回のみ適用）。
  * **N-band 保護帯**：上位 **4%** の高感度出力行を `Dense INT8 (W8A8)` 保護帯へ退避（層実効 **`4.171 bpw`**、理論 WMMA 比 **`1.92×`**）。
  * **実行コスト**：コードブック LDS **`0 B`**、SWAR 復号 **`0 inst/w`**。`v_wmma_i32_16x16x32_iu4`（`A_signed=true, B_signed=true`）へロード直結。
  * **STE 完全一致**：フルパラメータ STE 中に最適化する `i4 [-8, +7]` および `Dense INT8 [-127, +127]` の量子化グリッドが本番カーネルの格納値と **100% 一致（再量子化ギャップ = `0.000`）** するため、STE 完了後の再探索・仕上げ QAD を一切要さない。

#### 全層ハイブリッド完全対照実測（`Muse-Glimmer-1.5-30B`、50.2% = 最良 95 MLP mods ＋ 残り 321 mods Pass 1 実 `SRD-4b`）

同一の前処理（平均引き＋$\sqrt{\sigma}$ 白色化＋`(had_k=128, had_n=32)`＋Hessian 32 列ブロック LDLQ＋`group K=128 A4 (clip=0.92)`）での PTQ 対照（[`raw_int4_k128n32_d4_full_hybrid.json`](../research/results/raw_int4_k128n32_d4_full_hybrid.json)）：

| 方式（95 MLP W4A4 側） | 層 bpw (+scale) | 全体平均 bpw | 単層 WMMA | `test.jsonl` KLD / Top-1 / PPL | `val_16k` KLD / Top-1 / PPL |
| :--- | :---: | :---: | :---: | :---: | :---: |
| *(参考)* `W16A4` 8% A8 保護（残り BF16） | 16.0 | — | — | `0.04560` / `93.73%` / `8.131` | `0.02065` / `95.00%` / `7.016` |
| `SRD-3b` 8% Dense (`4096/2048`, 実 HIP) | 3.402 | ~3.79 | 1.85× | `0.11999` / `88.33%` / `8.241` | `0.08551` / `89.04%` / `7.432` |
| 生 INT4 `K128×N32` 0% Dense | 4.004 | 4.104 | 2.00× | `0.09697` / `89.41%` / `8.324` | `0.07256` / `90.41%` / `7.191` |
| 生 INT4 `K128×N1` 0% Dense | 4.125 | ~4.15 | 2.00× | `0.09526` / `90.42%` / `8.180` | `0.07377` / `90.58%` / `7.187` |
| 生 INT4 `K128×N32` 4% Dense | 4.173 | 4.189 | 1.92× | **`0.09037`** / `89.89%` / **`8.169`** | `0.06758` / `90.53%` / `7.289` |
| **生 INT4 `per-ch` 4% Dense（v2.4 主力）** | **4.171** | **4.188** | **1.92×** | **`0.09128`** / **`90.14%`** / `8.209` | **`0.06525`** / **`90.65%`** / `7.225` |
| 生 INT4 `per-ch` 8% Dense | 4.320 | ~4.25 | 1.85× | `0.09075` / `89.59%` / `8.246` | `0.06186` / `91.16%` / `7.251` |

* **結論**：白色化＋両側 Hadamard 回転後は 128 列ごとの分散が既に均一なため、W 側の `K=128` 細分化（`+0.48 dB`）よりも **4% の `Dense INT8 (W8A8)` 保護（A4→A8 退避）** の方が異ドメイン（`val_16k`）まで安定して効く。一方、4% → 8% への増強は `test KLD` が `-0.0005` でほぼ飽和するため、**`Raw-INT4 per-ch + 4% Dense`（全体 `4.188 bpw`）を W4A4 のパレート最適仕様として確定**する。

---

### 3.1 Decode 特化オプション：`SRD-3b`（3.000 payload bpw — **原則 `W3A8` (`A8` 必須)**、旧 `i4` W4A4 検証記録）

> **運用制約（v2.4 確定）**：3-bit VQ は重み単体でも誤差が大きいため、さらに活性化を `A4` に落とすと `W3 × A4` の二重劣化で精度崩壊が激しい（Step A 50% 実測：`W3A16` `test KLD=0.0833 / Top-1=90.92%` に対し `W3A4` `0.1067 / 89.11%`、全層統合 `0.1200 / 88.33%`）。したがって **`SRD-3b` を採用する場合は活性化を `A8`（`W3A8` / `iu8` WMMA、6-bit ディザ `i8` 復元）に限定**し、`A4`（`iu4`）側は §3.0 の `Raw-INT4` を用いる。以下は `i4` 試作時の実装・検証記録として保持する。

#### ペイロードレイアウトと SoA タイル配置（32 重み = 96 bit = 12 B）

* **共通 32-bit split-seed `w[0] = U`**（SRD-4b と完全共通）：
  * `s_a = U & 0x3FFFFF`（下位 22 bit：`local_a 10b | shared_g 12b`、前半 16 重み `k = 0..15`）
  * `s_b = U >> 10`（上位 22 bit：`shared_g 12b | local_b 10b`、後半 16 重み `k = 16..31`）
  * 固定 24-bit 奇数乗数：`M0 = {0x9E3779u, 0x85EBCDu, 0xC2B2AFu, 0x6B43A9u}`（`per8` ディザでは `M0[0]`, `M0[1]` のみ使用）
* **`iu4`（`K=32`）向け連続バイト境界配置 `p[0..7]`（各レーン片側 half-seed のみ参照）**：
  * `w[1]`（`sub_half = 0`, `k = 0..15`）：**`p[0] | (p[1] << 8) | (p[2] << 16) | (p[3] << 24)`**（**`s_a` のみ使用**）
  * `w[2]`（`sub_half = 1`, `k = 16..31`）：**`p[4] | (p[5] << 8) | (p[6] << 16) | (p[7] << 24)`**（**`s_b` のみ使用**）
  * *注：`SQ-3 (iu8, 16×16×16)` のインターリーブ配置 `(p0,p1,p4,p5)` / `(p2,p3,p6,p7)` とは異なる。Step 1 の最初に単位行列テストで `gfx1201` 実機の `iu4` レーン配置を確定する。*
* **GPU タイル配置（16 行 × 32 列 = `192 B`）**：
  * SoA `48 × uint32`（`[0..15]=w0[r]`, `[16..31]=w1[r]`, `[32..47]=w2[r]`）。Wave32 各レーンは `p[n_lane]` + `p[16 + lane]` の `u32 × 2` ロードでコアレスド取得する。

### 3.2 ニブル・ゼロキャリー SWAR 復号（`per8` `d_u2` ＋ `^ 0x88888888u` `signed i4` 化、`~1.000 inst/w`）

* **コードブック `T_nibble[256]`**：各要素 $t \in [0, 12]$（4 要素 = 16 bit = `uint16_t`、量子化中心 `+6.5` バイアス）。テーブル全体サイズは **`256 × 2 B = 512 B` LDS**（`gfx1201` 64 KiB LDS の 0.8% 未満）。
* **既定量子化パラメータ（机上検証済み）**：`scale_init ≈ 0.42〜0.44`, `sp ≈ 0.90〜0.95`, 2-bit ディザ `d_u2`（$d \in [0, 3]$、`MASK = 0x33333333u`、`raw2` = `shift = 2`）。
* **復号式（16 重み / レーン = `2 × uint32`、`__umul24` は 2 命令、`signed B` 直結・`row_sum_A` 完全不要）**：

```cpp
// sub_half=0 は s_a、sub_half=1 は s_b の片側のみ取得
uint32_t s = sub_half ? (U >> 10) : (U & 0x3FFFFFu);

// 前 8 重み (p0, p1) と 後 8 重み (p2, p3) を各 1 命令の __umul24 で一括復号
uint32_t d_lo8 = (__umul24(s, M0[0]) >> 2) & 0x33333333u;
uint32_t d_hi8 = (__umul24(s, M0[1]) >> 2) & 0x33333333u;

uint32_t t_lo8 = (uint32_t(T_nibble[p1]) << 16) | uint32_t(T_nibble[p0]);
uint32_t t_hi8 = (uint32_t(T_nibble[p3]) << 16) | uint32_t(T_nibble[p2]);

// ニブル間キャリーゼロ加算 [0, 15] -> 各ニブル MSB 反転 (^ 0x8 = -8) で 2 の補数 signed i4 [-8, +7]
uint32_t i4_lo8 = (t_lo8 + d_lo8) ^ 0x88888888u;
uint32_t i4_hi8 = (t_hi8 + d_hi8) ^ 0x88888888u;
```

* **復元値**：$i_4 = (t + d) - 8 = (t - 6.5) + (d - 1.5) \in [-8, +7]$。`T_nibble` の量子化中心を `6.0 → 6.5` にシフトするだけで 16 段階のダイナミックレンジを一切失わず、`A_signed = true, B_signed = true` に直結して **`row_sum_A` の計算・保持・減算を完全撤廃**できる。
* **復号コスト**：`^ 0x88888888u` は 8 重みあたり 1 命令（`+0.125 VALU/w`、in-place で追加 VGPR ゼロ）。16 重みあたり約 `12 VALU + 4 DS = 16 inst`（**`~1.000 inst/w`**、`SRD-4b` の半分以下）。

### 3.3 机上検証結果（`N(0,1)` 半ブロック 16 重み、4,096 seed 実計算）

| 方式（コードブック 256 エントリ） | MSE | SQNR | 最適 `(scale, sp)` | 備考 |
| :--- | :---: | :---: | :---: | :--- |
| `SQ-3 (u8)` 基準（6-bit ディザ `0x3F3F3F3F`） | `0.02839` | 15.47 dB | `(0.036, 0.84)` | 全 $2^{22}$ seed で `~17.24 dB` |
| 純粋 4D VQ → `u4`（ディザなし） | `0.10218` | 9.91 dB | — | — |
| `SRD-3b (u4)` 1-bit ディザ `0x11111111` (`per8`, `raw2`) | `0.04283` | 13.68 dB | `(0.44, 1.00)` | 振幅不足 |
| `SRD-3b (u4)` 2-bit ディザ `0x33333333` (`per8`, `raw2`, `-7.5`) | `0.03130` | 15.04 dB | `(0.40, 0.95)` | 要 `row_sum_A` |
| **`SRD-3b (i4)` 2-bit ディザ `0x33333333` (`per8`, `raw2`, `^0x88888888`)** | **`u4` 比 `+0.00048`** | **`u4` 比 `-0.08 dB`** | **`(0.44, 0.90)`** | **本命（同条件対照：`15.26` vs `15.34 dB`、`row_sum_A` 不要＋`group K=128` で `+1.1 dB` 以上純増）** |
| `SRD-3b (u4)` 2-bit ディザ `0x33333333` (`per4`, `shift=2`) | `0.03085` | 15.11 dB | `(0.40, 0.95)` | `per8` と `0.07 dB` 差（命令 2 倍） |
| `SRD-3b (u4)` 3-bit ディザ `0x77777777` (`per8`, `raw0`) | `0.03136` | 15.04 dB | `(0.32, 0.88)` | `t` レンジが狭く不利 |

### 3.4 オフライン厳密決定論的エンコーダ（`s_cost[4][256]` 4 KiB LDS・近似ロス `0.00%`）

* `SRD-3b` の 2-bit 4D ディザはグループあたり $4^4 = 256$ 通りしか存在しないため、LUT 近似を使わずブロック先頭で 1,024 スレッド並列に **`s_cost[4][256]`（`4 KiB` LDS、`col_weights_32` 対角 Hessian 重み対応）** を厳密事前計算する（[`src/srd_quark_plugin/kernels/srd3b.hip`](../src/srd_quark_plugin/kernels/srd3b.hip) `srd3b_encode_exact_kernel`、`VGPR=30/34, LDS=29.5 KiB, SPILL=0 B`）。
* プリセットは `fast` を廃止し、**`quality`**（`G_lim=4096`、全 $2 \times 2^{22} \times 256$ 厳密最適、`16.76 dB` / `298k w/s`）と **`balanced`**（`G_lim=2048`、`16.59 dB` / `540k w/s`）の 2 構成とする（再実行差分 0）。

### 3.5 保護設計と実効性能（N-band 8〜10% + LDLQ）

`Muse-Glimmer-1.5-30B` の代表 12 MLP モジュール（L18/L28/L38/L46、Hessian 3 帯域 `4096/2048`、`clip_a4=0.92`）での Dense 比率スイープ実測結果：

| Dense 設定 | 実効 Dense | payload bpw | 理論 WMMA 比 | `W3A16` (`test`) KLD / Top-1 | **`W4A4` (`test.jsonl`) KLD / Top-1** | `W4A4` (`val_16k`) KLD / Top-1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **6% Dense** | ~6.1% | 3.30 bpw | 1.89× | `0.01323` / `96.69%` | `0.01811` / `95.86%` | — |
| **8% Dense（Pass 1 既定）** | 8.04% | **3.402 bpw** | **1.85×** | `0.01309` / `96.67%` | `0.01737` / **`96.28%`** | `0.01482` / `95.87%` |
| **10% Dense（Pass 2 推奨）** | 10.23% | **3.512 bpw** | **1.82×** | `0.01321` / **`97.17%`** | `0.01713` / **`96.62%`** | `0.01464` / **`96.07%`** |
| **12% Dense** | ~12.1% | 3.60 bpw | 1.79× | `0.01313` / `97.10%` | `0.01672` / `96.58%` | — |

* **選定根拠**：`W3A16` KLD は 6%〜12% でほぼ横ばいだが、`W4A4` では高感度行を `W8A8`（A8 活性化）側へ退避する効果が `6% → 10%` で大きく効き、`10% → 12%` で Top-1 が完全に頭打ちになる。したがって **帯域重視の Pass 1 は `8%`（`3.40 bpw` / `1.85×`）、精度重視の Pass 2 は `10%`（`3.51 bpw` / `1.82×`）** を標準とする。

---

## 4. Tier 2: `SRD-4b`（4.000 payload bpw → `i8` W8A8 WMMA）仕様

敏感層（先頭数層、ド末尾 1〜2 層、外れ値の強い `down_proj`）を担う高精度保護ティア。

* **ペイロード・タイル配置**：現行 SRD 4-bit 凍結仕様（`src/srd_quark_plugin/` / `softm-infer` SQ-4 互換）準拠。32 重み = `4 × uint32 = 16 B`（`4.000 payload bpw`、`w[0]` = 32b split-seed、`w[1..3]` = 8 × 12b インデックス、`sub_half` 対称配置）。GPU タイルは AoS `16 × uint4`（`256 B`、16 B 整列 `uint4 × 1` ロード）。
* **復号式と性能**：`Tp[4096]`（`16 KiB` LDS、`PACK_BIAS = +97`、`[2, 192]`）＋ 6-bit ディザ `0x3F3F3F3Fu`（`[0, 63]`）→ `i8x4 = (vp + d) ^ 0x80808080u`（`[-126, +127]`、キャリーゼロ・`signed B` 直結・`row_sum_A` 補正不要）。復号コスト `2.125 inst/w`、`0.3092 ps/w`。
* **オフライン高速エンコーダ**：`srd_encode_fast_kernel`（`32^4` 非一様 LUT ＋ `16^4` 2-bit 下界ビットマップ ＋ 厳密 4,096 点再評価 ＋ `col_weights_32` 対角 Hessian 重み付き）を標準採用。
* **任意オプション（`Hex16x` 1 KiB 折り畳み）**：`16 KiB` LDS 圧迫による `A` ダブルバッファ不足が実測でボトルネックになる場合のみ、12-bit インデックスを「符号 4 bit + 正象限 8 bit（256 エントリ = `1 KiB`）」＋ 5-bit ディザ `d_u5`（`u = (T_pos[idx8] ^ SIGN_LUT[sign4]) + d_u5 ∈ [32, 254]`、復元 $u - 143.5$）へ折り畳む選択肢を残す。

---

## 5. N-banding・TP シャード対応（Plan A）と `gfx1201` 実行契約

### 5.1 3 帯 N-banding ポリシーとアライメント規則

* **帯構成**：Hessian 出力行感度 $\mathrm{diag}(H_O)$ の高い上位行から順に、以下の帯へ割り当てる：
  1. **Dense INT8 (`W8A8`) 保護帯**：
     - **`Raw-INT4`（主力 W4A4）層**：**`4%` 固定**（`4.171 bpw` / 理論 WMMA `1.92×`、パレート最適点）。
     - **`SRD-3b`（Decode 特化オプション）層**：`8%`（Pass 1）→ ボトルネック層のみ `10%`。
     - **`SRD-4b`（W8A8 保護）層**：**`2%`**（Pass 1）→ ボトルネック層（LOO 上位の `o_proj` 等）のみ **`4%`**、先頭・超高感度層は **`15%`** → 足を引っ張る層のみ **`25%`**（`5.00 bpw`、極小 `k/v` で致命的な場合のみ最大 `100%` 可）。
  2. **`SRD-4b` / `SRD-3b` 残余 SRD 行の 2 帯分割**：上位 **20%** を `quality` 帯、残り **80%** を `balanced` 帯（`1 : 4`、`fast` 不使用、`n_band_srd_row_order = "orig"`）。`Raw-INT4` 層は残余 96% 全行が均一な生 `i4`（探索・帯分割不要）。
* **アライメント規則**：最小単位 `a = had_n`（既定 `32`、回転なし時は `16`）。`dense_rows` および各帯幅は必ず `a * dense_shards` の倍数に丸める。

### 5.2 Column-Parallel 層の TP シャード対応 `dense_rows`（Plan A / `dense_shards = 2`）

Column-parallel 層（`q/k/v`, `gate/up` 等）を TP=2 で出力行分割した際、全行一括ソートされた `dense_rows` が rank 0 へ偏る問題を防ぐため、**Plan A** を標準契約とする：

1. **シャード別独立 N-banding**：出力行を `S = dense_shards`（Column-parallel は `2`、Row-parallel の `o_proj`/`down_proj` は `1`）シャードへ事前分割し、各シャード内で独立に `dense_per_shard` 行（`had_n` 倍数）の Dense INT8 を確保する。
2. **シャード間 `su` 完全一致**：`hadamard_rms_scale = False`（純粋 `{-1, +1}` 符号のみ）とし、入力側回転ベクトル `su` を全シャード間で完全に一致させる。
3. **連結と置換**：`weight_payload`, `scales`, `dense_q_i8`, `dense_scales`, `sv` はシャード順に `axis=0` で連結し、`inv_row_perm` は各シャードの局所置換へ `s * shard_n` を加算して連結する（TP=1 / TP=2 両対応）。
4. **H1 ブロック LDL キャッシュ共有**：同一入力を共有するシャード間で `H1` のブロック LDL 分解を再利用し、Cholesky 計算を 2 倍高速化する。

### 5.3 GPU 実行パスと Epilogue の厳密な演算順序（`signed B` 一本・`group K=128` 対応）

1. **真の 1 パス同時 `A4 / A8` 量子化（`group K=128` 既定・`row_sum_A` 完全廃止）**：
   - `group K=128` は入力 FWHT ブロック幅 `had_k = 128` と厳密一致するため、全 $K$ 横断の `amax` 縮約や中間バッファを一切必要としない。
   - 128 要素ブロックごとにレジスタ完結で `Mean-sub → √σ 白色化 → had_k=128 FWHT → ブロック内 amax` を実行し、同一レジスタ値から **`A4`（signed `i4 ∈ [-7, +7]`、ブロック単位最適クリップ、`scale_A4[m, kg]`、`iu4` CTA 用）** と **`A8`（signed `i8`、`scale_A8[m, kg]` または per-token、`N_dense` の `iu8` CTA 用）** を 1 パスで同時書き出しする。`SRD-3b` / `SRD-4b` ともに `signed B` のため **`row_sum_A` 集計は不要**。
2. **CTA 単位の `iu4` / `iu8` 完全分離と `group K=128` 累積**：
   - 各シャード内の `[0 .. dense_per_shard)` は Dense INT8（`iu8` WMMA、`A_signed = true, B_signed = true`、Wave32 レーン一致 `512 B` タイル）、残余は `SRD-3b`（`iu4` WMMA、**`A_signed = true, B_signed = true`**、SoA `192 B` タイル）へ CTA 単位で分離。ループ内分岐ゼロかつ **128-CTA グリッドアライメント** を維持する。
   - `group K=128` モードでは、`iu4` WMMA 4 回（$= K=128$）ごとに部分 `acc_i32` を `acc_f32 += float(acc_i32) * scale_A4[m, kg]` へ昇格加算して `acc_i32` をゼロクリアする（`scale_W[n]` は $K$ 非依存なので Epilogue で 1 回だけ適用）。
   - *VGPR 注意点*：`group K=128` は K ループ内で `acc_i32` と `acc_f32` を同時保持するため、`per-token`（`acc_i32` のみ）比で **`+8 × MT` VGPR**（`MT=2` で `+16`、`MT=4` で `+32`）増加する。Step 1 マイクロベンチで `spill = 0` と占有率を確認したうえで最適な `MT`（および必要に応じ `per-token` との切替）を確定する。
3. **レジスタ融合 Epilogue の厳密な演算順序（入れ替え厳禁）**：
   1. **重みスケール適用（`had_n=32` より必ず前、`row_sum_A` 減算なし）**：
      - `group K=128` 時：`val = acc_f32 * scale_W[n]`
      - `per-token` 時：`val = float(acc_i32) * scale_A[m] * scale_W[n]`
   2. **出力側 `had_n = 32` 逆回転**：Wave32 `__shfl_xor (1, 2, 4, 8, 16)` ＋ `* (1.0f / sqrtf(32.0f))`
   3. **出力側符号／スケール適用**：`val *= sv[n]`
   4. **平均引き補正バイアス加算（`had_n=32`・`sv` の必ず後）**：`val += mean_bias[n]`（事前計算した $(\mu^\top W)[n]$）
   5. **元順復元書出し**：`row_perm[n]` に従い scatter store（`gate/up` → `down` 間は中間順列一致で省略可）

---

## 6. 層別割り当てアルゴリズムと 2-Pass 構築方針（`Muse-Glimmer-1.5-30B`）

Transformer の層感度は **先頭数層とド末尾 1〜2 層が高く、中盤〜後半が低い「U 字型」** になる特性を利用し、`models/meta-models/Muse-Glimmer-1.5-30B`（テキスト部 52 層 × 8 線形射影 = 416 Linear、`sliding_attention` × 39 + `full_attention` × 13）に対して `SRD-3b (W4A4)` と `SRD-4b (W8A8)` を振り分ける。

### 6.1 割当原則（Step 3・Step A・Step B の実測知見）

1. **FLOP 効率基準（$\Delta\text{KL}_\ell / \text{params}_\ell$）での割当**：素の $\Delta\text{KL}_\ell$ 昇順では極小の `k_proj`/`v_proj`（`1.7 M`、`dKL/Gparam ≈ 0.81〜0.89`）が KL 予算を消費してしまう一方、`mlp.gate_proj` / `mlp.up_proj` / `mlp.down_proj`（各 `132.9 M`、`dKL/Gparam ≈ 0.020〜0.025`）は **FLOP あたり KL コストが約 36〜44 倍優れる**。したがって **Attention 全体は `SRD-4b (W8A8)` 保護とし、中盤〜後半（Layers 14〜49）の MLP（`gate/up_proj` 優先＋穏やかな `down_proj`）を $\Delta\text{KL}_\ell / \text{params}_\ell$ 昇順に `SRD-3b (W4A4)` へ割り当てる**。
2. **PTQ 天井と 50% W4A4 到達条件**：Step A により、50% params（105 モジュール）では **`W16A4`（重み無劣化＋A4 のみ）だけでも `test.jsonl` Top-1 = `92.65%` / `val_16k` = `94.21%`** と PTQ 天井に突き当たることが判明済み。さらに Step B でコード凍結・小バッチの軽量 QAD のみでは 50% W4A4 を `Top-1 ≥ 94.5%` に届かせるのが構造的に厳しいことも確認された。
   * したがって **Pass 1（軽量ベースライン＋ボトルネック特定）→ Pass 2（ボトルネック層の N-band 引き上げ＋フル STE QAD）** の 2 段階フローで **最終 W4A4 適用率 50%（Top-1 ≥ 94.5%）** を狙う。

---

### 6.2 Pass 1：軽量ベースライン構築（低め N-band ＋ スケール中心の軽量 QAD）

* **目的**：容量・速度寄りの初期設定で E2E を通し、層別の残差誤差・地雷 `down_proj` 等のボトルネック層を実測で特定する。
* **量子化後チューニング**：**軽量 QAD**（SRD コード完全凍結・**`W_dense` 凍結**・**BOS 整合**・`srd_scales` / `sv` / `su_whitened` / `mean_bias` / `clip_ratio_a4` / `RMSNorm` 中心）。

| テキスト層範囲 | Attention (`q, k, v, o, gate`) | MLP (`gate, up, down`) | 備考 |
| :--- | :--- | :--- | :--- |
| **Layers 0〜3**<br>（先頭 4 層） | **SRD-4b**（W8A8）固定<br>・ベース **`2%`** Dense（`4.08 bpw`）<br>・前半重要層（`o_proj` / FullAttn）：**`15%`** Dense（`4.60 bpw`） | **SRD-4b**（W8A8）固定<br>・`gate/up_proj`：**`2%`** Dense<br>・`down_proj`：**`15%`** Dense（`4.60 bpw`） | 固定保護枠（[`step3_muse_glimmer_scan.py`](../scripts/step3_muse_glimmer_scan.py) `--protect-head 4`）。まずは 15% 保護でベースラインを計測。 |
| **Layers 4〜13**<br>（前半 10 層） | **SRD-4b**（W8A8）保護<br>・ベース **`2%`** Dense<br>・前半の超高感度 FullAttn：**`15%`** Dense | **SRD-4b**（W8A8）保護<br>・ベース **`2%`** Dense<br>・超高感度層（`L5/L6/L9/L13`）：**`15%`** Dense | 実測で高感度と判明した領域。W4A4 は適用せず `SRD-4b` で保持。 |
| **Layers 14〜49**<br>（中〜後半 36 層） | **SRD-4b**（W8A8）保護推奨<br>・ベース **`2%`** Dense（`4.08 bpw`）<br>・超高感度層（`L19 o_proj` 等）：**`15%`** Dense | **SRD-3b**（W4A4 + Hessian 3 帯域）主力適用対象<br>・Dense INT8：**`8%`**（`3.40 bpw` / 理論 WMMA `1.85×`）<br>・`gate/up_proj` 優先、穏やかな `down_proj` を $\Delta\text{KL}/\text{params}$ 昇順に割当 | 現実的な初期目標は全テキストパラメータの **`25〜35%`** を SRD-3b 化（Top-1 ≥ 94.5% ラインを確認しつつボトルネック層を抽出）。<br>※Plan A：Col-parallel は `dense_shards=2`、Row-parallel は `1`。 |
| **Layers 50〜51**<br>（末尾 2 層） | **SRD-4b**（W8A8）固定<br>・ベース **`2%`** Dense（出力射影は必要に応じ `8%`） | **SRD-4b**（W8A8）固定<br>・ベース **`2%`** Dense（`down_proj` は必要に応じ `8%`） | 固定保護枠（`--protect-tail 2`）。 |

> **Pass 1 全体 bpw 目安**：SRD-3b 適用率 **30%** でテキスト部平均 **約 `3.92 bpw`**（メタ込 `~3.94 bpw`）。

---

### 6.3 Pass 2：50.2% `Raw-INT4 per-ch 4% Dense` ＋ 95 mods 限定・真のフルパラメータ STE QAD

* **目的**：Pass 1 LOO で **保護側 `SRD-4b` 25 層は誤差要因でない（LOO KLD 回復合計 `-0.0036`）** こと、および `W16A4` 対照で **50% W4A4 における PTQ 天井（`test 93.73% / KLD 0.0456`）を超えるにはフル STE が不可避** であることが確定した。
  そこで Pass 2 では、**`L14〜49` MLP の最良 95 モジュール（50.2% パラメータ、地雷 `down_proj` 6 本を含むワースト 13 本は `SRD-4b` 保護へ逃がす）を `Raw-INT4 per-ch + 4% Dense`（`4.171 bpw / 1.92×`）** とし、残り 321 モジュールは **Pass 1 量子化済み `SRD-4b`（重み凍結、ボトルネック層のみ選択的に Dense 引き上げ）** を再利用して、**全体 `~4.19 bpw` で Top-1 ≥ 94.5%（`test KLD ≤ 0.032〜0.035`）** を狙う。
* **ハードウェア実装・オプティマイザ戦略（4 × R9700 / 128 GB VRAM）**：
  1. **95 mods 限定・真のフルパラメータ STE（LoRA の低ランク制約を排除）**：更新対象を `Raw-INT4` 95 mods の回転空間重み `W_rot`（`12.63 B` BF16）＋全層 `RMSNorm` / スケール / `clip_a4` に限定し、VRAM 均等配分 `dmap`（`L00..18` / `L19..30` / `L31..41` / `L42..51`）＋ 4-GPU 1F1B パイプライン並列（[`pipeline_qad.py`](../src/srd_quark_plugin/pipeline_qad.py)）で実行する。
  2. **第一候補オプティマイザ：`Blockwise8BitAdamW`**（[`optim8bit.py`](../src/srd_quark_plugin/optim8bit.py)、ブロック 256・平方根／4 乗根コンパンディング・チャンク FP32 更新・BF16 確率的丸め、`2.03 B/param`、最大静的 VRAM `~26.3 GiB / 32 GiB`）。VRAM 圧迫時は同モジュールの `MemoryEfficientAdafactor`（`~20.2 GiB / 32 GiB`）へフォールバック。
  3. **再量子化ギャップ `0.000`**：`Raw-INT4` は STE 中に最適化する `i4 [-8, +7]` / `Dense INT8` グリッドが本番カーネル入力と完全一致するため、STE 完了後の再量子化探索・仕上げ QAD を必要としない。
  4. **BOS 整合と大バッチ**：`train` シーケンスの 50% に `<bos>` を整合付与し、先頭 4 トークンを loss マスク、実効バッチ **`64K tok/step`** で安定学習する。

#### 1 発目先行チェック（5M〜10M tok）の撤退・分岐ゲート

| 50.2% 構成での実測 KLD 削減率（PTQ `0.0913 / 0.0653` 基準） | 到達 KLD 目安 (`test` / `val_16k`) | 次の打ち手 |
| :--- | :---: | :--- |
| **`-60〜65%` 以上に到達** | `≤ 0.035` / `≤ 0.025` (`~94.5%+`) | **GO**。本番 20M〜50M tok 仕上げ＋`Raw-INT4` 専用 `iu4` HIP カーネル＆融合量子化を実装し、`shelf` E2E Prefill `1.30×` を確定 |
| **`-45〜55%` 付近で頭打ち** | `0.041〜0.050` / `0.029〜0.036` | W4A4 比率を **`35〜42%`（Prefill `1.20〜1.25×`）** へ調整し、`Top-1 ≥ 94.5%` を死守 |
| **`-45%` 未満で頭打ち** | `> 0.050` (`< 93.0%`) | A4 ノイズ床が物理天井と判定。Prefill 1.3× W4A4 路線を見直し、W4A8 (`SRD-4b`) 最適化軸へ舵を切る |

---

## 7. 実装・検証ロードマップ（`Muse-Glimmer-1.5-30B`）

| Step | 状態 | マイルストーン | 完了条件（Go / No-Go ゲート） / 実測結果 |
| :--- | :---: | :--- | :--- |
| **Step 1** | **済 (GO)** | `iu4` レーン単位行列テスト ＋ `SRD-3b → i4` + `group K=128` + `had_n=32` マイクロベンチ | `v_wmma_i32_16x16x32_iu4` 連続レーン確定、`K=5120, N=10240`, `M=512..8192` で `SRD-4b (iu8)` 比 **`1.73×〜2.10×`** 実測、`group K=128 (MT=2)` で **`VGPR=171, LDS=512 B, SPILL=0 B`**、全 6 構成 **`max_diff=0`** |
| **Step 2** | **済 (GO)** | `SRD-3b` 厳密エンコーダ（`s_cost[4][256]` + `per8 d_u2` + `i4` + LDLQ + N-band + `1:4` + §2 白色化 + Plan A + 層別 `dense_top_frac`） | 独立ホールドアウト 2,048b で **`quality 16.76 dB`** / **`balanced 16.59 dB`**（目標 `>= 16.5 dB` 達成）、合成 `channel_outliers` **`20.17 dB`** / `swiglu_down_proj` **`20.58 dB`**、層別 `dense_top_frac` オーバーライド実装済（`srd3b_worker.py` / `config.py`） |
| **Step 3** | **済** | `Muse-Glimmer-1.5-30B` 層別 $\Delta\text{KL}$ スキャン | Layer 4〜49 全 368 モジュールの実 `SRD-3b` W4A4 単層 $\Delta\text{KL}$ 完了（[`step3_muse_glimmer_30b_scan.json`](../research/results/step3_muse_glimmer_30b_scan.json)）。`dKL/params` 順で MLP が Attention 比 36〜44× 高効率と確定 |
| **Step A** | **済** | 50% W4A4 劣化分解（`W16A4` vs `W3A16` vs `W4A4`）＋ Dense 比率スイープ（6% / 8% / 10% / 12%） | 50% params で `W16A4 (clip=0.92)` のみで `test` Top-1 `92.65%` / `val_16k` `94.21%`、`W4A4` PTQ は `89.11%`（`G=256, 6%`）。12 モジュール Hessian 3 帯域スイープで **`10%` Dense（`3.51 bpw`, `96.62%`）がスイートスポット（`12%` で飽和）**、帯域重視時は **`8%`（`3.40 bpw`, `96.28%`）** と確定 |
| **Step B** | **済** | 50% W4A4 ミニ QAD パイプライン＆実機一致検証 | 4-GPU LPT 並列量子化（`328.9s` / OOM ゼロ）および QAD-sim → 実機 `gfx1201` `iu4` WMMA 書き戻しの一致（KLD 差 `0.0007〜0.0010`）を 100% 検証完了。一方、`W_dense` 小バッチ更新の過学習と BOS ミスマッチを特定し、**Pass 1（`W_dense` 凍結・BOS 整合）→ Pass 2（フル STE）** の 2-Pass 設計へ反映 |
| **Pass 1** | **済** | 軽量ベースライン構築（30.1% `SRD-3b 8%` + 69.9% `SRD-4b` ＋ `W_dense` 凍結 2.1M tok QAD ＋ 全 52 層 LOO） | [`pass1_report.json`](../research/results/pass1_muse_glimmer_30b/pass1_report.json) 完了：`val_16k` KLD `0.0597 → 0.0498` (`Top-1 91.60%`)、`test` `0.0835 → 0.0853` (`Top-1 90.99%`)。純粋 `SRD-4b` 25 層の LOO 合計は `-0.0036` と判明し、誤差支配項が W4A4 側であることを確定 |
| **Step C** | **済 (GO)** | 50.2%（最良 95 MLP mods）`Raw-INT4` vs `SRD-3b` vs `W16A4` 完全対照（Pass 1 実 `SRD-4b` 統合含む） | [`raw_int4_k128n32_d4_full_hybrid.json`](../research/results/raw_int4_k128n32_d4_full_hybrid.json) 完了：**`Raw-INT4 per-ch + 4% Dense`（`4.171 bpw / 1.92×`、全体 `4.188 bpw`）** が `SRD-3b 8%` 比 KLD `-24%`（`0.0913 / 0.0653`）かつパレート最適と確定。`W16A4` 天井（`93.73%`）により 50% W4A4 でのフル STE 必須を確定 |
| **Pass 2** | 次着手 | 50.2%（95 mods 限定）`Raw-INT4 per-ch 4% Dense` 真のフルパラメータ STE（`Blockwise8BitAdamW` + 4-GPU 1F1B、5M〜10M tok 先行チェック） | 上記 3 分岐ゲートで実測 KLD 削減率を確定（`-60〜65%+` 到達で本番仕上げ＋`Raw-INT4` 専用 `iu4` カーネル実装＆`shelf` E2E Prefill `1.30×` 検証へ） |

---

## 8. 凍結事項：`SRD-2.5b`（2.500 bpw W4A4）の扱い

* **現状**：**PTQ 主力としては凍結維持（PoC 検証済）**。
* **PoC 実測結果（`Muse-Glimmer-1.5-30B`、Hessian 3 帯域 + 12% Dense = `3.16 bpw` payload）**：
  * ガウス `N(0,1)` 比較では `B2`（`24b` split-seed `7|10|7` + `8×7b`, `P=128`）が **`14.01 dB`**（`14.8M w/s`・SRD-3b 比 ~50× 高速）、バイト整列版 `C2`（`16b 4|8|4` + `8×8b`, `P=256`）が **`13.94 dB`**（`30.9M w/s`）を達成。
  * しかし `Muse-Glimmer-1.5-30B` 実機評価では、12% Dense（`3.16 bpw`, WMMA `1.79×`）でも 12 モジュール `W4A4` Top-1 `95.13%`（`C2`: `95.36%`）、25% 適用 `91.20%`、35% 適用 `88.74%`、**50% 適用 `86.93%`（KLD `0.1378`）** に留まり、同帯域の **`SRD-3b + 6% Dense`（`3.30 bpw`, WMMA `1.89×`, 50% `89.11%`, KLD `0.1067`）に精度・速度ともに劣る**ことが確定（88% 本体側の重み誤差増加を Dense 倍増では相殺できない）。
* **再開・転用条件**：50% 適用でも PPL 劣化は `+0.44%`（`8.294 → 8.331`）・Top-5 `99.17%` と安定しておりエンコードも極めて高速なため、PTQ 主力ではなく **Speculative Decoding 用 Draft モデル**、あるいは **Pass 2 フル STE QAT パイプライン確立後の超低ビット実験ティア** としてのみ検討対象に残す。