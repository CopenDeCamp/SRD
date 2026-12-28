# SRD Hybrid Quantization Blueprint (v2.2 — Signed `i4` & Group `K=128`): Partial W4A4 (`SRD-3b`) + W8A8 (`SRD-4b`) for RDNA 4 (`gfx1201`)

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

### ティア構成（現行スコープ）

| ティア | 格納形式 | WMMA 実行 | N-band 保護 (`W8A8` Dense INT8) | 実効ペイロード bpw (scale 込目安) | 理論 WMMA 比 (`iu8`=1×) | 適用対象・ステータス |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **SRD-3b** | 3.000 bpw SRD → `i4` | **W4A4** (`iu4`) | **~6%** | **3.30 bpw** (~3.40) | **1.89×** | **主力（実装対象）**：中盤〜後半の低 $\Delta\text{KL}$ 層（`q/k/v/o`, `gate/up`, 穏やかな `down_proj`） |
| **SRD-4b** | 4.000 bpw SRD → `i8` | **W8A8** (`iu8`) | **~2%** | **4.08 bpw** (~4.11) | **1.00×** | **保護層（実装対象）**：先頭数層、ド末尾 1〜2 層、外れ値が厳しい `down_proj` |
| **SRD-2.5b** | 2.500 bpw SRD → `u4` | W4A4 (`iu4`) | ~8% | 2.94 bpw (~3.05) | 1.85× | **凍結（Frozen）**：ベース 92% 側の精度リスクが高く QAD 必須のため見送り |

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

## 3. Tier 1: `SRD-3b`（3.000 payload bpw → `i4` W4A4 WMMA）仕様

`softm-infer` の SQ-3 32-bit split-seed＋バイト境界 8-bit インデックス構造をベースとしつつ、**`v_wmma_i32_16x16x32_iu4`（1 命令で `K=32`）のレーン配置に合わせて `w[1]/w[2]` を連続配置へ変更**する。

### 3.1 ペイロードレイアウトと SoA タイル配置（32 重み = 96 bit = 12 B）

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

### 3.5 保護設計と実効性能（N-band ~6% + LDLQ）

* **実効ペイロード**：`0.94 × 3.0 + 0.06 × 8.0 = 3.30 bpw`（scale 込 ~3.40 bpw、EXL3-INT8 比 約 -16% 容量、Decode 帯域 `1.19×`）。
* **Prefill WMMA 時間比**：`0.94 / 2.0 + 0.06 / 1.0 = 0.53` → **理論 `1.89×` 高速**。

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

* **帯構成**：Hessian 出力行感度 $\mathrm{diag}(H_O)$ の高い上位行から順に、以下の 3 帯へ割り当てる：
  1. **Dense INT8 (`W8A8`) 保護帯**：`SRD-3b` 層は ~6%、`SRD-4b` 層は ~2%。
  2. **`quality` 帯**：残余 SRD 行の上位 **20%**（`k_grid=2, K_g_target=768, refine_M=4`）。
  3. **`balanced` 帯**：残余 SRD 行の残り **80%**（`k_grid=2, K_g_target=512, refine_M=4`）。
  * 本番では **`quality : balanced = 1 : 4`（`0.20 : 0.80`）** を既定とし、`fast` プリセットは不使用。SRD 帯内部の行順序は既定 `n_band_srd_row_order = "orig"` で元の行順を保持する。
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

## 6. 層別割り当てアルゴリズム（`Muse-Glimmer-1.5-30B` 感度ベース部分 W4A4）

Transformer の層感度は **先頭数層とド末尾 1〜2 層が高く、中盤〜後半が低い「U 字型」** になる特性を利用し、`models/meta-models/Muse-Glimmer-1.5-30B`（テキスト部 52 層 × 8 線形射影 = 416 Linear）に対して貪欲法で安全に `SRD-3b (W4A4)` の比率を最大化する。

1. **単層 $\Delta\text{KL}$ スキャン**：全 52 層を BF16 / `SRD-4b (W8A8)` としたベースラインから、1 モジュールずつ `SRD-3b (W4A4, group K=128) + 6% W8A8` に差し替えたときの出力ロジット $\Delta\text{KL}_\ell$ を検証セットで計測（[`scripts/step3_muse_glimmer_scan.py`](../scripts/step3_muse_glimmer_scan.py)）。
2. **FLOP 効率基準（$\Delta\text{KL}_\ell / \text{params}_\ell$）での貪欲割り当てとガードレール**：
   * **Step 3 実測からの重要知見**：素の $\Delta\text{KL}_\ell$ 昇順で並べると、パラメータ比が極小の `k_proj`/`v_proj`（`1.7 M`、`dKL/Gparam ≈ 0.81〜0.89`）が先に入り KL 予算を消費してしまう一方、`mlp.gate_proj` / `mlp.up_proj` / `mlp.down_proj`（各 `132.9 M`、`dKL/Gparam ≈ 0.020〜0.025`）は **FLOP あたり KL コストが約 36〜44 倍優れる**。したがって、**Attention（特に `k_proj`/`v_proj`/`o_proj`）は `SRD-4b (W8A8)` 保護とし、中盤〜後半（特に Layer 14〜49）の MLP（`mlp.gate_proj`/`mlp.up_proj` 優先）から $\Delta\text{KL}_\ell / \text{params}_\ell$ 昇順に `SRD-3b (W4A4)` へ割り当てる**。
   * 固定保護枠：テキスト部の先頭 **Layer 0〜3**（実測では Layer 4〜13 も高感度）、最終 **Layer 50〜51**、および高感度モジュール（`L5/L6/L9/L13` の MLP・`L19 o_proj` 等）は **`SRD-4b (W8A8)`** に固定。`embed_tokens`・`lm_head`・Vision 50 層は非量子化（`vision.safetensors` 分離）。
   * 残余モジュールを $\Delta\text{KL}_\ell / \text{params}_\ell$ 昇順に **`SRD-3b (W4A4)`** へ切り替え、独立テストセットでの **Top-1 一致率が `>= 94.5%`** を割る直前で停止する。
3. **目標バランス**：テキスト部 416 Linear の **50〜60%**（特にパラメータ比率の大きい `mlp.gate_proj` / `mlp.up_proj` `6656×19968` および穏やかな `mlp.down_proj` `19968×6656`）を `SRD-3b (W4A4)` に乗せられれば、Prefill の Linear 全体で **`1.3×〜1.4×`** の明確な実測加速と **約 10% 前後の VRAM 削減** を QAT なしで両立できる。

---

## 7. 実装・検証ロードマップ（`Muse-Glimmer-1.5-30B`）

| Step | 状態 | マイルストーン | 完了条件（Go / No-Go ゲート） / 実測結果 |
| :--- | :---: | :--- | :--- |
| **Step 1** | **済 (GO)** | `iu4` レーン単位行列テスト ＋ `SRD-3b → i4` + `group K=128` + `had_n=32` マイクロベンチ | `v_wmma_i32_16x16x32_iu4` 連続レーン確定、`K=5120, N=10240`, `M=512..8192` で `SRD-4b (iu8)` 比 **`1.73×〜2.10×`** 実測、`group K=128 (MT=2)` で **`VGPR=171, LDS=512 B, SPILL=0 B`**、全 6 構成 **`max_diff=0`** |
| **Step 2** | **済 (GO)** | `SRD-3b` 厳密エンコーダ（`s_cost[4][256]` + `per8 d_u2` + `i4` + LDLQ + 6% N-band + `1:4` + §2 白色化 + Plan A） | 独立ホールドアウト 2,048b で **`quality 16.76 dB`** / **`balanced 16.59 dB`**（目標 `>= 16.5 dB` 達成）、合成 `channel_outliers` **`20.17 dB`** / `swiglu_down_proj` **`20.58 dB`**（W4A4 `group K=128`）、全 71 テスト通過 |
| **Step 3** | **スキャン済（要 FLOP 効率再評価 / Step 5 検討）** | `Muse-Glimmer-1.5-30B` 層別 $\Delta\text{KL}$ スキャン & 部分 W4A4 構築 | Layer 4〜49 全 368 モジュールの実 `SRD-3b` W4A4 単層 $\Delta\text{KL}$ を完了（[`step3_muse_glimmer_30b_scan.json`](../research/results/step3_muse_glimmer_30b_scan.json)）。素の $\Delta\text{KL}$ 順では `Top-1 >= 94.5%` が `125/416 mods (30.0% mods / 8.3% params, Top-1=94.55%, KLD=0.03164)`、88.5% W4A4 でも `PPL +0.66%` / `Top-5 98.41%`（`Top-1 84.95%`）。**`dKL/params` 順なら同 KL 予算で 2〜4× のパラメータ比率を W4A4 化可能**と判明（次は `dKL/params` 順＋本番 `quality/balanced` での実測および Step 5 QAD 判定へ） |
| **Step 4** | 未着手 | `Muse-Glimmer-1.5-30B` E2E A/B ベンチ（Hybrid W4A4+W8A8 vs `SRD-4b` 全層 / BF16） | 大バッチ Prefill (`8192×2`) と Decode (`M=1..16`) の双方で速度・VRAM・KLD・Top-1 一致率を実測比較（TP=1 / Plan A TP=2） |
| **Step 5 (Opt)** | 未着手 | N-band 凍結 QAD（KL 蒸留） | Step 3 で W4A4 適用率が 40% 未満に留まった場合のみ、N-band 6%＋スケール/クリップの軽量 QAD で適用率を押し上げる |

---

## 8. 凍結事項：`SRD-2.5b`（2.500 bpw W4A4）の扱い

* **現状**：**一旦凍結（Frozen）**。
* **凍結理由**：ベース 92% 側の重み精度が `~12.2–13.5 dB` 帯に落ちるため、PTQ ベースで Top-1 `94.5%` ラインを維持するリスクが高い。
* **再開条件**：Step 1〜4 で `SRD-3b` ハイブリッドの実測優位が確立し、かつ Step 5 の **N-band 凍結 QAD** によって低ビット層の KL 回収パイプラインが運用可能になった段階で、中盤〜後半の特に感度が低い層（または Draft / Speculative モデル）向けに追加検討する。