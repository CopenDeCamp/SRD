# EXL3-INT8 v2 仕様書（共有 Seed 2D/4D 層化トレリス × 3-Band N-Band × W8A8）

**Status**: v1.0（`src/srdt` 本番実装済・Stage 1〜2 実測完了・Muse-30B 全 52 層実測＆動的ビット配分確定版）  
**Target Architecture**: AMD RDNA 4 (`gfx1201`, Radeon AI PRO R9700 32 GiB × 1〜4) / 汎用 CPU・GPU 移植対応  
**Scope**: `1.5〜5.0 bpw` 静的重み量子化（Dense / MoE 両対応）。`W8` 退避帯はネイティブ INT8、KV キャッシュはオンライン格子 VQ（`docs/kv/`）へ分離。

---

## 1. 設計目的と位置づけ

`EXL3-INT8 v2` は、もともと LUT なし（`mcg/mul1` 等）でも復元できる **EXL3-INT8（16-bit トレリス→INT8 復元）** をベースに、SRD リポジトリで確立した **共有 Seed・3-band N-band・Hadamard＋白色化・実 Hessian LDLQ** を統合し、さらに **2D 共有結合（1.5–3.0b）** と **2D/4D 層化コセット（3.0–5.0b）** で全ビット帯の精度・速度を引き上げた後継仕様である。

デコード写像は **RDNA 4 GPU 本番では LDS 常駐の小型 `int8` テーブル（512 B〜4 KB・コードブック許容）＋ `v_dot4_i32_iu8`** で帯域飽和を最優先しつつ、移植性・CPU 用に **完全 0-LUT ALU 経路** も同一ビットストリームから復元可能な設計とする。

### 1.1 既存方式との比較

| 項目 | EXL3-INT8 v1 (`shelf mul24`, 1D) | SRD (3b/4b/5b) | **EXL3-INT8 v2（本仕様）** |
|---|---|---|---|
| **コア構造** | 16-bit 1D トレリス | 32 重みステートレス＋共有 Seed | **16/18-bit 2D/4D トレリス＋タイル共有 Seed** |
| **写像テーブル / LUT** | なし（ALU `mul24` + `udot4`） | 16 KiB LDS `Tp[4096]` | **GPU 本番：1〜16 KiB LDS `Tp`＋SWAR 6-bit ディザ（CPU/互換：0-LUT ALU）** |
| **`N(0,1)` 理論限界差 (`131k` 重み, `v=16`)** | `0.72` (3b) / `0.78` (4b) / **`1.01 dB` (5b)** | `0.88` (3b) / `0.86` (4b) / `0.71 dB` (5b 理論) | **`0.40` (2b) / `0.57` (3b) / `0.53` (4b, `T=1024: 0.48`) / `0.90 dB` (5b, 共有 `Tp`)** |
| **分数レート (`1.5 / 2.5 bpw`)** | ビット境界が複雑で Decode 減速 | 構造上困難 | **2D 共有結合で整数ビット幅・高速 Decode** |
| **3-band N-band** | 行ブロック混合レート可（5b が `0.98 dB` 落ち） | あり（別カーネル保守が必要） | **`srdt4b` と `srdt5b` が同一 16 KiB LDS `Tp[4096]` を完全共有（追加 LDS = 0 B）** |
| **Decode 復元先** | `INT8`（Irwin-Hall-4 `[-128, 123]`） | `INT8` / `INT4` | **`(s_tp[p] + d) ^ 0x80808080u`（`2.25 inst/w`）→ `4.24×` (4b) / `5.26×` (3b) vs BF16** |
| **長文 Prefill (`M ≥ 512`)** | 2-Step `W8A8` | 1-Step 融合 `W8A8` | **2-Step `0.199 ms` 展開＋`W8A8`（実測 `1.32–1.65× BF16`）＋小 `M` 1-Step 融合可** |

### 1.2 量子化スタック全体の役割分担

| 対象 | 採用方式 | 理由 |
|---|---|---|
| 重み `1.5〜5.0 bpw` | **EXL3-INT8 v2** | オフライン Viterbi により Shannon 限界 `0.2〜0.55 dB` 帯＋帯域飽和 |
| 重み `W8` / Dense 退避帯 | **ネイティブ INT8** | `6 bpw` 以上は BF16 ノイズ床到達済み。デコード命令ゼロで最速 |
| KV キャッシュ | **オンライン格子 VQ**（`E8`/PolarQuant） | 推論中の毎トークン即時エンコードには Viterbi 不可 |

---

## 2. 数学仕様：0-LUT トレリス → Signed INT8 コーデック

すべてのビットレートで **0-LUT ALU 復元 → Signed INT8 `[-127, +127]`** に統一する。

### 2.1 共通：0-LUT ALU 写像と Signed INT8 復元

1. **フルレート 24-bit 整数ハッシュ（RDNA 4 `v_mul_u32_u24` = 1 cycle）**：
   ```cpp
   // 入力 key は 16〜18 bit の状態と位置ソルト・共有 Seed の XOR
   uint32_t h = key & 0xFFFFFFu;
   h = __umul24(h ^ (h >> 11), 0x9E3779u) & 0xFFFFFFu;
   // 高精度モード（Mode B / R>=3）のみ 2 段目を追加:
   // h = __umul24(h ^ (h >> 12), 0x85EBCDu) & 0xFFFFFFu;
   float u = ((float)h + 0.5f) * (1.0f / 16777216.0f); // (0, 1)
   ```
2. **逆正規写像 $\Phi^{-1}(p)$（ZERO LUT / ZERO `logf` / ZERO `sqrtf`）**：
   * **高速 Decode 用（`R ≤ 4.0 bpw`・5-FMA + 1 `rcp` Padé `[2,2]`、SQNR `42.28 dB`）**：
     $$x = 2p - 1,\quad y = \sigma_c \cdot x \cdot \frac{1.2429544 - 1.6490229 x^2 + 0.42795192 x^4}{1 - 1.5953665 x^2 + 0.60178959 x^4}$$
   * **高精度・高ビット用（`R > 4.0 bpw`・Zero-SFU IEEE-754 `log2` + 6-FMA 多項式、SQNR `> 80 dB`）**：
     $q = 4p(1-p)$ の浮動小数点ビット表現から指数・仮数を展開し、分岐ゼロの 6 次多項式で近似（`5〜6 bpw` でも近似床を出さない）。
   * 逆テストチャネル標準偏差：$\sigma_c = \sqrt{1 - 2^{-2R}}$。
3. **Signed INT8 量子化（復元出力）**：
   $$q = \mathrm{clamp}\!\left(\mathrm{round}\!\left(y \cdot \frac{127.0}{c_{\text{clip}}}\right),\; -127,\; +127\right) \in \mathbb{Z}_{[-127, 127]}$$
   * $c_{\text{clip}} = 4.4$（$N(0,1)$ の 8-bit MSE 最適クリップ点 $\approx 4.4\sigma$）。
   * INT8 表現の SQNR は約 `42 dB` のため、`1.5〜4.5 bpw`（`9〜27 dB`）のトレリス出力を INT8 化しても追加劣化は `< 0.01 dB`（実質無劣化）。
   * 2 ペア（4 重み）をそのまま `int8×4` パック済み `uint32_t` に収め、RDNA 4 の `v_dot4_i32_i8` / `v_wmma_i32_16x16x32_iu8` へ直結させる。

### 2.2 共通：SRD 由来「タイル共有 Seed（`b_seed`）」

SRD の「ブロック共有 Seed をオフライン探索して最良 1 つを選ぶ」発想を、トレリス全体へ適用する。

* **粒度**：1 スーパーブロック（`T = 256` または `T = 512` 重み）あたり **`b_seed = 5` bit（32 候補）**（高速量子化プリセットは `b_seed = 3` = 8 候補）。
* **レートコスト**：`T = 256` で `5 / 256 = 0.0195 bpw`、`T = 512` で `0.0098 bpw`、`T = 1024` で `0.0049 bpw`。
* **デコードコスト**：タイル先頭で 1 回だけ SGPR にロードし `seed_salt = __umul24(seed, 0x9E3779u)` を計算、各重みのハッシュ入力へ 1 XOR するのみ（**デコード速度低下ゼロ**）。
* **実測効果（R9700 実測）**：
  * `T = 256` タイルにおいて、`b_seed = 5` のビットコスト込み正味で **`-0.13 dB`（`R=2`）〜 `-0.47 dB`（`R=4`）** の改善を確認。タイル端の立ち上がり劣化と外れ値クラスタを同時に吸収する。

### 2.3 Mode A（`1.5〜3.0 bpw` 標準）：2D 共有結合トレリス（`16+16` 共有、`T16` 状態）

低ビット帯および分数ビット帯（`1.5 / 2.0 / 2.5 / 3.0 bpw`）の主力モード。1 ステップで **2 重み（`V = 2`）** を生成する。

* **状態数**：常に **`2^{16} = 65,536` 状態（`T16`）**。
* **ビット遷移**：1 ペアあたり `k_pair = 2R ∈ {3, 4, 5, 6}` bit をシフトインする。総窓幅は `16 + k_pair` bit（`20b` @ `2.0b`、`22b` @ `3.0b`）。
* **共有結合分割（2 つの 16-bit 状態 `s0, s1` で新ビット `new` と中位ビットを共有）**：
  * 前状態 `old (16b) = [old_hi (k_pair) | old_lo_top (16 - 2·k_pair) | old_lo_bot (k_pair)]`
  * 次状態 `next (16b) = [old_lo_top | old_lo_bot | new (k_pair)]`
  * **Weight 0 用 16-bit 窓**：`s0 = [old_hi | old_lo_top | new]`（16 bit）
  * **Weight 1 用 16-bit 窓**：`s1 = [old_lo_top | old_lo_bot | new]`（16 bit）
  * 共有ビット数：`16 - k_pair` bit（`R=2.0` で **12 bit 共有**、`R=3.0` で **10 bit 共有**）。
* **Viterbi 更新（min-plus 結合）**：
  $$\text{cost}_{\text{next}}(\text{lo\_top}, \text{lo\_bot}, \text{new}) = e_1(\text{lo\_top}, \text{lo\_bot}, \text{new}) + \min_{\text{hi} \in [0, 2^{k_{\text{pair}}})} \Big[\text{cost}_{\text{old}}(\text{hi}, \text{lo\_top}, \text{lo\_bot}) + e_0(\text{hi}, \text{lo\_top}, \text{new})\Big]$$
  * `R=2.0` (`k_pair=4`) は 16-way 最小化、`R=3.0` (`k_pair=6`) は 64-way 最小化であり、LDS タイル化により `T16` のまま高速に解ける。
* **R9700 実測精度（`hdr=0b`, 1-seed, `T=512`）**：
  * `R = 2.0 bpw`（20-bit, 12b 共有）：**SQNR `11.64 dB` / Shannon 差 `0.40 dB`**（単純 2D `0.52 dB`・EXL3 `0.42 dB`・ZTCQ Prod `0.51 dB` をすべて上回る）
  * `R = 3.0 bpw`（22-bit, 10b 共有）：**SQNR `17.51 dB` / Shannon 差 `0.55 dB`**（単純 2D `0.78 dB` から `+0.23 dB` 改善・ZTCQ Prod と同点）
  * ※ `R = 4.0 bpw`（24-bit, 8b 共有）は `0.76 dB` かつ 256-way min-plus が重くなるため、**`R > 3.0` は次節の Mode B を使用する**。

### 2.4 Mode B（`3.0〜5.0 bpw` 本命・**SRD-Trellis SWAR ファミリー：`srdt3b / srdt4b / srdt5b`**）

**SRD の最大資産（4D k-means コードブック `Tp[4096]` / `Tp_3b[256]` と 6-bit 無桁上がり SWAR 加算ディザ）をそのまま継承し、ステートレスな共有 Seed `U` だけを連続スライディング 4D トレリス（`srdt3b/4b`: `k_t = 4 bit/quad`、`srdt5b`: `k_t = 8 bit/quad`）へ差し替えた統一ファミリー**。

* **ペイロード構造（32 重み = 8 quad 単位、全ビット帯で共通の SWAR 復号）**：
  * **`srdt3b` (`R = 3.000 bpw`, 32 重み = `96 bit` = `12 Bytes` = `1 × uint32 + 1 × uint2`)**：
    * `stream_t`（`32 bit` = 8 quad × 4-bit `u4`）＋ `priv_u2`（`64 bit` = 8 quad × 8-bit `p8 ∈ [0, 255]`）
    * コードブック：`Tp_3b[256]`（`1 KiB` LDS、`scale_fp16 = 0.035, sp = 0.92`）
  * **`srdt4b` (`R = 4.000 bpw`, 32 重み = `128 bit` = `16 Bytes` = `1 × uint4` 一括ロード)**：
    * `.x`（`32 bit` = 8 quad × 4-bit `u4`）＋ `.y/.z/.w`（`96 bit` = 8 quad × 12-bit `p12 ∈ [0, 4095]`）
    * コードブック：既存 `SRD-4b` の `Tp_biased[4096]`（`16 KiB` LDS、**`srdt4b / srdt5b-A` 完全共有最適点：`scale_fp16 = 0.0320, sp = 0.96`**、安全域 `[-95, +95]`）
  * **`srdt5b` (`srdt5b-A`, `R = 5.000 bpw`, 32 重み = `160 bit` = `20 Bytes` = `5 × uint32`)**：
    * `stream_t2`（`uint2 = 64 bit` = 8 quad × **8-bit `u8` MSB 優先パック、1 quad = 1 byte**）＋ `priv_m0` (`uint32`) ＋ `priv_m12` (`uint2`)（計 `96 bit` = 8 quad × 12-bit `p12`、`srdt4b` と完全同一）
    * **`v = 16` 固定 × `k_t = 8 bit/quad`**：状態遷移が `s_t = (u_{t-1} << 8) | u_t` の **完全 2 バイト境界スライド窓** になり、1 シフトで状態抽出が完了。
    * コードブック：**`srdt4b` と完全同一の 16 KiB `Tp[4096]`（`scale_fp16 = 0.0320, sp = 0.96`）を追加 LDS `0 B` で共有**（`131,072` 重み大規模検証で `srdt4b` `0.00 dB` 妥協なし・`srdt5b-A` ピーク `29.22 dB` から `0.02 dB` 以内の `29.20 dB` を同時達成）。
  * **Wave32 `32×32` タイル規約（`v = 16` 固定・`__shfl_up` 状態引き継ぎ）**：
    * 各 `32 行 × 32 列`（`1,024` 重み = `256` quad）を独立した 1 本の `v=16` 連続トレリスとする。
    * Decode GEMV では Wave32 のレーン `l` (`0..31`) が直前レーンの終端状態を **1 命令の `__shfl_up`（1 cycle / 32 重み）** で受け取るため、**`w_prev` のグローバル読込ゼロ・32 列 Block-LDLQ と 100% 整合・`had_n = 32` N-band と 100% 整合・任意 TP `K_shard`（32 の倍数、`K_shard=320` 含む）でトレリス分断ゼロ**。`T_q=256` の立ち上がり損失は `0.01〜0.04 dB` と実測確認済み。
* **共通復号式（全 4 重みを 9 命令＝`2.25 命令 / 重み`、浮動小数点演算・SFU 完全ゼロ！）**：
  ```cpp
  // srdt3b / srdt4b (k_t = 4): hi = (hi << 4) | (lo >> 28); lo <<= 4; uint32_t st = hi & 0xFFFFu;
  // srdt5b          (k_t = 8): uint32_t st = ((uint32_t)u_prev << 8) | (uint32_t)u_curr;  // バイト境界スライド！
  uint32_t h = __umul24(st ^ pos, 0x9E3779u);
  uint32_t d = (h & 0x3Fu) | (((h >> 6) & 0x3Fu) << 8)
             | (((h >> 12) & 0x3Fu) << 16) | (((h >> 18) & 0x3Fu) << 24);
  int32_t wq = (int32_t)((s_tp[p] + d) ^ 0x80808080u);  // 無桁上がり SWAR 復号！
  acc = __builtin_amdgcn_sudot4(true, wq, true, xq, acc, false);
  ```
* **高速エンコード（SRD 既存 `32^4` Grid LUT 流用・実測済み）**：
  * 各トレリス状態 $s$ の残差 $r = x_t - d(s)$ に対する `Tp[4096]` 最近傍探索は、`srd.hip` 既存の `SRD_NU32_EDGES`（`32^4` Grid LUT, `k_grid = 2`）で **全 4,096 厳密探索との差 `0.01 dB`** を保ったまま O(1) 化。
  * **`srdt5b-A` も同速〜高速でエンコード可能**：ディザ `d(s_next)` が遷移先状態 `s_next` のみに依存するため、`k_t = 8` の Viterbi 更新は `256` グループの 256-way `min`（合計 `65,536` 比較）＋既存の `32^4` Grid LUT 参照 `65,536` 回のみで完結する。
  * 実測エンコード速度（1 GPU・`srdt4b`, `v=16, k_grid=2`）：**`2.24〜2.32 Mw/s`**（`SRD-4b quality` `0.50 Mw/s` の **`4.48 倍高速`**・4×R9700 で 27B を **約 48〜50 分**）。

#### 2.4.1 大規模実測精度比較：`~/work/shelf` `EXL3-INT8 (mul24)` vs `SRD-Trellis SWAR` (`3b / 4b / 5b`)

R9700 上で `~/work/shelf` の本番実装（`mul24 = 0x00DCD12D`, Irwin-Hall-4 `[-128, +123], std=36.95`）と同一の大規模データ（**`131,072` 重み `i.i.d. N(0,1)`, `v=16`, `hdr=0b`, FP64 `sum64`**）で直接比較した実測値（`srdt4b` / `srdt5b-A` は `s=0.0320, sp=0.96` の完全同一 16 KiB `Tp[4096]` を共有、`Wave32 32×32` `T_q=256`, `k_grid=2`）：

| ビットレート | Shannon 限界 | `shelf EXL3-INT8 (mul24)` | `EXL3 v1.7.6` / `ZTCQ Prod` (FP16) | 既存 `SRD` (stateless) | **`SRD-Trellis SWAR`（本仕様・共有 `Tp`）** | vs `shelf EXL3-INT8` |
|---|---:|---:|---:|---:|---:|---:|
| **`3.0 bpw`** | `18.06 dB` | `17.34 dB` (`0.72 dB`) | `17.56 / 17.51 dB` (`0.50 / 0.55`) | `17.18 dB` (`0.88 dB`) | **`17.49 dB` (`0.57 dB`, `T=1024: 17.52 / 0.54`)** | **`+0.15 dB`** |
| **`4.0 bpw`** | `24.08 dB` | `23.30 dB` (`0.78 dB`) | `23.48 dB` (`0.60 dB`) | `23.22 dB` (`0.86 dB`) | **`23.55 dB` (`0.53 dB`, `T=1024: 23.61 / 0.48`)** | **`+0.25 dB`** |
| **`5.0 bpw`** | `30.10 dB` | `29.09 dB` (`1.01 dB`) | `29.35 dB` (`0.75 dB`) | `29.39 dB` (`0.71 dB`, 2D理論) | **`29.20 dB` (`0.90 dB`, `s=0.034: 29.22 / 0.88`)** | **`+0.11 dB`** |

> **大規模検証で判明した INT8 出力 5.0 bpw の物理床と共有最適点 (`s = 0.0320`)**：
> 線形 `int8 ∈ [-127, +127]` で `N(0,1)` の裾（`±4.0σ`）をクリップせずに表現するには最小ステップ `s ≥ 0.0315σ` が必須となり、INT8 離散化フロアだけで `~0.4 dB`（`s = 0.025` のような小スケールでは `> 3.15σ` の裾クリップで `28.25 dB` まで悪化）が生じる。**`s = 0.0320, sp = 0.96`**（最大 `±4.03σ`）を選ぶことで、**1 つの 16 KiB `Tp[4096]` テーブルを完全共有したまま `srdt4b` は `0.00 dB` 無劣化（`23.55 dB`）、`srdt5b-A` もピーク近傍（`29.20 dB`）** を同時達成する（`k_grid=2 / 4 / 8` は `0.00 dB` 差で厳密一致）。

* **実 `Muse-Glimmer-1.5-30B` 6 モジュール（460M パラメータ、実 Hessian 32 列 Block-LDLQ ＋ 実 A8）での 3-Band 実測パレート**（`bench_srdt_3band_real.py`）：
  * **3b 帯（`Dense INT8 + srdt4b + srdt3b`）**：
    * Base `3.000 bpw`: **`H-OutSQNR = 25.062 dB`**（従来 `SRD-3b` `24.732 dB` 比 **`+0.330 dB`**）
    * **最良コスパ点 `2% D + 20% srdt4b` (`3.297 bpw`)**：`W-SQNR = 15.05 dB` / **`H-OutSQNR = 26.198 dB`**（従来 `SRD-3b` 同 bpw 比 **`+0.323 dB`**）/ `test KLD = 0.00865` / **`val16k KLD = 0.00487`**（従来 `0.00716` から `-32%`）
    * 最大 H-SQNR 点 `1% D + 25% srdt4b` (`3.298 bpw`)：`W-SQNR = 15.20 dB` / **`H-OutSQNR = 26.351 dB`** / `test KLD = 0.00837` (`Top1 98.14%`)
  * **4b 帯（`Dense INT8 + srdt5b-A + srdt4b`、共有 16 KiB `Tp[4096]` @ `s=0.0320`）**：
    * Base `4.000 bpw`: **`H-OutSQNR = 31.037 dB`**（従来 `SRD-4b` `30.456 dB` 比 **`+0.581 dB`** — 0% N-band で従来 `4% Dense` `31.056 dB` と同等！）
    * **最良コスパ点 `1% D + 20% srdt5b-A` (`4.239 bpw`)**：`W-SQNR = 20.89 dB` / **`H-OutSQNR = 32.102 dB`**（従来 `SRD-4b` `15% Dense` `4.599 bpw` の `31.616 dB` を `0.36 bpw` 軽く **`+0.486 dB`** 上回る！）/ **`test KLD = 0.00438` (`Top1 98.60%`)** / **`val16k KLD = 0.00293` (`Top1 98.41%`)**
    * 高精度点 `2% D + 24% srdt5b-A` (`4.317 bpw`)：`W-SQNR = 21.11 dB` / **`H-OutSQNR = 32.308 dB`** / **`test KLD = 0.00367` (`Top1 98.53%`)** / **`val16k KLD = 0.00321` (`Top1 98.49%`)**
    * Pure `srdt5b-A` (`5.000 bpw`)：`W-SQNR = 25.07 dB` / **`H-OutSQNR = 36.019 dB`** / **`test KLD = 0.00274` (`Top1 98.83%`)**

#### 2.4.2 実モデル検証・R9700 Cold-L2 速度実測（`srdt3b / srdt4b`）

* **実モデル `Muse-Glimmer-1.5-30B` `L06.self_attn.o_proj`（2,726 万重み・回転後 kurtosis `3.04`）**：
  * `SRD-4b quality`：`23.18 dB`（`54.5s`, `0.50 Mw/s`）
  * **`SRD-Trellis 4.0b` (`v=16, k_grid=2`)**：**`23.53 dB`（`12.2s`, `2.24 Mw/s`・`+0.35 dB` 勝ち＆`4.48×` 高速！）**
  * **32 列ブロック LDLQ 込み（異方性 $H$, $\kappa=1000$, `N` 方向トレリス）**：`SRD-4b` `23.92 dB` → **`SRD-Trellis 4.0b` `24.17 dB`（`+0.26 dB` 勝ち！）**
* **Decode 速度（R9700 Cold-L2 `15360×5120`, 厳密 2-mul24 ハッシュ Wave32 `32×32` タイル実測）**：
  * **`srdt3b` (`29.5 MB`, `u32+u2` + 1 KiB LDS)**：**BF16 比 `5.26×`**（`61.8 µs / 477.9 GB/s`）
  * **`srdt4b Wave32` (`39.3 MB`, `uint4` + 16 KiB LDS)**：**BF16 比 `4.19–4.24×`**（BF16 実効帯域の **`104.8–106.2%`**）
  * **`srdt5b-A Wave32` (`49.2 MB`, `u2+u32+u2` + 16 KiB LDS)**：**BF16 比 `3.44×`**（BF16 実効帯域の **`107.5%`**、`split_k=1` でビット完全一致 `max_abs_err = 0.000000e+00` 確認済み）
* **Prefill 速度（2-Step `unpack → INT8` + `torch._int_mm W8A8`）**：
  * 単体展開（`39.3 MB → 78.6 MB INT8`）：**`0.199 ms`（総 RW 帯域 `591.5 GB/s` 飽和）**
  * `M = 512`: **`0.52 ms`（`1.32×`）** / `M = 1024`: **`0.85 ms`（`1.65×`, `188.8 TOPS`）** / `M = 2048`: **`1.81 ms`（`1.59×`）** / `M = 4096`: **`3.32 ms`（`1.65×`, `193.9 TOPS`）**
  * `M = 16〜256`（MoE 小バッチ等）は復号式が `srd.hip` と完全同一のため **1-Step 融合 `v_wmma_i32_16x16x16_iu8`** へ直結可能。
* **0-LUT CPU 互換補完**：
  * 完全 0 B LUT / CPU 環境では、同じ `k_t = 1` bit/重み 構造の **Mode B-Strat（`4 KB` LDS `int8[4096]`：`2D v=16 R=4.0 = 0.42 dB`、`v=18 = 0.32 dB`、`R=5.0 = 0.41 dB`、または 0-LUT Padé `[2,2]` / Zero-SFU 多項式）** を使用する。

### 2.5 モード選択基準

| ビット帯 | 既定モード | 状態幅 `v` | 共有 Seed | R9700 実測（精度 / Decode） |
|---|---|---|---|---|
| `1.5〜2.5 bpw` | **Mode A（2D 共有結合）** | `16` | `5 bit / SB` | `2.0b: 0.40 dB`（1-seed） |
| `3.0 bpw` | **Mode B（`srdt3b` SWAR）** / Mode A | `16` | `0`（任意 `5`） | `0.55–0.60 dB` / **`61.8 µs`（`5.26× BF16`）** |
| `4.0 bpw` | **Mode B（`srdt4b` SWAR, `v=16` 固定）** | `16` | `0` | **`0.48–0.53 dB` (`131k` 実測) / BF16 比 `4.19–4.24×` / `2.42 Mw/s` 量子化** |
| **`5.0 bpw`** | **Mode B（`srdt5b-A` SWAR, `v=16` 固定）** | `16` | `0` | **`0.90 dB` (`29.20 dB`, `srdt4b` と `Tp[4096]` 完全共有) / BF16 比 `3.44×` / `1.37 Mw/s` 量子化** |
| 保護帯（上位 1–2%） | **Dense INT8** | — | — | デコード命令ゼロ |

---

## 3. 量子化パイプライン（SRD 資産の継承）

既存の `/home/zen/work/SRD/src/srdt/` の前処理・評価基盤をそのまま流用する。

### 3.1 Phase 1：Hadamard 回転＋$\sqrt{\sigma}$ 白色化（`rotation.py`）
* 重み行列 $W \in \mathbb{R}^{N \times K}$ に対し、入力側ブロック Hadamard 回転 $H_K$（`had_k = 128` 既定、`K=640 → K_shard=320` 等の TP 分割時は **`had_k = 64`**）と $\sqrt{\sigma}$ 対角スケーリングを適用し、外れ値をガウス化する。
* **A8 活性量子化ポリシー**：
  * FWHT 通過後の A8（`[-127, +127]`）は **純粋 `amax / 127.0`** を既定とする（ガウス分布の A8 MSE 最適クリップ点は `~4.4σ` であり、`128` 要素の `amax ~3.0σ` より外側のため RMS クリッピングは行わない）。

### 3.2 Phase 2：実 Hessian 収集＋ブロック LDLQ（`capture.py`, `ldlq.py`）
* トレリスを `K` 軸方向に長く走らせるとブロック内 LDLQ 誤差伝播が効かなくなるため、以下のいずれかを採用する：
  1. **既定：`16×16` タイル（`T = 256` 重み）＋ 16 列ブロック LDLQ ＋ `b_seed = 5`**
     * 16 列ごとに正確な LDLQ 誤差伝播を行い、タイル内の端効果は共有 Seed（`b_seed = 5`）で解消する。
  2. **長スーパーブロック構成：`N`（出力行）方向トレリス（`T = 256〜512` 行）＋ 32 列ブロック LDLQ**
     * 行ごとの分散差を事前行スケール $s_n$ で正規化してから `N` 方向にトレリスを走らせる。`K` 軸方向の任意分割（`K_shard = 320` 等）が 100% 自由になる。

### 3.3 Phase 3：3-Band N-Band 感度配分（`banding.py`, `sensitivity.py`）
Muse-Glimmer-1.5-30B（実 12 層・実 A8）の実測に基づき、**極端な高感度行（上位 1〜2%、ボトルネック層は最大 4%）だけを Dense INT8 に逃がし、次点 4〜20% に `+1 bpw` トレリスを振る 3-band 構成** を標準とする（`SRD-3b` では `Dense 4%` 単体比で `val16k KLD` が半減、`SRD-4b` では `Dense 15%` のような過剰退避が不要）。

さらに **`srdt4b` と `srdt5b-A` は同一の 16 KiB LDS `Tp[4096]` を共有できる** ため、`Dense INT8 + srdt5b + srdt4b` の 3-band 融合カーネルは **追加 LDS 0 B** で実行可能。加えて `~/work/shelf` と同様、MoE / Dense の **`self_attn` や `shared_expert` 層全体を専用 `srdt5b-A (s=0.025, 29.57 dB)` で丸ごと保護** するレイヤー保護プリセットも併用できる。

| プリセット名 | 構成（Dense INT8 / 中位トレリス / ベース） | 実効 bpw 目安 | 想定用途 |
|---|---|---|---|
| `v2-2.0b-3band` | `0.5–1% INT8` + `15% Mode A (2.5–3.0b)` + `84% Mode A (1.75–2.0b)` | `~2.00–2.15` | 極限圧縮・大容量 MoE |
| `v2-2.6b-3band` | `1% INT8` + `15–20% srdt3b` + `80% Mode A (2.25–2.5b)` | `~2.55–2.75` | **125B MoE → 2×R9700 (64 GiB)** |
| `v2-3.3b-3band` ★3b最良 | `2% INT8` + `20% srdt4b` + `78% srdt3b`（タイト枠：`1% D + 15% 4b = 3.20`） | `3.297` | **実 30B `H-OutSQNR 26.20 dB`, `val16k KLD 0.00487`（`-32%`）** |
| `v2-4.24b-3band` ★4b最良 | **`1% INT8` + `20% srdt5b-A` + `79% srdt4b`**（`Tp[4096]` 16 KiB 完全共有） | `4.239` | **実 30B `H-OutSQNR 32.10 dB`, `val16k KLD 0.00293`, `Top1 98.60%`** |
| `v2-4.32b-hi` | `2% INT8` + `24% srdt5b-A` + `74% srdt4b`（`Tp[4096]` 16 KiB 完全共有） | `4.317` | **実 30B `H-OutSQNR 32.31 dB`, `test KLD 0.00367`** |
| `v2-4.2b-attn5b` | `self_attn` / `shared_expert` 全体 `srdt5b-A` + 他層 `1% INT8 + srdt4b` | `~4.15–4.35` | `shelf` 流レイヤー保護の上位互換（`srdt5b-A` `H-OutSQNR 36.02 dB`） |

### 3.4 Phase 4：軽量ポスト量子化 QAD（任意・`pipeline_qad.py`）
* トレリスビット列 `stream_t` を凍結したまま、行スケール・Norm・Dense INT8 バンド・（Mode B のみ）非符号化ビット `m` または軽量 LoRA を 4-GPU 1F1B で微調整できる（PTQ で十分高精度な場合はスキップ）。

---

## 4. バイナリレイアウト・TP 分割規約

### 4.1 テンソル配置（RDNA 4 Wave32 128B コアレスド前提）
* **Mode A（2D 共有結合）**：
  * `payload_2d`: `[K_tiles, N]`（Word-major 配置。32 レーンが隣接する 32 行の同一 `K` タイルを 128B 連続読み込みし、`x` は Wave32 全体でスカラブロードキャスト `s_load_b32`）。
* **Mode B（SRD-Trellis SWAR、`[K/32, N]` Word-major 128B コアレスド）**：
  * `srdt3b`（`12 B / 32w`）：`stream_t`: `uint32[K/32, N]` + `priv_u2`: `uint2[K/32, N]`（8 quad × 8-bit `p8`）
  * `srdt4b`（`16 B / 32w`）：`payload_u4`: `uint4[K/32, N]`（`.x = stream_t`, `.y/.z/.w = 8 × 12-bit p12`、単一 128-bit ロード）
  * `srdt5b-A`（`20 B / 32w`）：`stream_t2`: `uint2[K/32, N]`（8 quad × 1-byte `u8`, バイト境界スライド）+ `priv_u3`: `uint32[K/32, 3, N]`（`srdt4b` と完全同一の `8 × 12-bit p12`）
* **Mode B-Strat（0-LUT / CPU 互換層化コセット）**：
  * `stream_t`: `uint32[K/32, N]`（1 bit/重み、MSB 優先パック）
  * `stream_m`: `uint32[K/32, k_u, N]`（ビットプレーン別パック、100% コアレスド）
* **共通メタデータ**：
  * `seeds`: `uint8[N_sb]`（`b_seed = 5` を 1 タイル 1 バイトまたは 5-bit パック）
  * `row_scales`: `fp16[N]`（$\sigma_c \cdot s_n \cdot c_{\text{clip}} / 127.0$ を事前統合）
  * `band_perm` / `band_offsets`: 行感度順にソート済みのバンド境界（上位 Dense INT8 行→中位トレリス行→ベーストレリス行の連続 3 区分）

### 4.2 TP 分割規約（1:1 分割保証）
* **Col-parallel（`qkv / gate / up`、N 軸分割）**：3-band の各バンド境界を `32 × TP` 行アライメントに揃えて分割。
* **Row-parallel（`o / down`、K 軸分割）**：
  * `had_k = 128`（`K_shard % 128 == 0`）または `had_k = 64`（`K = 640 → TP=2 K_shard = 320` 等）。
  * スーパーブロック境界を `K_shard` の約数（既定 `16` 列タイルまたは `N`-方向トレリス）に配置し、トレリス窓が TP 境界を跨がないことを保証する。

---

## 5. RDNA 4 (`gfx1201`) 推論カーネル＆ディスパッチ仕様

**単一の `[K/32, N]` Word-Major 重みバッファ（重み重複ゼロ・再パックゼロ・16 KiB `Tp[4096]` 共有）** のまま、トークン数 `M` に応じて 3 経路へ自動ディスパッチする。全 3 経路・全 3 バンド（`Dense INT8 + srdt5b-A + srdt4b`）で **`max_abs_err = 0` のビット完全一致** を R9700 上で検証済み。

### 5.1 1-Launch 3-Band 実測性能一覧（R9700 `15360×5120`, `1% Dense + 20% srdt5b-A + 79% srdt4b = 4.242 bpw`, `41.7 MB`）

| `M` | BF16 (`mv`/`mm`) | 1-Step 融合 WMMA | 2-Step `W8A8` | 選択経路 | **vs BF16** | 実効 TOPS |
|---:|---:|---:|---:|---|---:|---:|
| **`1`** (Cold-L2) | `598.1 µs` | — | — | **1-Launch 3-Band GEMV** | **`3.95×`** | *(104.8% BF16 BW)* |
| **`16`** (DFlash2 / MoE) | `0.273 ms` | **`0.096 ms`** | N/A | **1-Step WMMA (`MT=1`)** | **`2.85×`** | `26.3` |
| **`32`** (MoE) | `0.279 ms` | **`0.104 ms`** | `0.354 ms` | **1-Step WMMA (`MT=2`)** | **`2.67×`** | `48.2` |
| **`64`** (MoE) | `0.286 ms` | **`0.158 ms`** | `0.449 ms` | **1-Step WMMA (`MT=2`)** | **`1.81×`** | `63.8` |
| **`128`** | `0.307 ms` | **`0.180 ms`** | `0.442 ms` | **1-Step Dual-LDS `128×128`** | **`1.70×`** | `111.6` |
| `256` | `0.328 ms` | **`0.366 ms`** | `0.431 ms` | 1-Step Dual-LDS `128×128` | `0.89×` | `109.9` |
| **`512`** | `0.765 ms` | `0.703 ms` | **`0.548 ms`** | **2-Step `W8A8`** | **`1.40×`** | `147.0` |
| **`1024`** | `1.296 ms` | `1.790 ms` | **`0.892 ms`** | **2-Step `W8A8`** | **`1.45×`** | `180.6` |
| **`2048`** | `2.655 ms` | `3.644 ms` | **`1.604 ms`** | **2-Step `W8A8`** | **`1.66×`** | **`200.8`** |
| **`4096`** | `5.455 ms` | `7.384 ms` | **`3.354 ms`** | **2-Step `W8A8`** | **`1.63×`** | `192.1` |

### 5.2 各経路の実装要点
* **Decode 経路（`M = 1〜15`）：1-Launch 3-Band Wave32 GEMV**
  * バンド境界が `had_n = 32` 整列のため、Wave32 内の分岐ダイバージェンスは完全ゼロ。
  * 16 KiB `s_tp[4096]` を 1 回ロードして `srdt5b-A` と `srdt4b` で共有、Wave32 `__shfl_up` で `w_prev` 読込ゼロ、内積は `v_dot4_i32_iu8`。
* **小バッチ / MoE / DFlash2 検証経路（`M = 16〜256`）：1-Launch 3-Band 1-Step 融合 `iu8` WMMA**
  * **`M = 16〜64`**：Wave32 が 32 行（`lo=0..15` & `hi=16..31` の 2 WMMA タイル）をデコードし、**わずか 4 命令の `__shfl_xor(..., 16)`（`v_permlanex16_b32`）だけで LDS 転置ゼロのまま WMMA B オペランドへ直結**。スクラッチメモリゼロで **`1.81〜2.85× BF16`**。
  * **`M = 128〜256`**：Dual-LDS `128×128`（`4 N-waves` が `s_B` をデコードすると同時に `4 M-waves` が `s_A` をロード、`25 KiB` LDS）で **`M=128` が `1.70× BF16`（`111.6 TOPS`）**。
* **長文 Prefill 経路（`M ≥ 512`）：2-Step 3-Band Unpack + `torch._int_mm W8A8`**
  * 単一 Word-Major `[K/32, N]` バッファから `0.258 ms`（`466 GB/s`）で Row-Major INT8 スクラッチへ 1-launch 展開し、`torch._int_mm` で **`1.40〜1.66× BF16`（最大 `200.8 TOPS`）**。共有スクラッチは最大層 1 層分（Muse-30B で約 `82 MB`）を使い回す。

---

## 6. 数値規約と検証マイルストーン

### 6.1 数値再現規約（`AGENTS.md` 準拠）
* 評価指標（SQNR / NMSE / KLD / NLL）および参照モードの Hessian 構築・集約には、`Tensor.sum()` / `.mean()` / `@` / `einsum` / バッチ `cumsum` を使用せず、必ず `numeric.sum64` / `sum64_rows` / `dot64` / `mm64` / `mv64` を用いる。
* `fast_fp32` / `fast_fp64` 経路はオプトイン明示とし、参照との一致テストを同時追加する。

### 6.2 実装・検証ロードマップ

| Stage | 内容 | 状況 / 合格基準（R9700 / `gfx1201`） |
|---|---|---|
| **Stage 1a** | **`srdt3b / srdt4b` SWAR Cold-L2 Decode + `32^4` Grid LUT HIP エンコーダ + 2-Step W8A8 Prefill** | **完了（実測達成）**：`srdt4b` `23.60 dB` (`0.48 dB` 差) / Decode **`76.6 µs` (`513.9 GB/s`, `4.24× BF16`)** / Prefill **`1.65× BF16`** (`M=1024–4096`) / 量子化 **`2.24 Mw/s`**（`L06 o_proj` で `SRD-4b` 比 `+0.35 dB`・`4.48×` 高速）。 |
| **Stage 1b** | **`srdt5b-A` (`Tp[4096]` + `8b/quad` SWAR) HIP カーネル実装＆共有スケール＆実 30B 6 モジュール 3-Band 実測** | **完了（実測達成）**：Wave32 `32×32` `__shfl_up` で `max_abs_err = 0.000000e+00`、Cold-L2 Decode **`3.44× BF16`**（`107.5%` 帯域）、共有 `Tp[4096] (s=0.0320)` 確定、実 30B 6 モジュール（460M パラメータ）で 3b (`26.20 dB`)・4b (`32.10 dB`, `val16k KLD 0.00293`) の最良コスパ点を確定。 |
| **Stage 2** | **1-Step 融合 `M < 256`（MoE / DFlash2 / 小バッチ）＋ 3-Band 統合カーネル（`Dense + srdt5b + srdt4b`）** | **完了（実測達成）**：単一 `[K/32, N]` レイアウト＆16 KiB LDS 共有のまま全 3 経路 `max_abs_err = 0` を達成。`M=1: 3.95×` / `M=16: 2.85×` / `M=32: 2.67×` / `M=64: 1.81×` / `M=128: 1.70×` / `M=512..4096: 1.40–1.66× BF16`（最大 `200.8 TOPS`）。 |
| **Stage 3** | **`src/srdt` 本番統合＋全 52 層（416 モジュール）W4A8 スキャン＆動的ビット配分器実装** | **完了（実測達成）**：`src/srd_quark_plugin/` → `src/srdt/` 移行（既存 135 件 + 新規 9 件 = **144 passed**）。`Muse-Glimmer-1.5-30B` 全 52 層実測により `3.95 bpw` で `EXL3-INT8-4bpw` (`4.18 bpw`) を逆転（`0.965×`）、同 `4.18 bpw` で `-26.1%` 誤差削減を確認。 |
| **Stage 4** | **30B フル量子化（`3.95` / `4.18 bpw` 動的配分）＆ 125B MoE（TP=2, `K_shard=320`）E2E 検証** | 4×R9700 で 30B 量子化時間 **`≤ 60 分`**（`v=16` 固定）、Full-Vocab KLD・Pass@1・Decode/Prefill tok/s を `EXL3-INT8-4bpw` と直接 E2E 対決。 |

---

## 7. `Muse-Glimmer-1.5-30B` 全 52 層実測スキャン＆動的ビット配分の知見

`scripts/scan_srdt_allocate.py --scan-model`（前方 hidden-state キャッシュ＋`H128` 回転 `srdt4b` 較正サロゲート `23.6 dB` / `±3.88σ` クリップ）により、**全 52 層・全 416 線形モジュール（`L00..L51`, 25.164B Text パラメータ）** の実測 `delta_kld`・回転後 `W-SQNR`・回転後尖度（kurtosis）を取得した（[srdt_full_layer_scan.json](file:///home/zen/work/SRD/research/results/srdt_muse_30b_scan/srdt_full_layer_scan.json)、所要 `16.7 分`）。

### 7.1 全 52 層スキャンで判明した 3 つの決定的事実

1. **「末尾 2 層（`L50–L51`）保護」は誤り — 実際は全 52 層中もっとも感度が低い最易層**
   * 層合計 `dKLD` は前半 `L00–L11` が **`0.0247〜0.0295`**（Top-10 はすべて `L00–L09`、最難関 `L08 = 0.02950`）である一方、`L12→L51` に向かって単調減衰し、**`L51 = 0.00336`・`L50 = 0.00376`（前半の約 1/8！）** だった。
   * 先入観で末尾層を厚く保護すると、前半激戦層に回すべきビットを浪費する。
2. **回転後外れ値ワースト Top-10 は 10/10 すべて `self_attn.o_proj`**
   * 最悪 4 層：`L44.o_proj`（`22.22 dB, kurt=3.96`）、`L38.o_proj`（`22.31 dB, kurt=3.82`）、`L43.o_proj`（`22.44 dB, kurt=3.94`）、`L30.o_proj`（`22.62 dB, kurt=3.83`）。
   * 前半の `L02.o_proj` (`dKLD=0.00520`) / `L06.o_proj` (`0.00486`) / `L08.o_proj` (`0.00315`) は外れ値＋高感度の二重苦であり、`Dense INT8` または `srdt5b_2d` 保護が必須。
3. **1 ビット投資あたりのリターン密度（`dKLD / 100M params`）が最大 265 倍開く**
   * `self_attn.v_proj`（`L04–L11`: `0.1971`）と `self_attn.k_proj`（`0.1718`）は全 52 層合わせても Text 全体の **わずか `0.70%`（177M）** しかないため、ほぼ全層を **`Dense INT8` (`8.0 bpw`)** にしても全体増分は `+0.028 bpw` に留まり、誤差をほぼゼロ化できる。
   * 一方、後半 `L36–L51` の `mlp.gate_proj` / `mlp.up_proj` は `0.0004〜0.0005`（`v_proj` の 1/400！）であり、ここからビットを回収して `srdt3b` / `srdt3b_1d15m` に落とすことで、前半 `L00–L11` の激戦 MLP や `k/v/o_proj` へ再投資できる。

### 7.2 2 階層ラグランジュ最適配分（`src/srdt/allocator.py`）の実測比較

全 416 モジュール実測 `delta_kld` 上での比較（基準：`EXL3-INT8-4bpw` の `Attn=5b, MLP=4b` = `4.176 bpw`, `Proxy KLD = 0.4141`）：

| プラン | 実効 bpw | Proxy KLD 損失 | vs `EXL3-INT8-4bpw` | 主な割当傾向 |
|---|---:|---:|---:|---|
| `EXL3-INT8-4bpw`（固定配分） | `4.176` | `0.4141` | `1.000×` | Attn=5b, MLP=4b 固定 |
| `SRD-Trellis` 動的 `3.20 bpw` | `3.200` | `1.2060` | `2.913×` | 125B MoE 等 3b 帯向け |
| `SRD-Trellis` 動的 `3.80 bpw` | `3.800` | `0.4825` | `1.165×` | `k/v` 81層 Dense, 後半 MLP 3b |
| **`SRD-Trellis` 動的 `3.95 bpw` ★逆転点** | **`3.950`** | **`0.3998`** | **`0.965×`** | **`-0.23 bpw` 軽く `EXL3-4.18` を逆転** |
| **`SRD-Trellis` 動的 `4.00 bpw`** | **`4.000`** | **`0.3773`** | **`0.911×`** | `-0.18 bpw` かつ誤差 `-8.9%` |
| **`SRD-Trellis` 動的 `4.18 bpw` ★同サイズ最強** | **`4.180`** | **`0.3062`** | **`0.739×`** | **同サイズで誤差 `-26.1%` 削減**（`v_proj` 52/52 Dense, `k_proj` 48/52 Dense, `o_proj` 4 Dense + 45 5b, 前半 MLP 19層 5b, 後半 MLP 29層 3b） |

---

## 8. 設計上の教訓・棄却した案（再発防止メモ）

本仕様の確定までに検証・棄却したアプローチと理由を明記する。

1. **`v=18` 状態幅の既定化 → 棄却（`v=16` 一本に確定）**
   * `srdt4b` において `v=16 → v=18` はエンコード時間がきっちり **4 倍**（30B 50 分 → 3.5 時間）になる一方、4D コードブック `Tp[4096]` で既に球状シェイピング利得の大半を取っているため改善幅は **`+0.05 dB`** に留まりコスパが悪い。`v=16` 固定により `srdt5b-A` の完全 2 バイト境界スライドも例外なく統一できる。
2. **RDNA 4 GPU での完全 0-LUT 強制 → 棄却（16 KiB 固定 `Tp[4096]` を採用）**
   * 0-LUT は SIMD gather が遅い CPU 向けの利点。RDNA 4 では 64 KiB LDS の 1/4（全モデル共通の固定 16 KiB 定数）に `Tp[4096]` を置くことで、SFU・浮動小数点演算ゼロの **`2.25 命令/重み`・`514 GB/s`** と、4D 球状シェイピングによる `ZTCQ Prod` 超え精度を両立できる。
3. **`srdt5b-A` での小スケール `s = 0.0250` → 棄却（`s = 0.0320, sp = 0.96` 共有確定）**
   * 1,024 重みの小サンプルでは裾外れ値がなく `29.57 dB` に見えたが、`131,072` 重みの大規模検証では最大値 `126 × 0.025 = 3.15σ` の裾クリップにより `28.25 dB` へ急落。INT8 で `±4.0σ` をクリップせず表現するには `s ≥ 0.0315σ` が物理的に必須であり、**`s = 0.0320, sp = 0.96`** なら `srdt4b` (`23.55 dB`, 劣化 `0.00 dB`) と `srdt5b-A` (`29.20 dB`) が 1 つの 16 KiB テーブルを完全共有できる。
4. **全層一様の下位行 `3b` 混合による `3.80 bpw` 化 → 棄却（層別・モジュール別動的配分へ切替）**
   * Shannon 限界（`1 bpw = 6.02 dB`）により `-0.38 bpw` だけで理論上 `-2.29 dB` のハンデが生じるうえ、回転・白色化後の同一層内下位行は平均の 50〜70% の感度が残るため、一様 3b 混合では `-2.0〜-3.1 dB` 落ちる。一方、**層・モジュール間で最大 265 倍の感度差がある**ため、後半易層（`L36–L51` MLP）だけを 3b 化する動的配分なら `3.95 bpw` で `EXL3-INT8-4bpw` (`4.18 bpw`) を逆転できる。
5. **その他の棄却案**：
   * 2D 極座標 / 独立ハッシュ / 均一グリッド（層化コセット比 `-1.2 dB` 悪化）
   * 512 B 小 LDS `Φ⁻¹` LUT at `R=4.0`（`3.10σ` 裾クリップで `0.88 dB` 劣化）
   * Mode A 24-bit `R=4.0`（`0.76 dB` かつ 256-way min-plus が重い → `srdt4b` SWAR で全面代替）
   * A8（FWHT128 通過後）への RMS クリッピング（ガウス A8 最適点 `~4.4σ > amax ~3.0σ` のため純粋 `peak / 127.0f` が理論最適）
   * `s_A / s_B` LDS 配列の偶数ストライド `10`（2-way バンクコンフリクトで奇数ストライド `9` より減速 → ストライド `9` 採用）

### 8.1 本番コードマップ（`src/srdt`）
* [src/srdt/kernels/srd_trellis.hip](file:///home/zen/work/SRD/src/srdt/kernels/srd_trellis.hip) — `srdt3b/4b/5b-A` 統一エンコーダ＆3-Band 1-Launch GEMV / WMMA / Dual-LDS `128×128` / Unpack
* [src/srdt/trellis.py](file:///home/zen/work/SRD/src/srdt/trellis.py) — Python API・CPU ビット完全一致参照デコーダ・32 列 Block-LDLQ 量子化器
* [src/srdt/allocator.py](file:///home/zen/work/SRD/src/srdt/allocator.py) — 2 階層ラグランジュ動的ビット配分器
* [scripts/scan_srdt_allocate.py](file:///home/zen/work/SRD/scripts/scan_srdt_allocate.py) — 全層 `W4A8` 難易度スキャナ＆配分計画生成 CLI
* [tests/test_srdt_trellis.py](file:///home/zen/work/SRD/tests/test_srdt_trellis.py) — CPU/GPU ビット一致・3-Band 全経路・TP=2 `K_shard=320`・LDLQ・動的配分器テスト（`9 passed`、全体 `144 passed`）
