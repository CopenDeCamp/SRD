# SRD / SRD-Trellis（`src/srdt`）重み量子化仕様書

**SRD / SRD-Trellis（Seeded Residual Dither / 共有 Seed 層化トレリス）** は、AMD RDNA 4（`gfx1201` / Radeon AI PRO R9700 / Wave32）の `v_dot4_i32_iu8`・`v_wmma_i32_16x16x16_iu8`（W8A8）向けに設計された **`1.5〜5.0 bpw` 静的重み量子化仕様** である（実装パッケージ：[`src/srdt/`](../../src/srdt/)）。

- **現行主力（v2）**：4D コードブック＋6-bit 無桁上がり SWAR ディザへ連続 4D トレリス（`v=16` 固定、Wave32 `32×32` タイル `__shfl_up` 状態引き継ぎ）を融合した **`SRD-Trellis SWAR` ファミリー（`srdt3b / srdt4b / srdt5b-A`）**、低ビット帯用の **Mode A（2D 共有結合 `1.5〜3.0 bpw`）**、および `W8` 保護帯の **ネイティブ Dense INT8**（KV キャッシュは [docs/kv/](../kv/srd_kv_spec.md) へ分離）。
- **レガシー（v1）**：ステートレス `SRD-4b`（§5）。
- **量子化手順・動的ビット配分**: [srd_process.md](./srd_process.md)
- **計測・ベンチマーク記録**: [srd_benchmark.md](./srd_benchmark.md)
- **残作業・ロードマップ**: [srd_todo.md](./srd_todo.md)

---

## 1. 概要・適用範囲・スタック役割分担

- **対象**：LLM 線形層（2D `nn.Linear`）および 3D 分割 MoE Experts（`gate_proj` / `up_proj` / `down_proj`）の重み量子化（Dense / MoE 両対応）。
- **次元制約**：入力次元 `in_features` ($K$) は **32 の倍数**（WMMA 実行時は $M \equiv 0 \pmod{16}$, $N \equiv 0 \pmod{16}$, $K \equiv 0 \pmod{32}$）。

### 1.1 既存方式との比較

| 項目 | EXL3-INT8 v1 (`shelf mul24`, 1D) | ステートレス `SRD` (v1) | **`SRD-Trellis` (v2・本仕様主力)** |
|---|---|---|---|
| **コア構造** | 16-bit 1D トレリス | 32 重みステートレス＋共有 Seed | **16-bit 2D/4D トレリス＋共有 Seed（`v=16` 固定）** |
| **写像テーブル / LUT** | なし（ALU `mul24` + `udot4`） | 16 KiB LDS `Tp[4096]` | **GPU 本番：1〜16 KiB LDS `Tp`＋SWAR 6-bit ディザ（CPU/互換：0-LUT ALU）** |
| **`N(0,1)` 理論限界差 (`131k` 重み, `v=16`)** | `0.72` (3b) / `0.78` (4b) / `1.01 dB` (5b) | `0.88` (3b) / `0.86` (4b) | **`0.40` (2b) / `0.57` (3b) / `0.53` (4b, `T=1024: 0.48`) / `0.90 dB` (5b 共有 `Tp`)** |
| **分数レート (`1.5 / 2.5 bpw`)** | ビット境界が複雑で Decode 減速 | 構造上困難 | **Mode A（2D 共有結合）で整数ビット幅・高速 Decode** |
| **3-Band N-Band** | 行ブロック混合レート可（5b が `0.98 dB` 落ち） | 別カーネル保守が必要 | **`srdt4b` と `srdt5b-A` が同一 16 KiB LDS `Tp[4096]` を完全共有（追加 LDS `0 B`）** |
| **Decode 復元先** | `INT8`（Irwin-Hall-4 `[-128, 123]`） | `INT8`（`signed B`） | **`(s_tp[p] + d) ^ 0x80808080u`（`2.25 inst/w`）→ `4.19–4.24×` (4b) / `5.26×` (3b) / `3.44×` (5b) vs BF16** |
| **長文 Prefill (`M ≥ 512`)** | 2-Step `W8A8` | 1-Step 融合 `W8A8` | **単一 `[K/32, N]` で 1-Step 融合（`M=16..256`）＋ 2-Step `W8A8`（`M≥512`, `1.40–1.66× BF16`, 最大 `200.8 TOPS`）** |

### 1.2 量子化スタック全体の役割分担

| 対象 | 採用方式 | 理由 |
|---|---|---|
| 重み `1.5〜5.0 bpw` | **`SRD-Trellis`（Mode A / Mode B SWAR）** | オフライン Viterbi により Shannon 限界 `0.40〜0.90 dB` 帯＋完全帯域飽和 |
| 重み `W8` / Dense 退避帯 | **ネイティブ Dense INT8** | 上位 1〜2% 外れ値行および極小 `k_proj / v_proj` 用。デコード命令ゼロで最速 |
| KV キャッシュ | **オンライン格子 VQ**（`docs/kv/`） | 推論中の毎トークン即時エンコードには Viterbi 不可 |

---

## 2. 現行主力（v2）：`SRD-Trellis` 数学モデル・コーデック仕様

### 2.1 Mode B（`3.0〜5.0 bpw` 本命）：`SRD-Trellis SWAR`（`srdt3b / srdt4b / srdt5b-A`）

SRD の最大資産（4D k-means コードブック `Tp[4096]` / `Tp_3b[256]` と 6-bit 無桁上がり SWAR 加算ディザ）を継承し、ステートレスな共有 Seed `U` を連続スライディング 4D トレリス（`v = 16` 固定、`srdt3b/4b`: `k_t = 4 bit/quad`、`srdt5b-A`: `k_t = 8 bit/quad`）へ差し替えた統一ファミリー。

#### ペイロード構造（32 重み = 8 quad 単位）
- **`srdt3b`（`R = 3.000 bpw`, 32 重み = `96 bit` = `12 B` = `uint32 + uint2`）**：
  - `stream_t`（`32 bit` = 8 quad × 4-bit `u4`）＋ `priv_u2`（`64 bit` = 8 quad × 8-bit `p8 ∈ [0, 255]`）
  - コードブック：`Tp_3b[256]`（`1 KiB` LDS、`scale_fp16 = 0.035, sp = 0.92`、安全域 `[-95, +95]`）
- **`srdt4b`（`R = 4.000 bpw`, 32 重み = `128 bit` = `16 B` = `1 × uint4` 一括ロード）**：
  - `.x`（`32 bit` = 8 quad × 4-bit `u4`）＋ `.y/.z/.w`（`96 bit` = 8 quad × 12-bit `p12 ∈ [0, 4095]`）
  - コードブック：4D `Tp_biased[4096]`（`16 KiB` LDS、**`srdt4b / srdt5b-A` 完全共有最適点：`scale_fp16 = 0.0320, sp = 0.96`**、安全域 `[-95, +95]`、`PACK_BIAS = 97`）
- **`srdt5b-A`（`R = 5.000 bpw`, 32 重み = `160 bit` = `20 B` = `5 × uint32`）**：
  - `stream_t2`（`uint2 = 64 bit` = 8 quad × **8-bit `u8` MSB 優先パック、1 quad = 1 byte**）＋ `priv_m0` (`uint32`) ＋ `priv_m12` (`uint2`)（計 `96 bit` = 8 quad × 12-bit `p12`、`srdt4b` と完全同一）
  - **`v = 16` 固定 × `k_t = 8 bit/quad`**：状態遷移が `s_t = (u_{t-1} << 8) | u_t` の **完全 2 バイト境界スライド窓** になり、1 シフトで状態抽出が完了。
  - コードブック：**`srdt4b` と完全同一の 16 KiB `Tp[4096]`（`scale_fp16 = 0.0320, sp = 0.96`）を追加 LDS `0 B` で共有**（`131,072` 重み大規模検証で `srdt4b` 劣化 `0.00 dB`・`srdt5b-A` `29.20 dB` を同時達成）。

#### Wave32 `32×32` タイル規約（`v = 16` 固定・`__shfl_up` 状態引き継ぎ）
- 各 `32 行 × 32 列`（`1,024` 重み = `256` quad）を独立した 1 本の `v = 16` 連続トレリスとする。
- Decode GEMV では Wave32 のレーン `l` (`0..31`) が直前レーンの終端状態を **1 命令の `__shfl_up`（1 cycle / 32 重み）** で受け取るため、`w_prev` のグローバル読込ゼロ・32 列 Block-LDLQ と 100% 整合・`had_n = 32` N-band と 100% 整合・任意 TP `K_shard`（32 の倍数、`K_shard = 320` 含む）でトレリス分断ゼロ（`T_q = 256` の立ち上がり損失は `0.01〜0.04 dB`）。

#### 共通 SWAR 復号式（4 重みあたり 9 命令 = `2.25 inst/w`、FP/SFU 完全ゼロ）
```cpp
// srdt3b / srdt4b (k_t = 4): hi = (hi << 4) | (lo >> 28); lo <<= 4; uint32_t st = hi & 0xFFFFu;
// srdt5b-A        (k_t = 8): uint32_t st = ((uint32_t)u_prev << 8) | (uint32_t)u_curr;
uint32_t h = __umul24(st ^ pos, 0x9E3779u);
uint32_t d = (h & 0x3Fu) | (((h >> 6) & 0x3Fu) << 8)
           | (((h >> 12) & 0x3Fu) << 16) | (((h >> 18) & 0x3Fu) << 24);
int32_t wq = (int32_t)((s_tp[p] + d) ^ 0x80808080u);  // 無桁上がり SWAR 復号 -> signed INT8 [-126, +127]
acc = __builtin_amdgcn_sudot4(true, wq, true, xq, acc, false);
```

#### 高速 GPU エンコード（`32^4` Grid LUT 流用）
- 各トレリス状態 $s$ の残差 $r = x_t - d(s)$ に対する `Tp[4096]` 最近傍探索を既存 `SRD_NU32_EDGES`（`32^4` Grid LUT, `k_grid = 2`）で O(1) 化（全 4,096 厳密探索との差 `0.01 dB`、`k_grid = 2/4/8` は `0.00 dB` 一致）。
- `srdt5b-A` もディザ `d(s_next)` が遷移先状態のみに依存するため、`256` グループの 256-way `min`（計 `65,536` 比較）＋ Grid LUT 参照 `65,536` 回のみで完結する。
- 実測エンコード速度（1×R9700, `v=16, k_grid=2`）：`srdt3b` **`2.55 Mw/s`** / `srdt4b` **`2.24〜2.42 Mw/s`**（旧 `SRD-4b quality` 比 **`4.5×`**）/ `srdt5b-A` **`1.37 Mw/s`**。

### 2.2 Mode A（`1.5〜3.0 bpw` 低ビット・分数レート）：2D 共有結合トレリス（`T16`）＋タイル共有 Seed

低ビット帯および分数ビット帯（`1.5 / 2.0 / 2.5 / 3.0 bpw`）の主力モード。1 ステップで 2 重み（`V = 2`）を生成する。

- **状態数・遷移**：常に `2^16 = 65,536` 状態（`T16`）。1 ペアあたり `k_pair = 2R ∈ {3, 4, 5, 6}` bit をシフトイン（総窓幅 `16 + k_pair` bit）。
- **共有結合分割**（2 つの 16-bit 状態 `s0, s1` で新ビット `new` と中位 `16 - 2·k_pair` bit を共有）：
  - `old (16b) = [old_hi (k_pair) | old_lo_top (16 - 2·k_pair) | old_lo_bot (k_pair)]`
  - `next (16b) = [old_lo_top | old_lo_bot | new (k_pair)]`
  - Weight 0 用窓 `s0 = [old_hi | old_lo_top | new]`、Weight 1 用窓 `s1 = [old_lo_top | old_lo_bot | new]`（共有 `16 - k_pair` bit：`R=2.0` で 12b、`R=3.0` で 10b）。
- **Viterbi 更新（min-plus 結合）**：
  $$\text{cost}_{\text{next}}(\text{lo\_top}, \text{lo\_bot}, \text{new}) = e_1(\text{lo\_top}, \text{lo\_bot}, \text{new}) + \min_{\text{hi} \in [0, 2^{k_{\text{pair}}})} \Big[\text{cost}_{\text{old}}(\text{hi}, \text{lo\_top}, \text{lo\_bot}) + e_0(\text{hi}, \text{lo\_top}, \text{new})\Big]$$
- **タイル共有 Seed（`b_seed`）**：1 スーパーブロック（`T = 256` または `512` 重み）あたり **`b_seed = 5` bit（32 候補）**（高速プリセットは `b_seed = 3`）。レートコスト `0.0098〜0.0195 bpw`、デコード時はタイル先頭 1 XOR のみ（速度低下ゼロ）で正味 **`+0.13 dB` (`R=2`)〜`+0.47 dB` (`R=4`)** 改善。
- ※ `R > 3.0` では 256-way min-plus が重く精度も劣るため、**`R ≥ 3.0` の標準は §2.1 の Mode B（`SRD-Trellis SWAR`）** を用いる。

### 2.3 0-LUT ALU 写像（CPU / 移植互換補完）

GPU 本番では §2.1 の LDS `Tp` を用いるが、完全 0 B LUT / CPU 移植環境向けに同一ビットストリーム構造（Mode A / Mode B-Strat）で復元できる ALU 写像を定義する：

1. **24-bit 整数ハッシュ（`v_mul_u32_u24` = 1 cycle）**：
   ```cpp
   uint32_t h = key & 0xFFFFFFu;
   h = __umul24(h ^ (h >> 11), 0x9E3779u) & 0xFFFFFFu;
   // 高精度モード（Mode B / R>=3）のみ 2 段目追加:
   // h = __umul24(h ^ (h >> 12), 0x85EBCDu) & 0xFFFFFFu;
   float u = ((float)h + 0.5f) * (1.0f / 16777216.0f);
   ```
2. **逆正規写像 $\Phi^{-1}(p)$（ZERO LUT / ZERO `logf` / ZERO `sqrtf`）**：
   - 高速用（`R ≤ 4.0 bpw`, 5-FMA + 1 `rcp` Padé `[2,2]`, SQNR `42.28 dB`）：
     $$x = 2p - 1,\quad y = \sigma_c \cdot x \cdot \frac{1.2429544 - 1.6490229 x^2 + 0.42795192 x^4}{1 - 1.5953665 x^2 + 0.60178959 x^4}, \quad \sigma_c = \sqrt{1 - 2^{-2R}}$$
   - 高精度用（`R > 4.0 bpw`, Zero-SFU IEEE-754 `log2` + 6-FMA 多項式, SQNR `> 80 dB`）：$q = 4p(1-p)$ の IEEE-754 ビット展開から分岐ゼロの 6 次多項式で近似。
3. **Signed INT8 量子化**：$q = \mathrm{clamp}(\mathrm{round}(y \cdot 127.0 / c_{\text{clip}}), -127, +127)$（$c_{\text{clip}} = 4.4$、INT8 表現 SQNR `~42 dB`）。
4. **Mode B-Strat（`4 KiB` LDS `int8[4096]` / 0-LUT 互換）**：`k_t = 1 bit/w`＋非符号化ビット `stream_m` による層化コセット（`2D v=16 R=4.0: 0.42 dB`, `R=5.0: 0.41 dB`）。

### 2.4 モード選択基準

| ビット帯 | 既定モード | 状態幅 `v` | 共有 Seed | R9700 実測（精度 / Decode） |
|---|---|---|---|---|
| `1.5〜2.5 bpw` | **Mode A（2D 共有結合）** | `16` | `5 bit / SB` | `2.0b: 11.64 dB` (`0.40 dB` 差, 1-seed) |
| `3.0 bpw` | **Mode B（`srdt3b` SWAR）** / Mode A | `16` | `0`（任意 `5`） | `17.49 dB` (`0.57 dB` 差) / **`5.26× BF16`** (`61.8 µs`) |
| `4.0 bpw` | **Mode B（`srdt4b` SWAR）** | `16` | `0` | **`23.55 dB`** (`0.53 dB` 差, `T=1024: 23.61 / 0.48`) / **`4.19–4.24× BF16`** / `2.42 Mw/s` |
| **`5.0 bpw`** | **Mode B（`srdt5b-A` SWAR）** | `16` | `0` | **`29.20 dB`** (`0.90 dB` 差, `Tp[4096]` 共有) / **`3.44× BF16`** / `1.37 Mw/s` |
| 保護帯（上位 1–2% / `k,v`） | **Dense INT8** | — | — | デコード命令ゼロ |

---

## 3. RDNA 4 (`gfx1201`) バイナリレイアウト・TP 分割・3 経路推論ディスパッチ

### 3.1 テンソル配置（Word-Major `[K/32, N]` 128B コアレスド）

全 3 推論経路（GEMV / 1-Step 融合 WMMA / 2-Step Unpack）が **単一の `[K/32, N]` Word-Major 重みバッファ（重み重複ゼロ・再パックゼロ）** を共有する：

- **Mode B（`SRD-Trellis SWAR`）**：
  - `srdt3b`（`12 B / 32w`）：`stream_t`: `uint32[K/32, N]` ＋ `priv_u2`: `uint2[K/32, N]`（8 quad × 8-bit `p8`）
  - `srdt4b`（`16 B / 32w`）：`payload_u4`: `uint4[K/32, N]`（`.x = stream_t`, `.y/.z/.w = 8 × 12-bit p12`、単一 128-bit ロード）
  - `srdt5b-A`（`20 B / 32w`）：`stream_t2`: `uint2[K/32, N]`（8 quad × 1-byte `u8`）＋ `priv_u3`: `uint32[K/32, 3, N]`（`srdt4b` と完全同一の `8 × 12-bit p12`）
- **Mode A / Mode B-Strat**：
  - Mode A：`payload_2d[K_tiles, N]`（Word-major、Wave32 が隣接 32 行を 128B 連続読込）
  - Mode B-Strat：`stream_t`: `uint32[K/32, N]` ＋ `stream_m`: `uint32[K/32, k_u, N]`
- **共通メタデータ**：`seeds: uint8[N_sb]`（Mode A 任意）、`row_scales: fp16[N]`、`band_perm` / `band_offsets`（上位 Dense INT8 → 中位トレリス → ベーストレリスの連続 3 区分）。

### 3.2 TP 分割規約（1:1 分割保証）
- **Col-parallel（`q / k / v / gate / up`、N 軸分割）**：3-band の各バンド境界を `32 × TP` 行アライメントに揃えて分割（Plan A、`dense_shards = TP`）。
- **Row-parallel（`o / down`、K 軸分割）**：`had_k = 128`（`K_shard % 128 == 0`）または `had_k = 64`（`K = 640 → TP=2 K_shard = 320` 等）。Wave32 `32×32` タイル（`N` 方向トレリス）は `K` 軸 32 列ごとに完全独立のため、任意 `K_shard % 32 == 0` でトレリス分断ゼロ。

### 3.3 3 経路自動ディスパッチ仕様（全 3 経路・全 3 バンド `max_abs_err = 0` 検証済み）

| トークン数 `M` | 選択経路 | 実装要点 |
|---|---|---|
| **`M = 1〜15`**（Decode） | **1-Launch 3-Band Wave32 GEMV** | `had_n=32` 整列により Wave 内分岐ゼロ。16 KiB `s_tp[4096]` を 1 回ロードして `srdt5b-A / srdt4b` で共有、Wave32 `__shfl_up` で `w_prev` 読込ゼロ、内積は `v_dot4_i32_iu8`（Split-K `sk=4..8`）。 |
| **`M = 16〜64`**（MoE / DFlash2） | **1-Launch 3-Band 1-Step 融合 `iu8` WMMA** | Wave32 が 32 行（2 WMMA タイル）を復号し、**わずか 4 命令の `__shfl_xor(..., 16)`（`v_permlanex16_b32`）のみで LDS 転置ゼロのまま WMMA B へ直結**。スクラッチゼロで `1.81〜2.85× BF16`。 |
| **`M = 128〜256`**（中バッチ） | **1-Step Dual-LDS `128×128` WMMA** | `4 N-waves` が `s_B` を復号しつつ `4 M-waves` が `s_A` をロード（`25 KiB` LDS、バンクコンフリクト回避のため**奇数ストライド `9`** 採用）。`M=128` で `1.70× BF16`（`111.6 TOPS`）。 |
| **`M ≥ 512`**（長文 Prefill） | **2-Step 3-Band Unpack + `torch._int_mm W8A8`** | 単一 `[K/32, N]` バッファから `0.199–0.258 ms` で Row-Major INT8 スクラッチ（最大層 1 層分・Muse-30B で約 `82 MB` を全層共有）へ 1-launch 展開し、`W8A8` GEMM で `1.40〜1.66× BF16`（最大 **`200.8 TOPS`**）。 |

---

## 4. 共通前処理・スケーリング・両側 Hadamard 回転・3-Band N-banding

### 4.1 スケーリング方式

| `scale_mode` | `scales` 形状（$N_{\mathrm{srd}}$ 行） | 格納型 | 概要 |
|---|---|---|---|
| `per_channel`（既定） | `[N_srd]` | `fp16` / `fp32` | 出力行ごとのスケール |
| `per_128` | `[N_srd, K // group_size]` | `fp16` / `fp32` | グループ単位スケール（`group_size` は 32 の倍数） |
| `fixed` | `[1]` | `fp16` / `fp32` | 層共通スカラー `base_scale` |

任意の入力チャネルバランシング `s_in[K]`（`float32`、既定クリップ `[0.25, 4.0]`）をサポート。

### 4.2 活性化前処理（平均引き・$\sqrt{\sigma}$ 白色化）・両側 Hadamard 回転・A8 ポリシー

正規化 Sylvester Hadamard 行列 $H_n$（$H_n^\top = H_n, H_n^2 = I$）と共通前処理（`use_act_whitening=True`）の変換式：

$$
Y = \Bigl((X - \mathbf{1}\mu^\top) D^{-1} H_K^\top \cdot (H_K D W H_N)\Bigr) H_N^\top + \mathbf{1}(\mu^\top W)
$$

- **平均引き（$\mu$）**：入力から $\mu$ をオンライン減算し、$\mathrm{mean\_bias} = \mu^\top W$ を Epilogue 末尾（`had_n`・`sv` の後）にバイアス加算（追加 GEMM ゼロ）。
- **$\sqrt{\sigma}$ 白色化（死んだチャネル保護クランプ必須）**：
  $$
  \sigma_{\mathrm{med}} = \max\bigl(\mathrm{median}(\sigma),\ 10^{-4}\bigr), \quad
  \sigma_{\mathrm{floor}} = \max\bigl(0.05 \cdot \sigma_{\mathrm{med}},\ 10^{-4}\bigr), \quad
  d_k = \sqrt{\frac{\max(\sigma_k,\ \sigma_{\mathrm{floor}})}{\sigma_{\mathrm{med}}}}
  $$
  純粋符号 `su[k] ∈ {-1, +1}` へ `su_whitened[k] = su[k] / d_k` を合成して格納型（FP16 / FP32）へ丸め、**丸め後の実効値の逆数**を重み側 $DW$ へ吸収する。
- **許容 `(had_k, had_n)` ペア（7 種）**：`(128, 128)`, `(128, 64)`, `(128, 32)`, `(128, 16)`, `(64, 64)`, `(64, 32)`, `(64, 16)`（`K_shard=320` 時は `had_k=64`）。
- **決定論的符号ベクトル**：SHA-256 カウンタ PRNG（プレフィックス `srd_hadamard_v1:{seed}:{tag}:`、LSB 順）。
- **A8 活性化量子化ポリシー**：FWHT128 通過後のガウス活性化（`amax ≈ 3.0σ`）に対する INT8（`[-127, +127]`）の MSE 最適クリップ点は $\alpha^* \approx 4.3\text{–}4.5\sigma > 3.0\sigma$ のため、**RMS クリッピングは行わず純粋 `amax / 127.0f` を既定とする**。
- **推論演算順**：
  1. 入力バランシング／平均引き：$x_{\mathrm{bal}} = (x - \mu) \oslash s_{\mathrm{in}}$
  2. 入力回転（`had_k > 1`）：$x' = (x_{\mathrm{bal}} \odot s_u) H_K^\top$ → A8 量子化（`amax / 127.0f`）
  3. 量子化線形積：$y_{\mathrm{rot}} = x' \hat{W}_{\mathrm{rot}}^\top$（Dense INT8 → 中位トレリス → ベーストレリスの 3 帯域）
  4. 出力逆回転（`had_n > 1`）：$y_{\mathrm{perm}} = (y_{\mathrm{rot}} H_N) \odot s_v$
  5. 行順復元・バイアス加算：$y = y_{\mathrm{perm}}[:, \mathrm{inv\_row\_perm}] + \mathrm{mean\_bias} + b$

### 4.3 3-Band N-banding（出力感度別 3 帯域分割）

出力行感度 $\mathrm{diag}(H_O)$（YAQA 損失スコア等）に基づき、**極端な高感度行（上位 1〜2%）だけを Dense INT8 へ退避し、次点 10〜24% に `+1 bpw` トレリス（`srdt4b` / `srdt5b-A`）を割り当てる 3-Band 構成**を標準とする。

- **アライメント規則**：全帯幅は $a \cdot h$（$a = \mathrm{had\_n}$ 既定 `32`、回転なし時 `16`、Col-parallel 時は `a * TP`）の倍数に揃え、$H_{\mathrm{had\_n}}$ ブロック境界を跨ぐ誤差漏洩を防ぐ。
- **標準 3-Band プリセット一覧**：

| プリセット名 | 構成（Dense INT8 / 中位トレリス / ベース） | 実効 bpw 目安 | 想定用途 |
|---|---|---|---|
| `v2-2.0b-3band` | `0.5–1% INT8` + `15% Mode A (2.5–3.0b)` + `84% Mode A (1.75–2.0b)` | `~2.00–2.15` | 極限圧縮・大容量 MoE |
| `v2-2.6b-3band` | `1% INT8` + `15–20% srdt3b` + `80% Mode A (2.25–2.5b)` | `~2.55–2.75` | 125B MoE → 2×R9700 (64 GiB) |
| `v2-3.3b-3band` *(★3b 最良)* | `2% INT8` + `20% srdt4b` + `78% srdt3b`（タイト枠：`1% D + 15% 4b = 3.20`） | `3.297` | 3b 帯主力（実 30B `val16k KLD -32%`） |
| **`v2-4.24b-3band`** *(★4b 最良)* | **`1% INT8` + `20% srdt5b-A` + `79% srdt4b`**（`Tp[4096]` 16 KiB 共有） | **`4.239`** | 4b 帯主力（実 30B `32.10 dB / val16k 0.00293`） |
| `v2-4.32b-hi` | `2% INT8` + `24% srdt5b-A` + `74% srdt4b`（`Tp[4096]` 16 KiB 共有） | `4.317` | 4b 高精度層向け |
| `v2-4.2b-attn5b` | `self_attn` / `shared_expert` 全体 `srdt5b-A` + 他層 `1% INT8 + srdt4b` | `~4.15–4.35` | レイヤー保護プリセット（動的配分併用可） |

---

## 5. レガシー（v1）：ステートレス `SRD-4b` 16 B 仕様（既存互換）

既存の `srd_v1` チェックポイントおよびステートレス `SRDLinear`（`src/srdt/kernels/srd.hip`）との互換仕様を保持する。

### 5.1 ブロック構成・定数・プリセット
- 1 ブロック = `32` 重み = `8` グループ（前半 4 グループ `half A` / 後半 4 グループ `half B`）、ペイロード `16 B`（`4 × uint32`）。
- 復元式：$\hat{q}_{g,j} = T_p[p_g, j] + (d(s_h, q)_j - 31) \in [-126, +127]$、`CODEBOOK_SIZE = 4096`、`DITHER_BIAS = 31`、`DITHER_MAX = 63`、`TP_MIN/MAX = -95/+95`、`PACK_BIAS = 97`（`Tp_biased[4096] = 16 KiB` LDS）。
- 基準プリセット（400 万サンプル 4D k-means, `seed=1103`, 60 iter）：
  - `raw0`（既定）：`dmode=0`, `base_scale=float16(0.030)`, `sp=0.90`
  - `raw2`：`dmode=1`, `base_scale=float16(0.031707763671875)`, `sp=0.89`, ディザ `>> 2`

### 5.2 16 B 対称 WMMA レイアウト・SWAR 復号・エンコーダプリセット
- `w0 = U`（`local_a` 10b | `shared_g` 12b | `local_b` 10b → $s_A = U \mathbin{\&} \texttt{0x3FFFFF}, s_B = U \gg 10$）
- `w1 = p[0] | (p[1] << 12) | ((p[4] & 0xFF) << 24)`
- `w2 = ((p[4] >> 8) & 0xF) | (p[5] << 4) | (((p[6] >> 8) & 0xF) << 16) | (p[7] << 20)`
- `w3 = p[2] | (p[3] << 12) | ((p[6] & 0xFF) << 24)`
- 乗数 $M_0 = (\texttt{0x9E3779u}, \texttt{0x85EBCDu}, \texttt{0xC2B2AFu}, \texttt{0x6B43A9u})$、`u8x4 = s_tp[p_g] + d`、`i8x4 = u8x4 ^ 0x80808080u`（`signed B` 一本化、`row_sum_A` 不要）。
- GPU タイル：`[N_srd // 16, K // 32, 16, 4]`（`256 B`）。
- `FAST_ENCODER_PRESETS`：`quality` (`k_grid=2, K_g_target=768, refine_M=4`) / `balanced` (`k_grid=2, K_g_target=512, refine_M=4`) / `fast` (`k_grid=1, K_g_target=256, refine_M=4`)（すべて `G_lim=4096, A_lim=B_lim=1024`）。

---

## 6. チェックポイント保存形式（`srd_v1` / `srdt`）

### 6.1 ディレクトリ構成

| ファイル名 | 必須 | 内容 |
|---|---|---|
| `srd_model.safetensors` | 必須 | 共有コードブック、全量子化層テンソル、および非量子化コア層（`metadata={"format": "srd_v1"}`） |
| `srd_config.json` | 必須 | フォーマットバージョン・コーデック設定・各層メタデータ・分離ファイル一覧 |
| `engram.safetensors` | 任意 | 分離出力した PLE N-gram（Engram）テーブル（`kind="engram"`） |
| `mtp.safetensors` | 任意 | 分離出力した Multi-Token Prediction 層（`kind="mtp"`） |
| `vision.safetensors` | 任意 | 分離出力した VLM 視覚エンコーダ／プロジェクタ（`kind="vision"`） |

### 6.2 テンソルキー一覧（`srd_model.safetensors`）

**共有コードブック（モデル共通・1 組）**

| キー | 形状 | dtype | 説明 |
|---|---|---|---|
| `srd.tp_biased` | `[4096]` | `int32` | バイアス済み `uint8x4` コードブック（`Tp + 97`、`srdt4b/5b-A` 共有時は `s=0.0320, sp=0.96`） |
| `srd.tp_i8` | `[4096, 4]` | `int8` | 符号付き元コードブック（`[-95, +95]`） |

**2D 量子化層（プレフィックス `{name}`）**

| キー | 形状 | dtype | 条件 |
|---|---|---|---|
| `{name}.weight_payload` | `[N_srd, K // 32, 4]`（`srdt` は `[K // 32, N]` Word-major 拡張予定） | `int32` | 必須 |
| `{name}.scales` | `[N_srd]` / `[N_srd, K // G]` / `[1]` | `fp16` / `fp32` | 必須（異種帯時はプレースホルダ `[1]`） |
| `{name}.band_scales_{i}` | 帯 `i` のスケール形状 | `fp16` / `fp32` | `heterogeneous_bands == true` 時 |
| `{name}.s_in` | `[K]` | `fp32` | `has_s_in == true` 時 |
| `{name}.su` / `{name}.sv` | `[K]` / `[N]` | `fp16` / `fp32` | 回転有効時 |
| `{name}.act_mu` / `{name}.mean_bias` | `[K]` / `[N]` | `fp32` | `use_act_whitening == true` 時 |
| `{name}.dense_q_i8` / `{name}.dense_scales` | `[N_dense, K]` / `[N_dense]` | `int8` / `fp16` | `dense_rows > 0` 時 |
| `{name}.inv_row_perm` | `[N]` | `int64` | `has_inv_row_perm == true` 時 |
| `{name}.bias` | `[N]` | 元 dtype | バイアスあり時 |

**3D 分割 MoE Experts（プレフィックス `{name}.{gate_proj|up_proj|down_proj}`）**：上記 2D キーの先頭次元に `E = num_experts` を付与。

### 6.3 `srd_config.json` スキーマ（`srd_v1` 基準）

```json
{
  "format_version": "srd_v1",
  "codec": { "...": "SRDConfig.to_dict()" },
  "codebook_size": 4096,
  "quantized_layers": {
    "<layer_name>": {
      "in_features": 4096,
      "out_features": 4096,
      "dmode": 0,
      "scale_mode": "per_channel",
      "scale_dtype": "fp16",
      "rot_scale_dtype": "fp16",
      "group_size": 128,
      "has_s_in": false,
      "has_bias": false,
      "had_k": 128,
      "had_n": 32,
      "has_su": true,
      "has_sv": true,
      "dense_rows": 64,
      "has_inv_row_perm": true,
      "band_meta": [],
      "band_align": 32,
      "heterogeneous_bands": false,
      "effective_bpw": 4.239
    }
  },
  "quantized_experts": {},
  "other_keys": []
}
```

---

## 7. 数値規約・設計上の教訓（棄却案）・本番コードマップ

### 7.1 数値規約と再現性保証（`AGENTS.md` 準拠）
- **順序固定 FP64 集約（`math_mode="exact"` 既定）**：スケール計算・Hadamard 回転・Hessian 構築・感度集計・評価指標のすべての浮動小数集約は、`Tensor.sum()` / `.mean()` / `@` / `einsum` / バッチ `cumsum` を禁止し、`numeric.sum64` / `sum64_rows` / `dot64` / `mm64` / `mv64`（CPU/GPU 0-ULP 一致の昇順 FP64 和・GEMM）を用いる。
- `fast_fp32` / `fast_fp64` 経路はオプトイン明示とし、参照との一致テストを同時追加する。
- **復号経路 bit 一致**：独立 Python 参照デコーダ・NumPy デコーダ・HIP 単独デコーダ・3-Band 3 経路（GEMV / 1-Step WMMA / 2-Step Unpack）はすべて `max_diff = 0` で完全一致する。

### 7.2 設計上の教訓・棄却した案（再発防止メモ）
1. **`v=18` 状態幅の既定化 → 棄却（`v=16` 一本に確定）**：`v=16 → v=18` はエンコード時間が **4 倍**（30B 50 分 → 3.5 時間）になる一方、`Tp[4096]` で球状シェイピング利得の大半を既に獲得済みのため改善は **`+0.05 dB`** に留まる。`v=16` 固定により `srdt5b-A` の完全 2 バイト境界スライドも統一できる。
2. **RDNA 4 GPU での完全 0-LUT 強制 → 棄却（16 KiB 固定 `Tp[4096]` を採用）**：0-LUT は SIMD gather が遅い CPU 向けの利点。RDNA 4 では 64 KiB LDS の 1/4 に固定 `Tp[4096]` を常駐させることで SFU/FP ゼロの **`2.25 inst/w`・`514 GB/s`** と `ZTCQ Prod` 超え精度を両立できる。
3. **`srdt5b-A` での小スケール `s = 0.0250` → 棄却（`s = 0.0320, sp = 0.96` 共有確定）**：1,024 重みの小サンプルでは `29.57 dB` に見えたが、`131,072` 重みでは最大値 `126 × 0.025 = 3.15σ` の裾クリップにより `28.25 dB` へ急落。INT8 で `±4.0σ` を無クリップ表現するには `s ≥ 0.0315σ` が物理的に必須であり、`s = 0.0320, sp = 0.96` なら `srdt4b` (`23.55 dB`, 劣化 `0.00 dB`) と `srdt5b-A` (`29.20 dB`) が同一 16 KiB テーブルを完全共有できる。
4. **全層一様の下位行 `3b` 混合による `3.80 bpw` 化 → 棄却（層別・モジュール別動的配分へ切替）**：回転・白色化後の同一層内下位行は平均の 50〜70% の感度が残るため一様 3b 混合は `-2.0〜-3.1 dB` 落ちる。一方、**層・モジュール間では最大 265 倍の感度差がある**ため、後半易層（`L36–L51` MLP）のみを 3b 化する動的配分なら `3.95 bpw` で `EXL3-INT8-4bpw` (`4.18 bpw`) を逆転できる。
5. **その他の棄却案**：
   - 単純 2D 10-bit VQ (`1024` エントリ、トレリスなし：`25.05 dB` に留まり 4 dB の整形損) / 2D 極座標 / 独立ハッシュ / 均一グリッド
   - 512 B 小 LDS `Φ⁻¹` LUT at `R=4.0`（`3.10σ` 裾クリップで `0.88 dB` 劣化）
   - Mode A 24-bit `R=4.0`（`0.76 dB` かつ 256-way min-plus が重い → `srdt4b` SWAR で全面代替）
   - FWHT128 通過後 A8 への RMS クリッピング（$\alpha^* \approx 4.4\sigma > \text{amax}\approx 3.0\sigma$ のため純粋 `peak / 127.0f` が最適）
   - Dual-LDS `s_A / s_B` 配列の偶数ストライド `10`（2-way バンクコンフリクト → 奇数ストライド `9` 採用）

### 7.3 本番コードマップ（`src/srdt/`）
- [`src/srdt/kernels/srd_trellis.hip`](../../src/srdt/kernels/srd_trellis.hip) — `srdt3b/4b/5b-A` 統一エンコーダ＆3-Band 1-Launch GEMV / WMMA / Dual-LDS `128×128` / Unpack
- [`src/srdt/trellis.py`](../../src/srdt/trellis.py) — Python API・CPU ビット完全一致参照デコーダ・32 列 Block-LDLQ 量子化器
- [`src/srdt/allocator.py`](../../src/srdt/allocator.py) — 2 階層ラグランジュ動的ビット配分器
- [`scripts/scan_srdt_allocate.py`](../../scripts/scan_srdt_allocate.py) — 全層 `W4A8` 難易度スキャナ＆配分計画生成 CLI
- [`tests/test_srdt_trellis.py`](../../tests/test_srdt_trellis.py) — CPU/GPU ビット一致・3-Band 全経路・TP=2 `K_shard=320`・LDLQ・動的配分器テスト（`9 passed`、スイート全体 `144 passed`）

---

## 8. 関連ドキュメント

- 量子化手順・動的ビット配分：[srd_process.md](./srd_process.md)
- 計測・ベンチマーク記録：[srd_benchmark.md](./srd_benchmark.md)
- 残作業・ロードマップ：[srd_todo.md](./srd_todo.md)
- KV キャッシュ量子化仕様（`SRD-KV`）：[srd_kv_spec.md](../kv/srd_kv_spec.md)
