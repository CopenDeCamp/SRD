# SRD W4A4 ハイブリッド拡張仕様書（`Raw-INT4` / `SRD-3b` + `SRD-4b`・`gfx1201`）

本書は、AMD RDNA4（`gfx1201` / Wave32）の `v_wmma_i32_16x16x32_iu4`（`iu8` 比 2× 理論 TOPS）を中盤〜後半の低感度 MLP 層へ部分適用し、高精度保護層を `SRD-4b`（`iu8` WMMA）で担う **W4A4 / W8A8 ハイブリッド重み量子化仕様（v2.4）** を定義する。

- **コア仕様（`SRD-4b`・共通前処理・`srd_v1`）**: [srd_spec.md](./srd_spec.md)
- **量子化手順（2-Pass 構築・N-banding・Plan A・STE）**: [srd_process.md](./srd_process.md)
- **計測・ベンチマーク記録（全実測表・Step 1〜C・`SRD-2.5b` 凍結根拠）**: [srd_benchmark.md](./srd_benchmark.md)
- **残作業・Pass 2 分岐ゲート**: [srd_todo.md](./srd_todo.md)

---

## 1. 背景と 3 ティア構成（v2.4 確定版）

従来の 4 bpw クラス W4A8（`v_wmma_i32_16x16x16_iu8`）では、小バッチ（Decode）が GDDR6 帯域律速、大バッチ（Prefill）が `iu8` WMMA 演算天井に張り付く。本仕様では、誤差蓄積の少ない中盤〜後半 MLP に `iu4` WMMA（W4A4）を部分適用しつつ、先頭・末尾・Attention・高感度層を `SRD-4b`（W8A8）で保護する。

| ティア | 格納形式 | WMMA 実行 | N-band 保護 (`W8A8` Dense INT8) | 実効 bpw（メタ込目安） | 理論 WMMA 比 (`iu8`=1×) | 役割・ステータス |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **`Raw-INT4`** *(主力 W4A4)* | **生 signed `i4` `[-8, +7]` 直接格納**（`4.000 bpw`, `per-ch` FP16 スケール） | **W4A4** (`iu4`) | **4%（パレート最適点）** | **4.169 bpw** (`4.171`) | **1.92×** *(復号 0・LDS 0 B)* | **主力（v2.4 採用）**：中盤〜後半 MLP（最良 95 mods = 50.2%）。STE 再量子化ギャップ **`0.000`** |
| **`SRD-4b`** *(主力保護層)* | 4.000 bpw SRD → `i8`（256 段階 VQ、詳細は [srd_spec.md](./srd_spec.md)） | **W8A8** (`iu8`) | 2%（ボトルネック 4%）/ 先頭・高感度 15%（25%） | 4.08〜4.17 bpw *(25% 層 5.00 bpw)* | **1.00×** | **保護層（実装済）**：先頭・前半高感度・末尾・Attention 全体・地雷 `down_proj` |
| **`SRD-3b`** *(Decode 特化オプション)* | 3.000 bpw SRD → **`i8`（`W3A8` 推奨）** ※`i4` W4A4 併用非推奨 | **W3A8** (`iu8`) | 6〜8%（ボトルネック 10%） | 3.30〜3.40 bpw | 1.00× *(Decode 帯域 +22%)* | **オプション**：3-bit 重みと `A4` の併用は二重劣化するため、3-bit VQ 時は活性化 `A8` を必須とする |
| **`SRD-2.5b`** | 2.500 bpw SRD → `i4` | W4A4 (`iu4`) | 12% 検証済 | 3.16 bpw | 1.79× | **凍結（PoC 不採用）**：Draft / 超低ビット QAT 実験候補のみ |

> **v2.4 役割分担原則**：
> - **Prefill 加速（`A4` / `iu4` 2× WMMA）**：`Raw-INT4 per-ch + 4% Dense`（`4.171 bpw / 1.92×`）に限定する。
> - **高精度保護（`A8` / `iu8` WMMA）**：同帯域で 256 段階 INT8 復元できる `SRD-4b`（[srd_spec.md](./srd_spec.md)）。
> - **Decode 帯域圧縮（3-bit VQ）**：`SRD-3b` は **`A8`（`W3A8`）** とのみ併用する。

---

## 2. 主力 W4A4：`Raw-INT4`（`per-channel` + 4% Dense INT8）仕様

- **前処理・回転**：[srd_spec.md](./srd_spec.md) §4.2 の共通前処理（平均引き $\mu$・死んだチャネル保護付き $\sqrt{\sigma}$ 白色化・両側ブロック Hadamard 回転 `(had_k=128, had_n=32)`）＋ Plan A（`dense_shards = 2` for `gate/up`, `1` for `down`）＋ 32 列ブロック LDLQ を適用する。
- **格納形式・タイル配置**：回転済み重みをそのまま **2 の補数 signed `i4 ∈ [-8, +7]`（`4.000 bpw`、32 重み = `4 × uint32 = 16 B`、16×32 タイル = `256 B`）** として格納する（2 ニブル/バイト、下位ニブル = 偶数列、上位ニブル = 奇数列）。
- **スケール・N-band 構成**：
  - **重みスケール**：行単位 `per-channel` FP16 `scale_W[n]`（`+0.002 bpw`）。$K$ ループ内での重みスケール乗算は不要（Epilogue で 1 回のみ適用）。
  - **N-band 保護帯**：上位 **4%** の高感度出力行を `Dense INT8 (W8A8)` 保護帯へ退避（層実効 `4.171 bpw`、理論 WMMA 比 `1.92×`）。4% 超への増強は W4A4 天井で飽和するため 4% で打ち止めとする。
- **実行・STE 特性**：コードブック LDS **`0 B`**、SWAR 復号 **`0 inst/w`**、`v_wmma_i32_16x16x32_iu4`（`A_signed=true, B_signed=true`）へロード直結。STE 学習グリッドと本番格納値が 100% 一致するため **再量子化ギャップ = `0.000`**。

---

## 3. オプションティア：`SRD-3b`（3.000 payload bpw）仕様

> **運用制約**：実測で `W3 × A4` 二重劣化が確定したため、`SRD-3b` は **`W3A8`（`A8` / `iu8` WMMA・6-bit ディザ `i8` 復元）** を原則とする。以下は `src/srd_quark_plugin/kernels/srd3b.hip` に実装済みの 3-bit ペイロード配置・`i4` 復号・厳密エンコーダ仕様である。

### 3.1 ペイロードレイアウトと SoA タイル配置（32 重み = 96 bit = 12 B）

- **共通 32-bit split-seed `w[0] = U`**（`SRD-4b` と完全共通）：
  - `s_a = U & 0x3FFFFF`（前半 16 重み `k = 0..15`）、`s_b = U >> 10`（後半 16 重み `k = 16..31`）
  - 固定 24-bit 奇数乗数：`M0 = {0x9E3779u, 0x85EBCDu, 0xC2B2AFu, 0x6B43A9u}`（`per8` ディザでは `M0[0]`, `M0[1]` のみ使用）
- **`iu4`（`K=32`）向け連続バイト境界配置 `p[0..7]`（各レーン片側 half-seed のみ参照）**：
  - `w[1]`（`sub_half = 0`, `k = 0..15`）：`p[0] | (p[1] << 8) | (p[2] << 16) | (p[3] << 24)`（`s_a` のみ）
  - `w[2]`（`sub_half = 1`, `k = 16..31`）：`p[4] | (p[5] << 8) | (p[6] << 16) | (p[7] << 24)`（`s_b` のみ）
- **GPU タイル配置（16 行 × 32 列 = `192 B`）**：SoA `48 × uint32`（`[0..15]=w0[r]`, `[16..31]=w1[r]`, `[32..47]=w2[r]`）。Wave32 各レーンは `u32 × 2` ロードでコアレスド取得。

### 3.2 ニブル・ゼロキャリー SWAR 復号（`per8 d_u2` + `^ 0x88888888u` `signed i4` 化）

- **コードブック `T_nibble[256]`**：各要素 $t \in [0, 12]$（4 要素 = 16 bit = `uint16_t`、量子化中心 `+6.5` バイアス）、サイズ **`512 B` LDS**。既定パラメータ `scale_init ≈ 0.44`, `sp ≈ 0.90`, 2-bit ディザ `d_u2 ∈ [0, 3]`（`MASK = 0x33333333u`, `shift = 2`）。
- **復元値**：$i_4 = (t + d) - 8 = (t - 6.5) + (d - 1.5) \in [-8, +7]$（`signed B` 直結・`row_sum_A` 完全不要、復号コスト `~1.000 inst/w`）：

```cpp
uint32_t s = sub_half ? (U >> 10) : (U & 0x3FFFFFu);
uint32_t d_lo8 = (__umul24(s, M0[0]) >> 2) & 0x33333333u;
uint32_t d_hi8 = (__umul24(s, M0[1]) >> 2) & 0x33333333u;
uint32_t t_lo8 = (uint32_t(T_nibble[p1]) << 16) | uint32_t(T_nibble[p0]);
uint32_t t_hi8 = (uint32_t(T_nibble[p3]) << 16) | uint32_t(T_nibble[p2]);
uint32_t i4_lo8 = (t_lo8 + d_lo8) ^ 0x88888888u;  // signed i4 [-8, +7]
uint32_t i4_hi8 = (t_hi8 + d_hi8) ^ 0x88888888u;
```

### 3.3 オフライン厳密決定論的エンコーダ（`s_cost[4][256]` 4 KiB LDS・近似ロス `0.00%`）

- 2-bit 4D ディザはグループあたり $4^4 = 256$ 通りのため LUT 近似を廃止し、ブロック先頭で 1,024 スレッド並列に `s_cost[4][256]`（`4 KiB` LDS、`col_weights_32` 対角 Hessian 重み対応）を厳密事前計算する（[`src/srd_quark_plugin/kernels/srd3b.hip`](../../src/srd_quark_plugin/kernels/srd3b.hip) `srd3b_encode_exact_kernel`、`VGPR=30/34, LDS=29.5 KiB, SPILL=0 B`）。
- プリセットは **`quality`**（`G_lim=4096`）と **`balanced`**（`G_lim=2048`）の 2 構成（`fast` 廃止、再実行差分 0）。

---

## 4. `gfx1201` 実行契約（1 パス同時 `A4/A8` 量子化・`group K=128`・Epilogue 順序）

1. **真の 1 パス同時 `A4 / A8` 量子化（`group K=128` 既定・`row_sum_A` 完全廃止）**：
   - `group K=128` は入力 FWHT ブロック幅 `had_k = 128` と厳密一致するため、全 $K$ 横断の `amax` 縮約や中間バッファを一切要さない。
   - 128 要素ブロックごとにレジスタ完結で `Mean-sub → √σ 白色化 → had_k=128 FWHT → ブロック内 amax` を実行し、同一レジスタ値から **`A4`（signed `i4 ∈ [-7, +7]`、ブロック単位最適クリップ、`scale_A4[m, kg]`、`iu4` CTA 用）** と **`A8`（signed `i8`、`scale_A8[m, kg]` または per-token、`N_dense` の `iu8` CTA 用）** を 1 パスで同時書き出しする。全ティア `signed B` のため **`row_sum_A` 集計は不要**。
2. **CTA 単位の `iu4` / `iu8` 完全分離と `group K=128` 累積**：
   - 各シャード内の `[0 .. dense_per_shard)` は Dense INT8（`iu8` WMMA、`A_signed = true, B_signed = true`、Wave32 レーン一致 `512 B` タイル）、残余は W4A4（`iu4` WMMA、`A_signed = true, B_signed = true`、`Raw-INT4` `256 B` または `SRD-3b` SoA `192 B` タイル）へ CTA 単位で分離。ループ内分岐ゼロかつ **128-CTA グリッドアライメント** を維持する。
   - `group K=128` モードでは、`iu4` WMMA 4 回（$= K=128$）ごとに部分 `acc_i32` を `acc_f32 += float(acc_i32) * scale_A4[m, kg]` へ昇格加算して `acc_i32` をゼロクリアする（`scale_W[n]` は $K$ 非依存のため Epilogue で 1 回のみ適用）。
   - *VGPR 制約*：`group K=128` は `acc_i32` と `acc_f32` を同時保持するため `per-token` 比で `+8 × MT` VGPR 増加する（`MT=2` で `+16`、`MT=4` で `+32`）。`SPILL = 0 B` を維持する `MT` を選定すること。
3. **レジスタ融合 Epilogue の厳密な演算順序（入れ替え厳禁）**：
   1. **重みスケール適用（`had_n=32` より必ず前、`row_sum_A` 減算なし）**：
      - `group K=128` 時：`val = acc_f32 * scale_W[n]`
      - `per-token` 時：`val = float(acc_i32) * scale_A[m] * scale_W[n]`
   2. **出力側 `had_n = 32` 逆回転（`had_n_mode = 3`、回転用 LDS `0 B`）**：隣接 2 タイル（32 行）を Wave32 `__shfl_xor (1, 2, 4, 8, 16)` ＋ `* (1.0f / sqrtf(32.0f))` でレジスタ完結逆回転
   3. **出力側符号／スケール適用**：`val *= sv[n]`
   4. **平均引き補正バイアス加算（`had_n=32`・`sv` の必ず後）**：`val += mean_bias[n]`（事前計算した $(\mu^\top W)[n]$）
   5. **元順復元書出し**：`row_perm[n]` に従い scatter store（`gate/up` → `down` 間は中間順列一致で省略可）
