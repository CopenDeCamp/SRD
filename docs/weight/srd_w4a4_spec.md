# SRD W4A4 ハイブリッド拡張仕様書（`Raw-INT4` / `SRD-3b` + `SRD-4b`・`gfx1201`）

> **ステータス（2026-12-30 確定）：R9700 (`gfx1201`) での W4A4 (`iu4`) 路線は凍結（アーカイブ）**
>
> Pass 2 フル STE（50.2% `per-ch` 80-step / 40.1% `W=K128, A=K128` RMS+`amax` ガード 36-step）および `W16A4` 粒度スイープの実測により、以下の理由で **`gfx1201` 上の W4A4 は打ち切り、A8 軸（`SRD-4b` W4A8 および `SRD-3b → i8` W3A8）へ一本化** した（詳細実測：[srd_benchmark.md](./srd_benchmark.md) §4.4）：
> 1. **A4 活性化の物理天井**：`K=128` 単位の A4 量子化は `W16A4`（重み BF16）でも `test 92.49% / val16k 92.77%` で頭打ちとなり、40.1% W4A4 のフル STE（7,560 万連続 `W=K128` スケール・2.36M tok）でも `test KLD 0.074〜0.078 / Top-1 90.5〜91.1%`・`val16k KLD 0.048〜0.050 / Top-1 91.6〜92.2%` に留まり、`Top-1 ≥ 94.5%` には到達不能。
> 2. **R9700 の ISA 制約（`WMMA+Scale` 命令の不在）**：A4 精度を引き上げるには最低でも **`K=32` 毎（理想は `K=16`）のマイクロスケール** が必要だが、R9700（`gfx1201`）の `v_wmma_i32_16x16x32_iu4` にはハードウェア内蔵のブロック・スケール命令（MXFP4/NVFP4 相当）が存在しない。`K=32` ごとに `i32→f32` 変換・スケール乗算・FP32 累算を挟むと `iu8`（W4A8）比のスループット優位が崩壊する。
> 3. **活性化クリッピング理論の整理**：FWHT128 後のガウス分布では `amax ≈ 3.0σ` に対し、MSE 最適クリップ点は **A4 が $\alpha^* \approx 2.55\sigma < 3.0\sigma$（RMS+`amax` ガード有効）**、一方 **A8 は $\alpha^* \approx 4.3\text{–}4.5\sigma > 3.0\sigma$（丸め誤差が A4 の約 1/330）** であり、A8 は切らずに純粋な `peak / 127.0f` を使うのが理論上ほぼ最適。
> 4. **再開条件**：将来ハードウェア（CDNA 4 / RDNA 5 等のネイティブ `WMMA+Scale` 対応機）で `K=32` / `K=16` マイクロスケールがゼロ・オーバーヘッド実行可能になった時点で再評価する。なお、本仕様 §3 の **`SRD-3b → i8`（W3A8・統一 `iu8` 3 帯域）** は A8 軸の実装済みティアとして引き続き有効。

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
| **`SRD-3b` (`i8`)** *(Decode 統一 3 帯域)* | **3.000 bpw SRD → `i8`**（`Tp_3b[256]` = 1 KiB LDS, `192 B` SoA）＋ **1 層内 3 帯域**（`1〜2% Dense` + `10〜15% SRD-4b` + `84〜88% SRD-3b`） | **W3A8 / W4A8** (`iu8` 1 launch) | 層内 `1〜2%` Dense + `10〜15%` 4b | **3.20 bpw** *(同容量 2 帯比 MSE `-6〜26%`)* | 1.00× *(Decode 帯域 `+22〜32%`)* | **実装済（[`srd3b_i8.py`](../../src/srd_quark_plugin/srd3b_i8.py) / [`srd3b_i8.hip`](../../src/srd_quark_plugin/kernels/srd3b_i8.hip)）**：`A8` 統一 `iu8` 経路。`3b × A4` 併用は非推奨 |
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

## 3. Decode 特化・統一 `iu8` ティア：`SRD-3b → i8`（3.000 bpw）＋ 1 層内 3 帯域仕様

> **運用原則**：実測で `W3 × A4` 二重劣化が確定したため、`SRD-3b` は **`W3A8`（`iu8` WMMA・6-bit ディザ `i8` 復元）** を本命とし、同一層の出力行 $N$ 内で **`Dense INT8`（1〜2%）＋ `SRD-4b`（10〜15%）＋ `SRD-3b → i8`（84〜88%）** を 1 launch で融合実行する。

### 3.1 `SRD-3b → i8` 12 B ペイロード配置と `192 B` SoA タイル（[`srd3b_i8.hip`](../../src/srd_quark_plugin/kernels/srd3b_i8.hip)）

- **ペイロード（32 重み = 96 bit = `3 × uint32 = 12 B`、厳密 `3.000 bpw`）**：
  - `w0 = U`：`SRD-4b` と完全共通の 32-bit split-seed（`sA = U & 0x3FFFFF`, `sB = U >> 10`）
  - `w1`（`sub_half = 0`、lanes `0..15`, `k = 0..7, 16..23`）：`p0 | (p1 << 8) | (p4 << 16) | (p5 << 24)`
  - `w2`（`sub_half = 1`、lanes `16..31`, `k = 8..15, 24..31`）：`p2 | (p3 << 8) | (p6 << 16) | (p7 << 24)`
- **SoA タイル（`16 × 32 = 192 B = 48 × uint32`）**：`[0..15] = w0[r]`（`64 B` ブロードキャスト）、`[16..47] = [w1[r], w2[r]]`（`128 B` を 32 レーンが一括コアレスド読込：`2 × global_load_b32`、レーンシャッフル 0、12-bit 跨ぎ展開 0）。
- **コードブック `Tp_3b[256]`（`1 KiB` LDS）と 6-bit 無桁上がり復号**：
  - `SRD-4b` と完全共通の安全域 `[-95, +95]`＋`PACK_BIAS = 97`・6-bit ディザ（`raw0`: `scale=float16(0.035), sp=0.85` / `raw2`: `0.036, 0.84`）。復号式は `(s_tp3b[p] + d) ^ 0x80808080u`（$N(0,1)$ 机上 **`17.15〜17.24 dB`**、Shannon 3 bpw 上限 `18.06 dB` まで残り `0.82 dB`）。
- **1 Launch 統一 3 帯域 `iu8` WMMA GEMM（`srd_3band_iu8_wmma_gemm`）**：
  - 出力行を重い帯から **`[0..N_dense)`（Dense INT8）→ `[N_dense..N_dense+N_4b)`（SRD-4b）→ `[N_dense+N_4b..N)`（SRD-3b → i8）** の順に配置（各帯幅は `had_n * dense_shards` 倍数）。
  - CTA 単位で該当帯のコードブックのみ条件ロード（最大 `17 KiB` LDS = `16 KiB + 1 KiB`）、Wave 単位で K ループ前に 1 回分岐（ループ内分岐ゼロ）。
  - `gfx1201` コンパイル実測：`MT=1` **`VGPR=51`**, `MT=2` **`VGPR=46`**, `MT=4` **`VGPR=74`**, `LDS=17,408 B`, **`SPILL=0 B`**（純粋 `SRD-3b → i8` は `MT=2 VGPR=45, LDS=1,024 B, SPILL=0 B`）。

### 3.2 *(レガシー／参考)* `SRD-3b → i4`（[`srd3b.hip`](../../src/srd_quark_plugin/kernels/srd3b.hip)）

- `T_nibble[256]`（`512 B` LDS）＋ 2-bit ディザ `0x33333333u` ＋ `^ 0x88888888u` による `iu4` 経路（$N(0,1)$ `16.76 dB`）。`W3 × A4` 二重劣化により主力 W4A4 は §2 の `Raw-INT4` へ移行済み。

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
