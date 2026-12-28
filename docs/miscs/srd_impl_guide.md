# SRD 推論・分散実装ガイド（Phase 1〜3 / TP 対応）

本書は、SRD（Phase 1: ブロック Hadamard 回転＋`su`/`sv` RMS スケール吸収、Phase 2: 32 列ブロック LDLQ、Phase 3: 出力感度 $\mathrm{diag}(H_O)$ による $N$ 方向帯分割＋上位 2% Dense INT8 保持）を、**実推論エンジン（`gfx1201` / RDNA4 融合 WMMA カーネル）および Tensor Parallel（TP=2 等）構成へ実装・統合するための設計規約と注意点**をまとめたものです。

基本仕様は `docs/srd.md`、ベンチマーク実測値は `docs/miscs/srd_poc_report.md`、参照実装は `src/srd_quark_plugin/` を参照してください。

---

## 1. 推論パイプラインの厳密な演算順序

1 つの量子化線形層（重み形状 $[N, K]$、入力 $x \in \mathbb{R}^{M \times K}$、出力 $y \in \mathbb{R}^{M \times N}$）に対する推論経路は、`src/srd_quark_plugin/module.py` の `SRDLinear.forward` と厳密に以下の順序で定義されます。

1. **任意・入力バランス除算**（`s_in` がある場合のみ）：
   $$x_0 = x \oslash s_{\mathrm{in}}$$
2. **入力側ブロック Hadamard 回転＋RMS スケール**（`had_k > 1` かつ `su` がある場合）：
   $$x' = (x_0 \odot s_u)\, H_{K}^T$$
   ここで $H_K = \mathrm{diag}(H_{\mathrm{had\_k}}, \dots, H_{\mathrm{had\_k}})$ はブロックサイズ `had_k` の正規化 Sylvester Hadamard 行列（$H_n^T = H_n,\ H_n^T H_n = I_n$）。
3. **融合 INT8 WMMA GEMM**（保存順＝感度降順・回転後空間）：
   - 先頭 `dense_rows` 行（`0` または `16` の倍数）：per-row Dense INT8 行列積 $y'_{\mathrm{dense}} = x' (W_{\mathrm{dense}})^T$
   - 残り `srd_rows = N - dense_rows` 行：SRD 復号融合 WMMA GEMM $y'_{\mathrm{srd}} = x' (\hat{W}'_{\mathrm{srd}})^T$
   - 結合：$y' = [\,y'_{\mathrm{dense}},\ y'_{\mathrm{srd}}\,] \in \mathbb{R}^{M \times N}$
4. **出力側ブロック Hadamard 逆回転＋RMS スケール**（`had_n > 1` かつ `sv` がある場合）：
   $$y_{\mathrm{perm}} = (y' H_{N}) \odot s_v$$
   ここで $H_N = \mathrm{diag}(H_{\mathrm{had\_n}}, \dots, H_{\mathrm{had\_n}})$ はブロックサイズ `had_n` のブロック対角行列。
5. **出力行の逆置換**（`inv_row_perm` がある場合）：
   $$y[:, i] = y_{\mathrm{perm}}[:, \mathrm{inv\_row\_perm}[i]]$$
   （同値に、epilogue で書き出す場合は `y[:, row_perm[j]] = y_perm[:, j]`）
6. **バイアス加算**（`bias` がある場合）：
   $$y \leftarrow y + b$$

> **重要**：
> - `su` / `sv` にチャネル RMS スケールが畳み込まれているため、推論時の除算は不要（要素積＋ブロック FWHT のみ）。
> - `had_n` は必ず **行並べ替え（`row_perm`）と帯分割の後** に各 `had_n` 行ブロック内部へ閉じる形で適用されているため、推論時も **「出力 FWHT（`had_n`）→ `sv` 乗算 → `inv_row_perm` 復元」** の順序を厳守すること。順序を入れ替えると結果が破壊されます。

---

## 2. チェックポイント形式と層別メタデータ仕様（`srd_v1`）

`src/srd_quark_plugin/export.py` が書き出す `srd_model.safetensors` ＋ `srd_config.json` は、**層ごとに独立した回転幅・Dense 行数・帯構成**を保持できます。

### 2.1 `srd_model.safetensors` のテンソル配置

| キー名 | 形状 | dtype | 説明 |
|---|---|---|---|
| `srd.tp_biased` | `[4096]` | `int32` | 共有 4D コードブック（`+97` バイアス済み `uint8x4` パック、16 KiB。全層共有） |
| `srd.tp_i8` | `[4096, 4]` | `int8` | 参照用 4D コードブック（任意） |
| `{layer}.weight_payload` | `[N_srd, K//32, 4]` | `int32` | 16 B 対称 WMMA ペイロード（`uint32[4]` のビット列） |
| `{layer}.scales` | `[N_srd]` / `[N_srd, K//G]` / `[1]` | `fp16` / `fp32` | SRD 側の量子化スケール |
| `{layer}.su` | `[K]` | `fp16`（既定、`scale_dtype="fp32"` 時のみ `fp32`） | 入力側符号＋RMS 回転スケール（`has_su=true` 時、量子化前に `[1e-4, 65504]` クランプ＋FP16 丸め確定） |
| `{layer}.sv` | `[N]` | `fp16`（既定、`scale_dtype="fp32"` 時のみ `fp32`） | 出力側符号＋RMS 回転スケール（`has_sv=true` 時、並べ替え後順、量子化前に `[1e-4, 65504]` クランプ＋FP16 丸め確定） |
| `{layer}.dense_q_i8` | `[dense_rows, K]` | `int8` | 先頭高感度帯の Dense INT8 重み（`dense_rows > 0` 時） |
| `{layer}.dense_scales` | `[dense_rows]` | `fp16` / `fp32` | 先頭高感度帯の per-row スケール（`dense_rows > 0` 時） |
| `{layer}.inv_row_perm` | `[N]` | `int64` | 出力行の逆置換インデックス（`has_inv_row_perm=true` 時） |
| `{layer}.bias` | `[N]` | `fp16` / `bf16` / `fp32` | 元の線形層バイアス（`has_bias=true` 時） |

### 2.2 `srd_config.json` の層別メタデータ

```json
{
  "quantized_layers": {
    "model.layers.0.mlp.down_proj": {
      "in_features": 640,
      "out_features": 4096,
      "dmode": 0,
      "scale_mode": "per_channel",
      "scale_dtype": "fp16",
      "rot_scale_dtype": "fp16",
      "group_size": 128,
      "had_k": 64,
      "had_n": 32,
      "has_su": true,
      "has_sv": true,
      "dense_rows": 96,
      "has_inv_row_perm": true,
      "band_align": 32,
      "heterogeneous_bands": false,
      "band_meta": [
        {"start": 0, "end": 96, "preset": "dense_int8", "scale_mode": "per_channel", "is_dense_int8": true},
        {"start": 96, "end": 608, "preset": "quality", "scale_mode": "per_channel", "is_dense_int8": false},
        {"start": 608, "end": 2048, "preset": "balanced", "scale_mode": "per_channel", "is_dense_int8": false},
        {"start": 2048, "end": 4096, "preset": "fast", "scale_mode": "per_channel", "is_dense_int8": false}
      ],
      "effective_bpw": 4.1477
    }
  }
}
```

> **TP 対応時の推奨拡張フィールド**（分散ロード時の安全検査用）：
> - `tp_size`: 量子化時に前提とした TP 分割数（例：`1`, `2`, `4`）
> - `tp_axis`: `"row"`（$K$ 分割） / `"col"`（$N$ 分割） / `"none"`
> - `shard_dense_rows`: Column-Parallel 時に各シャード先頭の Dense INT8 行数（全シャード均等なら単一整数または配列）

---

## 3. 層別メタデータ駆動のテンプレート特殊化ディスパッチ

全層を単一の回転幅（例：全層 `64×32` または全層 `128×16`）へ無理に固定する必要はありません。**ロード時に層ごとのメタデータ `(had_k, had_n, dense_rows, has_inv_row_perm, dmode)` を読み、ホスト側ディスパッチでテンプレート特殊化されたカーネルを呼び出す設計**を標準とします。

### 3.1 許容回転ペアと特殊化するテンプレートパラメータ

回転有効時（`use_hadamard=true`）の `(had_k, had_n)` は、以下の **7 通り**（`ALLOWED_HADAMARD_PAIRS`、常に `had_n <= had_k`）から選択します（未回転時のみ `(1, 1)`）：

- **`had_k = 128` 系**：`128×128`, `128×64`, `128×32`, `128×16`
- **`had_k = 64` 系**：`64×64`, `64×32`, `64×16`

| パラメータ | 推奨特殊化値 | 用途・狙い |
|---|---|---|
| `HAD_K` | `1, 64, 128` | `K % 128 == 0`（かつ TP 分割後も 128 の倍数）は `128`、`K_local = 320` 等の層のみ `64`、未回転は `1` |
| `HAD_N` | `1, 16, 32, 64, 128` | 7 許容ペアの $N$ 側幅（`HAD_N <= HAD_K`）。`16` / `32` は Wave32 レジスタバタフライ（LDS ゼロ）で完結 |
| `HAS_DENSE` | `false, true` | `dense_rows == 0` の層では Dense INT8 分岐をコンパイル時に完全除去 |
| `HAS_PERM` | `false, true` | `inv_row_perm == nullptr` の層では epilogue の間接書き出しを除去 |
| `DMODE` | `0`（既定）, `1` | `raw0`（0 shift、`i8`: `2.125 inst/w` / `u8`: `1.875 inst/w`）を既定、`raw2` を任意対応 |
| `B_SIGNED` | `true`（既定）, `false` | WMMA の重み符号（`true`: `i8`・バイアス補正不要、`false`: `u8`・`row_sum_a` 補正必須。詳細はセクション 4.3） |

### 3.2 ホスト側ディスパッチ例（C++ / HIP）

入力 FWHT＋動的量子化カーネルと、融合 WMMA GEMM＋出力 FWHT＋逆置換カーネルの **2 段（最小構成）** に分けると、組み合わせ爆発（`HAD_K × HAD_N` の直積）を避けられます。

```cpp
// Stage 1: 入力回転 + 動的 per-token INT8 量子化（x -> A_i8, scale_a）
// 特殊化数は HAD_K の 3 通り（1, 64, 128）のみ
template <int HAD_K>
__global__ void srd_input_fwht_quant_kernel(
    const half* __restrict__ x,          // [M, K]
    const half* __restrict__ su,         // [K] FP16 既定（レジスタ上で FP32 昇格、HAD_K > 1 時のみ参照）
    int8_t* __restrict__ a_i8,           // [M_pad, K]
    float* __restrict__ scale_a,         // [M]
    int M, int K);

// Stage 2: 融合 WMMA GEMM (Dense INT8 + SRD) + 出力 FWHT + sv + row_perm + bias
// 特殊化数は HAD_N (1, 16, 32, 64, 128) x HAS_DENSE (0, 1) x HAS_PERM (0, 1) で最大 20 通り程度
// 既定は B_SIGNED=true (i8) とし、row_sum_a バッファ・前段集計・epilogue 補正を完全に省く
template <int HAD_N, bool HAS_DENSE, bool HAS_PERM, int DMODE = 0, bool B_SIGNED = true>
__global__ void srd_wmma_gemm_epilogue_kernel(
    const int8_t* __restrict__ a_i8,          // [M_pad, K]
    const float* __restrict__ scale_a,        // [M]
    const uint32_t* __restrict__ w_payload,   // [N_srd/16, K/32, 16, 4] WMMA タイル配置
    const uint32_t* __restrict__ tp_biased,   // [4096] 16 KiB LDS 常駐
    const half* __restrict__ srd_scales,    // [N_srd]
    const int8_t* __restrict__ dense_q_i8,    // [dense_rows, K] (HAS_DENSE 時のみ)
    const half* __restrict__ dense_scales,    // [dense_rows]    (HAS_DENSE 時のみ)
    const half* __restrict__ sv,              // [N] FP16 既定   (レジスタ上で FP32 昇格、HAD_N > 1 時のみ)
    const int32_t* __restrict__ row_perm,     // [N] permuted_idx -> orig_idx (HAS_PERM 時のみ)
    const half* __restrict__ bias,            // [N] (nullable)
    half* __restrict__ y_out,                 // [M, N]
    int M, int N, int K, int dense_rows);
    // ※ B_SIGNED=false (u8) を採用する場合のみ、Stage 1 で算出した row_sum_a (int32[M],
    //    per-128 スケール時は K/128 ごとの block_sum_a) を追加引数で渡し、
    //    SRD タイル側で C_i32 -= 128 * row_sum_a[m] を補正する（セクション 4.3）
```

- **直積を避ける効果**：Stage 1（`HAD_K` のみ）と Stage 2（`HAD_N, HAS_DENSE, HAS_PERM`）を分離することで、テンプレート実体化数は合計 10〜15 個程度に収まり、コンパイル時間・バイナリサイズともに軽量です。
- しかも、`M=16` デコード域では Stage 1（入力ベクトル長 `K` の FWHT＋INT8 量子化）は極小コストであり、直後の `q_proj / k_proj / v_proj` や `gate_proj / up_proj` のように **同一入力 $x$ を共有する層（共通 `su`・共通 `had_k` を採用した場合）では Stage 1 を 1 回にまとめる** ことも可能です。

---

## 4. 2% Dense INT8 保持＋出力 FWHT を単一融合カーネルへ収める設計

`docs/miscs/srd_poc_report.md` セクション 5.3 のとおり、`M=16`（デコード域）の `K=5120, N=10240` GEMM は **`0.030 ms`（30 μs）** で完了します。もし Dense INT8 帯の GEMM や出力 FWHT や `inv_row_perm` を別カーネルで起動すると、HIP カーネル起動遅延（各 5〜10 μs）だけでせっかくの `2x` 速度優位が失われます。

これを防ぐため、Stage 2 カーネル内で以下をすべて 1 グリッドへ融合します。

### 4.1 タイル番号による Dense INT8 / SRD 切替（分岐発散ゼロ）

- WMMA の出力ブロックは $N$ 方向 16 行単位（`tile_n = blockIdx.x`、または `HAD_N=32` の場合は 1 ブロック 32 行＝2 タイル）で割り当てます。
- `dense_rows` は必ず `16`（`HAD_N=32` 併用時は `32`、詳細はセクション 6）の倍数なので、**同一ブロック／同一 Wave 内の全スレッドが完全に同じ分岐を取る**（SIMT 分岐発散ゼロ）：
  ```cpp
  const int row_base = tile_n * TILE_N;
  if constexpr (HAS_DENSE) {
      if (row_base < dense_rows) {
          // Dense INT8 パス: int8x4 をそのまま global load -> v_wmma_i32_16x16x16_iu8(signed_A=true, signed_B=true)
          // per-row dense_scales を適用
      } else {
          // SRD パス: 16 B ペイロード -> LDS s_tp[4096] 参照 + SWAR 加算 (u8x4 = q + 128)
          // 既定 (B_SIGNED=true): u8x4 ^= 0x80808080u -> v_wmma_i32_16x16x16_iu8(signed_A=true, signed_B=true)
          //   （バイアス補正不要、Dense パスと同一 epilogue）
          // 任意 (B_SIGNED=false): XOR 省略 -> v_wmma_i32_16x16x16_iu8(signed_A=true, signed_B=false)
          //   （epilogue で C_i32 -= 128 * row_sum_a[m] の補正が必須）
          // srd_scales[row - dense_rows] を適用
      }
  } else {
      // SRD パスのみ（コード生成時に Dense 経路は消滅）
  }
  ```
- **コードブック LDS ロードの扱い**：SRD ブロックだけ 16 KiB の `s_tp[4096]` を LDS へロードし、Dense ブロック（全ブロックの約 2%）はロードをスキップすれば、メモリ帯域も消費しません。

### 4.2 Epilogue での出力 FWHT（`HAD_N`）＋`sv`＋`row_perm` 書き戻し融合

- **重要**：出力側 FWHT のブロック幅 `HAD_N` と GEMM ブロックの出力担当幅 `BLOCK_N` を **`BLOCK_N % HAD_N == 0`**（例：`HAD_N = 16` なら `BLOCK_N = 16` or `32`、`HAD_N = 32` なら `BLOCK_N = 32` or `64`）に揃えます。
- これにより、WMMA 累積完了後のレジスタ／LDS 上の `[BLOCK_M, BLOCK_N]` タイル内で **ブロック間通信ゼロのまま** 以下を連続実行できます：
  1. `C_f32 = C_i32 * scale_a[m] * scale_w[n]`
  2. `HAD_N` 点 FWHT（`HAD_N = 16` は 4 段、`HAD_N = 32` は 5 段の Wave32 `v_permlane` / `ds_bpermute` バタフライで LDS ゼロ実装可能）＋ $1/\sqrt{\mathrm{HAD\_N}}$ 正規化
  3. `sv[n]` 乗算（FP16 ロード→FP32 昇格。$1/\sqrt{\mathrm{HAD\_N}}$ はロード時に `sv` へ事前吸収して FP32 キャッシュすると推論時乗算 1 回削減可能）
  4. `HAS_PERM` 時は `orig_n = row_perm[n]` を引き、`y_out[m * N + orig_n] = val + bias[orig_n]` へ直接書き出し

> **補足（`row_perm` vs `inv_row_perm`）**：
> チェックポイントに保存されているのは `inv_row_perm`（`orig_idx -> perm_idx`、`out.index_select(-1, inv_row_perm)` 用）です。カーネルの epilogue で scatter 書き出し（`y_out[orig_n] = val`）を行う場合は、ロード時に一度だけ逆引き配列 `row_perm[inv_row_perm[i]] = i`（`int32[N]`）を構築して GPU に置いておくと、epilogue で連続した `n` から `orig_n = row_perm[n]` を O(1) で引けます。

### 4.3 WMMA 重み符号の選択：`i8`（`B_SIGNED=true`・既定推奨）vs `u8`（`B_SIGNED=false`）

SWAR 復元（`u8x4 = s_tp[p_g] + d`）では、バイアス `+97` 済みのコードブック（`[2..192]`）と残差 `d`（`[0..63]`）の和として、まず **`u8 = q + 128`（`[2..255]`）** が得られます。ここから WMMA に投入する経路には `u8` と `i8` の 2 通りがありますが、**実推論の融合カーネルでは `i8`（`B_SIGNED=true`）を既定推奨**とします。

| 項目 | `u8` 経路（`B_SIGNED=false`） | `i8` 経路（`B_SIGNED=true`・既定推奨） |
|---|---|---|
| 復号の最後 | そのまま WMMA へ投入（XOR 不要） | `u8x4 ^= 0x80808080u` で `-128`（`+1 VALU / 4 重み`） |
| 純粋復号命令数（`raw0`） | **`1.875 inst/w`** | `2.125 inst/w`（`+0.25 VALU/w`） |
| WMMA 計算内容 | $\sum A \cdot (q + 128)$ | $\sum A \cdot q$（そのまま正解） |
| **バイアス補正** | **必須**：`C_i32 -= 128 * row_sum_a[m]` | **不要（ゼロ）** |
| 前段集計・追加バッファ | `row_sum_a[M]`（`per-128` 時は 128 要素ごとの `block_sum_a`）の計算・保存・読込が必要 | **不要** |

※ RDNA4（`gfx1201`）の `v_wmma_i32_16x16x16_iu8` はハードウェア自体が `signed_B=true`（`i8`）と `signed_B=false`（`u8`）を同一スループットで実行できます。

#### 命令数が増える `i8` の方が実融合カーネルで同等〜高速になる理由

1. **追加のライブレジスタ（VGPR / SGPR）を増やさない**：
   - `i8` の `r ^= 0x80808080u` は同一レジスタへの in-place 上書きであり、生存レジスタ数が実質増えません（定数 `0x80808080` は 1 本共有または即値）。
   - `u8` は `row_sum_a` のポインタ・オフセット・ロード値（`per-128` では $K$ ブロックごとの `block_sum_a`）を保持する必要があり、VGPR 数に敏感な RDNA4 では占有率（CU あたりの wave 数）低下の要因になります。
2. **軽量 VALU 1 命令がメモリ／WMMA 待ちの裏に隠れる**：
   - Decode（`M=1..16`）は VRAM 帯域律速、Prefill は `A`/`W` ロードや WMMA 発行待ちが支配的であり、4 重みに 1 回の 1 サイクル `v_xor_b32` はレイテンシの裏にほぼ隠蔽されます。対して `u8` の `row_sum_a` 前段集計・epilogue ロード・乗算減算はそのまま追加メモリアクセス・依存チェーンになります。
3. **Dense INT8 混在・`per-128` グループスケールとの整合**：
   - 先頭 `dense_rows` の Dense INT8 重みは符号付き `i8` です。SRD 帯も `i8` に揃えると、`row_sum_a` 関連の引数・バッファ・Dense/SRD 間の epilogue 分岐を丸ごと消去できます。
   - さらに `per-128` グループスケール使用時、`u8` では $K$ 全体で 1 個の `row_sum_a` では足りず、**128 要素ごとの `block_sum_a` を $K$ ループ内で毎回補正する**必要が生じ、`u8` の優位が失われます。
4. **`int32` アキュムレータのオーバーフロー余裕が 2 倍**：
   - `u8` は常に正（平均 `~128`）のため入力 `A` の平均偏りで累積値が片側へ約 2 倍速く膨らみますが、`i8` は 0 中心対称でレンジ余裕が大きくなります。

#### `gfx1201` 実測データに見る純粋復号と実融合 GEMM の逆転（`docs/miscs/srd_poc_report.md` セクション 5.2〜5.3）

- **純粋復号プロキシ**（`row_sum_a` なし・VALU 律速）：
  - `raw0_u8`: `0.2897 ps/w`（`1.875 inst/w`） vs `raw0_i8`: `0.3092 ps/w`（`2.125 inst/w`） → 純粋復号単体では `u8` が **`+6.7%`** 高速。
- **実融合 WMMA GEMM**（`K=5120, N=10240`、`row_sum_a` 補正込み）：
  - `M=16`: `u8` `55.8 TOPS` vs **`i8` `56.7 TOPS`**（`i8` 優勢）
  - `M=64`: `u8` `79.1 TOPS` vs **`i8` `81.2 TOPS`**（**`i8` が `+2.7%` 高速**）
  - `M=512`: `u8` `66.0 TOPS` vs **`i8` `66.5 TOPS`**（`i8` 優勢）
  - `M=32, 128`: `u8` がやや優勢（`M=32`: `70.2` vs `68.1 TOPS`、`M=128`: `65.5` vs `60.9 TOPS` — 復号 VALU 負荷が強く効く領域）

#### 使い分け指針

- **`i8`（`B_SIGNED=true`・既定）**：実推論の融合カーネル全般（VGPR が厳しい Decode 域、Dense INT8 混在、`per-128` グループスケール、前段で `row_sum_a` を持ちたくない構成）。
- **`u8`（`B_SIGNED=false`・任意最適化）**：`per-channel` スケール固定で、Stage 1 の動的量子化カーネル内で `row_sum_a` をほぼ無コストに併算でき、かつ復号 VALU 帯域が律速となる中バッチ GEMM 域（`M=32, 128` 付近）を特化最適化したい場合のみ検討。

---

## 5. Tensor Parallel（TP=2 等）における必須設計ルール

実 LLM（例：`Qwen3.8FlashNext` の `K=640` 行列など）を TP=2（あるいは TP=4）で均等分割して推論する場合、**「量子化時点」と「シャードロード時点」の整合**が最も重要です。

### 5.1 Row-Parallel 層（$K$ 方向分割：`o_proj`, `down_proj` 等）

#### 落とし穴：`K = 640` を TP=2 で均等分割すると `K_local = 320` になる
- `640` は `128` で割り切れるため、単一 GPU 前提で `resolve_hadamard_size(640, 128)` を呼ぶと **`had_k = 128`** が選ばれます。
- しかし、TP=2 で均等に `320 + 320` へ分割すると、**3 番目の 128 ブロック `[256:384]` がシャード境界 `320` で分断**され、入力 FWHT がシャード内で閉じなくなります（結果として `256 + 384` の 2:3 不均等分割を余儀なくされます）。

#### 必須ルール（Row-Parallel）
1. **量子化時の `(had_k, had_n)` 決定**：
   ```python
   assert K % tp_size == 0
   k_local = K // tp_size
   had_k, had_n = resolve_hadamard_pair(k_local, N, cfg.hadamard_k, cfg.hadamard_n)
   ```
   - `K = 640, tp_size = 2` → `k_local = 320` → `64×64` / `64×32` / `64×16` から選択（`320 = 64 × 5` でシャード境界と完全一致）。
   - `K = 4096, tp_size = 2` → `k_local = 2048` → `128×128` / `128×64` / `128×32` / `128×16` を維持。
2. **シャード分割**：
   - `weight_payload`: $K/32$ 軸を各 Rank へ均等スライス（`[N_srd, K_local//32, 4]`）
   - `dense_q_i8`: $K$ 軸を均等スライス（`[dense_rows, K_local]`）
   - `su`: $K$ 軸を均等スライス（`[K_local]`）
   - `scales`, `dense_scales`, `sv`, `inv_row_perm`: 全 $N$ 行分を各 Rank へ複製（または `sv` / `inv_row_perm` / `bias` は AllReduce 後に 1 回だけ適用しても数学的に厳密一致：
     $$\sum_r \bigl((y'_r H_N) \odot s_v\bigr) = \Bigl(\bigl(\sum_r y'_r\bigr) H_N\Bigr) \odot s_v$$
     のため、**AllReduce 前に出力 FWHT・`sv`・`row_perm` を省き、AllReduce 後に 1 回だけ適用する**最適化も可能です）。

#### `had_k = 64` を使う層の精度特性（実測知見）
- RTN（LDLQ なし）および全チャネル相関活性化（`correlated_acts`）では、`64×32` は `128×128` / `128×16` とほぼ完全同等〜`+0.12 dB` 優位。
- 対角の活性化外れ値偏り（`channel_outliers`）＋32 列ブロック LDLQ では、回転後 Hessian が `had_k × had_k` ブロック対角となるため、誤差伝播段数が `128/32 = 4` ブロックから `64/32 = 2` ブロックへ減り、約 `-1.2 dB` 弱くなる傾向があります。
- したがって、**「全層を 64 に落とす」のではなく「`K_local % 128 != 0` の層（`K=640, TP=2` 等）だけ `had_k=64` にし、他層は `had_k=128` を維持する」層別メタデータ方式が精度・速度・TP 均等性のすべてで最適**です。

---

### 5.2 Column-Parallel 層（$N$ 方向分割：`q_proj`, `k_proj`, `v_proj`, `gate_proj`, `up_proj` 等）

#### 落とし穴：$N$ 全体で感度ソートしてそのまま TP 分割すると壊れる
- 出力 $N$ 行全体を感度降順に並べ替えて先頭 2% を Dense INT8 にすると、そのまま $N$ を前半・後半で TP=2 分割したときに：
  1. **Rank 0 に Dense INT8（2%）と高感度行がすべて集中**し、Rank 1 は低感度行ばかりになる（計算負荷・メモリ帯域・精度の不均衡）。
  2. Attention の head 単位や `gate_up_proj` のペア構造が Rank 間で混ざり、後続の RoPE / Attention / SwiGLU がシャード内で完結しなくなる。

#### 必須ルール（Column-Parallel）
1. **シャード内閉包の帯分割・回転**：
   - 量子化時に出力軸 $N$ をあらかじめ `tp_size` 個のシャード（各 `N_local = N // tp_size`、fused `qkv_proj` / `gate_up_proj` の場合は各サブ射影のシャード単位）に分け、**各シャードの内部に閉じて**以下を実行する：
     - `had_k, had_n = resolve_hadamard_pair(K, N_local, cfg.hadamard_k, cfg.hadamard_n)`
     - `row_perm_r` / `inv_row_perm_r`（長さ `N_local`、各シャード内で閉じた置換）
     - `dense_rows_r`（各シャード先頭の 2% Dense INT8 行）
     - `sv_r`（長さ `N_local`）
   - 入力側 `had_k`・`su`・`H_I` は全シャード共通（入力 $x$ は全 Rank へ複製されるため、シャードを跨いで `had_k = 128` をそのまま使用可能）。
2. **`inv_row_perm` の推論時ゼロ化（MLP 向けの任意最適化）**：
   - `gate_proj` と `up_proj`（Column-Parallel）に**共通のシャード内 `row_perm_r`** を適用し、直後の `down_proj`（Row-Parallel）の入力列（`K_local` 側）を同じ `row_perm_r` で事前に並べ替えてから量子化すると、間の SwiGLU は要素ごとの演算なので **`gate_proj` / `up_proj` の出力 `inv_row_perm` を推論時に一切実行せずに消去できます**。
   - 一方、Attention の `q_proj / k_proj / v_proj` は直後に head 単位の RoPE / Attention が来るため、シャード内で `inv_row_perm_r` を復元してください（セクション 4.2 の epilogue 融合で追加カーネルなしに復元可能）。

---

## 6. NBand グループ化幅（$a \cdot h$）と小行列での BPW 制御

### 6.1 NBand グループ化規約（下限 $a = \mathrm{had\_n}$ の整数倍率 $h$）

`src/srd_quark_plugin/banding.py`（`resolve_n_band_align`）および `SRDConfig` は、選択した出力回転幅 `had_n` をグループ化の下限 $a$ として、**整数倍率 $h \in \mathbb{Z}_{\ge 1}$**（`n_band_group_mult=h` または `n_band_align=a * h`）を指定することで、同一の精度プロファイル（`dense_int8` / `quality` / `balanced` / `fast`）を使うバンド幅のグループ化単位を

$$\mathrm{band\_align} = a \cdot h \qquad (h \in \mathbb{Z}_{\ge 1},\quad a = \mathrm{had\_n})$$

から選択できる仕様とします（未回転時のみ $a = 16$、未指定時は既定 $h = 1$ すなわち $\mathrm{band\_align} = a$）。

- 例：`had_n = 16` のとき `band_align ∈ {16, 32, 48, 64, 80, ...}`（$h = 1, 2, 3, 4, 5, \dots$）、`had_n = 32` のとき `{32, 64, 96, 128, ...}`、`had_n = 64` のとき `{64, 128, 192, ...}`、`had_n = 128` のとき `{128, 256, 384, ...}`。
- 各バンドの行数（バンド幅）は常に `band_align`（$= a \cdot h$）の整数倍になり、比率指定（`n_band_ratios`）または明示幅指定（`n_band_widths`）のどちらでも指定可能です。
- どの整数倍率 $h \ge 1$ を選んでも $a = \mathrm{had\_n}$ の整数倍であるため、出力 Hadamard ブロック $H_{\mathrm{had\_n}}$ がバンド境界を跨ぐことは決してありません。

### 6.2 なぜ小行列では BPW が跳ね上がるか

`dense_top_frac > 0` のとき、先頭 Dense INT8 帯は `band_align`（$= a \cdot h$）の倍数へ切り上げて最低 1 グループを割り当てます。

- `512×512`・`had_n=32` のとき：`ceil(512 * 0.02 / 32) * 32 = 32` 行（**6.25%** → Dense 増分だけで `+0.250 bpw`、さらに FP16 `su/sv` `+0.0625` ＋ FP16 scale `+0.03125` ＝ **`4.344 bpw`**）。
- `4096×4096`・`had_n=32` のとき：`ceil(4096 * 0.02 / 32) * 32 = 96` 行（**2.34%** → Dense 増分 `+0.09375 bpw`、FP16 scale `+0.00391` ＋ FP16 `su/sv` `+0.00781` ＝ **`4.105 bpw`**、`128×16` と完全一致）。

### 6.3 実モデル向け BPW 抑制の推奨ルール

メタデータ生成（量子化）側で以下のいずれかを適用すると、小行列（例：`N <= 640` や TP シャード後 `N_local = 320`）での不要な BPW 肥大を防げます。

1. **小層での自動 `dense_rows = 0` フォールバック（最も単純・推奨）**：
   - `N_local * dense_top_frac < align`（あるいは `aligned_dense / N_local > max_dense_frac`、例 `0.04`）となる小さい層・シャードでは `dense_rows = 0`（pure 4-bit）としてメタデータに記録する。
   - 推論カーネルは `HAS_DENSE=false` テンプレートを呼ぶだけで一切分岐コストなし。
2. **Dense INT8 帯の出力側 Hadamard 省略（上級最適化）**：
   - Dense INT8 は per-row 8-bit であり、本来 $N$ 方向 Hadamard 回転 $H_N$ の恩恵がほぼ不要です。
   - Dense 帯を `16` 行（WMMA タイル幅）アライン、SRD 帯を `had_n` アライン（ただし `(N_local - dense_rows) % had_n == 0` を満たすよう調整）にすれば、Dense 行数を最小限に抑えられます。
3. **`su` / `sv` の FP16 保存（標準仕様・実装済み）**：
   - `rotation.py` の既定仕様（`scale_dtype="fp16"`）として、量子化前に `su` / `sv` を `[1e-4, 65504]` へクランプしつつ FP16 へ丸めてから回転・量子化します（推論時はレジスタ上で FP32 昇格）。
   - 精度影響は合成 4 層で `±0.013 dB` 以内、極端ダイナミックレンジ（`1e5`）層ではデッドチャネル過増幅の抑制により `+0.53〜+1.84 dB` 改善しつつ、`su`/`sv` オーバーヘッドを $16/K + 16/N$ に半減します（`512×512` で `+0.0625 bpw`、`4096×4096` で `+0.0078 bpw`、`4096×320` シャードで旧 FP32 比 `-0.0539 bpw` 削減）。
   - 既存の FP32 `su`/`sv` チェックポイントも `export.py` の `rot_scale_dtype` 検出により後方互換でロード可能です。

---

## 7. 数値決定性と受け入れ検証チェックリスト

推論カーネルや TP ローダを実装した際は、以下のチェックをすべて通すことを受け入れ基準とします。

1. **順序固定 FP64 集約の厳守（量子化・評価側）**：
   - `AGENTS.md` に従い、スケール・RMS・Hessian・誤差評価の浮動小数集約はすべて `srd_quark_plugin.numeric` の `sum64` / `sum64_rows` / `dot64` / `mm64` / `mv64` を使うこと（`Tensor.sum()` / `@` / `einsum` / `cumsum` 禁止）。
2. **WMMA 整数部 `max_diff = 0`**：
   - Dense パス・SRD パスともに、ランダム重み・ランダムコードブック上で CPU 参照 INT32 行列積と **`max_diff = 0`（bit 完全一致）**。
3. **Epilogue 融合（`HAD_K`, `HAD_N`, `HAS_DENSE`, `HAS_PERM` 全組合せ）の参照一致**：
   - `SRDLinear.forward`（CPU 参照 `mm64` 経路）に対し、許容 7 ペア `{128×128, 128×64, 128×32, 128×16, 64×64, 64×32, 64×16}`（および未回転 `1×1`）× `HAS_DENSE ∈ {false, true}` の全組合せで許容誤差内（FP32 参照比 `max_abs < 1e-4` 程度、FP16 出力なら ULP 基準内）を確認。
4. **TP=2 分割前後の一致テスト**：
   - Row-Parallel（`K = 640`, `tp_size = 2`, `had_k = 64`）および Column-Parallel（`N = 640`, `tp_size = 2`, シャード内帯分割）において、単一 GPU 実行結果と TP=2 結合結果が一致すること。
5. **チェックポイント往復一致**：
   - `export_srd_safetensors` → `load_srd_safetensors` 後の全メタデータ（`had_k`, `had_n`, `rot_scale_dtype`, `band_align`, `dense_rows`, `inv_row_perm`）と出力の bit 完全一致。
6. **実速度リグレッション確認（`M = 16, 32, 64, 256, 512`）**：
   - `HAS_DENSE=true, HAS_PERM=true` 融合カーネルが、`M=16` デコード域で EXL3-INT8 に対する速度優位を維持していること（別カーネル分割による launch overhead 悪化がないこと）。
