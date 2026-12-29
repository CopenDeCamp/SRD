# SRD（Seeded Residual Dither）重み量子化仕様書

**SRD（Seeded Residual Dither）** は、AMD RDNA4（`gfx1201` / Wave32）の Packed INT8 WMMA（`v_wmma_i32_16x16x16_iu8`）向けに設計された、非 Trellis・状態遷移なし・厳密 **`4.000 payload bpw`** の 4-bit 重み量子化仕様である。

- **W4A4 ハイブリッド拡張仕様（`Raw-INT4` / `SRD-3b`）**: [srd_w4a4_spec.md](./srd_w4a4_spec.md)
- **量子化手順**: [srd_process.md](./srd_process.md)
- **計測・ベンチマーク記録**: [srd_benchmark.md](./srd_benchmark.md)
- **残作業・今後のタスク**: [srd_todo.md](./srd_todo.md)

---

## 1. 概要と適用範囲

- **対象**：LLM 線形層（2D `nn.Linear`）および 3D 分割 MoE Experts（`gate_proj` / `up_proj` / `down_proj`）の重み量子化
- **コア特性**：
  - **厳密 `4.000 payload bpw`**：32 重みあたり 16 バイト（`4 × uint32`）。
  - **状態遷移なし並列復号**：Trellis / Viterbi 依存を持たず、ブロック独立かつ 1 回の 32-bit 加算で 4 重み（`uint8x4`）を同時復元。
  - **桁上がりゼロ SWAR 復号**：バイアス済み 4D コードブック `Tp_biased[4096]`（16 KiB LDS）へ 6-bit SWAR ディザを直接加算（`u8x4`）し、直後に `i8x4 = u8x4 ^ 0x80808080u` で符号付き INT8 へ変換して `v_wmma_i32_16x16x16_iu8(signed_A=true, signed_B=true)` へ投入（`row_sum_A` 補正不要）。
- **次元制約**：入力次元 `in_features` ($K$) は **32 の倍数**であること（`WMMA` 実行時は $M \equiv 0 \pmod{16}$, $N \equiv 0 \pmod{16}$, $K \equiv 0 \pmod{32}$）。

---

## 2. 数学モデルとコードブック仕様

### 2.1 ブロック構成と復元式

1 ブロック（32 重み）を 8 グループ（$g \in \{0, \dots, 7\}$、各 4 重み）に分割し、前半 4 グループ（`half A`, $g = 0..3$）と後半 4 グループ（`half B`, $g = 4..7$）で構成する。

各グループ $g$（ハーフ内番号 $q = g \bmod 4$、要素 $j \in \{0, 1, 2, 3\}$）の量子化整数コード $\hat{q}_{g, j} \in [-126, +127]$ および実数復元値 $\hat{w}_{g, j}$ は次式で定義する。

$$
\hat{q}_{g, j} = T_p[p_g, j] + \bigl(d(s_h, q)_j - 31\bigr), \qquad
\hat{w}_{g, j} = \mathrm{scale} \cdot \hat{q}_{g, j}
$$

ここで：
- $p_g \in \{0, \dots, 4095\}$：グループ $g$ の 12-bit private 4D コードブックインデックス。
- $s_h \in [0, 2^{22})$：32-bit 共有 seed $U$ から得る 22-bit ハーフ seed（$g < 4$ なら $s_A$、$g \ge 4$ なら $s_B$）。
- $d(s_h, q)_j \in \{0, \dots, 63\}$：固定乗数から生成する 6-bit 無符号 SWAR ディザ。

### 2.2 コードブック定数・安全域制約

| 定数 | 値 | 役割 |
|---|---:|---|
| `BLOCK_WEIGHTS` | `32` | 1 ブロックあたりの重み数 |
| `GROUPS_PER_BLOCK` | `8` | 1 ブロックあたりの 4D グループ数 |
| `PAYLOAD_BYTES` | `16` | 1 ブロックあたりのペイロード長（`4 × uint32`） |
| `CODEBOOK_SIZE` | `4096` | 4D コードブックエントリ数（12-bit インデックス） |
| `DITHER_BIAS` | `31` | 6-bit ディザの中心バイアス（符号付き値域 `[-31, +32]`） |
| `DITHER_MAX` | `63` | 6-bit ディザ最大値（無符号値域 `[0, 63]`） |
| `TP_MIN` / `TP_MAX` | `-95` / `+95` | 符号付き INT8 コードブック `Tp[4096, 4]` の安全域 |
| `PACK_BIAS` | `97` (`128 - 31`) | 無符号パック用バイアス（`Tp_biased = Tp + 97 ∈ [2, 192]`） |

`Tp_biased[4096]` は 4 要素を little-endian の `uint8x4`（`uint32` 1 ワード）にパックし、全体サイズ **`16,384 B`（`16 KiB`）** として LDS に常駐させる。各バイトの和は最大 $192 + 63 = 255 < 256$ に収まるため、隣接バイトへの桁上がりは数学的に発生しない。

### 2.3 基準プリセットと決定論的コードブック訓練

標準コードブックは、`seed = 1103` の 4,000,000 個の 4D 標準正規ベクトル $N(0, I_4)$ に対する 60 反復の決定論的 k-means（FP64 集計）で生成し、係数 `sp` と基準 `base_scale` を掛けて `[-95, +95]` の整数へ丸める。

| モード | `dmode` | 基準 `base_scale`（FP16） | コードブック伸縮係数 `sp` | ディザシフト |
|---|---:|---:|---:|---|
| `raw0`（既定） | `0` | `float16(0.030)` (`0.029998779296875`) | `0.90` | なし |
| `raw2` | `1` | `float16(0.031707763671875)` | `0.89` | `>> 2` |

---

## 3. 16 B ペイロード配置と SWAR 並列復号仕様

### 3.1 対称 WMMA 対応 16 B ペイロードレイアウト

32 重みを 4 個の little-endian `uint32`（`w0, w1, w2, w3`）に格納する。

| ワード | ビット配置（LSB → MSB） | 役割 |
|---|---|---|
| `w0` | `local_a` (10b) \| `shared_g` (12b) \| `local_b` (10b) | 共有 32-bit seed $U$（$s_A = U \mathbin{\&} \texttt{0x3FFFFF}$, $s_B = U \gg 10$） |
| `w1` | `p0` (12b) \| `p1` (12b) \| `p4_lo` (8b) | `sub_half = 0`（lanes `0..15`）用 |
| `w2` | `p4_hi` (4b) \| `p5` (12b) \| `p6_hi` (4b) \| `p7` (12b) | 下位 16b：`sub_half = 0`、上位 16b：`sub_half = 1` |
| `w3` | `p2` (12b) \| `p3` (12b) \| `p6_lo` (8b) | `sub_half = 1`（lanes `16..31`）用 |

ビットパック／アンパック定義：

```python
w0 = U & 0xFFFFFFFF
w1 = p[0] | (p[1] << 12) | ((p[4] & 0xFF) << 24)
w2 = ((p[4] >> 8) & 0xF) | (p[5] << 4) | (((p[6] >> 8) & 0xF) << 16) | (p[7] << 20)
w3 = p[2] | (p[3] << 12) | ((p[6] & 0xFF) << 24)
```

Wave32 の 1 タイル（$K = 32$）において、`sub_half = lane >> 4` が `0`（lanes `0..15`）なら $(p_0, p_1, p_4, p_5)$（$k \in [0..7], [16..23]$）を、`1`（lanes `16..31`）なら $(p_2, p_3, p_6, p_7)$（$k \in [8..15], [24..31]$）を分岐なし・レーンシャッフルなしで抽出する：

```cpp
uint32_t lo_w = sub_half ? w.w : w.y;
uint32_t hi_w = sub_half ? (w.z >> 16) : w.z;

uint32_t pA0 = lo_w & 0xFFFu;
uint32_t pA1 = (lo_w >> 12) & 0xFFFu;
uint32_t pB0 = alignbit_b32(hi_w, lo_w, 24u) & 0xFFFu;
uint32_t pB1 = (hi_w >> 4) & 0xFFFu;
```

### 3.2 無桁上がり SWAR ディザ生成と 4 重み同時復元

固定 24-bit 奇数乗数（4 グループ分）：

$$
M_0 = \bigl(\texttt{0x9E3779u},\ \texttt{0x85EBCDu},\ \texttt{0xC2B2AFu},\ \texttt{0x6B43A9u}\bigr)
$$

各グループ $g \in \{0, \dots, 7\}$（$q = g \bmod 4$、$s = s_A$ if $g < 4$ else $s_B$）について、1 回の `v_mul_u32_u24` と 1 回の 32-bit 加算で 4 重みを同時復元する：

```cpp
uint32_t prod = __umul24(s, M0[q]);
uint32_t d    = (DMODE == 0)
              ? (prod & 0x3F3F3F3Fu)            // raw0
              : ((prod >> 2) & 0x3F3F3F3Fu);    // raw2
uint32_t u8x4 = s_tp[p_g] + d;                  // [2..255], carry = 0（無桁上がり中間表現 = q_i8 + 128）
uint32_t i8x4 = u8x4 ^ 0x80808080u;             // 符号付き INT8 [-126..+127]
```

### 3.3 GPU WMMA タイル配置と符号付き実行契約（`signed B` 一本化）

- **行優先ペイロード**：`weight_payload[N_srd, K // 32, 4]`（`uint32` / `int32` ビュー）
- **WMMA タイル配置**：`[N_srd // 16, K // 32, 16, 4]`（1 タイル = `16 × uint4 = 256 B`、16 B 整列 `uint4` ロード）
- **WMMA 実行契約（`signed_A=true, signed_B=true`）**：
  - 復号結果 `i8x4 = (s_tp[p_g] + d) ^ 0x80808080u` を `v_wmma_i32_16x16x16_iu8(signed_A=true, signed_B=true)` へそのまま投入し、オフセット補正なしで $C_{m,n} = \sum_k A_{m,k} q_{n,k}$ を得る。
  - `v_xor_b32` は in-place 上書きで追加 VGPR を消費せず、`row_sum_A` / `block_sum_A` の事前集計・バッファ保持・epilogue 減算および Dense INT8 帯との分岐をすべて不要にする。

---

## 4. スケーリング・両側 Hadamard 回転・N-banding・符号化仕様

### 4.1 スケーリング方式

| `scale_mode` | `scales` 形状（`srd_rows` = $N_{\mathrm{srd}}$） | 格納型 | 概要 |
|---|---|---|---|
| `per_channel`（既定） | `[N_srd]` | `fp16` / `fp32` | 出力行ごとのスケール |
| `per_128` | `[N_srd, K // group_size]` | `fp16` / `fp32` | グループ単位スケール（`group_size` は 32 の倍数、128 時 `4.125 bpw`） |
| `fixed` | `[1]` | `fp16` / `fp32` | 層共通スカラー `base_scale` |

加えて、任意の入力チャネルバランシングベクトル `s_in[K]`（`float32`、既定クリップ `[0.25, 4.0]`）をサポートする。量子化前に $W_{\mathrm{bal}} = W \cdot \mathrm{diag}(s_{\mathrm{in}})$ とし、推論時は入力を $x_{\mathrm{bal}} = x \oslash s_{\mathrm{in}}$ で割る（`offline` モードでは重み側へ戻す）。

### 4.2 活性化前処理（平均引き・$\sqrt{\sigma}$ 白色化）および両側ブロック Sylvester Hadamard 回転

正規化 Sylvester Hadamard 行列 $H_n$（$H_n^\top = H_n$, $H_n^2 = I$）をブロック対角に適用する。活性化の DC オフセットおよびチャネル間分散偏りを除去する共通前処理（`use_act_whitening=True` 時、`SRD-4b`・`Raw-INT4`・`SRD-3b`・`Dense INT8` 全層共通）を併用すると、変換は次式となる：

$$
Y = \Bigl((X - \mathbf{1}\mu^\top) D^{-1} H_K^\top \cdot (H_K D W H_N)\Bigr) H_N^\top + \mathbf{1}(\mu^\top W)
$$

- **平均引き（$\mu$ 減算）**：活性化チャネル平均 $\mu$ をオンライン減算し、補正項 $\mathrm{mean\_bias} = \mu^\top W$ をオフライン事前計算して Epilogue 末尾（`had_n`・`sv` の後）にバイアス加算する（追加 GEMM ゼロ）。
- **$\sqrt{\sigma}$ 白色化と死んだチャネルの下限クランプ（必須）**：キャリブレーション上で低分散のチャネルが未知トークンで発火し $1/\sqrt{\sigma_k}$ で暴走するのを防ぐため、中央値基準の下限クランプと無次元化を適用する：
  $$
  \sigma_{\mathrm{med}} = \max\bigl(\mathrm{median}(\sigma),\ 10^{-4}\bigr), \quad
  \sigma_{\mathrm{floor}} = \max\bigl(0.05 \cdot \sigma_{\mathrm{med}},\ 10^{-4}\bigr), \quad
  d_k = \sqrt{\frac{\max(\sigma_k,\ \sigma_{\mathrm{floor}})}{\sigma_{\mathrm{med}}}}
  $$
  `hadamard_rms_scale=False` の純粋符号 `su[k] ∈ {-1, +1}` に合成して `su_whitened[k] = su[k] / d_k` とし、オンラインでは `(x[k] - mu[k]) * su_whitened[k]` の 1 FMA で平均引き＋白色化＋符号回転を完了させる。重み側の吸収 $D W$ には、`su_whitened` を格納型（FP16 / FP32）へ丸めた**後の実効値**の逆数を用いる。$\mu, \sigma$ は入力 $X$ 側の統計量であるため TP シャード間（Plan A）でも完全一致する。
- **許容 `(had_k, had_n)` ペア（7 種）**：
  `(128, 128)`, `(128, 64)`, `(128, 32)`, `(128, 16)`, `(64, 64)`, `(64, 32)`, `(64, 16)`
- **決定論的符号ベクトル**：SHA-256 カウンタ PRNG（プレフィックス `srd_hadamard_v1:{seed}:{tag}:`、LSB 順）で `{-1.0, +1.0}` を生成。
- **`su` / `sv` スケールベクトル**：`hadamard_rms_scale=True` 時は重みの行・列 RMS を `su[K]` / `sv[N]` に吸収し、格納型（既定 `fp16`、範囲 `[1e-4, 65504]`）へ事前に丸めた実効値で量子化・推論の両方を一致させる。`hadamard_rms_scale=False` 時は純粋符号 `{-1, +1}`（または上記 `su_whitened`）を用いる。
- **変換式と推論順**：
  - 量子化対象（回転後重み）：$W_{\mathrm{rot}} = H_N D_v^{-1} (P W_{\mathrm{bal}}) D_u^{-1} H_K^\top$（$D_u = \mathrm{diag}(s_u)$, $D_v = \mathrm{diag}(s_v)$, $P$ は N-banding 行置換）
  - 推論演算順：
    1. 入力バランシング／平均引き（任意）：$x_{\mathrm{bal}} = (x - \mu) \oslash s_{\mathrm{in}}$
    2. 入力回転（`had_k > 1`）：$x' = (x_{\mathrm{bal}} \odot s_u) H_K^\top$
    3. 量子化線形積：$y_{\mathrm{rot}} = x' \hat{W}_{\mathrm{rot}}^\top$（Dense INT8 帯 `[0 .. dense_rows)` と SRD 帯 `[dense_rows .. N)`）
    4. 出力逆回転（`had_n > 1`）：$y_{\mathrm{perm}} = (y_{\mathrm{rot}} H_N) \odot s_v$
    5. 行順復元・バイアス加算：$y = y_{\mathrm{perm}}[:, \mathrm{inv\_row\_perm}] + \mathrm{mean\_bias} + b$

### 4.3 N-banding（出力感度別帯分割）

出力行感度 $\mathrm{diag}(H_O)$（YAQA 損失スコア `diag(H_O)[n] * row_out_energy[n]` 等、または外れ値指標混合）に基づき、出力行を上位の **Dense INT8 保護帯** と残余の **SRD 帯** に分割する。

- **アライメント規則**：帯幅の最小単位は $a \cdot h$（$h \ge 1$ 整数）。下限 $a$ は回転有効時 $a = \mathrm{had\_n}$、回転無効時 $a = 16$。全帯の開始・終了位置は $a$ の倍数に揃えることで、$H_{\mathrm{had\_n}}$ ブロック境界を跨ぐ誤差漏洩を防ぐ。
- **Dense INT8 帯（`[0 .. dense_rows)`）**：行ごとの対称 INT8 量子化 `dense_q_i8[dense_rows, K]`（`int8`、`[-127, +127]`）と `dense_scales[dense_rows]`（`fp16`/`fp32`）。
- **SRD 帯の行順序（`n_band_srd_row_order`）**：
  - `"orig"`（既定）：非 Dense 行は元の行順を保持。`dense_rows == 0` かつ全 SRD 帯が同一 `scale_mode` の場合、置換が恒等となるため `inv_row_perm = None`（ランタイム置換ゼロ）。
  - `"desc"`：感度降順で SRD 帯を配置し、`inv_row_perm` で復元。

### 4.4 LDLQ と決定論的オフライン高速エンコーダ

- **ブロック LDLQ**：入力 Hessian $H_I$（回転時は $H' = H_K D_u H_I D_u H_K^\top$）の 32 列ブロック LDL 分解により、列ブロック間の量子化誤差を伝播する。任意で対角 Hessian 重み `col_weights_32` をエンコーダへ渡せる。
- **高速 GPU エンコーダ（`srd_encode_fast_kernel`）**：
  1. 非一様 `32^4` 4D LUT（軸境界 `SRD_NU32_EDGES`、`k_grid ∈ {1, 2}`）による高速近似
  2. 純 LDS `16^4` 2-bit 厳密下界ビットマップ（`48 KiB` LDS）＋ Wave32 生存圧縮
  3. 決定論的 TA 較正・bitonic sort・ラウンド同期 Half B 分枝限定探索
  4. 上位 `refine_M` 候補に対する厳密 4,096 点 FP32 再評価（任意で `col_weights_32` 重み付き）と 16 B 対称パック
- **エンコーダプリセット（`FAST_ENCODER_PRESETS`）**：

| プリセット | `k_grid` | `G_lim` | `A_lim` / `B_lim` | `S_init` | `K_g_target` | `refine_M` |
|---|---:|---:|---:|---:|---:|---:|
| `quality` | `2` | `4096` | `1024` / `1024` | `128` | `768` | `4` |
| `balanced`（既定） | `2` | `4096` | `1024` / `1024` | `128` | `512` | `4` |
| `fast` | `1` | `4096` | `1024` / `1024` | `64` | `256` | `4` |

---

## 5. チェックポイント保存形式（`srd_v1`）

### 5.1 ディレクトリ構成

| ファイル名 | 必須 | 内容 |
|---|---|---|
| `srd_model.safetensors` | 必須 | 共有コードブック、全量子化層テンソル、および非量子化コア層（`metadata={"format": "srd_v1"}`） |
| `srd_config.json` | 必須 | フォーマットバージョン・コーデック設定・各層メタデータ・分離ファイル一覧 |
| `engram.safetensors` | 任意 | 分離出力した PLE N-gram（Engram）テーブル（`kind="engram"`） |
| `mtp.safetensors` | 任意 | 分離出力した Multi-Token Prediction 層（`kind="mtp"`） |
| `vision.safetensors` | 任意 | 分離出力した VLM 視覚エンコーダ／プロジェクタ（`kind="vision"`） |

### 5.2 テンソルキー一覧（`srd_model.safetensors`）

**共有コードブック（モデル共通・1 組）**

| キー | 形状 | dtype | 説明 |
|---|---|---|---|
| `srd.tp_biased` | `[4096]` | `int32` | バイアス済み `uint8x4` コードブック（`Tp + 97`） |
| `srd.tp_i8` | `[4096, 4]` | `int8` | 符号付き元コードブック（`[-95, +95]`） |

**2D 量子化層（`SRDLinear`、プレフィックス `{name}`）**

| キー | 形状 | dtype | 条件 |
|---|---|---|---|
| `{name}.weight_payload` | `[N_srd, K // 32, 4]` | `int32` | 必須（`uint32` ビットパターン） |
| `{name}.scales` | `[N_srd]` / `[N_srd, K // G]` / `[1]` | `fp16` / `fp32` | 必須（異種帯時はプレースホルダ `[1]`） |
| `{name}.band_scales_{i}` | 帯 `i` のスケール形状 | `fp16` / `fp32` | `heterogeneous_bands == true` 時 |
| `{name}.s_in` | `[K]` | `fp32` | `has_s_in == true` 時 |
| `{name}.su` | `[K]` | `fp16` / `fp32` | `has_su == true` 時 |
| `{name}.sv` | `[N]` | `fp16` / `fp32` | `has_sv == true` 時 |
| `{name}.dense_q_i8` | `[N_dense, K]` | `int8` | `dense_rows > 0` 時 |
| `{name}.dense_scales` | `[N_dense]` | `fp16` / `fp32` | `dense_rows > 0` 時 |
| `{name}.inv_row_perm` | `[N]` | `int64` | `has_inv_row_perm == true` 時 |
| `{name}.bias` | `[N]` | 元 dtype | バイアスあり時 |

**3D 分割 MoE Experts（`SRDExperts` / `SRDStackedLinear`、プレフィックス `{name}.{gate_proj|up_proj|down_proj}`）**

上記 2D キーの先頭次元にエキスパート軸 `E = num_experts` を付与した形状（例：`weight_payload` は `[E, N_srd, K // 32, 4]`、`scales` は `[E, N_srd]` 等）で格納する。

### 5.3 `srd_config.json` スキーマ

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
      "had_n": 16,
      "has_su": true,
      "has_sv": true,
      "dense_rows": 80,
      "has_inv_row_perm": true,
      "band_meta": [],
      "band_align": 16,
      "heterogeneous_bands": false,
      "effective_bpw": 4.105
    }
  },
  "quantized_experts": {},
  "other_keys": []
}
```

---

## 6. 数値規約と再現性保証

- **順序固定 FP64 集約（`math_mode="exact"` 既定）**：量子化スケール計算・Hadamard 回転・Hessian 構築・感度集計・評価指標のすべての浮動小数集約は、CPU（`ordered_sum_cpu` / `ordered_gemm_cpu`、非ベクトル化・非アンロール）と GPU（`ordered_sum_hip` / `ordered_gemm_hip`）で 0 ULP 一致する昇順 FP64 和・GEMM を用いる。
- **エンコーダ決定性**：`srd_encode_fast_kernel` は再実行差分 0（100% bit-exact 決定論的）である。
- **復号経路の bit 一致**：独立 Python 参照デコーダ・NumPy デコーダ・HIP 単独デコーダ・融合 WMMA GEMM カーネルの 4 経路は、すべての有効ペイロードに対して `max_diff = 0` で完全一致する。

---

## 7. 関連ドキュメント

- 重み量子化 計測・ベンチマーク記録：[srd_benchmark.md](./srd_benchmark.md)
- 重み量子化 残作業（TODO）：[srd_todo.md](./srd_todo.md)
- 推論ランタイム実装ガイド：[srd_impl_guide.md](../miscs/srd_impl_guide.md)
- W4A4 ハイブリッド拡張仕様（`Raw-INT4` / `SRD-3b`）：[srd_w4a4_spec.md](./srd_w4a4_spec.md)
- KV キャッシュ量子化仕様（`SRD-KV`）：[srd_kv_spec.md](../kv/srd_kv_spec.md)
