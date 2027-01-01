# SRD / SRD-Trellis（`src/srdt`）重み量子化仕様書（v3.2）

**SRD / SRD-Trellis（Seeded Residual Dither / 共有 Seed 層化トレリス）** は、AMD RDNA 4（`gfx1201` / Radeon AI PRO R9700 / Wave32）の `v_dot4_i32_iu8`・`v_wmma_i32_16x16x16_iu8`（W8A8）向けに設計された **`1.5〜5.0 bpw` 静的重み量子化仕様** である（実装パッケージ：[`src/srdt/`](../../src/srdt/)、推論ランタイム：`~/work/shelf` `feat/srd_quant`）。

- **現行主力（v3.2 / チェックポイント形式 `srdt_v3`）**：
  - **単一入れ子 16 KiB `Tp[4096]`**（`srdt3b / srdt4b / srdt5b` すべてで共有）＋ **`2-mul24` Fast Byte-SWAR ハッシュ**＋**Unsigned B（`row_sum_A << 7` 補正）**
  - **非対称トレリス窓**：`srdt3b / srdt4b` は高速な **16-bit Moore（`KB=1`）**、`srdt5b` のみ高精度な **24-bit Mealy 窓（層化バケット DP `KB=4/8/16`, `29.47 dB`）**
  - **純直交 W/A8 バランシング（対角スケーリング完全廃止）**：出力側 **`sv_row_balance`**（`H32` ブロック内行 RMS 正規化）＋ 入力側 **`h128_2pass`**（`o_proj / down_proj` 用 1-Launch FP16 LDS 2 段直交回転）により、**純 Per-Token A8（Per-K128 スケールなし）** のまま `EXL3-INT8` および `EXL3-W4A16` を精度面で完全制覇（`Muse-Glimmer-1.5-30B` `4.1749 bpw` 未接触 `ood_final` 4/4 ドメイン全勝、`KLD 0.01946` vs EXL3-INT8 `0.02017` / EXL3-W4A16 `0.01970`）。
- **レガシー（v1）**：ステートレス `SRD-4b`（§5、`format_version: "srd_v1"`）。
- **量子化手順・動的ビット配分**: [srd_process.md](./srd_process.md)
- **計測・ベンチマーク記録**: [srd_benchmark.md](./srd_benchmark.md)
- **残作業・ロードマップ**: [srd_todo.md](./srd_todo.md)

---

## 1. 概要・適用範囲・スタック役割分担

- **対象**：LLM 線形層（2D `nn.Linear`）および 3D 分割 MoE Experts（`gate_proj` / `up_proj` / `down_proj`）の重み量子化（Dense / MoE 両対応）。
- **次元制約**：入力次元 `in_features` ($K$) は **32 の倍数**（`h128_2pass` 使用時は `K % 128 == 0` かつ `K * 2 <= 64512` B）。出力次元 `out_features` ($N$) は **`srdt_v3` で 32 の倍数**（`had_n = 32` ブロックおよび 3-Band 境界すべて 32 行整列）。

### 1.1 既存方式との比較

| 項目 | EXL3-INT8 (`shelf mul24`, 1D) | ステートレス `SRD` (v1) | **`SRD-Trellis` v3.2（`srdt_v3`・本仕様主力）** |
|---|---|---|---|
| **コア構造** | 16-bit 1D トレリス | 32 重みステートレス＋共有 Seed | **非対称 4D トレリス：`3b/4b` 16b-Moore ＋ `5b` 24b-Mealy（`v=16`）** |
| **写像テーブル / LUT** | なし（ALU `mul24` + `udot4`） | 16 KiB LDS `Tp[4096]` | **単一入れ子 16 KiB LDS `Tp[4096]`（`3b/4b/5b` 完全共有）＋ 6-VALU `2-mul24` SWAR** |
| **`N(0,1)` 理論限界差 (`131k` 重み)** | `0.72` (3b) / `0.78` (4b) / `1.01 dB` (5b) | `0.88` (3b) / `0.86` (4b) | **`0.57` (3b) / `0.53` (4b) / `0.63 dB` (5b 24b-Mealy `29.47 dB`)** |
| **A8 活性化量子化** | **Per-K128**（128 要素ごとスケール） | Per-Token（`amax/127`） | **厳密 Per-Token（`amax/127` のみ）＋ `o/down` 1-Launch LDS `h128_2pass`** |
| **W/A バランシング** | なし | A 側白色化（OOD 過学習あり） | **純直交（W 歪み 0・データフリー）：出力 `sv_row_balance` ＋ 入力 `h128_2pass`** |
| **Decode 復元先** | `INT8`（Irwin-Hall-4 `[-128, 123]`） | `INT8`（`signed B`） | **Unsigned B（`s_tp[p] + d`、`^0x80808080u` 削減、`row_sum_A << 7` 補正）** |
| **実 30B 未接触 `ood_final` KLD** | `0.02017` (`W4A16: 0.01970`) | — | **`0.01946`（4/4 ドメイン完勝・`EXL3-W4A16` すら撃破、`4.1749 bpw`）** |

### 1.2 量子化スタック全体の役割分担

| 対象 | 採用方式 | 理由 |
|---|---|---|
| 重み `3.0〜5.0 bpw` | **`SRD-Trellis v3.2`（`srdt3b / srdt4b / srdt5b`）** | 4D コードブック＋`2-mul24` SWAR＋`5b` 24b-Mealy により Shannon 限界 `0.53〜0.63 dB` 帯 |
| 重み `1.5〜2.5 bpw` | **Mode A（2D 共有結合トレリス）** | 分数ビット帯での整数幅高速 Decode（125B MoE 向け） |
| 重み `W8` / Dense 退避帯 | **ネイティブ Dense INT8** | 上位 1〜2% 外れ値行および極小 `k_proj / v_proj`・異常 `o_proj` 用 |
| KV キャッシュ | **オンライン格子 VQ**（`docs/kv/`） | 推論中の毎トークン即時エンコードには Viterbi 不可 |

---

## 2. 現行主力（v3.2）：`SRD-Trellis` 数学モデル・コーデック仕様

### 2.1 単一入れ子 16 KiB `Tp[4096]` と `2-mul24` Fast Byte-SWAR（v3.1/v3.2 統一）

#### 単一入れ子コードブック `Tp_biased[4096]`（全ティア共有・追加 LDS `0 B`）
- `Tp_biased[0..4095]`（`uint32[4096]`, `16 KiB`）をモデル全体で 1 組だけ保持する。
- 先頭 256 エントリ `Tp_biased[0..255]` は `srdt3b` 用 8-bit インデックス空間（`cb3_unit` 由来・一意エントリ保証）を入れ子配置し、`Tp_biased[0..4095]` 全体が `srdt4b / srdt5b` 用 12-bit 空間（`scale_fp16 = 0.0320, sp = 0.96`, 安全域 `[-95, +95]`, `PACK_BIAS = 97`）を構成する。
- これにより、3-Band カーネル（`Dense + srdt5b + srdt4b` および `Dense + srdt4b + srdt3b`）のすべてが **同一 16 KiB LDS テーブル 1 本のみ** で完結する。

#### 共通 `2-mul24` Fast Byte-SWAR ハッシュ（6 VALU / 4 重み、途中の `& 0xFFFFFFu` 不要）
旧 `1-mul24` では上位バイト `d_3` の独立性偏りがあったため、RDNA 4 の `v_mul_u32_u24`（1 cycle、ハードウェアで自動的に上位 8 bit をマスク）を 2 段連結した無偏バイト SWAR ハッシュを採用する：

```cpp
// lane_salt = ((uint32_t)lane * 0x9E3779u) & 0xFFFFFFu;
// k_salt = SRDT_KSALT[t_quad & 7] (8 定数)
uint32_t u = st_raw ^ lane_salt ^ k_salt;
uint32_t h = __umul24(u, 0x9E3779u);
h = __umul24(h ^ (h >> 11), 0x85EBCDu);
uint32_t d = h & 0x3F3F3F3Fu;   // 4 バイト独立 6-bit [0..63] ディザ（桁上がりなし）
```

- **Unsigned B 経路（`SIGNED_OUT = false`）**：
  - `uint32_t wq_u8 = s_tp4[p] + d;`（`^ 0x80808080u` の 1 VALU/quad を削減し、`[0..255]` のまま `v_dot4_i32_iu8(true, x_i8, false, wq_u8)` / `wmma_iu8(true, A, false, B)` へ供給）。
  - 行和補正 `-(row_sum_A[m] << 7)` を出力エピローグで 1 回だけ減算する（Dense バンドは元から signed `int8_t` のまま `sudot4(true, x, true, w)` で処理し補正不要）。
- **Signed B 経路（`SIGNED_OUT = true`）**：L2/L3 常駐 `gemmd` Producer（および `Super64` フォールバック）での 128 行ストリップ展開時は `(s_tp4[p] + d) ^ 0x80808080u` により標準 signed `int8_t` へ復元する。

### 2.2 非対称トレリス窓とペイロード構造（32 重み = 8 quad 単位）

`4b` のエンコード速度（1.0×）と `5b` の超高精度（`29.47 dB`, `+0.27 dB` vs v2）を両立するため、窓幅を非対称分離する：

| モード | 窓幅・遷移 | エンコード DP | 32 重みサイズ | ペイロード構成（Word-Major `[K/32, N]`） |
|---|---|---|---|---|
| **`srdt3b`** (`3.000 bpw`) | **16-bit Moore** (`k_t=4b/q`) | `KB=1` 厳密 Viterbi | `12 B` | `s3_st: u32` (`8×u4`) ＋ `s3_pv: u32[2]` (`8×p8`) |
| **`srdt4b`** (`4.000 bpw`) | **16-bit Moore** (`k_t=4b/q`) | `KB=1` 厳密 Viterbi | `16 B` (`uint4`) | `s4_u4: u32[4]` (`.x = 8×u4`, `.y/.z/.w = 8×p12`) |
| **`srdt5b`** (`5.000 bpw`) | **24-bit Mealy** (`k_t=8b/q`) | **層化バケット DP** (`KB=4/8/16`) | `20 B` | `s5_st2: u32[2]` (`8×u8`) ＋ `s5_m0: u32` ＋ `s5_m12: u32[2]` (`8×p12`) |
| **`Dense INT8`** (`8.000 bpw`) | なし | 直接量子化 | `32 B` (`2×uint4`) | `den_lo: u32[4]` (cols `0..15`) ＋ `den_hi: u32[4]` (cols `16..31`) |

- **`srdt5b` 24-bit Mealy 窓**：状態遷移 $s_{t-1}$ (16b) $\xrightarrow{u_t\text{ (8b)}}$ $s_t$ において、遷移枝のディザを **24-bit 窓 `st24 = (s_{t-1} << 8) | u_t`** で決定する。全 `2^24` 状態を持たず、現行 16-bit 状態を `256` グループ × 上位 `KB`（探索 `KB=4` / 本番 `KB=16`）の層化バケットで探索することで、`N(0,1)` SQNR **`29.47 dB`**（Shannon 限界差 `0.63 dB`、EXL3-INT8 5b `29.09 dB` 比 **`+0.38 dB`**）を達成する。
- **Wave32 `32×32` タイル規約**：各 `32 行 × 32 列`（`1,024` 重み = `256` quad）を独立トレリスとし、Wave32 のレーン `l` (`0..31`) が直前レーンの終端状態を 1 命令 `__shfl_up` で引き継ぐ（`srdt5b` は 2 バイト `prev_st16` を引き継ぐ）。`K` 軸 32 列ごとに完全独立のため、任意 `K_shard % 32 == 0` でトレリス分断ゼロ。

### 2.3 Mode A（`1.5〜2.5 bpw` 低ビット・分数レート補完）
低ビット帯（125B MoE 向け等）では 2D 共有結合トレリス（`v=16`, `k_pair = 2R ∈ {3, 4, 5}`, タイル共有 Seed `b_seed = 5`）を併用可能（`R=2.0: 11.64 dB`, Shannon 限界差 `0.40 dB`）。`R ≥ 3.0` の標準は §2.1–2.2 の `SRD-Trellis v3.2` を用いる。

---

## 3. 純直交 W/A8 バランシング仕様（v3.2 コア革新）

### 3.1 出力側：`sv_row_balance`（完全フリーランチ）
出力 $y$ は FP16/FP32 のまま受け取るため、左側 `H32` 回転前に 32 行ブロック内の行 RMS 偏りを `sv_fp16` へ逃がしても活性側への副作用がゼロである：

$$
s_{v,\mathrm{mag}}[r] = \mathrm{clip}\!\left(\frac{\mathrm{RMS}(W_{\mathrm{perm}}[r])}{\mathrm{median}_{r' \in \text{blk}_{32}(r)} \mathrm{RMS}(W_{\mathrm{perm}}[r'])},\; 0.25,\; 4.0\right), \quad s_v[r] = \mathrm{fp16}\bigl(\mathrm{sign}_v[r] \cdot s_{v,\mathrm{mag}}[r]\bigr)
$$

### 3.2 入力側：`h128_2pass`（`o_proj` / `down_proj` 限定 1-Launch LDS 2 段直交回転）
対角スケーリング（SmoothQuant / MACaQ / 活性化白色化）は 4b/5b 重みに歪みを押し付け、かつ未知 OOD ドメインで休眠チャネル増幅リスクを持つ。そこで **完全データフリーかつ厳密直交（$Q_{\mathrm{2pass}}^\top Q_{\mathrm{2pass}} = I$）** な 2 段 `H128` 変換を `o_proj`（Attention ヘッド間偏り）および `down_proj`（SwiGLU 単一巨大スパイク）へ適用する：

$$
T_{\mathrm{2pass}}(X) = \Bigl(\mathrm{reshape}\bigl(\mathrm{transpose}_{B, 128}(X_{\mathrm{view}(B, 128)} H_{128}),\; (B, 128)\bigr)\Bigr) H_{128}, \quad B = K / 128
$$

- **ブロック転置置換 $P_T$**：要素 $(b, j)$（線形位置 $128 b + j$）を線形位置 $j \cdot B + b$ へ写像する厳密直交置換。`down_proj`（$K=19,968, B=156$）では全 156 ブロックを横断混合し（`BlkRMS: 3.33x → 1.04x`, 日本語 OOD A8 SQNR `+6.38〜+6.89 dB`）、`o_proj`（$K=4,096, B=32$）では全 32 Attention ヘッドを均等混合する（`BlkRMS: 2.99x → 1.04x`）。
- **重み・Hessian の厳密整合**：重み行 $W_{\mathrm{rot}} = T_{\mathrm{2pass}}(H_{32} D_v^{-1} W_{\mathrm{perm}} D_u)$ と回転 Hessian $H_{\mathrm{rot}} = Q_{\mathrm{2pass}}^\top (D_u H D_u) Q_{\mathrm{2pass}}$ は $\langle T(w), T(x)\rangle = \langle w, x\rangle$ を FP64 で `< 1e-12` 厳密保存し、重み側への歪み押し付けは厳密にゼロ。
- **1-Launch バンク競合ゼロ FP16 LDS 融合実装（R9700 / `shelf` `srd_input_rotate_quant_2pass_kernel`）**：
  - 1 CTA = 1 トークン（`512` または `1,024` スレッド = `16〜32` Wave32 で CU Wave 占有率 100%）、128 要素ブロックごとに `+2` half-word パディング（`kBlockStride = 130`, 4-byte 整列 `ds_read2_b32`）を施した動的 LDS = `B × 260 B`（`o_proj`: `8.1 KiB`、`down_proj`: **`40.6 KiB` ≤ 64 KiB LDS**）により `B=32/156` の LDS バンク競合を完全解消。
  - Pass 1（`Direct / Swiglu / AttnGate` 融合読込＋SwiGLU 入力 `row_perm` 吸収＋`su`＋レジスタ内 `FWHT128`）→ FP16 クランプ転置ストア（`[-65504, 65504]`）→ `__syncthreads()` → Pass 2（`ds_read2_b32` 読込＋`FWHT128`＋VGPR 直接保持＋CTA `amax`）→ INT8 書き出しを **1 カーネル・LDS 1 往復・追加 VRAM トラフィック 0 B** で完結（FP16 中間 SQNR `> 60 dB` vs A8 `41 dB`、単体 GPU テスト `rel_l2 = 0.000e+00` 0-ULP 一致）。
- **適用対象**：RMSNorm 直後の `q/k/v/gate` および `mlp.gate/up` はもともとブロック間が均一のため `input_transform = "h128"`（1-pass）を維持し、非正規化入力の `o_proj` / `down_proj` のみ `input_transform = "h128_2pass"` を設定する（全 4 ストリーム 2-pass より `o/down` 限定のほうが精度・速度ともに優位）。

### 3.3 推論演算順（v3.2 標準・純 Per-Token A8）
1. **入力回転＋Per-Token A8 量子化**：$x_{\mathrm{rot}} = T(x \odot s_u)$（`h128` または `h128_2pass`、純符号 $s_u \in \{-1, +1\}$、`mu = 0`）→ $s_A = \max(|x_{\mathrm{rot}}|) / 127.0$、$q_A = \mathrm{clamp}(\mathrm{round}(x_{\mathrm{rot}} / s_A), -127, 127)$。
2. **3-Band 量子化線形積**：$y_{\mathrm{rot}} = (q_A \hat{W}_{\mathrm{rot}}^\top) \cdot s_A \cdot \mathrm{scales}$。
3. **出力逆回転＋行順復元**：$y = \bigl((y_{\mathrm{rot}} H_{32}) \odot s_v\bigr)[:, \mathrm{inv\_row\_perm}]$（`mean_bias = 0`）。

---

## 4. RDNA 4 (`gfx1201`) バイナリレイアウト・3 経路ディスパッチ・`shelf` 統合

### 4.1 統一 Word-Major `U8` ペイロードレイアウト（`srdt_v3`）
単一の 1D `uint8` テンソル `{prefix}.weight_payload` 内に 3 バンド（すべて 32 行整列・`dense_shards=2` 時は `compute_srdt_v3_band_perm` で `H32` ブロック単位で整列結合）を連続格納する（`W = K / 32`）：

1. **Band 0 (`Dense INT8`, `n_den` 行)**：`den_lo` (`W × n_den × 16 B`) ＋ `den_hi` (`W × n_den × 16 B`)
2. **Band 1 (`mid`, `n_mid` 行)**：
   - `base_bits == 4`（`mid = srdt5b`）：`s5_st2` (`W × n_mid × 8 B`) ＋ `s5_m0` (`W × n_mid × 4 B`) ＋ `s5_m12` (`W × n_mid × 8 B`)
   - `base_bits == 3`（`mid = srdt4b`）：`s4_u4` (`W × n_mid × 16 B`)
3. **Band 2 (`base`, `n_base` 行)**：
   - `base_bits == 4`（`base = srdt4b`）：`s4_u4` (`W × n_base × 16 B`)
   - `base_bits == 3`（`base = srdt3b`）：`s3_st` (`W × n_base × 4 B`) ＋ `s3_pv` (`W × n_base × 8 B`)

### 4.2 `shelf`（`feat/srd_quant`, `srd.hip`）推論ディスパッチ仕様

| トークン数 `M` | 選択経路 | 実装要点 |
|---|---|---|
| **`M = 1〜4`**（Decode） | **`srdt_v3_decode_m1_kcoop_multi_kernel` / `kcoop_kernel`** | 1 CTA（8 Wave32）が 32 行 `H32` タイルを K 軸協調処理し、Wave 0 レジスタ内 `FWHT32`＋`sv`＋`row_perm` を融合書き出し（`0-ULP` 一致）。同一量子化入力を共有する `q/k/v/gate`（4 射影）および `mlp.gate/up`（2 射影）は Sandwich `srd_norm_rotate_quant_multi_kernel`＋単一 `multi` GEMV に束ねて起動（`tg = 35.24 tok/s`, EXL3 超え）。 |
| **`M = 5〜32`**（DFlash2 Verify / Draft 小バッチ） | **`srdt_v3_wmma_kcoop_multi_kernel` / `wmma_kcoop_kernel` (`MT=1/2`)** | 8 Wave32 が 32 行 `H32` タイルを K 軸協調 WMMA 処理し、`s_tp4` (`16 KiB` LDS) 再利用の K 集約＋レジスタ内 `FWHT32`＋`sv`＋`row_perm` を 1 カーネル融合。`tmp_accum` と 416 回の出力逆回転起動を全廃し、`QKVG`/`GateUp` 多重射影も 1 起動に束ねる（DFlash2 Target Verify `72.15 → 40.45 ms/rnd`）。 |
| **`M = 33〜127`**（中バッチ） | `srdt_v3_wmma_3band_kernel` (`MT=2/4`) | 4 命令 `v_permlanex16_b32` 転置による 1-Step 融合 `wmma_iu8`。 |
| **`M = 128`（または `wshuf` なし時）** | `srdt_v3_wmma_dual_lds_128x128_kernel` | Dual-LDS 1-Step 融合 `128×128` WMMA（奇数ストライド 9）。 |
| **`M > 128`（本番 Prefill）** | **`srdt_v3_prefill_gemmd_kernel` / `splitk_kernel`** | L2/L3 キャッシュ常駐 Producer-Consumer 128 行ストリップ展開＋レジスタ内 `__shfl_xor` `H32` 逆回転融合＋次段 Norm/SwiGLU LDS での `row_perm` 吸収により `tmp_accum` と ~50 GB HBM 往復を全廃（`pp512 = 2,563.8 tok/s`, **`pp2048 = 3,003.8 tok/s`**）。 |

---

## 5. レガシー（v1）：ステートレス `SRD-4b` 16 B 仕様（既存互換）

既存の `srd_v1` チェックポイント（`src/srdt/kernels/srd.hip`、`shelf` `trellis_version == 0` 経路）との完全後方互換を維持する：
- 1 ブロック = `32` 重み（`16 B` = `4 × uint32`）、`CODEBOOK_SIZE = 4096`、`PACK_BIAS = 97`、`raw0` (`dmode=0, base_scale=0.030, sp=0.90`) / `raw2` (`dmode=1, base_scale=0.0317, sp=0.89`)。
- `w0 = U`, `w1..w3 = 8 × 12-bit p_g`, 乗数 `(0x9E3779u, 0x85EBCDu, 0xC2B2AFu, 0x6B43A9u)`, `signed B` (`^ 0x80808080u`)。

---

## 6. チェックポイント保存形式（`srdt_v3` / `srd_v1`）

### 6.1 ディレクトリ構成

| ファイル名 | 必須 | 内容 |
|---|---|---|
| `srd_model.safetensors` | 必須 | 共有 `srd.tp_biased` / `srd.tp_i8`、全量子化層テンソル、非量子化コア層（`metadata={"format": "srdt_v3", "codec": "srdt_v3.2"}`） |
| `srd_config.json` | 必須 | `format_version`, `codec_version`, `average_bpw`, `quantized_layers`, `other_keys`, `vision_file` |
| `vision.safetensors` / `engram.safetensors` / `mtp.safetensors` | 任意 | 分離出力した VLM 視覚部 / PLE / MTP |
| HF 設定・トークナイザ一式 | 必須（`shelf` 直読時） | `config.json`, `generation_config.json`, `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja` 等 |

### 6.2 `srdt_v3` テンソルキーと `srd_config.json` スキーマ

| キー | 形状 | dtype | 説明 |
|---|---|---|---|
| `srd.tp_biased` / `srd.tp_i8` | `[4096]` / `[4096, 4]` | `int32` / `int8` | 全層・全モード（3b/4b/5b）共有単一入れ子コードブック |
| `{prefix}.weight_payload` | `[payload_bytes]` | `uint8` | §4.1 の統一 Word-Major 3-Band ペイロード |
| `{prefix}.scales` | `[N]` | `fp16` | 3-Band 整列済み行スケール（QAD `row_scale_delta` 畳み込み済み） |
| `{prefix}.su` / `{prefix}.sv` | `[K]` / `[N]` | `fp16` | 純符号 `su ∈ {-1,+1}` / `sv_row_balance`＋QAD `sv_delta` 畳み込み済み `sv` |
| `{prefix}.inv_row_perm` | `[N]` | `int64` | 3-Band 整列＋行感度ソートの逆置換（恒等置換時は省略可） |

```json
{
  "format_version": "srdt_v3",
  "codec_version": "srdt_v3.2",
  "codebook_size": 4096,
  "average_bpw": 4.17492,
  "quantized_layers": {
    "model.language_model.layers.0.mlp.down_proj": {
      "in_features": 19968,
      "out_features": 6656,
      "had_k": 128,
      "had_n": 32,
      "input_transform": "h128_2pass",
      "dmode": 0,
      "scale_mode": "per_channel",
      "scale_dtype": "fp16",
      "rot_scale_dtype": "fp16",
      "trellis_version": 3,
      "base_bits": 4,
      "mid_bits": 5,
      "dense_rows": 64,
      "mid_rows": 6592,
      "base_rows": 0,
      "has_su": true,
      "has_sv": true,
      "has_inv_row_perm": true,
      "has_act_mu": false,
      "has_mean_bias": false,
      "has_s_in": false,
      "has_bias": false,
      "heterogeneous_bands": false,
      "tier": "srdt5b_2d",
      "effective_bpw": 5.028846
    }
  },
  "other_keys": [],
  "vision_file": "vision.safetensors",
  "vision_keys": []
}
```
※ `input_transform` 省略時は `"h128"`（1-pass）として後方互換ロードされる。

---

## 7. 数値規約・棄却した設計案・本番コードマップ

### 7.1 数値規約（`AGENTS.md` 準拠）
- スケール算出・回転・Hessian・評価指標のすべての浮動小数集約は `srdt.numeric.sum64` / `sum64_rows` / `dot64` / `mm64` / `mv64` を厳守（`Tensor.sum()` / `.mean()` / `@` / `einsum` / バッチ `cumsum` 禁止）。参照実装 `docs/design/quant_math_reference.py` は変更不可。
- 独立 Python 参照デコーダ・SRD HIP カーネル・`shelf` CPU/GPU デコーダは `max_diff = 0`（0-ULP）で完全一致する。

### 7.2 棄却した設計案（再発防止メモ）
1. **A 側活性化平均引き（`mu`/`mean_bias`）・$\sqrt{\sigma}$ 白色化・MACaQ 対角スケーリング**：キャリブレーション分布への過適合（旧 OOD `+28.1%` 悪化）および 4b/5b 重み側への歪み押し付け（`o_proj` H-SQNR `-2〜-3 dB`）を招くため全面廃止し、純直交 `sv_row_balance` + `h128_2pass` へ一本化。
2. **全 4 ストリームへの `h128_2pass` 適用**：RMSNorm 直後の `q/k/v/gate`・`mlp.gate/up` はもともとブロック間が均一で、`2pass_all`（`0.01067`）より `o_proj + down_proj` 限定 `2pass_od`（`0.01058`）のほうが高精度かつ高速。
3. **`1-mul24` ハッシュおよび `4b` への 24b-Mealy 適用**：`1-mul24` は第 4 バイト `d_3` に偏りがあり、`4b` の Mealy 化はエンコード 4× 減速に見合わないため、`2-mul24`＋非対称分離（`3b/4b` 16b-Moore, `5b` のみ 24b-Mealy）を確定。
4. **`v=18` 状態幅・0-LUT 強制・`s=0.025` 小スケール・一様 3b 混合・FWHT 後 A8 クリッピング**：いずれも大規模検証で棄却済み。

### 7.3 本番コードマップ
- [`src/srdt/kernels/srd_trellis.hip`](../../src/srdt/kernels/srd_trellis.hip) — v3.1/v3.2 統一エンコーダ（`2-mul24`, `5b` 24b-Mealy `KB=4/8/16`）＆ 3-Band Unsigned B カーネル
- [`src/srdt/trellis.py`](../../src/srdt/trellis.py) — Python API・単一入れ子 `Tp[4096]`・CPU 参照デコーダ・Block-LDLQ
- [`src/srdt/rotation.py`](../../src/srdt/rotation.py) — 順序固定 FP64 `H128/H32` および `apply_hadamard_2pass_right_f64` / `rotate_hessian_2pass`
- [`src/srdt/allocator.py`](../../src/srdt/allocator.py) — 2 階層ラグランジュ動的ビット配分器（`v3.1/v3.2 + sv_row_balance` 曲線）
- [`src/srdt/export.py`](../../src/srdt/export.py) / [`scripts/export_srdt_v3_muse.py`](../../scripts/export_srdt_v3_muse.py) — `srdt_v3` チェックポイントエクスポータ＋CPU ビット一致検証
- [`scripts/quantize_muse_srdt_418.py`](../../scripts/quantize_muse_srdt_418.py) — 4-GPU 本番 PTQ（`--two-pass-h128 od`, `--sv-row-balance`, `--reuse-layers-dir`）＋クリーン 512K QAD
- [`scripts/quantize_dflash2_srdt_v3.py`](../../scripts/quantize_dflash2_srdt_v3.py) — DFlash2 Block Drafter 用 4-GPU 本番 `SRDT-v3.2` PTQ（5-tap 実特徴捕捉・高速ブロック Cholesky・`--propagate-quant`・46/46 CPU 0-ULP 検証エクスポート）
- [`tests/test_srdt_trellis.py`](../../tests/test_srdt_trellis.py) — `13 passed`（`h128_2pass` 直交性・Hessian 合同・FP16 LDS 精度・3-Band 全経路・TP=2・LDLQ・動的配分器）
- `~/work/shelf`（`feat/srd_quant`）：`srd.hip`（`h128_2pass` バンク競合ゼロ 1-Launch LDS + `kcoop_multi` Decode + **`wmma_kcoop` / `wmma_kcoop_multi` `M <= 32` DFlash2 Verify/Draft** + Sandwich `norm_rotate_quant_multi` + L2 常駐 `srdt_v3_prefill_gemmd`）・`drafter_linear.hip`・`dflash2/weights.cpp`・`dflash2/executor.hip`・`direct_forward.hip`・`model_weights.cpp`・`hf_manifest.cpp`・`weight_loader.cpp`・`test_srd_codec`・`test_srd_linear`

---

## 8. 関連ドキュメント

- 量子化手順・動的ビット配分：[srd_process.md](./srd_process.md)
- 計測・ベンチマーク記録：[srd_benchmark.md](./srd_benchmark.md)
- 残作業・ロードマップ：[srd_todo.md](./srd_todo.md)
- KV キャッシュ量子化仕様（`SeededResidual-KV` / `SR-KV`）：[sr_kv_spec.md](../kv/sr_kv_spec.md)
