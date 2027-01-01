# SeededResidual-KV（SR-KV）キャッシュ量子化仕様書（v3.0：非対称 K-INT8 / V-FP16 Direct8D ＋ 平均引き・$\sqrt{\sigma}$ 白色化仕様）

- **文書ステータス**: v3.0（規範仕様書／机上計測記録は [sr_kv_benchmarks.md](./sr_kv_benchmarks.md)、残作業・実装前確定事項は [sr_kv_todo.md](./sr_kv_todo.md) に分離）
- **対象ハードウェア**: AMD RDNA4（`gfx1201` / Wave32、`v_wmma_i32_16x16x16_iu8`・`v_wmma_f32_16x16x16_f16`）
- **対象用途**: LLM 推論用 Paged KV キャッシュ（オンライン並列符号化＋圧縮状態直読 WMMA Attention）

---

## 1. 概要と標準ティア構成（`k4v3` / `k4v4` / `k3v3`）

**SeededResidual-KV（略称 `SR-KV`, CLI `sr_kv`）v3.0** は、非 Trellis・状態遷移ゼロの 16 要素独立 2D ベクトル量子化＋共有 Seed 学習済み 8D 残差テーブル（擬似乱数ディザ不使用、v2.1 と **100% 同一の物理バイナリレイアウト・bpc**）を基盤とし、次の 4 要素を統合した KV キャッシュ量子化仕様である。

1. **平均引き ($\mu$) ＋ $\sqrt{\sigma}$ 白色化 ＋ RHT-256/128 前処理（追加 KV バイト `0 B`）**：
   - 非均一ガウシアン分布に対し Cauchy-Schwarz 最適な $d_j = \sqrt{\sigma_j}$（Key 側は $Q$ 統計併用時 $d_{K,j} = \sqrt{\sigma_{K,j}/\sigma_{Q,j}}$）とチャネル平均引き $\mu$ を適用し、死んだチャネルの暴走を防ぐ下限クランプ $\sigma_{\mathrm{floor}} = 0.05\,\sigma_{\mathrm{med}}$ を設ける。
   - **Key 側の平均引き補正項 $q^\top \mu_K$ は Softmax シフト不変性により推論時計算が完全ゼロ**、**Value 側も $\sum_t p_t = 1$ により出口 1 FMA（$O(1)$）のみ**で厳密に閉じる。
2. **非対称 K-INT8 / V-FP16 `Direct8D` 残差テーブル（`__umul24` ハッシュ全廃）**：
   - `indep5`（5-bit = 32 候補）・`ov424`（6-bit = 64 候補）の half-seed 空間に対し、分散維持型・反相関 8D 残差 EM（`varlock_em`）で最適化した 8 要素残差テーブル `Td_8w[32]` / `[64]` を LDS に直接常駐させる。
   - **Key 側（$Q K^\top$ `iu8` WMMA）**：`uint2`（`256 B` / `512 B` LDS）を `ds_load_b64` 1 発で取得し、ゼロキャリー `u8x4` 加算から `v_wmma_i32_16x16x16_iu8` へ直結する。
   - **Value 側（$P V$ `f16` WMMA）**：`Tp_h2` + `Td_h8`（`half2×4`、`640 B〜1.5 KiB` LDS）を `ds_load_b128` 1 発＋`v_pk_add_f16` 1 命令で FP16 復元し、`u8 → f16` 変換と `-128` バイアス除去を廃止する（※WMMA 投入前の `[16_T × 16_D]` タイル転置契約は §6.2 を参照）。
3. **実最大表現半径に基づく厳密動的クリップ安全弁（§4.2）**：
   - 各レートの実最大表現値（`max_rec_int` / `max_rec`）を `amax` ガードの分母に採用し、RHT 後の残存スパイクに対する過クリップを防ぐ。
4. **定数キャッシュ（`__constant__`）常駐オンライン Encode（§5）**：
   - 残差テーブル `c_td_enc` を定数キャッシュに配置し、Wave32 単位で状態遷移なし・DP 用 LDS `0 B` のオンライン並列符号化を行う。

### 標準 3 ティア構成（主力採用：`k4v3` / `k4v4` / `k3v3`）

| 構成 (`--kv-cache-dtype`) | 推奨 seed モード | 実効 bpc (`d=256`) | 実効 bpc (`d=128`) | 位置づけ |
|---|---|---:|---:|---|
| **`sr_kv:k4v3`** *(既定主力)* | **`indep5`** (`32 ev`) | **`3.688`** | **`3.750`** | 精度・省 VRAM・復号 LDS 最小の既定構成 |
| **`sr_kv:k4v4`** *(高忠実度)* | **`indep5`**（極限精度時 `ov424`） | **`4.188`** | **`4.250`** | 出力忠実度最優先構成 |
| **`sr_kv:k3v3`** *(最大省 VRAM)* | **`ov424`** (`64 ev`, 高速時 `indep5`) | **`3.188`** | **`3.250`** | 超長文脈・最大圧縮向け構成 |

*5-bit（`k5v3`/`k5v4`/`k5v5`）も同一レイアウト互換の拡張レートとして §2.3・§3 で定義する。各構成の机上精度・速度比較は [sr_kv_benchmarks.md](./sr_kv_benchmarks.md) を参照。*

---

## 2. 数学モデルと非対称 K/V `Direct8D` コードブック仕様

### 2.1 ブロック構成と非対称 K/V 復元式（16 要素独立・10-bit seed）

ヘッド次元 $d \in \{128, 256\}$（32 の倍数）を WMMA 1 タイル（$K = 32$）対応の 32 要素スライスへ分割し、`gfx1201` Wave32 WMMA のサブハーフ担当（`sub = lane >> 4`）に厳密一致する **2 個の独立 16 要素ブロック** で構成する。

- **`blk 0`（`sub = 0`、`lanes 0..15` 担当）**：`half A` = 座標 `0..7`（4 ペア）、`half B` = 座標 `16..23`（4 ペア）、独立 10-bit seed $U_0$
- **`blk 1`（`sub = 1`、`lanes 16..31` 担当）**：`half A` = 座標 `8..15`（4 ペア）、`half B` = 座標 `24..31`（4 ペア）、独立 10-bit seed $U_1$

前処理後（§4.1：平均引き・$\sqrt{\sigma}$ 白色化・RHT）のベクトル $y$ に対し、各 16 要素ブロック $b$・ハーフ $h \in \{0, 1\}$・ハーフ内ペア $p \in \{0, 1, 2, 3\}$ の復元値を役割別に定義する。

- **Key 側（`iu8` WMMA 直結、整数ドメイン）**：
  $$\hat{y}^{(K)}_{b,h,2p:2p+2} = s_{\mathrm{vec}}^{(K)} \cdot \Bigl(T_p^{(K)}[c_{b,h,p}] + T_d^{(K)}[s_{b,h}, p]\Bigr)$$
- **Value 側（`f16` WMMA 直結、FP16 `half2` ドメイン）**：
  $$\hat{y}^{(V)}_{b,h,2p:2p+2} = s_{\mathrm{vec}}^{(V)} \cdot \mathrm{fp16}\!\Bigl(T_p^{(V)}[c_{b,h,p}] + T_d^{(V)}[s_{b,h}, p]\Bigr)$$

ここで：
- $s_{\mathrm{vec}} \ge 0$：ベクトル全体（$d$ 要素）で共有する **単一 FP16 スケール**（ゼロ入力時は `0.0`）。
- $c_{b,h,p} \in \{0, \dots, K_p - 1\}$：ペアごとの private 2D `Quad4x` コードブックインデックス（3-bit: 5b / 4-bit: 7b / 5-bit: 9b）。
- $s_{b,h}$：10-bit ブロック seed $U_b$ からビット連結のみで得るハーフ seed（`indep5`: 5 bit `[0..31]`、`ov424`: 6 bit `[0..63]`）。
- $T_d[s, 0..3]$：ハーフ seed $s$ が直接参照する **4 ペア（8 要素）一括の学習済み 8D 残差ベクトル**（`half A` / `half B` 共有で LDS 半減）。

### 2.2 K 側無桁上がり（Zero-Carry）SWAR バイアス契約

Key 側では `v_wmma_i32_16x16x16_iu8(signed_A=true, signed_B=false)` へ XOR なしで直結するため、符号付き整数和 $q = T_p + T_d \in [-126, +126]$ を無符号バイト和 $u = q + 128 \in [2, 254]$ へ写像する。

各テーブルの最大絶対値を $t_{\max} = \max|T_p^{(K)}|$、$td_{\max} = \max|T_d^{(K)}|$ とし、次を厳守する：

$$
b_d = td_{\max}, \qquad b_p = 128 - td_{\max}, \qquad t_{\max} + td_{\max} \le 126
$$

- メモリ／LDS 格納値：
  - `s_tp[c]`（`uint16_t` = `uint8x2`）：$T_p^{(K)}[c] + b_p \in [128 - td_{\max} - t_{\max},\ 128 - td_{\max} + t_{\max}] \subseteq [2, 254 - 2\,td_{\max}]$
  - `s_td[s]`（`uint2` = `uint8x8`）：$T_d^{(K)}[s] + b_d \in [0,\ 2\,td_{\max}]$
- 復元（2 ペア = 4 要素を 32-bit 整数加算 1 命令）：
  $$u_{8\times 4} = \bigl(\texttt{s\_tp}[c_0] \mid (\texttt{s\_tp}[c_1] \ll 16)\bigr) + \texttt{s\_td}[s].\texttt{x} \quad \in [2, 254]^4 < 256$$

> [!NOTE]
> **なぜ Key 側で `^ 0x80808080u`（signed B）ではなく `unsigned B + 128 * row_sum_Q` を採るか**：
> Weight 用の SRD-4b と異なり、SR-KV Key は全 $d$ 次元を通して **単一スカラー $s_K[t]$** を共有する。そのため `row_sum_Q[q]` はクエリあたり 1 個の `int32` のみで済み、エピーログの減算も 1 タイルあたり 1 回のみである。`unsigned B` 直結により 32 次元内ループから `4 × v_xor_b32` を削減しつつ、$d \le 512$ で `int32` オーバーフローおよび FP32 仮数丸め損失ゼロを保証できる（$\max|\text{acc}| \le 256 \times 127 \times 254 \approx 8.26 \times 10^6 < 2^{24}$）。

### 2.3 レート別・役割別 確定パラメータ一覧

訓練 `seed = 1103`・検証 `seed = 2207` で選定した標準パラメータ：

| パラメータ | **3-bit (`k3`/`v3`)** | **4-bit (`k4`/`v4`)** | *(互換拡張)* **5-bit (`k5`/`v5`)** |
|---|---:|---:|---:|
| ペア private bit $r_p$ ($K_p = 2^{r_p}$) / `Quad4x` 基底 $K_{\mathrm{base}}$ | `5 b` ($32$ / `8 点`) | `7 b` ($128$ / `32 点`) | `9 b` ($512$ / `128 点`) |
| ブロック seed bit（16 要素独立 × 2 / 32w） | `10 b × 2` (`0.625 bpc`) | `10 b × 2` (`0.625 bpc`) | `10 b × 2` (`0.625 bpc`) |
| **K 側 (`Direct8D-INT8`)** `c_base` / `alpha`* / `sd` (`indep5` / `ov424`) | `0.036` / `0.88`/`0.84` / `0.45` | `0.032` / `0.86`/`0.86` / `0.34` | `0.028` / `0.86`/`0.86` / `0.28` |
| **K 側** $(t_{\max}, td_{\max})$ / バイアス $(b_p, b_d)$ | `(56/54, 31)` / `(97, 31)` | `(84/82, 23)` / `(105, 23)` | `(107, 19)` / `(109, 19)` |
| **K 側** 実最大表現整数 `max_rec_int`（$= t_{\max} + td_{\max}$, §4.2 分母） | **`87` / `85`** | **`107` / `105`** | **`126` / `126`** |
| **K 側** Decode LDS（`s_tp + s_td`、`indep5` / `ov424`） | **`320 B` / `576 B`** | **`512 B` / `768 B`** | `1,280 B` / `1,536 B` |
| **V 側 (`Direct8D-FP16`)** `alpha`* / `sd` (`indep5` / `ov424`) | `0.88`/`0.84` / `0.45` | `0.86`/`0.86` / `0.28`/`0.34` | `0.86`/`0.86` / `0.28` |
| **V 側** 実最大表現半径 `max_rec`（§4.2 分母、`indep5`/`ov424`） | **`3.35` / `3.30`** | **`3.50` / `3.59`** | **`4.13` / `3.96`** |
| **V 側** Decode LDS（`s_tp_h2 + s_td_h8`、`indep5` / `ov424`）† | **`640 B` / `1,152 B`** | **`1,024 B` / `1,536 B`** | `2,560 B` / `3,072 B` |
| 推奨 Encode LUT（`Quad4x` 均一、`s_j1 + s_tb` LDS） | `G=32` (**`1,088 B`**) | `G=48` (**`2,560 B`**) | `G=64` (`5,120 B`) |

*\* `alpha` は `Quad4x` 初期基底のスケーリング係数（§2.4 参照）。`sd` は $T_d$ の **座標あたり RMS**（$\sqrt{\frac{1}{8S}\sum_{s,i} T_d[s,i]^2} = s_d$）。*
*† V 側の Decode LDS はテーブル本体のみの容量。$P V$ 融合 WMMA で LDS ステージング転置を行う場合は別途 `576 B〜1,152 B` を加算する（§6.2）。*

### 2.4 `Quad4x` 基底コードブック＋分散維持型・反相関 8D 残差 EM（`varlock_em`）

1. **初期化**：訓練専用 `seed = 1103` で第 1 象限折り畳み 2D ガウス k-means++（80 反復・FP64 重心更新）により初期 `Quad4x` コードブック $C_{\mathrm{q4}} \in \mathbb{R}^{K_p \times 2}$ を生成し、初期スケール係数 `alpha` を適用（$T_p^{(0)} = \alpha \cdot C_{\mathrm{q4}}$）する。残差表 $T_d^{(0)}$ は 8D 単位球面上の対蹠最遠点サンプリング（$\{v, -v\}$ 対、$S/2$ 対）を座標あたり RMS `sd` へスケールして生成する。
2. **分散維持型交互 EM（`varlock_em`, 18 反復, 65,536 個の 8D 標準正規標本）**：
   - **E ステップ**：各 8D 標本 $x$ に対し全 $S \in \{32, 64\}$ 候補の厳密最良ペア割り当て $(s^*, c^*_{0..3})$ を算出する。
   - **M ステップ（`Td` 更新＋分散ロック）**：対蹠対 $(s,\ s + S/2)$ を統合平均してゼロ平均・対蹠対称を厳密に保った後、全体の座標あたり RMS をターゲット `sd` へ毎回再正規化する（単純 EM による原点過集中・分散収縮を防止）。
   - **M ステップ（`Tp` 更新）**：残差 $x - T_d[s^*]$ を第 1 象限へ折り畳んで `Quad4x` 基底 $K_{\mathrm{base}}$ 点を更新し、4 象限へ再展開する。
   - **量子化投影**：K 側は `clip(rint(· / c_base), -t_max, t_max)` / `[-td_max, td_max]` の INT8 へ、V 側は `float16`（`half2`）へ丸めて確定する。
3. **インデックス符号化規約（$r_p$ bit）**：下位 $(r_p - 2)$ bit = 基底 `j ∈ [0, K_base - 1]`、bit $(r_p - 2)$ = `sgn0`、bit $(r_p - 1)$ = `sgn1`（v2.1 と完全同一）。

### 2.5 `Direct8D` 残差ロード規約（`__umul24` 全廃・10-bit seed 復元）

10-bit ブロック seed（`snA: 4b`, `snB: 4b`, `hi2: 2b`）からのハーフ seed `(sA, sB)` 復元はビット連結のみ（状態遷移なし）：
- **`indep5`（既定）**：`sA = snA | ((hi2 & 1u) << 4u)`、`sB = snB | ((hi2 >> 1u) << 4u)`（各 5 bit `[0..31]`）
- **`ov424`（高精度）**：`sA = snA | ((snB & 3u) << 4u)`、`sB = snB | (hi2 << 4u)`（各 6 bit `[0..63]`）

復号時の残差取得は `__umul24` を一切使わず LDS から 1 命令で取得する：

```cpp
// Key 側 (iu8 WMMA): 8 要素分のバイアス済み残差を 1 発の ds_load_b64 で取得
uint2 tdA = s_td_u2[sA];                          // tdA.x = pairs 0,1; tdA.y = pairs 2,3
uint32_t u0 = tpA0 + tdA.x;                       // [2..254]^4, carry = 0 -> iu8 WMMA (signed_B=false)

// Value 側 (f16 WMMA): 8 要素分の half2×4 残差を 1 発の ds_load_b128 で取得
Half8 tdA = s_td_h8[sA];                          // 4 x __half2 = 16 B
v_h2[0] = __hadd2(s_tp_h2[pA[0]], tdA.v0);        // v_pk_add_f16 (1 inst / 2w) -> [16_T x 16_D] 転置後に f16 WMMA
```

---

## 3. 物理バイナリレイアウトと Paged KV 格納仕様（v2.1 完全互換）

v2.1 と物理レイアウト・アライメント・bpc を **100% 維持** する。KV キャッシュページへの追加メタデータはゼロである。

### 3.1 対称 WMMA 完結ペイロード配置（`sub = 0` / `sub = 1` 完全分離 + `seed_hi2`）

| レート | サブハーフ内フィールド（16 要素 / tok / sub） | ロード命令 | ペイロード bpc |
|---|---|---|---:|
| **3-bit** | `lo32` = `segA[0..23] \| (segB[0..7] << 24)`、`hi16` = `segB[8..23]`（各 `seg = p0..p3(20b) \| (sn << 20)(4b)`）＋ `seed_hi2` (2b/tok) | `load_b32` + `load_u16` + 共有 `load_b32` | **`3.125`** |
| **4-bit** | `wA` = `p0..p3(28b) \| (snA << 28)(4b)`、`wB` = `p4..p7(28b) \| (snB << 28)(4b)`（`uint2`）＋ `seed_hi2` (2b/tok) | `load_b64` + 共有 `load_b32` | **`4.125`** |
| *(拡張)* **5-bit** | 4-bit 基底 `uint2`（各ペア下位 7b = `j ∈ [0..127]` × 8 + `snA/snB`）＋ `msb16`（ペア `p ∈ [0..7]` の `(sgn0, sgn1)` を bit `[2p+1 : 2p]` へ格納）＋ `seed_hi2` (2b/tok) | `load_b64` + `load_u16` + 共有 `load_b32` | `5.125` |

### 3.2 Paged KV キャッシュ SoA タイル配置（`page_tokens = 16`）

```text
Page layout (per layer, physical_page, kv_head; T = page_tokens = 16, D32 = head_dim / 32, SUB = 2):
  [3-bit]  code_lo32 : uint32_t[D32][2][16]   = D32 * 128 B   (d=256 -> 1,024 B)
           code_hi16 : uint16_t[D32][2][16]   = D32 *  64 B   (d=256 ->   512 B)  [基底計 1,536 B]
  [4-bit]  code_u2   : uint2   [D32][2][16]   = D32 * 256 B   (d=256 -> 2,048 B)
  [5-bit]  code_u2   : uint2   [D32][2][16]   = D32 * 256 B   (d=256 -> 2,048 B)
           code_msb  : uint16_t[D32][2][16]   = D32 *  64 B   (d=256 ->   512 B)  [基底計 2,560 B]
  [共通]   seed_hi2  : uint32_t[D32][2]       = D32 *   8 B   (d=256 ->    64 B)  (tok t in [0..15] -> bits [2t+1 : 2t])
           s_vec_f16 : uint16_t[16]           =        32 B   (16 トークン分の FP16 スケール)
```

- 全フィールド 32 B / 64 B / 128 B 整列、パディングゼロ。
- `seed_hi2` 書込み規約：ページ確保時に 0 クリア、Decode 1-tok 更新時は `(old & ~(3u << (2*t))) | (hi2 << (2*t))` でマスク更新、Prefill 時は Wave 内集約または `atomicOr` で一括書込みする。

### 3.3 容量・実効 bpc 一覧（`d = 256` および `d = 128`）

| 構成 (`--kv-cache-dtype`) | K / V (B/vec, `d=256`) | 合計 B/tok/head (`d=256`) | 実効 bpc (`d=256`) | 実効 bpc (`d=128`) |
|---|---:|---:|---:|---:|
| **`sr_kv:k3v3`** *(最大省 VRAM)* | `102` / `102` | `204 B` | **`3.188`** | `3.250` |
| **`sr_kv:k4v3`** *(既定主力)* | **`134` / `102`** | **`236 B`** | **`3.688`** | **`3.750`** |
| **`sr_kv:k4v4`** *(高忠実度)* | `134` / `134` | `268 B` | **`4.188`** | `4.250` |
| *(拡張)* `sr_kv:k5v3` / `k5v4` | `166` / `102`・`134` | `268` / `300 B` | `4.188` / `4.688` | `4.250` / `4.750` |
| *(参考比較)* `rotg4:k4v4` | `136` / `136` | `272 B` | `4.250` | `4.500` |

*`Sink-16` 共有スロット枠は別途確保。前処理統計（$\mu_K, u_K, d_{\mathrm{eff},K}, \mu_V, u_V, d_{\mathrm{eff},V}$）は FP32 保持でも全層合計数百 KiB 程度であり無視可能。*

---

## 4. 前処理・スケーリング・外れ値保護仕様

### 4.1 平均引き ($\mu$) ＋ $\sqrt{\sigma}$ 白色化 ＋ 正規直交 RHT-256/128 前処理

各 KV ヘッドごとにキャリブレーション集合から取得した統計量 $(\mu_K, \sigma_K, \sigma_Q)$（RoPE 層では **RoPE 適用後の $K_{\mathrm{post\text{-}rope}}, Q_{\mathrm{post\text{-}rope}}$**、NoPE 層ではそのまま $K, Q$）および $(\mu_V, \sigma_V)$ を用いて以下を適用する。

> [!WARNING]
> **RoPE 層の長文脈位相ドリフトに関する運用制約（監査指摘）**：
> RoPE 層の中周波ペア（$p \cdot \theta_i$ がキャリブレーション長と推論長で大きく回転する帯域）では、短文脈で推定した $K_{\mathrm{post\text{-}rope}}$ の平均 $\mu_K$ や非対称分散 $\sigma_K$ が超長文脈（64K〜128K）で位相回転し、量子化誤差を悪化させる可能性がある（Softmax シフト不変性自体は任意の固定 $\mu_K$ で常に厳密成立する）。RoPE 層の適用ポリシー確定タスクは [sr_kv_todo.md](./sr_kv_todo.md) を参照。

#### 白色化係数と死んだチャネル暴走防止ガード（`srd_hybrid` §2 同型）

$$\sigma_{\mathrm{med}} = \max\bigl(\mathrm{median}(\sigma),\ 10^{-4}\bigr), \qquad \sigma_{\mathrm{floor}} = \max\bigl(0.05 \cdot \sigma_{\mathrm{med}},\ 10^{-4}\bigr), \qquad \tilde{\sigma}_j = \max(\sigma_j,\ \sigma_{\mathrm{floor}})$$

- **Value 側（Cauchy-Schwarz 最適 $\sqrt{\sigma}$ 白色化）**：
  $$d_{V,j} = \mathrm{clip}\!\left(\sqrt{\frac{\tilde{\sigma}_{V,j}}{\sigma_{V,\mathrm{med}}}},\ 10^{-4},\ 65504.0\right)$$
- **Key 側（$Q$ 統計利用可能時は両側均衡 $\sqrt{\sigma_K/\sigma_Q}$、K のみの場合は $\sqrt{\sigma_K}$）**：
  $$d_{K,j} = \mathrm{clip}\!\left(\sqrt{\frac{\tilde{\sigma}_{K,j} / \sigma_{K,\mathrm{med}}}{\tilde{\sigma}_{Q,j} / \sigma_{Q,\mathrm{med}}}},\ 10^{-4},\ 65504.0\right) \quad \Bigl(\text{または } \sqrt{\tilde{\sigma}_{K,j} / \sigma_{K,\mathrm{med}}}\Bigr)$$

> [!IMPORTANT]
> **なぜフル $1/\sigma$（$d_j = \sigma_j$）ではなく $\sqrt{\sigma}$ を使うのか**：
> 回転空間で量子化して元空間へ掛け戻す際の総 MSE は $\bigl(\frac{1}{d}\sum \sigma_j^2/d_j^2\bigr)\bigl(\frac{1}{d}\sum d_j^2\bigr)$ に比例する。$\sqrt{\sigma}$ は Cauchy-Schwarz により $\bigl(\frac{1}{d}\sum\sigma_j\bigr)^2 \le \frac{1}{d}\sum\sigma_j^2$ へ厳密最小化し、下限クランプ $\sigma_{\mathrm{floor}}$ と合わせて死チャネルの未知発火に対する暴走を防ぐ。

#### 符号回転との融合と推論時 $O(1)$ 厳密閉包（FP32 逆数整合契約）

$\mathrm{RHT}_d$ は対称正規直交 Sylvester Hadamard 変換 $H_d / \sqrt{d}$（$\mathrm{RHT}_d^\top = \mathrm{RHT}_d,\ \mathrm{RHT}_d^2 = I_d$）とする。決定論的ランダム符号 $s_{\sigma} \in \{\pm 1\}^d$（K/Q 用 `salt = 11`、V/O 用 `salt = 29`）と融合した係数を **FP32 で厳密逆数対** として保持する（FP16 格納する場合でも、Decode/Query 側の実効係数は必ず `v_j = 1.0f / float(u_j)` と定義し、Encode/Decode 間の丸めゲイン誤差をゼロにする）：

$$u_{K,j} = \frac{s_{\sigma,K,j}}{d_{K,j}}, \quad v_{K,j} = \frac{1}{u_{K,j}} = s_{\sigma,K,j} \cdot d_{K,j}, \qquad u_{V,j} = \frac{s_{\sigma,V,j}}{d_{V,j}}, \quad v_{V,j} = \frac{1}{u_{V,j}} = s_{\sigma,V,j} \cdot d_{V,j}$$

- **Encode 側（トークン追加時・1 FMA + RHT）**：
  - $k_{\mathrm{rot}} = \mathrm{RHT}_d\bigl((k - \mu_K) \odot u_K\bigr)$
  - $v_{\mathrm{rot}} = \mathrm{RHT}_d\bigl((v - \mu_V) \odot u_V\bigr)$
- **Attention 実行側（トークンループ内追加命令ゼロ・$O(1)$）**：
  - **K 側（入口 1 回）**：クエリへ $q_{\mathrm{rot}} = \mathrm{RHT}_d(q \odot v_K)$ を適用し、回転空間のまま $q_{\mathrm{rot}}^\top \hat{k}_{\mathrm{rot}, t}$ を計算する。平均引き補正項 $q^\top \mu_K$ は全トークン $t$ 共通のスカラー定数であるため、**Softmax シフト不変性により計算不要（完全省略）**。
  - **V 側（出口 1 回）**：回転空間のまま $o_{\mathrm{rot}} = \sum_t p_t \hat{v}_{\mathrm{rot}, t}$ を集約し、出口で 1 回だけ逆 RHT 後に 1 FMA：
    $$o = \mathrm{RHT}_d(o_{\mathrm{rot}}) \odot v_V + \mu_V$$
- **ゼロ統計フォールバック**：キャリブレーション統計を持たないモデル／層では $\mu = 0,\ d = 1$（純粋 RHT）として同一カーネルで透過動作する。

### 4.2 単一 FP16 スケール算出と厳密最大表現半径ガード

前処理・RHT 後のベクトル $y \in \mathbb{R}^d$ の $\mathrm{rms} = \sqrt{\frac{1}{d}\sum_i y_i^2}$ と $\mathrm{amax} = \max_i |y_i|$ から、**各レートの実最大表現値（`max_rec_int` / `max_rec`、§2.3 確定値）** を分母として単一 FP16 スケールを決定する：

- **ゼロ入力規約（クランプ前に分岐）**：$\mathrm{amax} = 0$ の場合、全インデックス・seed を `0`、`s_vec = fp16(0.0)` として厳密ゼロを復元する。
- **非ゼロ入力（`amax > 0`）**：
  - **Key 側（`Direct8D-INT8`）**：
    $$s_{\mathrm{init}}^{(K)} = \mathrm{fp16}\!\left(\mathrm{clip}\!\left(\max\!\left(\mathrm{rms} \cdot c_{\mathrm{base}},\ \frac{\mathrm{amax}}{\mathrm{max\_rec\_int}}\right),\ s_{\min},\ 65504.0\right)\right)$$
  - **Value 側（`Direct8D-FP16`）**：
    $$s_{\mathrm{init}}^{(V)} = \mathrm{fp16}\!\left(\mathrm{clip}\!\left(\max\!\left(\mathrm{rms},\ \frac{\mathrm{amax}}{\mathrm{max\_rec}}\right),\ s_{\min},\ 65504.0\right)\right)$$
  ここで下限 $s_{\min} = 10^{-7}$（FP16 非正規化数有効環境）または FP16 最小正規化数 $6.1035 \times 10^{-5}$（FTZ 環境）とする。
- **任意スケール後処理（1 パス完結）**：
  - Value 側 LS 再適合：$s_{\mathrm{ls}} = \mathrm{fp16}(\langle y, \hat{y}_{\mathrm{unit}} \rangle / \|\hat{y}_{\mathrm{unit}}\|^2)$
  - Key 側ノルム保存補正：$s_{\mathrm{nc}} = \mathrm{fp16}(\|y\|_2 / \|\hat{y}_{\mathrm{unit}}\|_2)$

### 4.3 `Sink-16` 連携の厳密契約

シーケンス先頭 16 トークン（`pos < 16`）は FP16 のまま `k_sink_pool` / `v_sink_pool` に保持する。**この際、Sink トークンにも圧縮ページと完全に同一の前処理（$k_{\mathrm{sink}} = \mathrm{RHT}_d((k - \mu_K) \odot u_K)$、$v_{\mathrm{sink}} = \mathrm{RHT}_d((v - \mu_V) \odot u_V)$）を適用して格納すること。**

これにより：
1. Softmax 内の定数シフト $q^\top \mu_K$ が `pos < 16`（Sink）と `pos >= 16`（圧縮ページ）の全トークンで厳密に一致し、シフト省略の数学的正当性が 100% 保たれる。
2. Attention 出口の逆 RHT・$v_V$ 乗算・$+\mu_V$ 加算も Sink 寄与分と圧縮ページ寄与分を区別せず 1 回で完結する。

---

## 5. オンライン符号化仕様（非 Trellis・Wave32・`__constant__` Direct8D）

### 5.1 2 つの非 Trellis モード（同一レイアウト互換）

| モード | 10-bit seed 分割 | 探索評価数 | 推奨用途 |
|---|---|---:|---|
| **`indep5`（既定）** | `s_A(5b) \| s_B(5b)`（完全独立） | `32 ev/pair` | **`k4v3` / `k4v4` 標準**（Wave32 1 候補/lane） |
| **`ov424`（高精度）** | `a(4b) \| g(2b) \| b(4b)`（1 段 2-half） | `64 ev/pair` | **`k3v3` 既定推奨**・`k4v4` 極限精度時（2 候補/lane） |

### 5.2 Wave32 完全並列符号化アルゴリズム（DP 用 LDS = 0 B）

1 Wave32（32 レーン）が 1 個の 16 要素ブロックを担当する。残差テーブル `c_td_enc`（**K 用 INT8 最大 `512 B` / V 用 FP16 最大 `1,024 B`**）は **定数メモリ（`__constant__`）** に常駐させる。

```mermaid
flowchart LR
    A["1. (x - mu) * u + RHT + s_vec (0 B LDS)"] --> B["2. 16 要素ロード & shfl 配信"]
    B --> C["3. Half A/B 並列評価 (c_td_enc 定数参照 + Quad4x LUT j1)"]
    C --> D["4. shfl_xor argmin (indep5: 独立2回 / ov424: g=0..3統合)"]
    D --> E["5. 勝者 seed で 8 ペア並列 index 確定 (3b: 8点厳密 / 4b: tau=2)"]
    E --> F["6. sub 完結 SoA ページ + seed_hi2 へ pack 格納"]
```

- **距離評価規約**：均一 $G \times G$ `Quad4x` LUT にはセル中心の事前距離ではなく **最近傍基底インデックス `j1`（`uint8`）** を格納し、実残差ベクトル `|y|` と基底座標 `s_tb[j1]` の正確な距離 `|| |y| - s_tb[j1] ||^2` を評価する。

---

## 6. 復号化 & 融合 WMMA Attention 仕様（`gfx1201`）

### 6.1 $Q K^\top$ 融合 `iu8` WMMA カーネル（`Direct8D-INT8`・転置ゼロ）

1 Wave32 が `[16 queries × 16 KV tokens]` タイルを担当し、32 次元スライスごとに以下を実行する（`k_tile` LDS `0 B`、単一スケール一気通し、`__umul24` ゼロ）：

1. **Q 前処理（ヘッドごと 1 回）**：$q_{\mathrm{rot}} = \mathrm{RHT}_d(q \odot v_K)$ を per-query INT8 量子化し、同時に `row_sum_Q[m] = sum_d Q_i8[m, d]` を算出。
2. **K 復号 → `iu8` WMMA 直結**：ワークグループ起動時に `s_tp[K_p]` と `s_td[S]`（合計 `320 B〜768 B` LDS）を 1 回ロード。各レーン（`t = lane & 15, sub = lane >> 4`）はトークン `t` の 16 次元分を復号し、`s_td[sA]` / `s_td[sB]` を `ds_load_b64` 1 発ずつで引いた無桁上がり `u8x4` 加算結果を、**転置なしでそのまま** `__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, false, b, acc, false)` へ投入する（縮約軸が $D$ のためレジスタ配置が完全一致）。
3. **バイアス補正＆ロジットスケール（ループ後 1 回のみ、$q^\top \mu_K$ 補正不要）**：
   $$\mathrm{logit}[q, t] = \bigl(\mathrm{acc}[q, t] - 128 \cdot \mathrm{row\_sum\_Q}[q]\bigr) \cdot \frac{s_q[q] \cdot s_K[t]}{\sqrt{d}}$$

### 6.2 $P V$ 融合 `f16` WMMA カーネル（`Direct8D-FP16`＋`[16_T × 16_D]` タイル転置契約）

V 側は `Direct8D-FP16`（`half2` 直接復元）を標準採用する。

1. **P 側スケーリング（ブロック局所オンライン Softmax 正規化）**：
   - グローバル正規化後の微小 $p_{q,t}$ に $s_V[t]$ を直接掛けると長文脈（32K〜128K）で FP16 アンダーフローを起こすため、FlashAttention の **ブロック局所非正規化重み $\tilde{p}_{q,t} = \exp(l_{q,t} - m_{\mathrm{new}}) \in [0, 1]$** を用いる。
   - さらに 16 トークンページ内の最大スケール $s_{V,\mathrm{blk}} = \max_{t \in \mathrm{page}} s_V[t]$ で規格化した $p'_{q, t} = \mathrm{fp16}\bigl(\tilde{p}_{q, t} \cdot (s_V[t] / s_{V,\mathrm{blk}})\bigr) \in [0, 1]$ を WMMA の `A` 行列へ投入し、タイル累算後に FP32 アキュムレータへ $s_{V,\mathrm{blk}}$ を掛けることで FP16 のアンダーフロー・オーバーフローを完全防止する。
2. **V 復号 → `[16_T × 16_D]` タイル転置 → `f16` WMMA 投入**：
   - ワークグループ起動時に `s_tp_h2[K_p]` と `s_td_h8[S]`（合計 `640 B〜1,536 B` LDS）を 1 回ロードし、各レーン（`t = lane & 15, sub = lane >> 4`）が `ds_load_b128` + `__hadd2`（`v_pk_add_f16`）でトークン `t` の 16 次元分 `V[t, d_slice]` を復元する。
   - **必須転置ステップ（監査追加）**：`v_wmma_f32_16x16x16_f16`（$M=16_Q, N=16_D, K=16_T$）の `B` オペランドは「各レーン `n = d` が $T$ 方向の 8 要素 `V[8*sub .. 8*sub+7, d]` を保持」することを要求する。復号直後は「各レーン `t` が $D$ 方向の 8 要素を保持」しているため、WMMA 投入前に **Wave32 内 `[16_T × 16_D]` 転置**（パディング付き LDS ステージング `+576 B〜1,152 B`、または `v_permlane16_swap_b32` / `ds_bpermute_b32` によるレジスタ転置）を必ず行うこと。
3. **出口 1 FMA 復元（ヘッドごと 1 回のみ）**：全 KV ページ集約・オンライン Softmax 正規化後、逆 RHT を掛けて $o = \mathrm{RHT}_d(o_{\mathrm{rot}}) \odot v_V + \mu_V$ を出力する。

---

## 7. 数値決定論契約と実装フェーズの受け入れゲート

### 7.1 数値決定論契約
- すべての浮動小数集約（コードブック・`varlock_em` 重心・前処理統計 $\mu, \sigma$・MSE・KL・ロジット誤差）は順序固定 FP64（`sum64` / `sum64_rows` / `dot64` / `mm64`）を用いる。
- 整数和（`row_sum_Q`・bit 比較）は順序非依存のため `int32` 集計を許可する。

### 7.2 実装フェーズの受け入れゲート

1. **ゼロキャリー＆Bit 一致ゲート（必須）**：
   - 全 K 側テーブルが $t_{\max} + td_{\max} \le 126,\ b_p + b_d = 128$ を満たし、全組み合わせ `uint32` パック加算の `exhaustive_diff = 0`。
   - 3-bit / 4-bit × `indep5` / `ov424` 全構成について、CPU 参照デコーダと GPU 融合 $Q K^\top$（`iu8` WMMA）が **`max_abs_diff = 0`**、転置込み GPU 融合 $P V$（`f16` WMMA、$T$ 軸縮約）が **`max_abs_diff ≤ 1e-4`**。
2. **リソース・速度契約ゲート（`gfx1201`）**：
   - Encode / $Q K^\top$ / $P V$ 全カーネルで **`Spill = 0 B`**。
   - $Q K^\top$ `LDS ≤ 1 KiB`・`VGPR ≤ 40`、転置込み $P V$ の `LDS` / `VGPR` / 実スループット（`M=64` および `M=1` 帯域律速条件）を再計測して基準確定すること。
   - Encode が v2.1 SWAR 比で速度退行なし（`≥ 0.98×`）。
3. **前処理＆`Sink-16` 整合ゲート**：
   - ゼロ統計（$\mu=0, d=1$）時に純粋 RHT 動作へ透過フォールバックすること。
   - `Sink-16` と圧縮ページの双方に同一の $(\mu, u, \mathrm{RHT})$ を適用した際、$q^\top \mu_K$ 省略による Attention 出力誤差が FP16 丸め誤差の範囲内であること。
4. **実モデル品質ゲート（対 BF16 KV / 対 `rotg4`）**：
   - 実モデル（Muse-Glimmer-1.5-30B / Qwen3.5 等）の RoPE/NoPE 層ごとに統計を取得して `sr_kv:k4v3`（主力）・`k4v4`・`k3v3` を評価し、`k4v3` が `rotg4:k4v4`（`KL ≤ 0.05`, `Top-1 ≥ 95%`）を `-13.2%` 省 VRAM のまま上回ること、および長文脈（8K/32K/128K RULER）と投機デコード（`verify_pages`）での回帰がないことを確認する。

*実装前確定事項・再計測および実装フェーズの残作業一覧は [sr_kv_todo.md](./sr_kv_todo.md) を参照。*
