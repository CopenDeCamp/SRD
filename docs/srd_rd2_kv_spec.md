# SRD-rd2 KV キャッシュ量子化仕様書（3-bit / 4-bit / 5-bit 対応・非 Trellis 10-bit Seed 仕様）

- **文書ステータス**: Draft v2.1（非 Trellis・状態遷移ゼロ・10-bit ブロック seed 仕様／机上ガウシアン＆RHT-256 MSE・`gfx1201` 静的 ISA・Encode 実測スループット・全 6 構成 GPU 融合 WMMA bit 一致検証済み）
- **対象ハードウェア**: AMD RDNA4（`gfx1201` / Wave32、`v_wmma_i32_16x16x16_iu8`・`v_wmma_f32_16x16x16_f16`）
- **対象用途**: LLM 推論用 Paged KV キャッシュ（オンライン並列符号化＋圧縮状態直読 WMMA Attention）

---

## 1. 概要と設計目標

**SRD-rd2（SRD-2VQ）** は、[SRD（重み量子化 PoC）](file:///home/zen/work/SRD/docs/srd.md) と同型の **「非 Trellis・状態遷移なし（完全独立または 1 段 2-half 分割）＋無桁上がり SWAR ディザ加算＋並列 stateless 復号」** を **2 次元ベクトル量子化（2VQ）** へ適用し、**3-bit / 4-bit / 5-bit** の全レートで超軽量オンライン KV キャッシュ量子化を実現する固定レートコーデックである。

4 段 Trellis（Viterbi DP・バックトラック）を完全撤廃し、グループスケールの代わりに **`+0.125 bpc`（16 要素ブロックあたり +2 bit）をブロック seed 側（`8b → 10b`）へ配分**することで、**単一 FP16 スケール（WMMA 一気通し）を維持したまま、状態遷移ゼロで旧 4 段 Trellis を全レートで上回る精度**と超高速オンライン符号化を両立する。

### 設計目標
1. **状態遷移ゼロの超軽量オンライン Encode**: Trellis・Viterbi DP・バックトラックを一切持たない。既定の **`indep5`**（完全独立 `g = 0`、**`32 ev/pair`**）は共有ビットすらゼロで Wave32 に 1:1 適合し、`gfx1201` 実測で全レート **VGPR `27`・LDS `2.02〜4.25 KiB`・Spill `0 B`・`16 waves/SIMD`**、スループット **`9.5〜10.5 Gcoords/s`**（3/4-bit、`37.2〜41.1 M vec(d=256)/s`）を達成する。高精度オプション **`ov424`**（`srd.md` 同型 1 段 2-half、**`64 ev/pair`**）も **`45 VGPR`・`0 B Spill`** で動作する。
2. **単一 FP16 スケールのまま旧 Trellis・`rotg4` を全レートで凌駕**: グループスケールを持たない単一 FP16 スケール構成（`d=256` で **`3.188 / 4.188 / 5.188 bpc`**、4-bit は `rotg4` の `4.250 bpc` よりさらに小さい）のまま、既定 **`indep5`** で HayateQuant 比 **`-24.1%〜-26.5%`**・`rotg4` 比 **`-11.3%`**（4-bit）/ **`-18.7%`**（5-bit）、高精度 **`ov424`** で HayateQuant 比 **`-28.9%〜-31.8%`**・`rotg4` 比 **`-17.0%`**（4-bit）/ **`-24.5%`**（5-bit）を達成する。
3. **対称 WMMA 完結配置による `v_wmma_i32_16x16x16_iu8` 直結**: `sub=0` / `sub=1` が各 16 要素ブロックを完全独立に保持し、追加 2 bit/トークンは 16 トークン分を 1 個の `uint32_t`（`seed_hi2[D32][2]`、`64 B/page`）にパックしてブロードキャスト読込みする。`k_tile` の LDS ステージング（`8.4 KiB`）を完全撤廃し、**VGPR `31〜39`・LDS `64 B〜1 KiB`・Spill `0 B`** で `iu8` WMMA へ直結する（旧 4 段 Trellis 比でも全レートで低 VALU・低 VGPR）。
4. **3 / 4 / 5 bit 統一・非対称 K/V 配分対応**: K と V で独立にレートを指定可能（例: `srd_rd2:k4v4`, `k4v3`, `k5v3`, `k5v4`, `k3v3`、末尾 `:s16` / `:s0` で `Sink-16` 制御）。

---

## 2. 数学モデルとコードブック仕様

### 2.1 ブロック構成と復元式（非 Trellis・16 要素独立 10-bit seed ブロック）

ヘッド次元 $d \in \{128, 256\}$（32 の倍数）を、WMMA 1 タイル（$K = 32$）に対応する 32 要素スライスへ分割し、各スライスを **`gfx1201` Wave32 WMMA のサブハーフ担当（`sub = lane >> 4`）に厳密一致する 2 個の独立 16 要素ブロック** で構成する。

- **`blk 0`（`sub = 0`、`lanes 0..15` 担当）**: 前半 `half A` = 座標 `0..7`（4 ペア）、後半 `half B` = 座標 `16..23`（4 ペア）、独立 **10-bit** seed $U_0$
- **`blk 1`（`sub = 1`、`lanes 16..31` 担当）**: 前半 `half A` = 座標 `8..15`（4 ペア）、後半 `half B` = 座標 `24..31`（4 ペア）、独立 **10-bit** seed $U_1$

回転後ベクトル $y = \mathrm{RHT}_d(x)$ に対し、各 16 要素ブロック $b$・ハーフ $h \in \{0, 1\}$（$0=\text{A}, 1=\text{B}$）・ハーフ内ペア $p \in \{0, 1, 2, 3\}$ の復元値は次式で定義する。

$$
\hat{y}_{b, h, 2p:2p+2} = s_{\mathrm{vec}} \cdot \Bigl( T_p[c_{b, h, p}] + \bigl(d(s_{b, h}, h, p) - d_{\mathrm{bias}}\bigr) \Bigr)
$$

ここで：
- $s_{\mathrm{vec}} > 0$：ベクトル全体（$d$ 要素）で共有する **単一 FP16 スケール**。
- $c_{b, h, p} \in \{0, \dots, K_p - 1\}$：ペアごとの private 2D コードブックインデックス（$r_p \in \{5, 7, 9\}$ bit）。
- $T_p[c] \in [-T_{\max}, +T_{\max}]^2 \cap \mathbb{Z}^2$：符号付き INT8 2D コードブック。
- $s_{b, h}$：10-bit ブロック seed $U_b$ からビット連結のみで得るハーフ seed（`indep5`: 5 bit、`ov424`: 6 bit）。
- $d(s_{b, h}, h, p) \in \{0, \dots, 2^{d_{\mathrm{bits}}} - 1\}^2$：無符号 SWAR ディザ。

### 2.2 無桁上がり（Zero-Carry）SWAR 復元条件

メモリおよび LDS 上にはバイアス $\mathrm{pack\_bias} = 128 - d_{\mathrm{bias}}$ を加算した無符号バイト列 $T_p^{\mathrm{biased}}[c] = T_p[c] + \mathrm{pack\_bias}$ を `uint16_t`（`uint8x2`）として保持する。2 ペア（4 要素）を `uint32_t` に連結し、32-bit 整数加算 1 命令で 4 要素同時に復元する。

$$
u_{8\times 4} = \bigl(T_p^{\mathrm{biased}}[c_0] \mid (T_p^{\mathrm{biased}}[c_1] \ll 16)\bigr) + d_{u32} \quad \in [2, 255]^4
$$

桁上がりゼロを保証する十分条件は次式であり、各バイトの和が最大 $255 < 256$ に収まるため隣接バイトへの桁上がりは数学的に発生しない：

$$
d_{\mathrm{bias}} = 2^{d_{\mathrm{bits}}-1} - 1, \quad
\mathrm{pack\_bias} = 128 - d_{\mathrm{bias}}, \quad
T_{\max} = 126 - d_{\mathrm{bias}}
$$

- `u8x4` は $q_{\mathrm{i8}} + 128$ に厳密一致するため、**`v_wmma_i32_16x16x16_iu8(signed_A=true, signed_B=false)` の B オペランドへ XOR なしで直結可能**。
- 符号付き `int8x4` が必要な場合のみ `u8x4 ^ 0x80808080u`（4 要素あたり 1 命令）を適用する。

### 2.3 レート別パラメータ一覧（3 / 4 / 5 bit 確定値）

検証集合 `seed = 2207` で選定し、独立本評価集合 `seed = 202612045 + 202612046`（65,536 座標、`sum64`）で検証済みの標準パラメータ：

| パラメータ | **3-bit** (`k3`/`v3`) | **4-bit** (`k4`/`v4`) | **5-bit** (`k5`/`v5`) |
|---|---:|---:|---:|
| ペアあたり private bit $r_p$ ($K_p = 2^{r_p}$) | `5 bit` ($K_p = 32$) | `7 bit` ($K_p = 128$) | `9 bit` ($K_p = 512$) |
| `Quad4x` 基底点数 ($K_{\mathrm{base}} = K_p / 4$) | **`8 点`**（3b + 符号 2b） | **`32 点`**（5b + 符号 2b） | **`128 点`**（7b + 符号 2b） |
| ブロック seed bit（`N=16` × 2 / 32w） | `10 bit × 2` (`0.625 bpc`) | `10 bit × 2` (`0.625 bpc`) | `10 bit × 2` (`0.625 bpc`) |
| ディザ幅 $d_{\mathrm{bits}}$ / SWAR マスク | **`6 bit`** (`0x3F3F3F3F`) | **`5 bit`** (`0x1F1F1F1F`) | **`5 bit`** (`0x1F1F1F1F`) |
| $d_{\mathrm{bias}}$ / $\mathrm{pack\_bias}$ / $T_{\max}$ | `31` / `97` / `95` | `15` / `113` / `111` | `15` / `113` / `111` |
| 基準スケール係数 $c_{\mathrm{base}}$（単位 RMS 時） | `0.032` | `0.042` | `0.032` |
| 最大表現レンジ（$127 \cdot c_{\mathrm{base}}$） | **`±4.06 σ`** | **`±5.33 σ`** | **`±4.06 σ`** |
| 基底コードブック伸縮係数 $\alpha$ | **`0.88`** | **`0.90`** | **`0.86`** |
| Decode 展開テーブル `s_tp[K_p]` (`uint16`) | **`64 B`** (`0.06 KiB`) | **`256 B`** (`0.25 KiB`) | **`1,024 B`** (`1.00 KiB`) |
| 推奨 Encode LUT (`Quad4x` 均一) | `32×32 i8x2` (**`2.02 KiB`**) | `48×48 u8` (**`2.31 KiB`**) / `32×32 i8x2` (**`2.06 KiB`**) | `64×64 u8` (**`4.25 KiB`**) |

> [!NOTE]
> 4-bit で **`d_u5`（5-bit ディザ, `0x1F1F1F1F`, `c_base = 0.042`）** を採用することで、最大表現レンジが **`±5.33σ`** に広がり、RHT-256 後の残存外れ値に対するクリップ耐性と高 MSE 効率を両立する。10-bit seed による探索力向上に合わせて 3-bit / 5-bit の伸縮係数 $\alpha$ を `0.88` / `0.86` に最適化した。

### 2.4 `Quad4x` コードブック生成・格納規約

1. **決定論的訓練**: 訓練専用 `seed = 1103 + 400 + K_p` から標準正規標本 $x \sim \mathcal{N}(0, I_2)$ を 300 万点生成し、第 1 象限折り畳み $|x| = (|x_0|, |x_1|)$ に対して k-means++ 初期化＋150 反復の決定論的 Lloyd-Max（`np.bincount` FP64 重心更新）で基底コードブック $C_{\mathrm{base}} \in \mathbb{R}_{\ge 0}^{K_{\mathrm{base}} \times 2}$ を学習する。
2. **INT8 量子化**:
   $$T_{\mathrm{base}}[j] = \mathrm{clip}\bigl(\mathrm{rint}(\alpha \cdot C_{\mathrm{base}}[j] / c_{\mathrm{base}}),\ 0,\ T_{\max}\bigr) \in [0, T_{\max}]^2$$
3. **インデックス符号化規約（$r_p$ bit）**:
   - 下位 $(r_p - 2)$ bit：`j ∈ [0, K_base - 1]`（基底インデックス）
   - bit $(r_p - 2)$：`sgn0`（`1` なら第 0 座標を負反転）
   - bit $(r_p - 1)$：`sgn1`（`1` なら第 1 座標を負反転）
4. **Decode 展開テーブル**: 起動時に永続定数バッファへ $K_p$ エントリを展開して `tp_biased_u16[c]`（2 バイト/エントリ）を作成し、カーネル実行時は LDS へ 1 回ロードする。

### 2.5 フルレート 24-bit SWAR ディザ生成規約（シフトゼロ・全 4 バイト一様）

5〜6 bit のハーフ seed を RDNA4 1-cycle full-rate の 24-bit 整数演算（`v_mad_u32_u24` + `v_mul_u32_u24`）のみで 24-bit 空間へ拡散してから SWAR 乗算する。

```cpp
static constexpr uint32_t C_SPREAD = 0x03B1D5u;  // 63 * C_SPREAD + C_OFF_1 = 0xE882BB < 2^24
static constexpr uint32_t C_OFF_0  = 0x010203u;
static constexpr uint32_t C_OFF_1  = 0x080705u;
static constexpr uint32_t M24_0    = 0x9E3779u;
static constexpr uint32_t M24_1    = 0x85EBCDu;

// half_id in {0 (half A), 1 (half B)}, half_seed in [0, 63]
// d_mask = 0x3F3F3F3Fu (3-bit, d_u6) or 0x1F1F1F1Fu (4-bit/5-bit, d_u5)
uint32_t s_in = __umul24(half_seed, C_SPREAD) + (half_id ? C_OFF_1 : C_OFF_0); // v_mad_u32_u24 (1 inst / 8w)
uint32_t d0   = __umul24(s_in, M24_0) & d_mask;                                // pairs 0, 1 (4 coords)
uint32_t d1   = __umul24(s_in, M24_1) & d_mask;                                // pairs 2, 3 (4 coords)
```

- `s_in < 2^24` が `indep5`（`≤ 31`）・`ov424`（`≤ 63`）の双方で厳密に保証され、`__umul24` の切り捨てなしで全 4 バイトが一様分散する（`d_u5` 5-bit seed で全 8 座標の標準偏差 `8.94〜9.30`、理論一様分布 `9.23`）。
- 10-bit ブロック seed（`snA: 4b`、`snB: 4b`、`hi2: 2b`）からのハーフ seed `(s_A, s_B)` 復元（状態遷移なし・`U10` 全体合成不要）：
  - **`indep5`（既定・完全独立）**:
    - `s_A = snA | ((hi2 & 1u) << 4u)`（5 bit）
    - `s_B = snB | ((hi2 >> 1u) << 4u)`（5 bit）
  - **`ov424`（高精度・1 段 2-half）**: `snA = a(4b)`、`snB = g(2b) | b_lo(2b)`、`hi2 = b_hi(2b)`
    - `s_A = snA | ((snB & 3u) << 4u)`（`a:4b | g:2b` = 6 bit）
    - `s_B = snB | (hi2 << 4u)`（`g:2b | b:4b` = 6 bit、`snB` のシフトゼロ）

---

## 3. 物理バイナリレイアウトと Paged KV 格納仕様

### 3.1 対称 WMMA 完結ペイロード配置（`sub = 0` / `sub = 1` 完全分離 + `seed_hi2`）

各 32 要素スライスは、`sub = 0`（`blk 0`: 座標 `0..7`, `16..23`）と `sub = 1`（`blk 1`: 座標 `8..15`, `24..31`）の **2 個の完全独立な 16 要素ブロック** として格納する。10-bit seed の下位 8 bit（`snA: 4b`, `snB: 4b`）は基底ペイロード内へ、上位 2 bit（`hi2`）は **16 トークン（1 ページ）まとめて 1 個の `uint32_t`（`seed_hi2`）** へパックする。

#### A. 4-bit（基底 `16 B/32w` + `seed_hi2` `0.5 B/32w` = 厳密 `4.125 payload bpc`）
各レーンは `global_load_b64`（8 B）で基底ペイロードを 1 発読込みし、16 レーン共通の `seed_hi2`（`uint32_t`, 4 B）から自分の 2 bit を `(hi2_word >> (lo * 2)) & 3u`（1 命令）で抽出する。

| サブハーフ内フィールド | ビット配置（LSB → MSB） | 担当範囲（`sub=0` / `sub=1`） | WMMA ステップ |
|---|---|---|---|
| `wA` (`v.x`, 4 B/tok) | `p0(7b) \| p1(7b) \| p2(7b) \| p3(7b) \| snA(4b)` | `k=0..7` / `k=8..15` | step 0 (`b0`) |
| `wB` (`v.y`, 4 B/tok) | `p4(7b) \| p5(7b) \| p6(7b) \| p7(7b) \| snB(4b)` | `k=16..23` / `k=24..31` | step 1 (`b1`) |
| `seed_hi2` (4 B / 16 tok) | `tok0_hi2(2b) \| tok1_hi2(2b) \| ... \| tok15_hi2(2b)` | 16 トークン共有（1 ワード） | step 0 & 1 |

#### B. 5-bit（基底 `16 B` + MSB `4 B` + `seed_hi2` `0.5 B` = 厳密 `5.125 payload bpc`）
基底 `wA, wB`（`uint2`）と `seed_hi2` は 4-bit と完全同一とし、別プレーン `msb16`（`uint16_t`, 2 B/tok/sub）に 8 ペアの上位 2 bit をパックする：

| フィールド | ビット配置（LSB → MSB） | 役割 |
|---|---|---|
| `wA, wB` (`uint2`) | 4-bit と完全同一（下位 7 bit × 8 + `snA, snB`） | 基底プレーン（`global_load_b64`） |
| `msb16` (`uint16_t`) | `m_halfA(8b) \| m_halfB(8b)`（各ペア 2 MSB bit × 4） | 拡張プレーン（`global_load_u16`） |
| `seed_hi2` (`uint32_t`) | 4-bit と完全同一（16 トークン × 2 bit） | 上位 2-bit seed プレーン（16 レーン共有読込み） |

#### C. 3-bit（基底 `12 B` + `seed_hi2` `0.5 B` = 厳密 `3.125 payload bpc`）
各ハーフを 24 bit（`segA = p0..p3(20b) | snA(4b)`、`segB = p4..p7(20b) | snB(4b)`）とし、2 ハーフ計 48 bit を `lo32`（4 B）+ `hi16`（2 B）に格納し、`seed_hi2` を組み合わせる：

| フィールド | ビット配置（LSB → MSB） | ロード命令 |
|---|---|---|
| `lo32` (`uint32_t`) | `segA[0..23]` (24b) \| `segB[0..7]` (8b) | `global_load_b32` |
| `hi16` (`uint16_t`) | `segB[8..23]` (16b) | `global_load_u16` |
| `seed_hi2` (`uint32_t`) | 16 トークン × 2 bit（16 レーン共有読込み） | ブロードキャスト `load_b32` |

*(注：極限省容量が必要な場合は `seed_hi2` プレーンを省略して下位 8 bit のみを使う互換 8-bit seed モード `ov323` / `indep4`（`3.063 / 4.063 / 5.063 bpc`）へ同一基底レイアウトのままフォールバック可能。)*

### 3.2 Paged KV キャッシュ SoA タイル配置（`page_tokens = 16`）

WMMA タイル幅（16 トークン）と `shelf` 既存ページ単位（`page_tokens = 16`）を 1:1 対応させ、1 ページ（1 KV head 分）を **サブハーフ別・トークン軸連続の SoA タイル** で格納する：

```text
Page layout (per layer, physical_page, kv_head; T = page_tokens = 16, D32 = head_dim / 32, SUB = 2):
  [3-bit]  code_lo32 : uint32_t[D32][2][16]   = D32 * 128 B   (d=256 -> 1,024 B)
           code_hi16 : uint16_t[D32][2][16]   = D32 *  64 B   (d=256 ->   512 B)  [基底計 1,536 B]
  [4-bit]  code_u2   : uint2   [D32][2][16]   = D32 * 256 B   (d=256 -> 2,048 B)
  [5-bit]  code_u2   : uint2   [D32][2][16]   = D32 * 256 B   (d=256 -> 2,048 B)
           code_msb  : uint16_t[D32][2][16]   = D32 *  64 B   (d=256 ->   512 B)  [基底計 2,560 B]
  [共通]   seed_hi2  : uint32_t[D32][2]       = D32 *   8 B   (d=256 ->    64 B)  (16 トークン × 2 bit)
           s_vec_f16 : uint16_t[16]           =        32 B   (16 トークン分の FP16 スケール)
```

- **全フィールドが 32 B / 64 B / 128 B 整列**となり、パディング・断片化が完全にゼロ。
- `seed_hi2` 書き込み規約：ページ割当時に 0 クリアし、1 トークン単位の `kv_append`（Decode）は対象 2-bit マスク更新（`(old & ~(3u << (2*tok))) | (hi2 << (2*tok))`）、複数トークン同時書込み（Prefill）は Wave 内集約または `atomicOr` で更新する。

### 3.3 容量・実効 bpc 比較表（`d = 256` および `d = 128`）

| 構成 (`--kv-cache-dtype`) | K / V (B/vec, `d=256`) | 合計 B/tok/head (`d=256`) | 実効 bpc (`d=256`) | 実効 bpc (`d=128`) | Qwen3.8-27B 128Ki VRAM (16L×4H)* |
|---|---:|---:|---:|---:|---:|
| `srd_rd2:k3v3` | `102` / `102` | `204 B` | **`3.188`** | `3.250` | **`1.594 GiB`**（`rotg4` 比 `-25.0%`） |
| `srd_rd2:k4v3` | `134` / `102` | `236 B` | **`3.688`** | `3.750` | **`1.844 GiB`**（`rotg4` 比 `-13.2%`） |
| **`srd_rd2:k4v4`** *(標準)* | **`134` / `134`** | **`268 B`** | **`4.188`** | **`4.250`** | **`2.094 GiB`**（`rotg4` 比 **`-1.5%`**） |
| `srd_rd2:k5v3` | `166` / `102` | `268 B` | **`4.188`** | `4.250` | **`2.094 GiB`**（`rotg4` 未満） |
| `srd_rd2:k5v4` | `166` / `134` | `300 B` | **`4.688`** | `4.750` | **`2.344 GiB`**（`rotg4:k5v4` 比 `-1.3%`） |
| `srd_rd2:k5v5` | `166` / `166` | `332 B` | **`5.188`** | `5.250` | **`2.594 GiB`** |
| *(比較)* `rotg4:k4v4` | `136` / `136` | `272 B` | `4.250` | `4.500` | `2.125 GiB` |
| *(比較)* `rotg4:k5v4` | `168` / `136` | `304 B` | `4.750` | — | `2.375 GiB` |

*\* `Sink-16` 共有スロット枠（最大 64 MiB）は `rotg4` と同一仕様で別途確保。*

---

## 4. 前処理・スケーリング・外れ値保護仕様

### 4.1 RHT-256 / RHT-128 直交前処理（必須）

- 入力ベクトル $x \in \mathbb{R}^d$ に対し、決定論的ランダム符号 $D_\sigma \in \{\pm 1\}^d$（K/Q 用 `salt = 11`、V/O 用 `salt = 29`）と正規化 Sylvester Walsh-Hadamard 変換 $H_d / \sqrt{d}$ を適用する：$y = H_d D_\sigma x / \sqrt{d}$。
- **ビットマスク符号最適化**: 256-bit（32 B）の符号マスクを定数メモリ／SGPR に保持し、IEEE754 符号ビットの XOR で適用することで **`0.79 phys WaveInst/w`・`0 B` LDS・30 VGPR** で完了する。
- **回転空間での厳密 Attention**:
  - **K 側**: キャッシュ上の $K_{\mathrm{rot}}$ は逆回転せず、クエリ $q$ 側のみ入口で 1 回 $q_{\mathrm{rot}} = \mathrm{RHT}(q)$ を適用する。
  - **V 側**: キャッシュ上の $V_{\mathrm{rot}}$ は逆回転せず、集約結果 $O_{\mathrm{rot}} = \sum_i a_i V_{\mathrm{rot}, i}$ の出口で 1 回だけ逆 RHT を掛ける（オプションとして固定 $W_V, W_O$ へ事前吸収すれば V 側 RHT は Encode/Decode とも `0` 命令）。

### 4.2 単一 FP16 スケール算出と動的クリップ安全弁

回転後ベクトル $y \in \mathbb{R}^d$ の $\mathrm{rms} = \sqrt{\frac{1}{d}\sum_{i=0}^{d-1} y_i^2}$ と $\mathrm{amax} = \max_i |y_i|$ から、初期スケールを次式で決定する：

$$
s_{\mathrm{init}} = \mathrm{fp16}\!\left(\mathrm{clip}\!\left(\max\!\left(\mathrm{rms} \cdot c_{\mathrm{base}},\ \frac{\mathrm{amax}}{127.0}\right),\ 10^{-7},\ 65504.0\right)\right)
$$

- **ゼロ入力規約**: $\mathrm{amax} = 0$ の場合、全インデックス・seed を `0`、`s_vec = fp16(0.0)` として厳密ゼロを復元する。
- **役割別スケール後処理（オプション）**:
  - **Key（NC / そのまま）**: 上式 $s_{\mathrm{init}}$ のまま、またはノルム保存補正 $s_{\mathrm{nc}} = \mathrm{fp16}(\|y\| / \|\hat{q}_{\mathrm{i8}}\|)$ を適用（符号化やり直し不要）。
  - **Value（1 スカラー LS 再適合）**: 符号化後の復元整数 $\hat{q}_{\mathrm{i8}}$ に対し $s_{\mathrm{ls}} = \mathrm{fp16}(\langle y, \hat{q}_{\mathrm{i8}} \rangle / \|\hat{q}_{\mathrm{i8}}\|^2)$ で単一 FP16 スケールのみ再適合する（2 パス再符号化不要で 1 パス完結）。

### 4.3 `Sink-16` 連携

シーケンス先頭 16 トークン（`pos < 16`）は RHT 済み FP16 のまま `k_sink_pool` / `v_sink_pool` に格納する（`shelf` 現行 `rotg4` の `Sink-16` 契約と 100% 互換）。

---

## 5. オンライン符号化仕様（非 Trellis・状態遷移ゼロ・Wave32）

### 5.1 2 つの非 Trellis モード（10-bit ブロック seed・同一レイアウト互換）

すべてのモードは 16 要素ブロック（前半 A: 4 ペア + 後半 B: 4 ペア、10-bit seed）を独立に処理し、**多段状態遷移・Viterbi DP・バックトラックを持たない**。

| モード | 10-bit seed 分割 | 状態遷移 | 探索評価数 | 適用場面 |
|---|---|---|---:|---|
| **`indep5`（既定・標準）** | `s_A(5b) \| s_B(5b)`（`g = 0`、完全独立） | **完全ゼロ** | **32 ev/pair** | 標準運用（27 VGPR・Wave32 1 候補/lane・旧 Trellis 超え） |
| **`ov424`（高精度オプション）** | `a(4b) \| g(2b) \| b(4b)`（`srd.md` 同型 2-half） | **なし（1 段分岐）** | **64 ev/pair** | 3-bit (`k3v3`/`k4v3`) 等で極限精度優先時（旧 Trellis 比 `-10%`） |

### 5.2 Wave32 完全並列符号化アルゴリズム（DP 用 LDS = 0 B）

1 Wave32（32 レーン）が 1 個の 16 要素ブロックを担当する。

- **`indep5`（既定・完全独立）**:
  - 共有ビット $g$ すら持たない完全独立最小化：$\min_{s_A \in [0,32)} C_A(s_A) + \min_{s_B \in [0,32)} C_B(s_B)$。
  - 全 32 候補（5 bit）が `lane ∈ [0..31]` に 1:1 対応する。`half A` を 32 レーン並列で 1 ステップ評価して `shfl_xor(16, 8, 4, 2, 1)` の 5 回で `s_A*` を即確定し、続けて `half B` も同様に `s_B*` を即確定する（共有統合ゼロ・バックトラックゼロ・**全レート 27 VGPR**）。
- **`ov424`（高精度・[SRD `docs/srd.md`](file:///home/zen/work/SRD/docs/srd.md#L87-L95) 同型 1 段 2-half）**:
  - 共通 $g \in \{0, 1, 2, 3\}$（2 bit）を固定すると前半と後半が分離する：
    $$\min_{a, g, b}\bigl\{C_A(a, g) + C_B(g, b)\bigr\} = \min_{g}\Bigl\{\min_{a} C_A(a, g) + \min_{b} C_B(g, b)\Bigr\}$$
  - 各ハーフ 64 候補を 1 レーン 2 候補で評価し、$g$ ごとの `minA[g]` / `minB[g]` を `shfl_xor` 3 回ずつで算出、`lanes 0..3` で `minA[g] + minB[g]` の最小 $g$ を 2 回の `shfl_xor` で確定する（バックトラックゼロ）。
- **勝者確定（共通）**: `lanes 0..7` が勝者 `(s_A*, s_B*)` で全 8 ペアの最終 index `p_0..p_7` を並列確定し、SoA ページ（基底ペイロード + `seed_hi2`）へ格納する。

```mermaid
flowchart LR
    A["1. RHT + s_vec 算出 (0 B LDS)"] --> B["2. 16 要素ロード & shfl 配信 (0 B LDS)"]
    B --> C["3. Half A / B 並列評価 (indep5: 32候補=1/lane, ov424: 64候補=2/lane)"]
    C --> D["4. shfl_xor argmin (indep5: 独立2回, ov424: g=0..3統合 / DP 0)"]
    D --> E["5. 勝者 seed で 8 ペア並列最終 index 確定 (lanes 0..7, tau=2)"]
    E --> F["6. sub 完結 SoA ページ + seed_hi2 へ pack 格納"]
```

### 5.3 `Quad4x` 均一 2D LUT、`tau=2` 勝者確定、および `gfx1201` 実測性能

探索時のペア誤差評価は `Quad4x` 折り畳み $a_0 = |x_0 - d_0|,\ a_1 = |x_1 - d_1|$ ののち均一 $G \times G$ 2D LUT（範囲 $[0, 140]^2$）を引く。勝者確定（1 ブロック 1 回、8 ペア並列）は 3-bit のみ 8 点全走査、4-bit / 5-bit は第 2 近傍表を使う **`tau=2` LUT 比較**（厳密走査との MSE 差 `< 0.14%`）とする。

`gfx1201`（Radeon AI PRO R9700、`hipcc -O3`、ランダム入力 1M 座標×50 回計測）での全構成実測値：

| 構成（10-bit seed Encode カーネル） | VGPR / SGPR | LDS / WG | Spill | Occupancy | 静的 WaveInst/w | 実測速度 (`Gcoords/s`) | 換算 (`M vec(d=256)/s`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **3-bit `indep5`** *(既定, `G32 i8x2`)* | **`27 / 14`** | **`2,064 B`** | **`0 B`** | **`16 w/SIMD`** | **`38.4`** | **`9.8`** | **`38.37`** |
| **3-bit `ov424`** (`G32 i8x2`) | `45 / 14` | `2,064 B` | `0 B` | `16 w/SIMD` | `50.2` | `7.6` | `29.86` |
| **4-bit `indep5`** *(既定, `G48 u8`)* | **`27 / 20`** | **`2,368 B`** | **`0 B`** | **`16 w/SIMD`** | **`36.8`** | **`9.5`** | **`37.17`** |
| **4-bit `indep5`** (`G32 i8x2` 低遅延) | **`27 / 24`** | **`2,112 B`** | **`0 B`** | **`16 w/SIMD`** | **`36.1`** | **`10.5`** | **`41.08`** |
| **4-bit `ov424`** (`G48 u8`) | `45 / 20` | `2,368 B` | `0 B` | `16 w/SIMD` | `50.2` | `7.7` | `30.27` |
| **5-bit `indep5`** *(既定, `G64 u8`)* | **`27 / 24`** | **`4,352 B`** | **`0 B`** | **`16 w/SIMD`** | **`38.5`** | **`7.1`** | **`27.55`** |
| **5-bit `ov424`** (`G64 u8`) | `45 / 24` | `4,352 B` | `0 B` | `16 w/SIMD` | `51.9` | `6.0` | `23.55` |

> [!TIP]
> Qwen3.8-27B（16 Full-Attention 層 × 4 KV heads × K/V = 128 ベクトル/トークン、`d=256`）換算で、**4-bit `indep5` の 1,000 トークン一括 Prefill 量子化は全 16 層合計わずか `3.1〜3.4 ms`**（1 層あたり `~0.21 ms`、1 トークンあたり `~3.4 µs`）に収まる。

---

## 6. 復号化 & 融合 WMMA Attention 仕様（`gfx1201`）

### 6.1 対称 `sub0/sub1` ゼロシャッフル `v_wmma_i32_16x16x16_iu8` $Q K^\top$ カーネル

1 Wave32 が `[16 queries × 16 KV tokens]` タイルを担当し、32 次元スライス（WMMA 2 ステップ）ごとに以下を実行する（`lo = lane & 15`, `sub = lane >> 4`）：

1. **Q 前処理（ヘッドごと 1 回のみ）**: `Q_rot = RHT(Q)` を per-head INT8 量子化（`s_q = amax(Q_rot) / 127.0`）し、同時に `row_sum_Q[m] = sum_d Q_i8[m, d]`（厳密整数和）を算出。
2. **K 復号 → WMMA 直結（`k_tile` LDS 0 B、単一スケール一気通し）**:
   - `s_tp[K_p]`（`64 B` / `256 B` / `1,024 B` LDS）をワークグループ起動時に 1 回ロード。
   - 各レーンは自分の `sub` 専用スロット（基底ペイロード）と 16 レーン共通の `seed_hi2[(pg * D32 + d32) * 2 + sub]` を読み、`hi2 = (hi2_word >> (lo * 2)) & 3u` から `(s_A, s_B)` を即座に復元し、`half A` (`b0`) と `half B` (`b1`) を分岐なし・シャッフルなしで `uint8x4` 生成。
   - `__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, false, b0, acc, false)` および `a1, b1` を全次元にわたって **単一 INT32 アキュムレータ `acc` へ一気累積**。
3. **バイアス補正＆ロジットスケール（ループ後 1 回のみ）**:
   $$
   \mathrm{logit}[q, t] = \bigl(\mathrm{acc}[q, t] - 128 \cdot \mathrm{row\_sum\_Q}[q]\bigr) \cdot \frac{s_q[q] \cdot s_{K}[t]}{\sqrt{d}}
   $$

### 6.2 レート別 `gfx1201` 融合 WMMA カーネル実測値（`hipcc -O3`）

`seed_hi2` 読込みを含めても、旧 4 段 Trellis 仕様比で全レートにおいて低 VALU・低 VGPR を維持している：

| レート | モード | VGPR / SGPR | **LDS (`s_tp` のみ)** | Spill | 32 次元内ループ ISA（WMMA 2 発 = 16w/lane） |
|---|---|---:|---:|---:|---|
| **3-bit** (`12.5 B/32w`) | `indep5` / `ov424` | **`31` / `17`** | **`64 B`** | **`0 B`** | `WMMA=2, VALU=57, DS=8, MEM=5, SALU=8` |
| **4-bit** (`16.5 B/32w`) | `indep5` / `ov424` | **`32` (`31`) / `15`** | **`256 B`** | **`0 B`** | `WMMA=2, VALU=52, DS=8, MEM=4, SALU=10` |
| **5-bit** (`20.5 B/32w`) | `indep5` / `ov424` | **`38` (`39`) / `20`** | **`1,024 B`** | **`0 B`** | `WMMA=2, VALU=70, DS=8, MEM=5, SALU=9–11` |

*(全 6 組み合わせ＝3/4/5-bit × `indep5`/`ov424` について、`gfx1201` 実機上で `M=64, N=256, D=256` ランダム入力に対し CPU 参照デコーダ・GPU 単独デコーダ・GPU 融合 WMMA $Q K^\top$ の 3 経路で **`max_abs_diff = 0`（bit 完全一致）**、全カーネル **`Occupancy = 16 waves/SIMD`** を確認済み。)*

### 6.3 $P V$ 計算パスの選択

| 構成 | $Q K^\top$ | $P V$ | Attention 全体 LDS 目安 | 特徴 |
|---|---|---|---|---|
| **ハイブリッド WMMA（推奨）** | `iu8` WMMA 直結（`k_tile` 0 B） | `p_scaled = fp16(p * s_V)` + FP16 WMMA | **`~13.5 KiB`**（`rotg4` 比 `-38%`） | $P$ の量子化誤差ゼロ・実装最小 |
| **フル `iu8` WMMA（最小 LDS）** | `iu8` WMMA 直結（`k_tile` 0 B） | `p_scaled` を per-query `uint8` 化 + INT8 `v_tile` (`4 KiB`) + `iu8` WMMA | **`~6–8 KiB`**（`rotg4` 比 `-65%`） | 最大オキュパンシ・超長文脈／高バッチ向け |

---

## 7. 数値契約・机上基準値・検証受け入れゲート

### 7.1 数値決定論契約
- すべての浮動小数集約（コードブック RMS・MSE・KL・ロジット誤差・スケール診断）は順序固定 FP64（`sum64` / `sum64_rows` / `dot64`）を用いる。
- 整数和（`row_sum_Q`・ヒット数・bit 比較）は順序非依存のため `int32` 集計を許可する。

### 7.2 机上ガウシアン MSE 基準値（独立 65,536 座標、`d=256` 動的単一 FP16 スケール、`sum64` 実測）

| レート（実効 bpc @ `d=256`） | HayateQuant (2D VQ) | `rotg4` (`g=32`) | *(参考)* 旧 4 段 Trellis (`80 ev`) | **`indep5` (`32 ev`, Exact / LUT+`tau=2`)** *(既定)* | **`ov424` (`64 ev`, Exact / LUT+`tau=2`)** *(高精度)* |
|---|---:|---:|---:|---:|---:|
| **3-bit** (`3.188 bpc`) | `0.029261` | — | `0.023345` | **`0.022144` / `0.022217`** (`G32`, **`-24.1%`**) | **`0.020721` / `0.020792`** (`G32`, **`-28.9%`**) |
| **4-bit** (`4.188 bpc`) | `0.007538` | `0.006365` (`4.25`) | `0.005840` | **`0.005569` / `0.005647`** (`G48`, **`-25.1%`**) | **`0.005210` / `0.005283`** (`G48`, **`-29.9%`**) |
| **5-bit** (`5.188 bpc`) | `0.001941` | `0.001753` (`5.25`) | `0.001469` | **`0.001390` / `0.001426`** (`G64`, **`-26.5%`**) | **`0.001289` / `0.001323`** (`G64`, **`-31.8%`**) |

*(括弧内は推奨 LUT＋`tau=2` 勝者確定の HayateQuant 比 MSE 削減率。既定 `indep5` は旧 4 段 Trellis 比 `-2.9%〜-4.8%`、`rotg4` 比 `-11.3%`（4-bit）/ `-18.7%`（5-bit）。高精度 `ov424` は旧 4 段 Trellis 比 `-9.5%〜-10.9%`、`rotg4` 比 `-17.0%`（4-bit）/ `-24.5%`（5-bit）。また外れ値混入＋Student-t の RHT-256 後分布でも、8-bit `ov323` 比で `indep5` が `+0.54〜+0.60 dB`、`ov424` が `+0.85〜+0.91 dB` の一貫した改善を確認済み。)*

### 7.3 実装フェーズの受け入れゲート

1. **Bit 完全一致ゲート（必須・プロトタイプ検証済み）**:
   - 3-bit / 4-bit / 5-bit × `indep5` / `ov424` 全 6 構成について、CPU 参照デコーダ・GPU 単独デコーダ・GPU 融合 `iu8` WMMA（$Q K^\top$）の 3 経路で **`max_abs_diff == 0`**。
2. **リソース契約ゲート（`gfx1201`・プロトタイプ検証済み）**:
   - Encode / Decode / 融合 WMMA の全カーネルで **`Scratch Spill = 0 B`**・**`Occupancy = 16 waves/SIMD`**、Encode **`LDS ≤ 4.5 KiB`・`VGPR ≤ 48`**（既定 `indep5` は全レート `27`）、WMMA $Q K^\top$ **`LDS ≤ 1.5 KiB`・`VGPR ≤ 40`**。
3. **実モデル品質ゲート（対 BF16 KV / 対 `rotg4`）**:
   - 実モデル（Qwen3.8-27B 等）の RHT-256 + Sink-16 後の K/V テンソルで KL / Top-1 を机上比較し、`indep5` の `k4v4` が `rotg4:k4v4`（`KL ≤ 0.05`, `Top-1 ≥ 95%`）を明確に上回り、`k4v3` / `k3v3` / `k5v3` および `ov424` の速度・品質トレードオフが設計通りであることを確認する。
   - 長文脈（8K / 32K RULER・`coding_8k`）および DFlash2 投機デコード（`verify_pages`）での Greedy 一致長・スループット回帰なしを確認する。
