# SRD（Seeded Residual Dither）重み量子化 ベンチマーク・実測記録

- **仕様書**: [srd_spec.md](./srd_spec.md)（SRD 4-bit コア仕様） / [srd_w4a4_spec.md](./srd_w4a4_spec.md)（W4A4 ハイブリッド拡張仕様）
- **量子化手順**: [srd_process.md](./srd_process.md)
- **残作業・検証タスク**: [srd_todo.md](./srd_todo.md)
- **対象ハードウェア**: AMD Radeon AI PRO R9700（`gfx1201` / RDNA4 / Wave32）

---

## 1. SRD-4b（4.000 payload bpw / W4A8・W8A8）マイクロベンチマーク＆単体精度

詳細レポート：[srd_poc_report.md](../old/srd_poc_report.md) / [srd_beat_exl3_poc_results.md](../old/srd_beat_exl3_poc_results.md)

| 指標 | 条件 | 実測結果 | 対照比較 |
|---|---|---|---|
| **復号 ISA 命令数** | `gfx1201` `SRD-raw0` (`signed B`: `+^0x80808080u`) | **`2.125 inst/w`**（unsigned 経路 `1.875 inst/w`） | 手最適化 EXL3-INT8（`6.000 inst/w`）の約 1/3 |
| **計算律速復号プロキシ** | `gfx1201` 定常クロック | **`0.3092 ps/w`**（unsigned `0.2897 ps/w`） | EXL3-INT8 比 **`2.33×`**、Overlap32-G12 比 **`3.83×`** |
| **実融合 WMMA GEMM (`iu8`)** | `K=5120, N=10240`, `max_diff = 0` | `M=16`: **`55.8〜56.7 TOPS`** / `M=512`: **`66.0〜66.5 TOPS`** | EXL3-INT8 比 **`2.08×〜2.11×`** (`M=16`) / **`1.72×〜1.73×`** (`M=512`) |
| **独立 Gaussian MSE** | 2,048 ブロック（65,536 重み, $N(0,1)$） | `raw2`: **`0.00460450`** / `raw0`: **`0.00461539`** | Overlap32-G12（`0.00457065`）比 `+0.74% / +0.98%` |
| **Phase 1〜3 統合 OutSQNR** | `srd_nband_ldlq` (`128×16`, 実効 `4.105 bpw`) | 合成 4 層平均 **`25.46 dB`**（`channel_outliers` `26.05 dB`） | `exl3_int8_ldlq`（`25.22 dB`）比 **`+0.24 dB`**（1 位） |

---

## 2. 実モデル E2E 推論実測（`shelf` / R9700 単独・`Qwen3.8-27B` / `Qwen3.5-4B`）

詳細レポート：[srd_shelf_qwen38_27b_results.md](../old/srd_shelf_qwen38_27b_results.md) / [srd_qwen38_27b_bf16_exl3_compare.md](../old/srd_qwen38_27b_bf16_exl3_compare.md) / [srd_qwen35_4b_compare.md](../old/srd_qwen35_4b_compare.md)

- **`Qwen3.8-27B-SRD`（加重平均 `4.0952 bpw`, Dense `2.20%`）vs `EXL3-INT8`（4-run AB/BA 計測, `shelf` `0f0fe79b`, `--kv-cache-dtype bf16`）**：
  - **`tg`（decode, ctx=128, 64 tok）**: p50 **`35.38 tok/s`**（`28.269 ms/tok`）vs `34.19 tok/s`（**`+3.5%`**）
  - **`pp512`（prefill 512 tok）**: median **`2,538.5 tok/s`** vs `2,476.6 tok/s`（**`+2.5%`**）
  - **`pp2048`（prefill 2048 tok）**: median **`2,806.2 tok/s`** vs `2,698.8 tok/s`（**`+4.0%`**）
  - **品質（BetterBench `pos=256`）**: `ctx=128` PPL **`18.825`** vs `22.670`（**`-16.96%`**）、`ctx=512` PPL **`13.550`** vs `21.703`（**`-37.56%`**）
  - **非融合ベースラインとの一致**: `LOGIT_MAX_ABS_DELTA = 0`, `KL_MEAN = 0`, `TOP1 = 1.0`
  - **VRAM（`rank0_arena_used_bytes`）**: `13.23 GiB`（EXL3-INT8 `13.20 GiB`）

---

## 3. W4A4 ハイブリッド机上検証・単体実測（前処理・`SRD-3b`・Dense スイープ）

### 3.1 活性化前処理・スケール粒度 合成データ検証（`M=512, K=2048, N=512`）

| 方式（前処理・スケール粒度） | 純粋 `N(0,1)` | 外れ値 Ch＋平均＋スパイク (ACのみ) | SwiGLU `down_proj` 想定 |
| :--- | :---: | :---: | :---: |
| **W4A8** EXL3-INT8 + A8 (`FWHT` のみ) | 23.37 dB | 23.21 dB (21.39 dB) | 23.46 dB |
| **W4A8** EXL3-INT8 + A8 (`平均+√σ+FWHT`) | 23.41 dB | 29.07 dB (27.25 dB) | 27.22 dB |
| **W4A4** 前処理なし (per-tok/per-ch) | 14.42 dB | 5.84 dB (4.03 dB) | 7.65 dB |
| **W4A4** `平均+√σ` のみ (per-tok/per-ch) | 14.44 dB | 9.29 dB | 10.33 dB |
| **W4A4** `平均+√σ+FWHT` (per-tok, 最適clip) | 15.74 dB | **21.01 dB** (19.19 dB) | **19.17 dB** |
| **W4A4** `平均+√σ+FWHT` (`group K=128`, 最適clip) | 16.28 dB | **22.18 dB** (20.37 dB) | **20.45 dB** |

### 3.2 `SRD-3b` 机上検証結果（`N(0,1)` 半ブロック 16 重み、4,096 seed 実計算）

| 方式（コードブック 256 エントリ） | MSE | SQNR | 最適 `(scale, sp)` | 備考 |
| :--- | :---: | :---: | :---: | :--- |
| `SQ-3 (u8)` 基準（6-bit ディザ `0x3F3F3F3F`） | `0.02839` | 15.47 dB | `(0.036, 0.84)` | 全 $2^{22}$ seed で `~17.24 dB` |
| 純粋 4D VQ → `u4`（ディザなし） | `0.10218` | 9.91 dB | — | — |
| `SRD-3b (u4)` 1-bit ディザ `0x11111111` (`per8`, `raw2`) | `0.04283` | 13.68 dB | `(0.44, 1.00)` | 振幅不足 |
| `SRD-3b (u4)` 2-bit ディザ `0x33333333` (`per8`, `raw2`, `-7.5`) | `0.03130` | 15.04 dB | `(0.40, 0.95)` | 要 `row_sum_A` |
| **`SRD-3b (i4)` 2-bit ディザ `0x33333333` (`per8`, `raw2`, `^0x88888888`)** | **`u4` 比 `+0.00048`** | **`u4` 比 `-0.08 dB`** | **`(0.44, 0.90)`** | **採用（同条件 `15.26` vs `15.34 dB`、`row_sum_A` 不要＋`group K=128` で `+1.1 dB` 以上純増）** |
| `SRD-3b (u4)` 2-bit ディザ `0x33333333` (`per4`, `shift=2`) | `0.03085` | 15.11 dB | `(0.40, 0.95)` | `per8` と `0.07 dB` 差（命令 2 倍） |
| `SRD-3b (u4)` 3-bit ディザ `0x77777777` (`per8`, `raw0`) | `0.03136` | 15.04 dB | `(0.32, 0.88)` | `t` レンジが狭く不利 |

### 3.2b `SRD-3b → i8`（W3A8）＋ 1-Launch 統一 3 帯域 `iu8` `gfx1201` 実機実測（[`srd3b_i8.hip`](../../src/srd_quark_plugin/kernels/srd3b_i8.hip)）

- **独立 2,048 ブロック（65,536 重み, $N(0,1)$, 順序固定 FP64 `sum64`）精度＆単 GPU エンコード速度**：
  - `raw0`（`scale=float16(0.035), sp=0.85`）：`quality` **`17.20 dB`**（`MSE = 0.019043`, `643.5k w/s`） / `balanced` **`17.20 dB`**（`MSE = 0.019064`, `688.1k w/s`）
  - `raw2`（`scale=float16(0.036), sp=0.84`）：`quality` **`17.23 dB`**（`MSE = 0.018922`, `652.1k w/s`） / `balanced` **`17.23 dB`**（`MSE = 0.018934`, **`723.7k w/s`**）
  - ※Shannon 3.000 bpw 理論上限（`18.06 dB`）まで残り `0.83 dB`。現行 `SRD-3b → i4`（`16.76 dB`, `298k w/s`）比で **`+0.47 dB` かつエンコード `2.2〜2.4×` 高速**。
- **実融合 `iu8` WMMA GEMM（`K=5120, N=10240`, `max_diff = 0`, `SPILL = 0 B`, `3-Band = 2.2% Dense + 10.0% SRD-4b + 87.8% SRD-3b → i8` [`3.21 bpw`]）**：

| バッチ `M` (`MT`) | `Dense INT8` (`8.0 bpw`) | `SRD-4b` (`4.0 bpw`) | **`SRD-3b → i8` (`3.0 bpw`)** | **`1-Launch 3-Band` (`3.21 bpw`)** |
| :---: | :---: | :---: | :---: | :---: |
| **`M=16`** (`MT=1`) | `0.044 ms` (`37.8 T`) | `0.028 ms` (`59.3 T`) | **`0.026 ms` (`64.4 T`, `1.09×`)** | `0.036 ms` (`46.3 T`, `0.78×`) |
| **`M=32`** (`MT=2`) | `0.050 ms` (`67.6 T`) | `0.040 ms` (`84.9 T`) | **`0.036 ms` (`92.0 T`, `1.08×`)** | `0.042 ms` (`80.8 T`, `0.95×`) |
| **`M=64`** (`MT=2`) | `0.090 ms` (`74.8 T`) | `0.080 ms` (`83.9 T`) | `0.076 ms` (`87.9 T`, `1.05×`) | **`0.074 ms` (`90.1 T`, `1.07×`)** |
| **`M=128`** (`MT=4`) | `0.146 ms` (`91.9 T`) | `0.175 ms` (`76.6 T`) | `0.188 ms` (`71.3 T`, `0.93×`) | **`0.168 ms` (`79.9 T`, `1.04×`)** |
| **`M=512`** (`MT=4`) | `0.587 ms` (`91.5 T`) | `0.821 ms` (`65.4 T`) | `1.038 ms` (`51.7 T`, `0.79×`) | **`0.730 ms` (`73.6 T`, `1.13×`)** |

*(注: `3-Band` が `M=64..512` で `SRD-4b` を **`1.04×〜1.13×`** 上回るのは、`17 KiB` LDS による自然な 3 CTA/CU 占有率制御＋`SRD-3b` 帯の 12-bit 展開不要による高速復号による。`M=16` で `3-Band` が `0.036 ms` に留まるのは非 split-K 構成で先頭 `Dense` 4 CTA が `8 bpw` 読込律速となるためで、Decode 向け split-K 化で解消可能。)*

### 3.3 `SRD-3b` Dense 比率スイープ実測（`Muse-Glimmer-1.5-30B` 代表 12 MLP mods: L18/28/38/46、`clip_a4=0.92`）

| Dense 設定 | 実効 Dense | payload bpw | 理論 WMMA 比 | `W3A16` (`test`) KLD / Top-1 | **`W4A4` (`test.jsonl`) KLD / Top-1** | `W4A4` (`val_16k`) KLD / Top-1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **6% Dense** | ~6.1% | 3.30 bpw | 1.89× | `0.01323` / `96.69%` | `0.01811` / `95.86%` | — |
| **8% Dense（Pass 1 既定）** | 8.04% | **3.402 bpw** | **1.85×** | `0.01309` / `96.67%` | `0.01737` / **`96.28%`** | `0.01482` / `95.87%` |
| **10% Dense（Pass 2 推奨）** | 10.23% | **3.512 bpw** | **1.82×** | `0.01321` / **`97.17%`** | `0.01713` / **`96.62%`** | `0.01464` / **`96.07%`** |
| **12% Dense** | ~12.1% | 3.60 bpw | 1.79× | `0.01313` / `97.10%` | `0.01672` / `96.58%` | — |

---

## 4. `Muse-Glimmer-1.5-30B` ハイブリッド実測（Step 1〜Step C・全層対照・`SRD-2.5b` 凍結根拠）

### 4.1 全層ハイブリッド完全対照実測（50.2% = 最良 95 MLP mods ＋ 残り 321 mods Pass 1 実 `SRD-4b`）

同一前処理（平均引き＋$\sqrt{\sigma}$ 白色化＋`(had_k=128, had_n=32)`＋32 列ブロック LDLQ＋`group K=128 A4 (clip=0.92)`）での PTQ 対照（[`raw_int4_k128n32_d4_full_hybrid.json`](../../research/results/raw_int4_k128n32_d4_full_hybrid.json)）：

| 方式（95 MLP W4A4 側） | 層 bpw (+scale) | 全体平均 bpw | 単層 WMMA | `test.jsonl` KLD / Top-1 / PPL | `val_16k` KLD / Top-1 / PPL |
| :--- | :---: | :---: | :---: | :---: | :---: |
| *(参考)* `W16A4` 8% A8 保護（残り BF16） | 16.0 | — | — | `0.04560` / `93.73%` / `8.131` | `0.02065` / `95.00%` / `7.016` |
| `SRD-3b` 8% Dense (`4096/2048`, 実 HIP) | 3.402 | ~3.79 | 1.85× | `0.11999` / `88.33%` / `8.241` | `0.08551` / `89.04%` / `7.432` |
| 生 INT4 `K128×N32` 0% Dense | 4.004 | 4.104 | 2.00× | `0.09697` / `89.41%` / `8.324` | `0.07256` / `90.41%` / `7.191` |
| 生 INT4 `K128×N1` 0% Dense | 4.125 | ~4.15 | 2.00× | `0.09526` / `90.42%` / `8.180` | `0.07377` / `90.58%` / `7.187` |
| 生 INT4 `K128×N32` 4% Dense | 4.173 | 4.189 | 1.92× | **`0.09037`** / `89.89%` / **`8.169`** | `0.06758` / `90.53%` / `7.289` |
| **生 INT4 `per-ch` 4% Dense（v2.4 主力）** | **4.171** | **4.188** | **1.92×** | **`0.09128`** / **`90.14%`** / `8.209` | **`0.06525`** / **`90.65%`** / `7.225` |
| 生 INT4 `per-ch` 8% Dense | 4.320 | ~4.25 | 1.85× | `0.09075` / `89.59%` / `8.246` | `0.06186` / `91.16%` / `7.251` |

- **選定根拠**：白色化＋両側 Hadamard 後は 128 列分散が均一なため W 側 `K=128` 細分化より **4% Dense INT8 保護** が異ドメイン（`val_16k`）まで安定して効く。4% → 8% は `test KLD` `-0.0005` で飽和するため **`Raw-INT4 per-ch + 4% Dense`（全体 `4.188 bpw`）がパレート最適**。

### 4.2 完了済み検証マイルストーン履歴（Step 1〜Step C）

| Step | 状態 | マイルストーン | 実測結果 |
| :--- | :---: | :--- | :--- |
| **Step 1** | **済 (GO)** | `iu4` レーン確定 ＋ `SRD-3b → i4` + `group K=128` + `had_n=32` マイクロベンチ | `K=5120, N=10240`, `M=512..8192` で `SRD-4b (iu8)` 比 **`1.73×〜2.10×`**、`group K=128 (MT=2)` で **`VGPR=171, LDS=512 B, SPILL=0 B`**、全 6 構成 **`max_diff=0`** |
| **Step 2** | **済 (GO)** | `SRD-3b` 厳密エンコーダ（`s_cost[4][256]` + `i4` + LDLQ + N-band + 白色化 + Plan A） | 独立 2,048b で **`quality 16.76 dB`** (`298k w/s`) / **`balanced 16.59 dB`** (`540k w/s`)、合成 `channel_outliers` `20.17 dB` / `swiglu_down_proj` `20.58 dB` |
| **Step 3** | **済** | `Muse-Glimmer-1.5-30B` 層別 $\Delta\text{KL}$ スキャン | L4〜49 全 368 mods 完了（[`step3_muse_glimmer_30b_scan.json`](../../research/results/step3_muse_glimmer_30b_scan.json)）。`dKL/params` 順で MLP が Attention 比 36〜44× 高効率 |
| **Step A** | **済** | 50% W4A4 劣化分解（`W16A4` vs `W3A16` vs `W4A4`）＋ Dense スイープ | 50% params で `W16A4` 単体 `test 92.65%` / `val_16k 94.21%`、`W3A16` `0.0833 / 90.92%` → `W3A4` `0.1067 / 89.11%`（二重劣化を確認） |
| **Step B** | **済** | 50% W4A4 ミニ QAD パイプライン＆実機一致検証 | 4-GPU 並列量子化 `328.9s` / OOM ゼロ、QAD-sim → 実機 `iu4` WMMA 書き戻し差 `0.0007〜0.0010` KLD。小バッチ `W_dense` 過学習と BOS ミスマッチを特定 |
| **Pass 1** | **済** | 30.1% `SRD-3b 8%` + 69.9% `SRD-4b` ＋ `W_dense` 凍結 2.1M tok QAD ＋ 全 52 層 LOO | [`pass1_report.json`](../../research/results/pass1_muse_glimmer_30b/pass1_report.json)：`val_16k` KLD `0.0597 → 0.0498` (`Top-1 91.60%`)、`test` `0.0835 → 0.0853` (`90.99%`)。純粋 `SRD-4b` 25 層 LOO 合計 `-0.0036` により誤差支配項が W4A4 側と確定 |
| **Step C** | **済 (GO)** | 50.2%（最良 95 MLP mods）`Raw-INT4` vs `SRD-3b` vs `W16A4` 完全対照 | 上記 §4.1 の通り `Raw-INT4 per-ch + 4% Dense` が `SRD-3b 8%` 比 KLD `-24%` でパレート最適、50% W4A4 でのフル STE 必須を確定 |

### 4.3 凍結ティア `SRD-2.5b`（2.500 bpw）PoC 実測記録

- **ガウス $N(0,1)$ 単体**：`B2`（`24b` split-seed `7|10|7` + `8×7b`, `P=128`）で **`14.01 dB`**（`14.8M w/s`）、バイト整列 `C2`（`16b 4|8|4` + `8×8b`, `P=256`）で **`13.94 dB`**（`30.9M w/s`）。
- **`Muse-Glimmer-1.5-30B` 実測（Hessian 3 帯域 + 12% Dense = `3.16 bpw`, WMMA `1.79×`）**：12 モジュール `W4A4` Top-1 `95.13%`（`C2`: `95.36%`）、25% 適用 `91.20%`、35% 適用 `88.74%`、**50% 適用 `86.93%`（KLD `0.1378`、PPL `+0.44%`: `8.294 → 8.331`、Top-5 `99.17%`）** に留まり、同帯域の **`SRD-3b + 6% Dense`（`3.30 bpw`, WMMA `1.89×`, 50% `89.11%`, KLD `0.1067`）に精度・速度とも劣後**したため PTQ 主力としては凍結。

---

## 5. 過去詳細レポート一覧（`docs/old/`）

- [srd_poc_report.md](../old/srd_poc_report.md) — SRD 4-bit PoC 設計経緯・ISA/GEMM/Gaussian/Phase 1–3 詳細実測
- [srd_beat_exl3_poc_results.md](../old/srd_beat_exl3_poc_results.md) — 対 EXL3-INT8 精度改善（Phase 1–3）PoC 詳細
- [srd_shelf_qwen38_27b_results.md](../old/srd_shelf_qwen38_27b_results.md) — `shelf` 推論ランタイム最適化・`Qwen3.8-27B` AB/BA 実測
- [srd_qwen38_27b_bf16_exl3_compare.md](../old/srd_qwen38_27b_bf16_exl3_compare.md) — `Qwen3.8-27B` BF16 / EXL3 / SRD 品質比較
- [srd_qwen35_4b_compare.md](../old/srd_qwen35_4b_compare.md) — `Qwen3.5-4B` 量子化比較
