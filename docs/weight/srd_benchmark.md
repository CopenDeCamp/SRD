# SRD / SRD-Trellis 重み量子化 ベンチマーク・実測記録（v3.2 本番確定版）

- **仕様書**: [srd_spec.md](./srd_spec.md)（`SRD-Trellis` v3.2 / `srdt_v3`, `src/srdt/`）
- **量子化手順**: [srd_process.md](./srd_process.md)
- **残作業・検証タスク**: [srd_todo.md](./srd_todo.md)
- **対象ハードウェア**: AMD Radeon AI PRO R9700（`gfx1201` / RDNA 4 / Wave32）

---

## 1. `Muse-Glimmer-1.5-30B` 本番 E2E 対決結果（`SRDT-v3.2` `4.1749 bpw` vs `EXL3-INT8` `4.1761 bpw`）

すべての評価指標は **順序固定 FP64（`sum64` / `sum64_rows`）・Full-Vocab（`V = 202,048`）** で計測。`SRDT-v3.2` は **厳密 Per-Token A8（1 トークン 1 スケール、Per-K128 スケールなし）**、`EXL3-INT8` は **Per-K128 A8**。

### 1.1 未接触ホールドアウト `ood_final`（4 ドメイン, 16,384 tail / 65,536 full tok — 完全一発評価）

結果ファイル：[`ood_final_head_to_head.json`](../../research/results/MuseGlimmer-1.5-SRDT-v3.2-4.175bpw/ood_final_head_to_head.json)

| ドメイン (`ood_final`) | **SRDT-v3.2 (`4.1749 bpw`, PerToken A8)** | SRDT-v3.1 (`4.1749`, 1-pass) | EXL3-INT8 (`4.1761`, Per-K128 A8) | *EXL3-W4A16 (A8誤差0参考)* | **vs EXL3-INT8** |
|---|---:|---:|---:|---:|---|
| **`wikitext2_test` (英語)** | **`0.01212`** (`fullPPL 6.490`) | `0.01263` | `0.01339` (`6.522`) | *`0.01301`* (`6.520`) | **`-9.5%` 大勝（W4A16 超え）** |
| **`gsm8k_test` (数学)** | **`0.00361`** (`Top1 97.88%`) | `0.00425` | `0.00395` | *`0.00386`* | **`-8.6%` 大勝（W4A16 超え）** |
| **`humaneval_test` (コード)** | **`0.05190`** (`Top5 99.85%`) | `0.05531` | `0.05302` | *`0.05163`* | **`-2.1%` 逆転勝利** |
| **`dolly_ja_test` (日本語)** | **`0.01020`** (`Top5 99.95%`) | `0.01002` | `0.01033` | *`0.01030`* | **`-1.3%` 勝利（W4A16 超え）** |
| **OVERALL 4 ドメイン KLD** | **`0.01946`** (`Top5 99.93%`) | `0.02055` | `0.02017` (`99.91%`) | *`0.01970`* (`99.91%`) | **`-3.5%`（4/4 完勝・W4A16 超え！）** |

### 1.2 中立 6 ドメイン `ood_select_v2`（24,576 tail / 97,824 full tok）＆直交 A8 アブレーション

結果ファイル：[`srdt_418_report.json`](../../research/results/MuseGlimmer-1.5-SRDT-v3.2-4.175bpw/srdt_418_report.json) / [`ablation_ood_select_v2_summary.json`](../../research/results/ood_eval_cache/ablation_ood_select_v2_summary.json)

| モデル / 条件 | Overall KLD | Top-1 | Top-5 | fullPPL | `wiki_en` | `mmlu` | `gsm8k` | `code_mbpp` | `dolly_ja` | `wiki_ja` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| EXL3-INT8 (`4.1761`, Per-K128 A8) | `0.01092` | `96.02%` | `99.92%` | `4.367` | `0.01200` | `0.00558` | `0.00449` | `0.01380` | `0.01549` | `0.01414` |
| *EXL3-W4A16 (A8誤差0参考)* | *`0.01084`* | *`96.16%`* | *`99.93%`* | *`4.366`* | *`0.01194`* | *`0.00545`* | *`0.00437`* | *`0.01340`* | *`0.01538`* | *`0.01447`* |
| SRDT-v3.1 PTQ (1-pass `H128`) | `0.01119` | `96.24%` | `99.93%` | `4.366` | `0.01215` | `0.00539` | `0.00416` | `0.01301` | `0.01713` | `0.01527` |
| SRDT-v3.1 QAD@12 (1-pass `H128`) | `0.01087` | `96.26%` | `99.94%` | `4.356` | `0.01193` | `0.00535` | `0.00429` | `0.01229` | `0.01606` | `0.01530` |
| **SRDT-v3.2 純 PTQ (`h128_2pass` `o/down`)** | **`0.01080`** | `96.23%` | **`99.95%`** | `4.364` | `0.01178` | `0.00533` | `0.00432` | `0.01273` | `0.01580` | `0.01486` |
| **SRDT-v3.2 QAD@12 (`lr_scale=0.35`, 本番)** | **`0.01045`** | **`96.26%`** | **`99.95%`** | **`4.358`** | **`0.01142`** | **`0.00515`** | **`0.00439`** | **`0.01206`** | `0.01558` | **`0.01410`** |
| *参考: SRDT-v3.1 + `2pass_od` (再量子化なし)* | *`0.01058`* | *`96.26%`* | — | *`4.355`* | *`0.01160`* | *`0.00515`* | *`0.00428`* | *`0.01250`* | *`0.01533`* | *`0.01459`* |
| *参考: SRDT-v3.1 + `2pass_all` (全 4 系統)* | *`0.01067`* | *`96.27%`* | — | *`4.355`* | *`0.01178`* | *`0.00510`* | *`0.00429`* | *`0.01274`* | *`0.01536`* | *`0.01475`* |
| *参考: SRDT-v3.1 + `Per-K128 A8`* | *`0.01034`* | *`96.24%`* | — | *`4.353`* | *`0.01134`* | *`0.00502`* | *`0.00414`* | *`0.01223`* | *`0.01494`* | *`0.01439`* |
| *参考: SRDT-v3.1 W4A16 (A8 誤差ゼロ天井)* | *`0.01010`* | *`96.38%`* | — | *`4.354`* | *`0.01111`* | *`0.00487`* | *`0.00404`* | *`0.01216`* | *`0.01438`* | *`0.01406`* |

- **純 PTQ 時点で既に `EXL3-W4A16` を撃破**：`v3.1 PTQ (0.01119) → v3.2 PTQ (0.01080)` で `-0.00039` 改善（`mean W-SQNR = 28.14 dB`, `mean H-OutSQNR = 40.15 dB`）。
- **クリーン 512K QAD（`0% sidecar_v7`, `--qad-lr-scale 0.35`, Step 12）**：さらに `-0.00035` 改善し **`0.01045`**（EXL3-INT8 比 **`-0.00047`**、EXL3-W4A16 比 **`-0.00039`**）。

### 1.3 `shelf`（`feat/srd_quant`, 1× R9700, `kv=bf16`）E2E 実機ベンチマーク（AB/BA 交互計測）

エクスポート成果物：`models/srdt/Muse-Glimmer-1.5-30B-SRDT-v3.2-4.175bpw/`（`srd_model.safetensors = 17.41 GiB`, `vision.safetensors = 3.5 GiB`, `avg_bpw = 4.17492`, 24 モジュール CPU ビット一致検証済）。`test_srd_codec` および `test_srd_linear`（`srdt_v3` 26 ケース + 全 `srd_v1` ケース）全項目 PASS（`kcoop` Decode・`gemmd` LDS permute・`h128_2pass` SwiGLU・Sandwich `multi4` 単体 `rel_l2 = 0.000e+00` 0-ULP）。

| 計測項目（1× R9700, `kv=bf16`, AB/BA 4-run 平均） | **SRDT-v3.2 最適化後 (`gemmd` + Fused Norm/Multi + `Int8W32 lm_head`)** | SRDT-v3.2 *(BF16 `lm_head` 参考)* | SRDT-v3.2 最適化前 (`Super64` + BF16 `lm_head`) | EXL3-INT8 (`mcu_decode` + `Int8W32 lm_head`) | **vs EXL3-INT8** |
|---|---:|---:|---:|---:|---|
| **`tg` Decode (`ctx=128, 64 tok`)** | **`35.24 tok/s`** (`28.38 ms/tok`, p50 `35.26`) | `33.06 tok/s` (`30.25 ms`) | `28.30 tok/s` (`35.34 ms`) | `33.72 tok/s` (`29.66 ms/tok`, p50 `33.76`) | **`+4.5%` 勝利（永続 MK 超え）** |
| **`pp 512` Prefill (`runs=5` p50)** | **`2,563.78 tok/s`** (`199.71 ms`, min `199.15 ms`) | `2,558.7 tok/s` (`200.10 ms`) | `1,684.68 tok/s` (`303.9 ms`) | `2,587.23 tok/s` (`197.90 ms`) | **`-0.9%` 同等（初版比 `+52.2%`）** |
| **`pp 2048` Prefill (`runs=5` p50)** | **`3,003.84 tok/s`** (`681.80 ms`, min `678.63 ms`) | `2,916.5 tok/s` (`702.2 ms`) | `2,352.99 tok/s` (`870.4 ms`) | `2,924.42 tok/s` (`700.33 ms`) | **`+2.7%` 勝利（`>3,000 tok/s` 到達）** |
| **Arena VRAM (`tg` / `pp 512` / `pp 2048`)** | **`17.60 GB`** / `17.74 GB` / `18.31 GB` | `18.86 GB` / `19.00 GB` / `19.57 GB` | `18.86 GB` / `19.00 GB` / — | `17.89 GB` / `17.48 GB` / `18.06 GB` | **`tg -293 MB`・実行 WS `-179〜-189 MB`** |

- **出力完全一致 & `shelf-bench quality` Teacher-Forced KLD 検証（`context=128, positions=128, kv=bf16`, `V=202,048`）**：
  - **Greedy 64 トークン自己回帰生成（`context=512` `gemmd` + `64 tok` Decode, GSM8K）**：`unfused + BF16 lm_head` / `fused + BF16 lm_head` / `fused + Int8W32 lm_head` の全 3 条件で **`GREEDY_TOKEN_SUM = 806605` 完全一致**（`LOGITS argmax=24` も一致）。
  - **`Int8W32 lm_head` vs `BF16 lm_head` 直接比較**：GSM8K（SHA-256 `53491419...6a1be`）`KL = 7.11e-6`, **`Top-1 = 100.0%`**, **`Top-5 = 100.0%`**；HumanEval（SHA-256 `63c8f6ff...db5b3a`）`KL = 1.23e-5`, **`Top-1 = 100.0%`**, `Top-5 = 99.84%`（劣化実質ゼロで `-1.26 GB` VRAM・`+2.2 tok/s`）。
  - **対 公式 BF16 参照（`TP=4`）**：GSM8K で **`SRDT-v3.2: KL = 0.00727`** vs `EXL3-INT8: 0.00740`（`-1.7%` 優位）、HumanEval で **`SRDT-v3.2: KL = 0.10061` (`Top-1 92.19%`)** vs `EXL3-INT8: 0.12761` (`Top-1 91.41%`, **`-21.2%` 大勝**)。

### 1.4 `shelf` DFlash2 投機デコード実機ベンチマーク（`SRDT-v3.2` Target + `SRDT-v3.2` Drafter `4.742 bpw`, 1× R9700, 1,024 tok AB/BA）

- **DFlash2 Drafter 量子化成果物**：`models/srdt/Muse-Glimmer-1.5-30B-assistant-SRDT-v3.2-4.74bpw/`（[`dflash2_srdt_v32_report.json`](../../research/results/MuseGlimmer-1.5-assistant-SRDT-v3.2/dflash2_srdt_v32_report.json) / [`dflash2_r9700_bench.json`](../../research/results/MuseGlimmer-1.5-assistant-SRDT-v3.2/dflash2_r9700_bench.json)）
  - **構成**：全 46 線形層（`2.67B` 重み）純直交 `SRDT-v3.2`（`fc`・`conv.kernel_projection`: `srdt5b_2d`、`k/v`: `dense_i8`、`q`: `srdt5b`、`o_proj`: `srdt5b_2d + h128_2pass`、`mlp`: `srdt4b_1d50m` + `down_proj` `h128_2pass`、`{q,k,v}` および `{gate,up}` 純符号 `su` 共有、`KB=8`）、平均 **`4.7418 bpw`**、46/46 モジュール CPU 0-ULP 復号検証 PASS。
  - **未接触ホールドアウト E2E ドラフト特徴精度（6,144 tok）**：Backbone Output **`SQNR = 29.00 dB`**、**`Cosine = 0.999378`**。
  - **Drafter 重みサイズ & VRAM 削減**：`srd_model.safetensors = 1.673 GiB`（BF16 `5.16 GiB` → **`1.67 GiB`、`-3.49 GiB` / `-67.6%`**、単一 R9700 の KV 予算が `8.74 GiB → 12.01 GiB` へ拡大）。
  - **`M <= 32` K 協調融合 WMMA（`srdt_v3_wmma_kcoop` / `wmma_kcoop_multi`）**：Target `M=16` Verify 時間を **`72.15 ms/round → 40.45 ms/round`（`-43.9%`）** へ短縮し、永続メガカーネルなしで `EXL3-INT8` の `verify_megakernel`（`40.64〜41.43 ms/round`）を上回った。
- **計測プロンプト（`--max-new-tokens 1024 --max-seq-len 4096 --temperature 0 --device 0`, `flock /tmp/r9700.lock` 排他）**：
  - **P1 (`en_code_sys`, 200 tok)**：SHA-256 `ecc644849b447952fb2fe9fead18851d6704b4e242befeda206c22f0bcd3a0c8`
  - **P2 (`ja_math_algo`, 251 tok)**：SHA-256 `a410cbbcf958a25ca658ae20e76583f7511c544446ca109c5aa81c8e20727703`

| 条件（1× R9700, `1,024` tok 生成, AB/BA 平均） | Decode 速度 (`tok/s`) | ラウンド数 (`tok/round`) | Draft GPU (`ms/rnd`) | Verify GPU (`ms/rnd`) | Draft VRAM (`KV 予算`) | BF16 Drafter との 1,024 tok Greedy 一致 |
|---|---:|---:|---:|---:|---:|---|
| **P1 `kv=auto`: `SRDT-v3.2` + `SRDT-v3.2` Drafter** | **`80.99`** *(p50 `81.08`)* | **`258` (`3.965`)** | **`7.41`** | **`40.45`** | **`1.67 GiB`** (`12.01 GiB`) | **`1,024 / 1,024` 完全一致（受理劣化 `0.00%`）** |
| P1 `kv=auto`: `SRDT-v3.2` + BF16 Drafter | `70.75` *(旧 `45.49`)* | `258` (`3.965`) | `13.00` | `40.96` | `5.16 GiB` (`8.74 GiB`) | *(基準: SHA `51a4e3150c`)* |
| P1 `kv=auto`: `EXL3-INT8` + `EXL3-INT8` Drafter *(HeadScreen)* | `80.15` *(p50 `80.00`)* | `264` (`3.875`) | `6.67` | `40.64` | `1.48 GiB` (`11.89 GiB`) | 不一致 (`cddbc11b44` vs `6dfb7ffa1f`) |
| P1 `kv=auto`: `EXL3-INT8` + BF16 Drafter | `60.42` *(p50 `60.57`)* | `304` (`3.365`) | `12.13` | `41.43` | `5.16 GiB` (`8.42 GiB`) | *(EXL3 基準: SHA `6dfb7ffa1f`)* |
| **P2 `kv=auto` (日本語数理): `SRDT-v3.2` + `SRDT-v3.2` Drafter** | **`76.64`** | **`266` (`3.846`)** | **`7.46`** | **`41.76`** | **`1.67 GiB`** (`12.01 GiB`) | **`1,024 / 1,024` 完全一致（受理劣化 `0.00%`）** |
| P2 `kv=auto`: `SRDT-v3.2` + BF16 Drafter | `67.44` | `266` (`3.846`) | `13.06` | `41.89` | `5.16 GiB` (`8.73 GiB`) | *(基準: SHA `8bdb9739a3`)* |
| P2 `kv=auto`: `EXL3-INT8` + `EXL3-INT8` Drafter *(HeadScreen)* | `88.14` | `240` (`4.262`) | `6.62` | `40.78` | `1.48 GiB` (`11.89 GiB`) | 不一致 (`1e48bbd74a` vs `4a9e2b4870`) |
| P2 `kv=auto`: `EXL3-INT8` + BF16 Drafter | `72.72` | `249` (`4.108`) | `12.92` | `41.38` | `5.16 GiB` (`8.42 GiB`) | *(EXL3 基準: SHA `4a9e2b4870`)* |
| **P1 `kv=bf16`: `SRDT-v3.2` + `SRDT-v3.2` Drafter** | **`70.08`** | **`261` (`3.920`)** | **`7.43`** | **`47.49`** | **`1.67 GiB`** (`11.78 GiB`) | ラウンド数・受理率同一 (`3.920` vs `3.920`) |
| P1 `kv=bf16`: `SRDT-v3.2` + BF16 Drafter | `61.82` *(旧 `42.04`)* | `261` (`3.920`) | `13.17` | `48.26` | `5.16 GiB` (`8.50 GiB`) | *(基準: SHA `3339cd3df2`)* |

- **要点**：`SRDT-v3.2` Drafter（`4.742 bpw`）は、P1 英語・P2 日本語数理・P1 `kv=bf16` の全 3 条件で **BF16 Drafter とラウンド数・受理長が完全一致（劣化 `0.00%`、`kv=auto` では 1,024 トークン全 ID の SHA-256 まで 100% 一致）** しつつ、Draft GPU 時間を **`-43.0%`（`13.00 → 7.41 ms/rnd`、うち `~2.6 ms` は HeadScreen 近似なしの厳密全語彙 `Int8W32 lm_head` 読込で 5 層 Drafter 本体＋Selector は `~4.8 ms/rnd`）** に短縮し、非投機 AR（`35.24 tok/s`）比 **`2.30×`** の **`80.99 tok/s`** を達成した。

---

## 2. `SRD-Trellis` 単体精度・R9700 マイクロベンチマーク（v3.1/v3.2 ＆ v2 基準）

### 2.1 大規模 `N(0,1)` 単体精度比較（`131,072` 重み, `v=16`, 順序固定 FP64 `sum64`）

| ビットレート | Shannon 限界 | `shelf EXL3-INT8 (mul24)` | `EXL3 v1.7.6` / `ZTCQ Prod` (FP16) | 既存 `SRD` (v1) | **`SRD-Trellis v3.1/v3.2`（単一入れ子 `Tp`）** | vs `shelf EXL3-INT8` |
|---|---:|---:|---:|---:|---:|---:|
| **`2.0 bpw`** *(Mode A)* | `12.04 dB` | — | `11.62 / 11.53 dB` | — | **`11.64 dB`** (`0.40 dB` 差, 1-seed) | — |
| **`3.0 bpw`** *(16b-Moore)* | `18.06 dB` | `17.34 dB` (`0.72 dB`) | `17.56 / 17.51 dB` | `17.18 dB` | **`17.49 dB`** (`0.57 dB`) | **`+0.15 dB`** |
| **`4.0 bpw`** *(16b-Moore)* | `24.08 dB` | `23.30 dB` (`0.78 dB`) | `23.48 dB` (`0.60 dB`) | `23.22 dB` | **`23.55 dB`** (`0.53 dB`) | **`+0.25 dB`** |
| **`5.0 bpw`** *(**24b-Mealy `KB=16`**)* | `30.10 dB` | `29.09 dB` (`1.01 dB`) | `29.35 dB` (`0.75 dB`) | — | **`29.47 dB`** (`0.63 dB`, `v2 16b: 29.20 dB`) | **`+0.38 dB`** |

### 2.2 単体 R9700 (`gfx1201`) カーネル実測（[`srd_trellis.hip`](../../src/srdt/kernels/srd_trellis.hip)）

- **純ティア Cold-L2 Decode GEMV（`15360×5120`, `>196 MB` フラッシュ, `max_abs_err = 0`）**：
  - `srdt3b`：**`61.8 µs`**（`477.9 GB/s`, BF16 比 **`5.26×`**）
  - `srdt4b`：**`76.6 µs`**（`513.9 GB/s`, BF16 比 **`4.19–4.24×`**, BF16 帯域の `104.8–106.2%`）
  - `srdt5b`：BF16 比 **`3.44×`**（BF16 帯域の `107.5%`, 完全帯域飽和）
- **単一 `[K/32, N]` Word-Major 1-Launch 3-Band 実測（`15360×5120`, `4.242 bpw`, 全 3 経路 `max_abs_err = 0`）**：

| `M` | BF16 (`mv`/`mm`) | 1-Step 融合 WMMA | 2-Step `W8A8` | 選択経路 | **vs BF16** | 実効 TOPS |
|---:|---:|---:|---:|---|---:|---:|
| **`1`** (Cold-L2) | `598.1 µs` | — | — | **1-Launch 3-Band GEMV** | **`3.95×`** | *(104.8% BF16 BW)* |
| **`16`** (DFlash2 / MoE) | `0.273 ms` | **`0.096 ms`** | N/A | **1-Step WMMA (`MT=1`)** | **`2.85×`** | `26.3` |
| **`32`** (MoE) | `0.279 ms` | **`0.104 ms`** | `0.354 ms` | **1-Step WMMA (`MT=2`)** | **`2.67×`** | `48.2` |
| **`64`** (MoE) | `0.286 ms` | **`0.158 ms`** | `0.449 ms` | **1-Step WMMA (`MT=2`)** | **`1.81×`** | `63.8` |
| **`128`** | `0.307 ms` | **`0.180 ms`** | `0.442 ms` | **1-Step Dual-LDS `128×128`** | **`1.70×`** | `111.6` |
| **`512`** | `0.765 ms` | `0.703 ms` | **`0.548 ms`** | **2-Step `W8A8`** | **`1.40×`** | `147.0` |
| **`2048`** | `2.655 ms` | `3.644 ms` | **`1.604 ms`** | **2-Step `W8A8`** | **`1.66×`** | **`200.8`** |

---

## 3. レガシー v1 実測記録（`Qwen3.8-27B` / `SRD-4b`・`SRD-3b → i8`）

- **`Qwen3.8-27B-SRD` (`4.0952 bpw`) vs `EXL3-INT8`（`shelf`, 4-run AB/BA）**：`tg 35.38` vs `34.19 tok/s` (`+3.5%`)、`pp512 2,538.5` vs `2,476.6 tok/s` (`+2.5%`)、`pp2048 2,806.2` vs `2,698.8 tok/s` (`+4.0%`)。
- 詳細過去レポート一覧（`docs/old/`）：
  - [srd_poc_report.md](../old/srd_poc_report.md) / [srd_beat_exl3_poc_results.md](../old/srd_beat_exl3_poc_results.md) / [srd_shelf_qwen38_27b_results.md](../old/srd_shelf_qwen38_27b_results.md) / [srd_qwen38_27b_bf16_exl3_compare.md](../old/srd_qwen38_27b_bf16_exl3_compare.md) / [srd_qwen35_4b_compare.md](../old/srd_qwen35_4b_compare.md)
