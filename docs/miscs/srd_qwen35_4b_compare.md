# Qwen3.5-4B ベースライン比較: 現行 SRD vs EXL3-INT8

`opencode_srd_beat_exl3_poc.md` の各 PoC を実装・検証する前に、現行の SRD（コミット `1bcb2c0` 時点）と EXL3-INT8 を `models/Qwen/Qwen3.5-4B` 上で同一の未見評価セット・同一 BF16 教師キャッシュにより定量比較した記録。

---

## 1. 結論（サマリー）

- **現行 SRD は、`self_attn` の 5-bit 保護を行わず、校正トークン数も EXL3-INT8 の 1/8（65.5K vs 512K）でありながら、エンドツーエンドの全主要指標（KLD・Top1・Top5・PPL・Raw Logits NMSE）で EXL3-INT8 をすでに上回っている。**
- 一方で Trunk 平均ビット幅は SRD `4.1052 bpw` vs EXL3-INT8 `4.080 bpw`（`+0.025 bpw` 高い）。
- Weight SQNR（重み空間の単純二乗誤差）では `self_attn` 32 層が EXL3 の 5-bit 保護により `-5.3 dB` 負けているにもかかわらず、**実際の入力活性化 $X$ を通した出力空間 SQNR（H-weighted SQNR）では `linear_attn.in_proj_z / qkv` と `mlp.gate_proj / up_proj` のすべてで SRD が逆転勝利**しており（`mlp.gate_proj +0.43 dB`、`mlp.up_proj +0.55 dB`）、**最終 Block 31 の累積隠れ状態 SQNR は SRD が `+0.792 dB`（誤差エネルギー約 17% 減）上回る**。
- 実出力 SQNR のボトルネックは `self_attn`（4-bit でも `26.9〜32.6 dB`）ではなく **全 32 層に存在する `mlp.down_proj` / `mlp.up_proj`（`24.8 dB` 帯）と `linear_attn.out_proj`（`26.0 dB` 帯）** であることも判明し、以後の PoC で予算・最適化を向けるべき箇所が明確になった。

---

## 2. 計測条件・再現性情報

### 2.1 対象モデルと量子化範囲

- **ベースモデル**: `models/Qwen/Qwen3.5-4B`（32 層ハイブリッド構成：GDN `linear_attn` 24 層 + Full `self_attn` 8 層）
- **比較対象（trunk 200 linear 層を完全一致で置換）**:
  - `linear_attn`: `in_proj_qkv` (24), `in_proj_z` (24), `out_proj` (24) — 計 72 層（`in_proj_a` / `in_proj_b` は双方とも非量子化）
  - `self_attn`: `q_proj` (8), `k_proj` (8), `v_proj` (8), `o_proj` (8) — 計 32 層
  - `mlp`: `gate_proj` (32), `up_proj` (32), `down_proj` (32) — 計 96 層
  - 合計 **200 層**（`embed_tokens` / `lm_head` / `visual` / `mtp` は trunk 比較では BF16 固定。参考として EXL3-INT8 の `embed_tokens` INT8 + `lm_head` 6-bit 込み `full` も併記）

### 2.2 量子化設定

| 項目 | EXL3-INT8 (`models/Qwen/Qwen3.5-4B-EXL3-INT8`) | SRD 現行ベースライン (`1bcb2c0`) |
|---|---|---|
| 変換器 / スクリプト | `~/work/shelf/tools/quantize/shelf_quantize.py` (`exl3` v1.5.0, `mul1`) | `scripts/quantize_streaming.py` |
| 校正コーパス | `standard_cal_data` 250 × 2,048 = **512,000 tokens** | `standard_cal_data` 先頭領域から 64 × 1,024 = **65,536 tokens**（EXL3 と同 6 コーパス比） |
| Trunk ビット幅 | **`4.080 bpw`**（Non-SA 168 層: 4.0 bpw / `self_attn` 32 層: **5.0 bpw 保護あり**） | **`4.1052 bpw`**（全 200 層一様構成、**`self_attn` 保護なし**） |
| 主要オプション | `min_attn_shared_5bit=True`, `out_scales=always`, `head_bits=6`, `embed_tokens=int8_w32` | `--math-mode fast_fp32 --use-hadamard --hadamard 128x16 --use-ldlq --scale-refit --use-n-banding --local-sensitivity --local-sensitivity-tokens 8192 --n-band-group-mult 2 --n-band-presets balanced fast fast --n-band-scale-modes per_channel per_channel per_channel --n-band-dense-top-frac 0.02 --moe-defaults --exclude-mtp` |

### 2.3 未見評価コーパスと評価手法

- **評価データ**: EXL3-INT8・SRD 双方の校正領域から厳密に分離した **8 ドキュメント × 1,024 tokens（8,184 評価位置）**
  - `val_wiki_0..2`（`wiki.utf8` 末尾領域、offset 350,000+）
  - `val_code_0..1`（`code.utf8` 末尾領域、offset 250,000+）
  - `val_technical_0`（`technical.utf8` 末尾領域、offset 64,000+）
  - `val_tiny_0`（`tiny.utf8` 末尾領域、offset 35,000+）
  - `val_betterbench_0`（`BetterBench/corpus/v1` 全 8 カテゴリ結合）
- **教師キャッシュ**: BF16 単一パス生成（`teacher_hash = 430b92049b72b63b07a87907fd809e8911a714206d232d6ce089d72b434b84a5`、`split_hash = d6c81bf8d8edc3818ef725e8fa86b67dc256e86f620a386b9644e965a2839041`）
- **集計精度**: `axioq.evaluate` の昇順 FP64 集約（`sum64` / `sum64_rows`）を使用
- **EXL3 デコーダ・非量子化テンソル検証**:
  - 評価ハーネスの EXL3 デコード出力を公式 `exllamav3.modules.quant.exl3.LinearEXL3.get_weight_tensor()` と 4-bit 層（`layers.0.mlp.gate_proj`）・5-bit 層（`layers.3.self_attn.q_proj`）で照合し、`max|W_ours - W_official| = 0.000e+00`（完全 bit 一致）を確認
  - EXL3 出力の非量子化テンソルと BF16 元モデルの全照合も実施し、`linear_attn.norm.weight`（24 層）の FP32→BF16 丸め差（最大 `3.9e-3`）以外はすべて一致（`diff <= 1e-6`）を確認

---

## 3. 全体比較サマリー（8,184 評価位置）

| モデル | Trunk BPW | Trunk Weight SQNR (Non-SA / SA) | Mean KLD (vs BF16) ↓ | Top1 ↑ | Top5 ↑ | PPL ↓ (vs BF16) | Raw Logits NMSE ↓ |
|---|---:|---|---:|---:|---:|---:|---:|
| **BF16（教師基準）** | 16.000 | — | `0.000000` | `100.00%` | `100.00%` | `7.0677` | `1.33e-22` |
| **EXL3-INT8（trunk のみ）** | `4.080` | `22.404 dB` (`22.043` / `27.177`) | `0.016894` | `94.64%` | `99.94%` | `7.1503` (+1.17%) | `0.014231` |
| **EXL3-INT8（full: +embed/head）** | `4.080` | `22.404 dB` (`22.043` / `27.177`) | `0.017109` | `94.48%` | `99.96%` | `7.1565` (+1.26%) | `0.014127` |
| **SRD 現行（trunk のみ）** | `4.105` | `22.022 dB` (`22.044` / `21.852`) | **`0.015640`** | **`94.68%`** | **`99.95%`** | **`7.1233`** (+0.79%) | **`0.013037`** |

### 相対比較（SRD 現行 vs EXL3-INT8）

| 指標 | vs EXL3-INT8 (trunk のみ) | vs EXL3-INT8 (full) |
|---|---:|---:|
| Mean KLD | **-7.42%** (`0.015640` vs `0.016894`) | **-8.58%** (`0.015640` vs `0.017109`) |
| ΔPPL (`PPL - PPL_BF16`) | **-32.7%** (`+0.0556` vs `+0.0826`) | **-37.4%** (`+0.0556` vs `+0.0888`) |
| Top1 一致率 | **+0.05 pt** (`7749` vs `7745` / 8184) | **+0.21 pt** (`7749` vs `7732` / 8184) |
| Top5 包含率 | **+0.01 pt** (`8180` vs `8179` / 8184) | -0.01 pt (`8180` vs `8181` / 8184) |
| Raw Logits NMSE | **-8.39%** (`0.013037` vs `0.014231`) | **-7.72%** (`0.013037` vs `0.014127`) |

---

## 4. ドキュメント別評価結果

各ドキュメント `1,023` 評価位置（計 `8,184` 位置）。

| ドキュメント | BF16 PPL | EXL3-T KLD | EXL3-T Top1 | EXL3-T PPL | EXL3-T NMSE | SRD KLD | SRD Top1 | SRD PPL | SRD NMSE | KLD 差 (SRD vs EXL3-T) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `val_wiki_0` | 10.562 | `0.014363` | 93.26% | 10.788 | 0.01010 | **`0.013086`** | **94.13%** | **10.711** | **0.00828** | **-8.89%** |
| `val_wiki_1` | 10.838 | `0.016329` | 92.96% | 10.994 | 0.00997 | **`0.015386`** | **93.74%** | **10.968** | **0.00669** | **-5.77%** |
| `val_wiki_2` | 10.348 | `0.016013` | **95.01%** | 10.523 | **0.00900** | **`0.013958`** | 94.04% | **10.509** | 0.00906 | **-12.83%** |
| `val_code_0` | 3.893 | **`0.017336`** | 96.19% | **3.893** | 0.02766 | `0.017388` | **96.48%** | 3.965 | **0.02659** | +0.30% |
| `val_code_1` | 2.581 | `0.022886` | **97.26%** | 2.595 | **0.03519** | **`0.019848`** | 97.17% | **2.585** | 0.03561 | **-13.28%** |
| `val_technical_0` | 16.789 | **`0.010665`** | **93.65%** | 17.030 | **0.00633** | `0.011448` | 93.45% | **16.733** | 0.00694 | +7.34% |
| `val_tiny_0` | 5.139 | **`0.011175`** | **95.21%** | **5.157** | 0.00702 | `0.011184` | 95.01% | 5.187 | **0.00594** | +0.08% |
| `val_betterbench_0` | 6.062 | `0.026387` | **93.55%** | 6.170 | 0.02038 | **`0.022822`** | 93.45% | **6.034** | **0.01787** | **-13.51%** |

- 8 本中 **5 本**（`wiki` 全 3 本・`code_1`・`betterbench`）で SRD が KLD `-5.8%〜-13.5%` 優位。
- 2 本（`code_0`, `tiny_0`）はほぼ同点（`+0.08%〜+0.30%`）。
- EXL3-trunk が KLD で明確に優位だったのは `val_technical_0`（`+7.34%`）のみ（ただし PPL は SRD が低い）。

---

## 5. Weight SQNR の内訳

### 5.1 Projection 別 Weight SQNR（dB）

| Projection | 層数 | EXL3 平均 | EXL3 最小 | SRD 平均 | SRD 最小 | 差 (SRD - EXL3) |
|---|---:|---:|---:|---:|---:|---:|
| `mlp.up_proj` | 32 | `21.859` | 21.241 | **`22.245`** | 21.754 | **+0.386 dB** |
| `linear_attn.out_proj` | 24 | `21.177` | 20.227 | `21.189` | 20.198 | +0.012 dB |
| `mlp.down_proj` | 32 | `21.756` | 20.737 | `21.754` | 20.956 | -0.002 dB |
| `mlp.gate_proj` | 32 | `22.229` | 21.329 | `22.224` | 21.762 | -0.005 dB |
| `linear_attn.in_proj_qkv` | 24 | `22.330` | 21.544 | `22.243` | 21.793 | -0.086 dB |
| `linear_attn.in_proj_z` | 24 | **`22.528`** | 22.232 | `22.212` | 21.727 | **-0.316 dB** |
| `self_attn.q_proj` *(EXL3 5-bit)* | 8 | `27.361` | 26.769 | `22.272` | 22.187 | -5.089 dB |
| `self_attn.o_proj` *(EXL3 5-bit)* | 8 | `26.455` | 25.010 | `20.972` | 20.823 | -5.484 dB |
| `self_attn.k_proj` *(EXL3 5-bit)* | 8 | `28.264` | 28.100 | `22.292` | 21.942 | -5.971 dB |
| `self_attn.v_proj` *(EXL3 5-bit)* | 8 | `28.353` | 28.286 | `22.185` | 22.047 | -6.168 dB |

### 5.2 深さ帯別 Weight SQNR（dB）

| 層帯 | 全層 EXL3 | 全層 SRD | 差 | Non-SA EXL3 (4b) | Non-SA SRD | Non-SA 差 | SA EXL3 (5b) | SA SRD (4b) | SA 差 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `00-07` | 22.914 | 21.988 | -0.926 | 21.999 | 21.995 | -0.004 | 27.719 | 21.953 | -5.765 |
| `08-15` | 22.973 | 22.061 | -0.911 | 22.085 | 22.105 | +0.021 | 27.636 | 21.831 | -5.805 |
| `16-23` | 22.797 | 21.967 | -0.830 | 21.889 | 21.970 | +0.081 | 27.563 | 21.950 | -5.614 |
| `24-31` | 22.823 | 21.911 | -0.912 | 21.929 | 21.896 | -0.033 | 27.516 | 21.988 | -5.528 |

### 5.3 SRD のワースト 15 層（Weight SQNR 昇順）

| 層 | SRD SQNR | EXL3 SQNR | 差 |
|---|---:|---:|---:|
| `layers.30.linear_attn.out_proj` | `20.198 dB` | `20.227 dB` | -0.029 dB |
| `layers.28.linear_attn.out_proj` | `20.200 dB` | `20.499 dB` | -0.299 dB |
| `layers.29.linear_attn.out_proj` | `20.382 dB` | `20.761 dB` | -0.379 dB |
| `layers.3.self_attn.o_proj` | `20.823 dB` | `26.540 dB` | -5.717 dB |
| `layers.19.self_attn.o_proj` | `20.857 dB` | `26.450 dB` | -5.593 dB |
| `layers.24.linear_attn.out_proj` | `20.857 dB` | `20.580 dB` | +0.277 dB |
| `layers.31.self_attn.o_proj` | `20.911 dB` | `25.010 dB` | -4.099 dB |
| `layers.11.self_attn.o_proj` | `20.942 dB` | `26.813 dB` | -5.871 dB |
| `layers.6.mlp.down_proj` | `20.956 dB` | `20.737 dB` | +0.219 dB |
| `layers.27.self_attn.o_proj` | `20.981 dB` | `26.564 dB` | -5.583 dB |
| `layers.18.linear_attn.out_proj` | `20.985 dB` | `21.271 dB` | -0.286 dB |
| `layers.21.linear_attn.out_proj` | `20.989 dB` | `20.760 dB` | +0.229 dB |
| `layers.15.self_attn.o_proj` | `20.994 dB` | `27.046 dB` | -6.052 dB |
| `layers.16.linear_attn.out_proj` | `21.006 dB` | `21.289 dB` | -0.283 dB |
| `layers.7.self_attn.o_proj` | `21.057 dB` | `26.472 dB` | -5.415 dB |

### 5.4 Non-SA 層における SRD vs EXL3 の最大差

- **SRD が大きく勝つ上位（Non-SA）**:
  - `layers.6.mlp.gate_proj`: `+1.003 dB` (`22.332` vs `21.329`)
  - `layers.22 / 26 / 12 / 2 / 25 / 6 / 20 / 8.mlp.up_proj`: `+0.61〜+0.97 dB`
  - `layers.22.linear_attn.out_proj`: `+0.679 dB` (`21.113` vs `20.434`)
- **EXL3 が大きく勝つ上位（Non-SA）**:
  - `layers.0.linear_attn.out_proj`: `-0.691 dB` (`21.151` vs `21.842`)
  - `layers.0 / 6 / 1 / 9 / 25.linear_attn.in_proj_z`: `-0.38〜-0.51 dB`
  - `layers.29.mlp.down_proj`: `-0.428 dB` (`21.720` vs `22.148`)
  - `layers.1.linear_attn.in_proj_qkv`: `-0.423 dB` (`21.999` vs `22.422`)
  - `layers.31 / 30.mlp.up_proj`: `-0.40〜-0.41 dB`

---

## 6. 出力空間診断: なぜ Weight SQNR で負けて E2E で勝つのか

Weight SQNR は重みの全要素を等重みで評価するが、E2E 精度を決めるのは **実入力 $X$ を掛けた出力 $Y = X W^T$ の誤差**（H-weighted SQNR: $\text{tr}(\Delta W H \Delta W^T)$、$H = X^T X$）と **各ブロック通過後の累積隠れ状態誤差** である。`val_wiki_0` + `val_betterbench_0`（2,048 tokens）上で実測した結果を以下に示す。

### 6.1 Projection 別: Weight SQNR vs 実出力（H-weighted）SQNR（dB）

| Projection | EXL3 W-SQNR | SRD W-SQNR | ΔW (重み差) | EXL3 H-SQNR | SRD H-SQNR | **ΔH (実出力差)** |
|---|---:|---:|---:|---:|---:|---:|
| `linear_attn.in_proj_qkv` | 22.330 | 22.243 | -0.086 | 28.987 | **29.063** | **+0.076 dB** |
| `linear_attn.in_proj_z` | 22.528 | 22.212 | -0.316 | 31.361 | **31.558** | **+0.197 dB** |
| `linear_attn.out_proj` | 21.177 | 21.189 | +0.012 | **26.104** | 25.993 | -0.111 dB |
| `mlp.down_proj` | 21.756 | 21.754 | -0.002 | **24.855** | 24.825 | -0.030 dB |
| `mlp.gate_proj` | 22.229 | 22.224 | -0.005 | 28.855 | **29.289** | **+0.434 dB** |
| `mlp.up_proj` | 21.859 | **22.245** | +0.386 | 24.816 | **25.369** | **+0.553 dB** |
| `self_attn.k_proj` *(EXL3 5b)* | 28.264 | 22.292 | -5.971 | 32.920 | 27.212 | -5.708 dB |
| `self_attn.o_proj` *(EXL3 5b)* | 26.455 | 20.972 | -5.484 | 32.330 | 26.874 | -5.456 dB |
| `self_attn.q_proj` *(EXL3 5b)* | 27.362 | 22.272 | -5.090 | 37.128 | 32.626 | -4.502 dB |
| `self_attn.v_proj` *(EXL3 5b)* | 28.353 | 22.185 | -6.167 | 33.032 | 26.866 | -6.165 dB |

ここから 2 つの決定的な事実が読み取れる：

1. **重み空間と出力空間の逆転**: `linear_attn.in_proj_z` は重み SQNR で `-0.316 dB` 負けていたが、実入力 $X$ を掛けた出力 SQNR では **`+0.197 dB` 逆転勝利** している。`mlp.gate_proj` も重みでは互角（`-0.005 dB`）ながら実出力で **`+0.434 dB`**、`mlp.up_proj` は **`+0.553 dB`** と大きく勝っている。SRD の **出力感度バンディング + 上位 2% Dense INT8 行 + Hessian LDLQ/Scale Refit** が「重要でない方向に歪みを逃がし、実活性化で効く方向と出力行を守る」働きをしている結果である。
2. **誤差エネルギーの支配項は `self_attn` ではなく MLP / GDN**: `self_attn` は 4-bit のままでも実出力 SQNR が **`26.9〜32.6 dB`** あるのに対し、ボトルネックは全 32 層にある巨大行列 **`mlp.up_proj` / `mlp.down_proj`（`24.8 dB` 帯）** と **`linear_attn.out_proj`（`26.0 dB` 帯）** である。ノイズは対数（dB）ではなく線形エネルギーで加算されるため、すでに相対ノイズ 0.2%（27 dB）の `self_attn` を 5-bit で 0.06%（32 dB）にするより、相対ノイズ 0.33%（24.8 dB）の MLP を `+0.5 dB` 改善する方が E2E 誤差を大きく減らす。

### 6.2 全 32 ブロック通過後の累積隠れ状態 SQNR（vs BF16）

| Block | 種別 | EXL3 Hidden SQNR | SRD Hidden SQNR | 差 (SRD - EXL3) | Block | 種別 | EXL3 Hidden SQNR | SRD Hidden SQNR | 差 (SRD - EXL3) |
|---:|:---:|---:|---:|---:|---:|:---:|---:|---:|---:|
| 0 | GDN | 29.446 | **30.066** | **+0.620** | 16 | GDN | 18.259 | **18.332** | +0.074 |
| 1 | GDN | 26.327 | **26.468** | +0.141 | 17 | GDN | 18.646 | **18.723** | +0.077 |
| 2 | GDN | 22.601 | **22.918** | +0.317 | 18 | GDN | 18.698 | **19.078** | **+0.381** |
| 3 | SA | **22.708** | 22.666 | -0.042 | 19 | SA | 18.456 | **18.749** | +0.293 |
| 4 | GDN | 21.449 | **21.481** | +0.033 | 20 | GDN | 18.603 | **18.928** | +0.325 |
| 5 | GDN | 20.967 | **21.075** | +0.107 | 21 | GDN | 18.584 | **18.961** | +0.377 |
| 6 | GDN | 20.514 | **20.529** | +0.015 | 22 | GDN | 18.821 | **19.237** | +0.416 |
| 7 | SA | **20.143** | 19.920 | -0.223 | 23 | SA | 18.608 | **19.057** | +0.448 |
| 8 | GDN | **19.862** | 19.750 | -0.111 | 24 | GDN | 18.651 | **19.104** | +0.453 |
| 9 | GDN | **19.679** | 19.614 | -0.065 | 25 | GDN | 18.631 | **19.115** | +0.484 |
| 10 | GDN | 19.747 | **19.795** | +0.048 | 26 | GDN | 18.511 | **19.065** | +0.554 |
| 11 | SA | **19.309** | 19.269 | -0.040 | 27 | SA | 18.218 | **18.755** | +0.537 |
| 12 | GDN | 18.984 | **19.031** | +0.046 | 28 | GDN | 18.429 | **18.956** | +0.527 |
| 13 | GDN | 18.919 | **19.001** | +0.082 | 29 | GDN | 18.243 | **18.781** | +0.538 |
| 14 | GDN | 18.894 | **19.022** | +0.128 | 30 | GDN | 17.489 | **18.150** | +0.662 |
| 15 | SA | 18.524 | **18.567** | +0.043 | **31** | **SA** | **17.519** | **18.311** | **+0.792** |

- 前半の SA ブロック（Block 3, 7, 11）通過直後のみ EXL3 の `self_attn` 5-bit が効いて一時的に `-0.04〜-0.22 dB` 逆転される。
- Block 12 以降は、MLP（`gate` / `up`）の出力精度優位と **ブロック間誤差伝播（`block_propagation=True`）** によるドリフト抑制が累積し続け、後半 SA ブロック（Block 15, 19, 23, 27, 31）を通過しても差は縮まらず、**最終 Block 31 出力で SRD が `+0.792 dB`（誤差エネルギー約 17% 減）上回る**。これがそのまま最終ロジット NMSE `-8.4%`・KLD `-7.4%`・ΔPPL `-33%` に直結している。

---

## 7. 分析と `opencode_srd_beat_exl3_poc.md` への示唆

1. **感度ベースの部分 Dense 保護は、`self_attn` 一律 5-bit 保護より費用対効果が高い**
   - EXL3 の「全 `self_attn` 一律 5-bit（`+0.08 bpw`）」は明らかに過剰投資で、効果が見えるのは前半 SA ブロック（Block 3, 7, 11）のみ。
   - SRD の `+0.105 bpw`（2% Dense INT8 行 + バンディングメタデータ）は全 200 層の高感度出力チャネルに配分されるため、真のボトルネックである MLP と GDN の実出力誤差を直接削り、最終隠れ状態 SQNR で `+0.79 dB` のリードを生んだ。
2. **各 PoC の効きどころ（実出力 SQNR ベースで再整理）**
   - **PoC 3（異種予算配分 / `≤ 4.08 bpw` 厳密整合）**: 現状の全層一律 `dense_top_frac = 0.02`（`4.105 bpw`）から、実出力 SQNR が十分に高い層（`self_attn.q_proj` `32.6 dB`、`linear_attn.in_proj_z` `31.6 dB` 等）の Dense 比率を削って **`≤ 4.08 bpw` に収めつつ**、真のボトルネックである **`mlp.down_proj`（`24.8 dB`）・`mlp.up_proj`（`25.4 dB`）・`linear_attn.out_proj`（`26.0 dB`）・前半 `self_attn.o_proj`** へ厚めに再配分するのが最も高効率。
   - **PoC 2（LDLQ scale grid + 対角 Hessian ブロック重み）**: 実出力 SQNR で EXL3 にわずかに負けている `linear_attn.out_proj`（`-0.111 dB`）と `mlp.down_proj`（`-0.030 dB`）を直接底上げできる。
   - **PoC 1（ブロック単位の軽量ファインチューニング）**: 層間伝播誤差の蓄積をさらに抑え、`val_technical_0` を含めた全ドメインでリードを広げる仕上げとして有効。

---

## 8. 計測時に観測された安定性メモ（別件）

1. **ROCm 10.2 での 3-GPU マルチスレッド実行**: `--devices 0,1,2` の並列実行中、ブロック 27〜28 付近で間欠的に `hipErrorIllegalAddress (700)`（`hipblaslt.cpp:449`）が発生した。単一 GPU（`--devices 1`）では再現しなかった。
2. **チェックポイント再開のエッジケース**: `blocks/block_XXXX.safetensors` の書き込み完了後、`state/hidden_after_XXXX.pt` の書き込み完了前に異常終了した場合、次回再開時に孤立ブロックを参照して失敗する（孤立した `block_XXXX.safetensors` を削除すれば正常再開可能）。
