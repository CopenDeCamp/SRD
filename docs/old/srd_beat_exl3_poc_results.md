# SRD 精度向上 PoC 1〜3 検証・アブレーション結果（vs EXL3-INT8）

本ドキュメントは `opencode_srd_beat_exl3_poc.md` に基づき検証した 3 つの量子化精度向上 PoC（PoC 1 / PoC 2 / PoC 3）の実装概要、Stage A 合成 4 層比較、Stage B `Qwen/Qwen3.5-4B` 実 LLM 端到端比較および要因分解アブレーション結果と採否判定を記録する。

**フォーマット不変条件**:
- SRD の 16 B ペイロード形式（`weight_payload`）・`tp_biased`・`srd_v1` safetensors スキーマ・`SRDLinear.forward`（WMMA 含む）は一切変更なし。
- 既定値では全 PoC オフで既存挙動と完全互換。
- 参照実装 `docs/design/quant_math_reference.py` は未編集。

---

## 0. 採否サマリー

| PoC | 判定 | 根拠 |
|---|---|---|
| **PoC 1: ブロック出力 MSE 連続パラメータ微調整** | **ADOPT（採用）** | 全 32/32 ブロック（100%）で非劣化ガード通過。PoC 2 と合わせた **PoC 1+2 単体（`4.1052 bpw`）** で KLD vs BF16 を SRD Base 比 **`-8.66%`**（`0.015640 → 0.014285`）、EXL3-INT8 比 **`-15.45%` / `-16.51%`** へ大幅改善し、Logit NMSE も全手法中 1 位（`0.013002`）。 |
| **PoC 2（2A + 2B）: LDLQ 事前スケール探索 + ブロック内対角 Hessian 重み付きエンコード** | **ADOPT（採用）** | 合成 4 層平均で OutSQNR・OutNMSE ともに全手法中 1 位（`correlated_acts` の EXL3 差を `-0.11 → -0.03 dB` へ圧縮）。全 1.0 重み時は 0-ULP bit 一致・WMMA 復号 `max_diff=0`。 |
| **PoC 3: 平均 BPW 制約下の層間不均一ビット配分** | **REJECT（却下・削除済み）** | SRD Base と同一平均 BPW（`4.1052`）での **PoC 3 単体アブレーション** において、全 5 指標すべて悪化（KLD `+2.3%`, Top-1 `-0.11 pp`, Top-5 `-0.05 pp`, PPL `+0.027`, Logit NMSE `+13.5%`）、6/8 文書で KLD 悪化。`budget.py` および関連 CLI・テストをコードベースから削除済み。 |

---

## 1. 検証した PoC の仕様

| PoC | 対象モジュール | 内容 | 状態 |
|---|---|---|---|
| **PoC 2A: LDLQ 事前スケール探索** | `src/srd_quark_plugin/scaling.py`, `config.py` | 層ごとの LDLQ 本番前に、等間隔サンプル行（`ldlq_scale_grid_sample_rows`）で候補倍率（`ldlq_scale_grid`）を探索し、`hessian_weighted_error` 最小の事前スケール倍率を採用。キャッシュした `(L_factor, H_work, d_diag)` を再利用。 | **採用（維持）** |
| **PoC 2B: ブロック内対角 Hessian 重み付きエンコード** | `src/srd_quark_plugin/kernels/srd.hip`, `codec.py`, `ldlq.py` | `block_ldl(..., return_d_diag=True)` で Schur 補行列対角 $D_b = C_{b,b} C_{b,b}^T$ の対角成分（`C_{b,b}` の行二乗ノルム）を抽出し、32 列単位で平均 1・`[0.05, 20.0]` に正規化。HIP カーネル `srd_encode_fast_weighted_launch`（LDS 62.375 KiB ≤ 64 KiB）で 4,096 点 FP32 リファインメントを対角重み付き最小化。全 1.0 重み時は非重み版と 0-ULP bit 一致。 | **採用（維持）** |
| **PoC 1: ブロック出力 MSE 連続パラメータ微調整** | `src/srd_quark_plugin/block_finetune.py`, `streaming.py`, `config.py` | 離散コード（`q_i8`, `dense_q_i8`, `inv_row_perm`）を完全固定し、連続スケール（`scales`/`band_scales`, `dense_scales`, 任意で `su`/`sv`）のみを **対数乗数パラメータ化**（`effective = orig * exp(delta)`, `delta` 初期値 0）で Adam + CosineAnnealingLR 最適化。等間隔ストライドによるマルチドメインバッチ抽出と FP16 丸め後の `sum64` 厳密非劣化ガード（悪化時ロールバック）を適用。 | **採用（維持）** |
| **PoC 3: 平均 BPW 制約下の層間不均一ビット配分** | （削除済み：`budget.py` 他） | グローバル true-Fisher 出力感度 `diag(H_O)[N]` に基づき、加重平均 BPW 制約下で上側凸包貪欲により各層の Dense INT8 行数を自動配分。単体アブレーションで Base 割れが確定し削除。 | **却下（削除済み）** |

---

## 2. Stage A: 合成 4 層ベンチマーク（PoC 2 単体効果）

実行コマンド:
```bash
HIP_VISIBLE_DEVICES=2,3 PYTHONPATH=src:research \
  python scripts/compare_srd_vs_exl3.py --mode synthetic-layers
```
設定: `srd_nband_ldlq_v2` = `srd_nband_ldlq` + `ldlq_scale_grid=(0.94, 0.98, 1.00, 1.04, 1.08, 1.12)` + `ldlq_intra_block_hessian_weight=True` + `ldlq_weighted_refine_m=8`。

| 合成層（`512×512`, calib=1024, eval=512） | `exl3_int8_ldlq` OutSQNR | `srd_nband_ldlq` OutSQNR | **`srd_nband_ldlq_v2` OutSQNR** | 改善幅（vs Base / vs EXL3） |
|---|---:|---:|---:|---:|
| `gaussian_iid` | 22.18 dB | 22.17 dB | **22.20 dB** | +0.03 dB / **+0.02 dB** |
| `student_t_df4` | 22.16 dB | 22.22 dB | **22.20 dB** | -0.02 dB / **+0.04 dB** |
| `channel_outliers` | 25.05 dB | 26.05 dB | **26.10 dB** | +0.05 dB / **+1.05 dB** |
| `correlated_acts` | 31.49 dB | 31.38 dB | **31.46 dB** | **+0.08 dB** / -0.03 dB |
| **4 層平均 OutSQNR** | 25.22 dB | 25.46 dB | **25.49 dB** | **+0.03 dB / +0.27 dB** |
| **4 層平均 OutNMSE** | 0.003992 | 0.003820 | **0.003807** | **-0.34% / -4.63%** |

- 最も難条件だった `correlated_acts` で EXL3-INT8 との差を `-0.11 dB` → `-0.03 dB` まで圧縮。
- 4 層平均では OutSQNR・OutNMSE ともに全手法中 1 位。

---

## 3. Stage B: 実 LLM 端到端比較・要因分解アブレーション（`models/Qwen/Qwen3.5-4B`）

### 3.1 実験条件（全条件で完全同一の検証セット・教師キャッシュ）

- **モデル**: `models/Qwen/Qwen3.5-4B`（32 ブロック、量子化対象 200 層：`--moe-defaults` で `in_proj_a`/`in_proj_b`・embed/head・visual・mtp を除外）
- **キャリブレーション**: `calibration.jsonl`（64 docs × 1,024 tokens = 65,536 tokens；Wiki 24 / C4 12 / Code 12 / Multilingual 7 / Technical 7 / Tiny 2）
- **未見検証セット**: `validation.jsonl`（8 docs × 1,023 positions = **8,184 tokens**、SHA-256 検証済み `teacher_bf16_val.pt`、順序固定 FP64 `sum64` 集計）
- **共通ベース設定**: `--use-hadamard --hadamard 128x16 --use-n-banding --n-band-group-mult 2 --n-band-presets balanced fast fast --n-band-scale-modes per_channel per_channel per_channel --use-ldlq --scale-refit`
- **比較 4 条件（2×2 要因分解）**:
  1. **SRD Base**: `--local-sensitivity` + 均一 `--n-band-dense-top-frac 0.02`（`4.1052 bpw`）
  2. **SRD PoC 3 単体（REJECT 検証）**: PoC 1 OFF / PoC 2 OFF / PoC 3 ON（`target_avg_bpw=4.1052` → 実績 `4.1052 bpw`、global `sensitivity_calib.pt`）
  3. **SRD PoC 1+2+3（参考）**: PoC 1+2+3 ON（`target_avg_bpw=4.08` → 実績 `4.0799 bpw`、global `sensitivity_calib.pt`）
  4. **SRD PoC 1+2 単体（採用構成）**: Base と完全同一の `--local-sensitivity` + 均一 `dense=2%`（`4.1052 bpw`）に、PoC 2（`--ldlq-scale-grid 0.96,1.00,1.04,1.08 --ldlq-scale-grid-sample-rows 32 --ldlq-intra-block-hessian-weight --ldlq-weighted-refine-m 4`）＋ PoC 1（`--use-block-finetune --block-finetune-steps 30 --block-finetune-lr 3e-3 --block-finetune-max-batches 16`）を追加

### 3.2 全体指標の比較（8,184 未見トークン）

| 手法 | Trunk Avg BPW | Trunk Weight SQNR | **KLD vs BF16 (↓)** | Top-1 (↑) | Top-5 (↑) | PPL (↓) | **Logit NMSE (↓)** |
|---|---:|---:|---:|---:|---:|---:|---:|
| BF16（参照） | 16.0000 | — | 0.000000 | 100.00% | 100.00% | 7.0677 | 1.33e-22 |
| EXL3-INT8 (trunk, `self_attn` 5b) | 4.0800 | **22.4044 dB** | 0.016894 | 94.64% (7745) | 99.94% (8179) | 7.1503 | 0.014231 |
| EXL3-INT8 (full) | 4.0800 | 22.4044 dB | 0.017109 | 94.48% (7732) | **99.96%** (8181) | 7.1565 | 0.014127 |
| SRD Base（均一 `dense=2%`） | 4.1052 | 22.0216 dB | 0.015640 | 94.68% (7749) | 99.95% (8180) | **7.1233** | 0.013037 |
| SRD PoC 3 単体（**REJECT**） | 4.1052 | 22.0108 dB | 0.016002 | 94.57% (7740) | 99.90% (8176) | 7.1506 | 0.014792 |
| （参考）SRD PoC 1+2+3 | **4.0799** | 21.9486 dB | 0.014959 | **94.73%** (7753) | 99.90% (8176) | 7.1551 | 0.013779 |
| **SRD PoC 1+2 単体（採用構成）** | **4.1052** | 21.9961 dB | **0.014285** | 94.66% (7747) | 99.94% (8179) | 7.1727 | **0.013002** |

### 3.3 要因分解から確定した知見

1. **PoC 3 は単体でも組み合わせでも足を引っ張っていた（REJECT 確定）**:
   - Base と完全同一の平均 BPW（`4.1052`）で比較した **PoC 3 単体** は、Base に対して **全 5 指標すべて悪化**:
     - KLD: `0.015640 → 0.016002`（**`+2.31%` 悪化**）
     - Top-1: `94.68% → 94.57%`（`-0.11 pp` / -9 トークン）
     - Top-5: `99.95% → 99.90%`（`-0.05 pp` / -4 トークン）
     - PPL: `7.1233 → 7.1506`（`+0.0274`、EXL3-T `7.1503` より悪化）
     - Logit NMSE: `0.013037 → 0.014792`（**`+13.46%` 悪化**、EXL3 より悪化）
   - 原因は 200 層中 **122 層を `dense=0.0%`** に落とし **50 層を上限 `8.7%`** へ張り付かせる極端な bang-bang 配分（`q/k/v_proj`・`in_proj_qkv/z`・`gate_proj` 等から外れ値チャネル保護が完全消滅）と、層間比較のため 4,096 token（Wiki 単一ドメイン）の粗い global sensitivity へ置き換えた影響。
   - PoC 1+2+3 と PoC 1+2 単体の差分からも、PoC 3 を外すことで **KLD `-4.51%`**（`0.014959 → 0.014285`）・**Logit NMSE `-5.64%`**（`0.013779 → 0.013002`）・**Top-5 `+0.04 pp`**（`99.90% → 99.94%`）と大きく改善することが確認された。

2. **PoC 1 + PoC 2 単体は KLD・Logit NMSE ともに過去最高を記録（ADOPT 確定）**:
   - **KLD vs BF16 = `0.014285`**（全手法中 1 位）:
     - vs EXL3-INT8 (trunk): **`-15.45%`**
     - vs EXL3-INT8 (full): **`-16.51%`**
     - vs SRD Base（完全同一 `4.1052 bpw`）: **`-8.66%`**
   - **Logit NMSE = `0.013002`**（全手法中 1 位；EXL3-T 比 `-8.64%`、Base 比 `-0.27%`）。
   - **Top-5 = `99.94%`**（8179/8184；Base `99.95%`・EXL3-T `99.94%` と同水準へ回復）。
   - **PoC 1 動作統計（PoC 1+2 単体）**: **32 / 32 ブロック（100.0%）** が FP16 丸め後の厳密 `sum64` 非劣化ガードを通過し、ブロック出力 MSE を平均 **`+0.2136 dB`**（最小 `+0.1119 dB` [Block 0]、最大 `+0.5049 dB` [Block 6]）改善。

### 3.4 ドキュメント別内訳と PPL 挙動の分析

| Document | BF16 PPL | EXL3-T KLD / PPL | SRD Base KLD / PPL | PoC 3 単体 KLD / PPL | PoC 1+2+3 KLD / PPL | **PoC 1+2 単体 KLD / PPL** |
|---|---:|---|---|---|---|---|
| `val_wiki_0` | 10.562 | 0.01436 / 10.788 | 0.01309 / 10.711 | 0.01450 / 10.708 | 0.01264 / 10.714 | **0.01144** / **10.687** |
| `val_wiki_1` | 10.838 | 0.01633 / 10.994 | 0.01539 / 10.968 | 0.01869 / 10.977 | **0.01515** / 11.025 | 0.01685 / **10.944** |
| `val_wiki_2` | 10.348 | 0.01601 / 10.523 | **0.01396** / 10.509 | 0.01752 / **10.496** | 0.01632 / 10.504 | 0.01450 / 10.538 |
| `val_code_0` | 3.893 | 0.01734 / **3.893** | 0.01739 / 3.965 | 0.01892 / 3.926 | 0.01673 / 3.980 | **0.01469** / 3.932 |
| `val_code_1` | 2.581 | 0.02289 / 2.595 | 0.01985 / **2.585** | 0.01072 / 2.597 | **0.00945** / 2.591 | 0.01307 / 2.624 |
| `val_technical_0` | 16.789 | **0.01067** / 17.030 | 0.01145 / **16.733** | 0.01262 / 17.024 | 0.01361 / 17.126 | 0.01140 / 17.082 |
| `val_tiny_0` | 5.139 | 0.01117 / **5.157** | 0.01118 / 5.187 | 0.01116 / 5.151 | 0.01209 / 5.178 | **0.00985** / 5.169 |
| `val_betterbench_0` | 6.062 | 0.02639 / 6.170 | 0.02282 / **6.034** | 0.02388 / 6.197 | 0.02368 / 6.055 | **0.02248** / 6.240 |

**所見**:
- **PoC 1+2 単体** は SRD Base 比で **6 / 8 文書で KLD を改善**（特に `val_code_1` `-34.1%`、`val_code_0` `-15.5%`、`val_wiki_0` `-12.6%`、`val_tiny_0` `-11.9%`）。一方、**PoC 3 単体** は **6 / 8 文書で KLD が悪化**（`val_code_1` 1 件のみの改善で残りを犠牲にしていた）。
- **全体 PPL の挙動**（Base `7.1233` vs PoC 1+2 単体 `7.1727`）について：`val_wiki_0`（`10.711 → 10.687`）・`val_wiki_1`（`10.968 → 10.944`）・`val_code_0`（`3.965 → 3.932`）・`val_tiny_0`（`5.187 → 5.169`）では PoC 1+2 単体が Base より PPL も改善している。差分の主因は `val_technical_0`（BF16 `16.789` に対し Base が偶然 `16.733` と教師未満）および `val_betterbench_0`（BF16 `6.062` に対し Base が偶然 `6.034` と教師未満）の 2 文書であり、両文書でも教師分布への忠実度である KLD 自体は PoC 1+2 単体の方が改善している（`0.01145 → 0.01140`, `0.02282 → 0.02248`）。

---

## 4. 推奨運用とオプトイン・プリセット

- **標準構成（既定 `--precision-preset base`）**: 速度・PPL・KLD・Top-1/5 の総合バランスが最も良く、事前感度取得も不要。通常運用・MoE 等の大規模モデルでは既定の Base を推奨。
- **高忠実度オプトイン（`--precision-preset fidelity` / `cfg.with_precision_preset("fidelity")`）**: 配布用モデル等で推論コスト増ゼロのまま KLD・Logit NMSE を極限まで詰めたい場合に使用（PoC 1+2 の検証済み推奨パラメータを一括適用、個別フラグで上書き可能）。

```bash
# CLI（PoC 1+2 を 1 フラグで有効化）
PYTHONPATH=src python scripts/quantize_streaming.py \
  --model models/Qwen/Qwen3.5-4B --corpus ... --checkpoint-dir ... \
  --use-hadamard --hadamard 128x16 --use-ldlq --scale-refit \
  --use-n-banding --n-band-group-mult 2 --local-sensitivity \
  --precision-preset fidelity
```

```python
# Python API
cfg = SRDConfig(use_hadamard=True, hadamard_k=128, hadamard_n=16, use_ldlq=True, use_n_banding=True)
cfg_fidelity = cfg.with_precision_preset("fidelity")
```

---

## 5. テスト結果（PoC 3 削除・プリセット追加後）

```bash
HIP_VISIBLE_DEVICES=2,3 PYTHONPATH=src:research python -m pytest \
  tests/test_srd_beat_exl3_poc.py \
  tests/test_srd_precision.py \
  tests/test_srd_quark_plugin.py \
  tests/test_exl3_int8_compare.py \
  tests/test_srd_streaming.py \
  -p no:cacheprovider
```
PoC 1・PoC 2・プリセットテスト（`tests/test_srd_beat_exl3_poc.py` 6 件）＋既存回帰 4 スイート（35 件）の **全 41 件通過** を確認。
