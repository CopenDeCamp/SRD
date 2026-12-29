# SRD 重み量子化 残作業・ロードマップ（TODO）

- **関連仕様書**: [srd_spec.md](./srd_spec.md)（SRD 4-bit コア仕様） / [srd_w4a4_spec.md](./srd_w4a4_spec.md)（W4A4 ハイブリッド拡張仕様 v2.4）
- **量子化手順**: [srd_process.md](./srd_process.md)
- **計測・ベンチマーク記録**: [srd_benchmark.md](./srd_benchmark.md)

---

## 1. 最優先：Pass 2（50.2% `Raw-INT4` フルパラメータ STE 検証・分岐判定）

`Muse-Glimmer-1.5-30B` の最良 95 MLP モジュール（50.2% パラメータ）を `Raw-INT4 per-ch + 4% Dense`（`4.171 bpw / 1.92×`）、残り 321 モジュールを Pass 1 `SRD-4b` 凍結で構成し、4-GPU 1F1B ＋ `Blockwise8BitAdamW` でフルパラメータ STE を検証する（[`scripts/pass2_ste_50pct_raw_i4.py`](../../scripts/pass2_ste_50pct_raw_i4.py)）。

- [ ] **Pass 2 先行チェック（3.15M〜10M tok）の完走と KLD 削減率判定**
  - Step 0 PTQ 基準（`test KLD = 0.0883〜0.0913` / `val_16k KLD = 0.0653〜0.0680`）からの実測 KLD 削減率を計測し、以下の 3 分岐ゲートで次方針を確定する：

| 50.2% 構成での実測 KLD 削減率（PTQ 基準） | 到達 KLD 目安 (`test` / `val_16k`) | 次の打ち手 |
| :--- | :---: | :--- |
| **`-60〜65%` 以上に到達** | `≤ 0.035` / `≤ 0.025` (`~94.5%+`) | **GO**：本番 20M〜50M tok 仕上げ ＋ `Raw-INT4` 専用 `iu4` HIP カーネル＆融合量子化実装 ＋ `shelf` E2E Prefill `1.30×` 検証へ |
| **`-45〜55%` 付近で頭打ち** | `0.041〜0.050` / `0.029〜0.036` | W4A4 比率を **`35〜42%`（Prefill `1.20〜1.25×`）** へ調整し、`Top-1 ≥ 94.5%` を死守 |
| **`-45%` 未満で頭打ち** | `> 0.050` (`< 93.0%`) | A4 ノイズ床が物理天井と判定。Prefill 1.3× W4A4 路線を見直し、W4A8 (`SRD-4b`) 最適化軸へ舵を切る |

---

## 2. Pass 2 GO 時の本番仕上げ・`gfx1201` カーネル＆ランタイム統合

- [ ] **本番フル STE 仕上げ学習（20M〜50M tok）と本番 INT4 パック出力**
  - `--save-final-payload` で signed INT4 `[-8, +7]` / Dense INT8 `[-127, +127]` / FP16 スケールへ厳密書き出し（再量子化ギャップ `0.000` を確認）。
- [ ] **`Raw-INT4`（`per-ch + 4% Dense`）専用 `gfx1201` `iu4` WMMA カーネル実装**
  - 復号命令 0・LDS `0 B` の生 signed `i4` タイル（`16×32 = 256 B`）＋ 1 パス同時 `A4/A8` 量子化（`group K=128`）＋ レジスタ融合 Epilogue（`scale_W → had_n=32 → sv → mean_bias → row_perm`）を実装し、CPU 参照と `max_diff = 0`・`SPILL = 0 B` を検証する。
  - `group K=128`（`acc_i32 + acc_f32` 併用）と `per-token` の `MT` 別 VGPR 占有率を実測し、最適タイルサイズを確定する。
- [ ] **`shelf` 推論ランタイム統合＆E2E ベンチマーク検証**
  - `Raw-INT4` + `SRD-4b` ハイブリッドチェックポイントを `shelf` へロワーリングし、E2E Prefill **`1.30×`**（vs W4A8）および Decode レイテンシ・VRAM・出力品質（長文脈・下流タスク）を検証する。

---

## 3. チェックポイント仕様・コード整備

- [ ] **`srd_v1` チェックポイント仕様（[srd_spec.md](./srd_spec.md) §5）の拡張更新**
  - `SRD-4b` の活性化平均引き／白色化フィールド（`act_mu`・`mean_bias`・`use_act_whitening`）は実装済みだが、`srd_spec.md` §5 のテンソルキー・`srd_config.json` スキーマへ正式反映する。
  - Pass 2 確定後、`Raw-INT4`（および必要に応じ `SRD-3b`）ハイブリッド層の保存スキーマを `srd_v1` / `srd_v2` として明文化する。

---

## 4. 任意オプション・凍結ティア（必要時のみ着手）

- [x] **Decode 特化 `SRD-3b → i8 (W3A8)` ＋ 1 層内 3 帯域統一 `iu8` 経路の実装＆`gfx1201` 実機検証完了**
  - [`srd3b_i8.hip`](../../src/srd_quark_plugin/kernels/srd3b_i8.hip) / [`srd3b_i8.py`](../../src/srd_quark_plugin/srd3b_i8.py) / [`test_srd3b_i8.py`](../../tests/test_srd3b_i8.py) を実装・検証（`8 passed in 5.33s`、全 22 カーネル `SPILL=0 B`、全経路 `max_diff=0`）。
  - 独立 2,048 ブロック $N(0,1)$ 実測：`raw2` **`17.23 dB`**（`723.7k w/s`）/ `raw0` **`17.20 dB`**（`688.1k w/s`）。`K=5120, N=10240` 実融合 WMMA：`SRD-3b → i8` **`64.4 T` (`M=16`, `1.09×`) / `92.0 T` (`M=32`, `1.08×`)**、`1-Launch 3-Band (2/10/88)` **`90.1 T` (`M=64`, `1.07×`) / `73.6 T` (`M=512`, `1.13×` vs `SRD-4b`)**（詳細: [srd_benchmark.md](./srd_benchmark.md) §3.2b）。
- [x] **`Raw-INT6`（`6.000 bpw`）高感度層向け机上効率計測 → 不採用（見送り）確定**
  - 実 `Muse-Glimmer-1.5-30B` 回転後重みで `Raw-INT6 = 29.65 dB (MSE 0.001084)` だが、`+2 bpw` 消費のため `4b → i6` 限界効率が `+3.14 dB/bpw` に留まり、`15% Dense (4.60 bpw)` 層でも同 bpw 改善幅は **`-8.6〜-10.5%` MSE（`+0.4 dB`）**（`4% Dense` 層は `-1.5%`）と費用対効果が見合わない。将来 `15〜25% Dense` 層をさらに詰める必要が出た場合のみ **`2D SRD-5b`（`5.000 bpw`, 512 B LDS, 同 `4.60 bpw` で `-31〜-35%` MSE / `+1.7〜+1.9 dB`）** を検討する。
- [ ] **`SRD-4b` `Hex16x` 1 KiB 折り畳みオプション（任意）**
  - `16 KiB` LDS 圧迫による `A` ダブルバッファ不足が実測でボトルネックになった場合のみ、`Hex16x`（1 KiB LDS + 5-bit ディザ `d_u5`）の復号カーネルを検討する。
- [ ] **`SRD-2.5b`（2.500 bpw）の転用検討（凍結中）**
  - PTQ 主力は不採用（凍結維持）。Speculative Decoding 用 Draft モデル、または Pass 2 フル STE QAT パイプライン確立後の超低ビット実験ティアとしてのみ再開を検討する。

---

## 5. `docs/old/` 廃止のための最新再計測タスク

[docs/old/](../old/) に封印中の 5 本の過去レポートは、いずれも **`signed B` 一本化・平均引き＋$\sqrt{\sigma}$ 白色化（`use_act_whitening`）・`n_band_srd_row_order="orig"`・`quality/balanced` 2 帯構成・最新 `shelf` 融合カーネル** の導入前に計測されたものである。以下を最新コードで再計測して [srd_benchmark.md](./srd_benchmark.md) へ転記すれば、`docs/old/` を安全に削除できる。

- [ ] **R1. 最新 `SRD-4b`（`signed B` 一本化）`gfx1201` マイクロベンチ＆単体精度再計測**（置換対象：`old/srd_poc_report.md`）
  - 独立 2,048 ブロック（65,536 重み, $N(0,1)$）Gaussian MSE（`raw0` / `raw2`、`sum64` 計測）および合成 4 層（`channel_outliers` / `correlated_acts` 等）の **`use_act_whitening=True` 込み** OutSQNR 対照（vs `EXL3-INT8`）。
  - `gfx1201` 融合 `iu8` WMMA GEMM（`K=5120, N=10240`, `M=1, 16, 32, 64, 128, 512`）の `signed B`（`^ 0x80808080u`）＋白色化 Epilogue 込みスループット・ISA・`SPILL=0 B`・`max_diff=0` 実測。
- [ ] **R2. 白色化あり環境での PoC 1 / PoC 2 有効性アブレーション再確認**（置換対象：`old/srd_beat_exl3_poc_results.md`）
  - `use_act_whitening=True`＋`quality/balanced` 2 帯ベースラインに対し、PoC 2（LDLQ 事前スケール探索＋対角 Hessian 重み付きエンコード）および PoC 1（ブロック連続パラメータ微調整）または軽量 QAD の上積み幅を再計測する。
  - ※却下・削除済みの PoC 3（`budget.py` 不均一ビット配分）は「全 5 指標悪化により却下」の 1 行根拠のみ [srd_benchmark.md](./srd_benchmark.md) へ残す。
- [ ] **R3. 軽量実モデル（`Qwen3.5-4B`）最新 `SRD-4b` vs `BF16` / `EXL3-INT8` 比較**（置換対象：`old/srd_qwen35_4b_compare.md`）
  - 最新 `SRD-4b`（`signed B`・白色化・`n_band_srd_row_order="orig"`）で `Qwen3.5-4B` を量子化し、同一評価セット・`sum64` で KLD / Top-1 / Top-5 / PPL / Logit NMSE を再計測する。
- [ ] **R4. 主力モデル短文＆長文（`ctx=128 / 4000 / 32K`）対 `BF16`（・`EXL3-INT8`）品質評価**（置換対象：`old/srd_qwen38_27b_bf16_exl3_compare.md`）
  - 最新 `SRD-4b`（および Pass 2 確定後のハイブリッド構成）で、主力モデル（`Muse-Glimmer-1.5-30B` / 必要に応じて `Qwen3.8-27B`）のマルチドメイン短文・長文 KLD / Top-1 / Top-5 / PPL を計測する。
- [ ] **R5. 最新 `shelf` 推論ランタイム AB/BA 速度・VRAM・bit 一致実測**（置換対象：`old/srd_shelf_qwen38_27b_results.md`）
  - `signed B`・`act_mu`/`mean_bias`・`had_n=32` 融合対応後の最新 `shelf` 上で、`tg`（`ctx=128 / 4000`）・`pp512` / `pp2048` / `pp4096` の対称 4-run AB/BA 速度・VRAM（`rank0_arena_used_bytes`）・非融合ベースラインとの bit 一致（`LOGIT_MAX_ABS_DELTA=0`）を計測する。
  - ※Iteration F 却下等の設計判断メモのうち今後も有効なものだけ [srd_benchmark.md](./srd_benchmark.md) へ要約転記する。
- [ ] **R6. `docs/old/` 削除＆リンク除去**
  - R1〜R5 の結果を [srd_benchmark.md](./srd_benchmark.md) に反映完了後、`docs/old/` を削除し、[README.md](../../README.md)・[docs/srd.md](../srd.md)・[srd_benchmark.md](./srd_benchmark.md) から `docs/old/` への参照を除去する。
