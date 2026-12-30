# SRD 重み量子化 残作業・ロードマップ（TODO）

- **関連仕様書**: [srd_spec.md](./srd_spec.md)（SRD 4-bit コア仕様） / [srd_w4a4_spec.md](./srd_w4a4_spec.md)（W4A4 ハイブリッド拡張仕様 v2.4）
- **量子化手順**: [srd_process.md](./srd_process.md)
- **計測・ベンチマーク記録**: [srd_benchmark.md](./srd_benchmark.md)

---

## 1. 最優先：A8 軸（`SRD-4b` W4A8 / `SRD-3b → i8` W3A8）への一本化と本番モデル構築

> **Pass 2 W4A4 分岐ゲート判定（2026-12-30 確定）：`PIVOT`（R9700 での W4A4 凍結）**
>
> 50.2% `per-ch` 80-step STE（`-14.7% / -21.3%`）および 40.1% `W=K128, A=K128` RMS+`amax` ガード 36-step STE（`test 0.074〜0.078 / 90.5〜91.1%`、`val16k 0.0487 / 92.19%`）はいずれも分岐ゲート「`-45%` 未満で頭打ち（`< 93.0%`）」に該当。W4A4 の精度確保には最低 `K=32` 毎のマイクロスケールが必要だが、R9700（`gfx1201`）には `WMMA+Scale` 命令がなくスループットが崩壊するため、`gfx1201` での W4A4 路線を凍結し **A8 軸（W4A8 / W3A8）** へ一本化した（詳細：[srd_benchmark.md](./srd_benchmark.md) §4.4 / [srd_w4a4_spec.md](./srd_w4a4_spec.md)）。

- [x] **Pass 2 W4A4 先行検証・粒度スイープ・分岐判定の完了（`PIVOT` 確定）**
- [ ] **`Muse-Glimmer-1.5-30B` 全層 W4A8（`SRD-4b`）本番量子化＆品質検証**
  - `use_act_whitening=True`＋`scale_refit=True`＋PoC 2（`ldlq_scale_grid` サンプル 32 行探索＋対角 Hessian 重み付きエンコード、推論コスト増 0・PTQ 追加時間 +10% 程度）で全 416 Linear を高精度 `SRD-4b` 化し、既キャッシュの `eval_teachers.pt`（`test.jsonl` / `val_16k`）で BF16 対照評価を実施する。
  - A8 活性化量子化は FWHT128 後 $\alpha^* \approx 4.3\text{–}4.5\sigma > \text{amax}\approx 3.0\sigma$ に基づき、RMS クリップなしの純粋 `peak / 127.0f` を維持する。
- [ ] **`SRD-3b → i8`（W3A8・1-Launch 3 帯域）実モデル適用検証（任意・Decode 帯域圧縮軸）**
  - 実装済みの [`srd3b_i8.hip`](../../src/srd_quark_plugin/kernels/srd3b_i8.hip) を低感度 MLP 層へ適用し、A8 統一のまま平均 bpw `~3.4〜3.7` で `Top-1 ≥ 94.5%` が維持できるか検証する。

---

## 2. *(凍結・アーカイブ)* W4A4 (`iu4`) 本番仕上げ・カーネル統合

> R9700（`gfx1201`）では `WMMA+Scale` 不在のため凍結。将来ハードウェア（CDNA 4 / RDNA 5 等のネイティブ `WMMA+Scale` 対応機で `K=32` / `K=16` スケールがゼロ・オーバーヘッド実行可能な環境）に移行した際にのみ再開する。

- [ ] *(凍結)* `Raw-INT4` 専用 `iu4` WMMA カーネル実装＆`shelf` W4A4 統合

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
