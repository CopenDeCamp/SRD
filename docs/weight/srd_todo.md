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

- [ ] **Decode 特化 `SRD-3b (W3A8)` 経路の整備（任意）**
  - Decode 帯域圧縮（`3.30〜3.40 bpw`, 帯域 `+22%`）が必要な場合、`A4` を併用せず **`A8`（`iu8` WMMA・6-bit ディザ `i8` 復元）** で `SRD-3b` を運用する経路を実装・評価する。
- [ ] **`SRD-4b` `Hex16x` 1 KiB 折り畳みオプション（任意）**
  - `16 KiB` LDS 圧迫による `A` ダブルバッファ不足が実測でボトルネックになった場合のみ、`Hex16x`（1 KiB LDS + 5-bit ディザ `d_u5`）の復号カーネルを検討する。
- [ ] **`SRD-2.5b`（2.500 bpw）の転用検討（凍結中）**
  - PTQ 主力は不採用（凍結維持）。Speculative Decoding 用 Draft モデル、または Pass 2 フル STE QAT パイプライン確立後の超低ビット実験ティアとしてのみ再開を検討する。
