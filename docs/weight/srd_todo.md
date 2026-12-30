# SRD / SRD-Trellis 重み量子化 残作業・ロードマップ（TODO）

- **仕様書**: [srd_spec.md](./srd_spec.md)（`SRD-Trellis` v2 / `SRD` v1 コア仕様、`src/srdt/`）
- **量子化手順**: [srd_process.md](./srd_process.md)
- **計測・ベンチマーク記録**: [srd_benchmark.md](./srd_benchmark.md)

---

## 1. 最優先：`SRD-Trellis`（`src/srdt`）Stage 4 フル量子化＆E2E 検証

### 完了済みマイルストーン（Stage 1a〜Stage 3）

| Stage | 内容 | 状況・確定結果（R9700 / `gfx1201`） |
|---|---|---|
| **Stage 1a** | `srdt3b / srdt4b` SWAR Cold-L2 Decode + `32^4` Grid LUT HIP エンコーダ + 2-Step W8A8 Prefill | **完了**：`srdt4b` `23.60 dB` (`0.48 dB` 差) / Decode **`4.24× BF16`** (`513.9 GB/s`) / Prefill **`1.65× BF16`** / 量子化 **`2.24 Mw/s`**（`SRD-4b` 比 `+0.35 dB`・`4.48×` 高速）。 |
| **Stage 1b** | `srdt5b-A`（`Tp[4096]` 共有 + `8b/quad` SWAR）HIP 実装＆共有スケール確定＆実 30B 6 モジュール 3-Band 実測 | **完了**：Wave32 `32×32` `__shfl_up` `max_abs_err = 0`、Decode **`3.44× BF16`**（`107.5%` 帯域）、共有 `Tp[4096] (s=0.0320, sp=0.96)` 確定、3b 最良 `2%D+20%4b` (`26.20 dB`)・4b 最良 `1%D+20%5b` (`32.10 dB`, `val16k KLD 0.00293`) を確定。 |
| **Stage 2** | 1-Step 融合 `M < 256`（MoE / DFlash2）＋ 1-Launch 3-Band 統合カーネル（`Dense + srdt5b + srdt4b`） | **完了**：単一 `[K/32, N]` ＆ 16 KiB LDS 共有のまま全 3 経路 `max_abs_err = 0`。`M=1: 3.95×` / `M=16: 2.85×` / `M=32: 2.67×` / `M=64: 1.81×` / `M=128: 1.70×` / `M=512..4096: 1.40–1.66× BF16`（最大 **`200.8 TOPS`**）。 |
| **Stage 3** | `src/srdt/` 本番統合＋全 52 層（416 モジュール）W4A8 スキャン＆2 階層ラグランジュ動的ビット配分器実装 | **完了**：`src/srd_quark_plugin/` → `src/srdt/` 移行（**144 passed**）。全 52 層実測で `3.95 bpw` で `EXL3-INT8-4bpw` (`4.18 bpw`) を逆転（`0.965×`）、同 `4.18 bpw` で **`-26.1%`** 誤差削減を確認。 |

### Stage 4 残タスク（最優先）

- [ ] **`Muse-Glimmer-1.5-30B` フル量子化（`3.95 bpw` / `4.18 bpw` 動的配分）＆ E2E 対決**
  - マルチドメイン層化コーパス `datasets/pass2_mixed_1024/train_mixed_1024.u32` から **`262K〜524K tok`**（全 14 ソース均等・ゼロリーク、`down_proj` `K=19,968` の `13〜26×`）でキャリブレーションし、4×R9700 で **`≤ 60 分`** 内に全 416 モジュールを量子化。
  - Full-Vocab KLD（`test.jsonl` / `val_16k`）・Pass@1・Decode / Prefill tok/s を `BF16` および `EXL3-INT8-4bpw` と直接 E2E 対決する。
  - A8 活性化量子化は FWHT128 後 $\alpha^* \approx 4.3\text{–}4.5\sigma > \text{amax}\approx 3.0\sigma$ に基づき純粋 `peak / 127.0f` を維持。
- [ ] **125B MoE（TP=2, `K_shard = 320`, `had_k = 64`）E2E 検証**
  - `v2-2.6b-3band` / `v2-3.3b-3band`（および動的配分）で 2×R9700 (64 GiB) 上の MoE 推論精度・小バッチ 1-Step 融合 WMMA 速度を検証する。
- [ ] **`shelf` 推論ランタイム統合（`SRD-Trellis` 3 経路ディスパッチ）**
  - `src/srdt/kernels/srd_trellis.hip` の 3-Band GEMV / 1-Step WMMA / 2-Step Unpack を `shelf` へ統合し、AB/BA 速度・VRAM・bit 一致を検証する。

---

## 2. チェックポイント仕様・コード整備

- [ ] **チェックポイント仕様（[srd_spec.md](./srd_spec.md) §6）の `srdt_v2` 正式拡張**
  - `SRD-Trellis` の Word-Major `[K/32, N]` テンソルキー（`srdt3b / srdt4b / srdt5b-A`・3-Band オフセット・動的配分メタデータ）および `act_mu` / `mean_bias` / `use_act_whitening` フィールドを正式スキーマ化し、`src/srdt/export.py` と `shelf` ローダを同期する。

---

## 3. 完了済み・任意オプション

- [x] **`SRD-5b` 設計・実装 → `srdt5b-A`（`Tp[4096]` 共有・追加 LDS `0 B`）で解決・採用済み**
  - 単純 2D VQ（`25.05 dB`）や `Raw-INT6`（見送り）の課題を、`srdt4b` と完全同一の 16 KiB `Tp[4096]`（`s=0.0320, sp=0.96`）＋`k_t=8` バイト境界スライドで解決（`29.20 dB`, Decode `3.44× BF16`, 実 30B `1%D+20%5b` で `val16k KLD 0.00293`）。
- [x] **ステートレス `SRD-3b → i8 (W3A8)` ＋ 1-Launch 3 帯域 `iu8` 経路（[`srd3b_i8.hip`](../../src/srdt/kernels/srd3b_i8.hip)）検証完了**
  - 既存レガシー互換として維持（主力は `+0.33 dB`・`4.5×` 高速な `srdt3b` へ移行）。
- [x] **`Raw-INT6`（`6.000 bpw`）机上効率計測 → 不採用確定**
- [ ] **Mode A（`1.5〜2.5 bpw` 2D 共有結合トレリス）の `src/srdt/` 本番実装（125B MoE 等で `≤ 2.6 bpw` が必要になった時点で着手）**
- [ ] **0-LUT CPU 互換デコーダ（Padé `[2,2]` / Zero-SFU 多項式 / Mode B-Strat）の実装（CPU 推論ターゲット必要時のみ）**

---

## 4. `docs/old/` 廃止のための最新再計測タスク

[docs/old/](../old/) に封印中の 5 本の過去レポートは、いずれも `SRD-Trellis`（`src/srdt`）・`signed B`・平均引き＋$\sqrt{\sigma}$ 白色化導入前に計測されたものである。以下を最新コード（`SRD-Trellis` 基準）で再計測して [srd_benchmark.md](./srd_benchmark.md) へ転記すれば、`docs/old/` を安全に削除できる。

- [ ] **R1. 最新 `srdt` マイクロベンチ＆合成 4 層（`use_act_whitening=True` 込み）OutSQNR 対照**（置換対象：`old/srd_poc_report.md`）
- [ ] **R2. 白色化あり環境での PoC 1 / PoC 2（`ldlq_scale_grid` + 対角 Hessian 重み付きエンコード）上積み確認**（置換対象：`old/srd_beat_exl3_poc_results.md`；PoC 3 は全 5 指標悪化で却下・削除済み）
- [ ] **R3. 軽量実モデル（`Qwen3.5-4B`）最新 `srdt` vs `BF16` / `EXL3-INT8` 比較**（置換対象：`old/srd_qwen35_4b_compare.md`）
- [ ] **R4. 主力モデル短文＆長文（`ctx=128 / 4000 / 32K`）対 `BF16` / `EXL3-INT8` 品質評価**（置換対象：`old/srd_qwen38_27b_bf16_exl3_compare.md` — Stage 4 の 30B フル量子化と統合実施可）
- [ ] **R5. 最新 `shelf` 推論ランタイム AB/BA 速度・VRAM・bit 一致実測**（置換対象：`old/srd_shelf_qwen38_27b_results.md`）
- [ ] **R6. `docs/old/` 削除＆リンク除去**（R1〜R5 完了後、[README.md](../../README.md)・[docs/srd.md](../srd.md)・[srd_benchmark.md](./srd_benchmark.md) から参照除去）
