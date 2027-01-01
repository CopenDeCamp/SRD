# SeededResidual-KV（SR-KV）残作業・実装前確定事項（TODO）

- **関連仕様書**: [sr_kv_spec.md](./sr_kv_spec.md)（SeededResidual-KV キャッシュ量子化仕様書 v3.0）
- **机上計測記録**: [sr_kv_benchmarks.md](./sr_kv_benchmarks.md)（机上検証・`gfx1201` マイクロベンチマーク記録）

---

## 1. 実装前確定事項（Open Spec Items）

仕様書（[sr_kv_spec.md](./sr_kv_spec.md)）と実装コードの 100% 同期のため、実装着手前に以下 5 項目を確定する。

- [ ] **`Quad4x` LUT 格子ドメインと `tau=2` の厳密定義**（仕様 §2.3・§5.2）
  - 均一 $G \times G$ LUT の座標上限 $R_{\mathrm{lut}}$・クリップ規則を明文化する。
  - LDS に `s_j2` を持たない（`s_j1 + s_tb` のみ：`1,088 B / 2,560 B`）構成で `4b: tau=2` 候補を生成する具体手順（近傍セル参照か、勝者 seed 上の 2 候補再評価か）を確定する。
- [ ] **`s_sigma`（`salt = 11 / 29`）の決定論的 PRNG 規約**（仕様 §4.1）
  - 層・ヘッドごとのシード導出式およびビット生成アルゴリズムを確定し、既存 `srd_quark_plugin.rotation.make_sign_vector` と統一するかを決める。
- [ ] **$P V$ `[16_T × 16_D]` タイル転置の実装方式選定**（仕様 §6.2）
  - パディング付き LDS ステージング転置（`+576 B〜1,152 B`）vs Wave32 レジスタ転置（`v_permlane16_swap_b32` / `ds_bpermute_b32`）を比較し、採用方式と LDS/VGPR 上限を確定する。
- [ ] **RoPE 層の長文脈 $\mu_K / d_K$ ポリシー確定**（仕様 §4.1）
  - 中周波 RoPE ペアの超長文脈（64K〜128K）位相ドリフト対策として、「長文脈キャリブレーション前提で全チャネル適用」「2D RoPE ペア間で $\sigma_{2i}=\sigma_{2i+1}$ 対称化」「NoPE／低周波チャネル限定」のいずれを既定とするか実モデル検証で決定する。
- [ ] **4-bit V-FP16 `ov424` の `sd` 設定確認**（計測 §2.3）
  - 机上 Attention E2E で `k4v4 ov424`（`34.89 dB`）が `indep5`（`34.93 dB`）を `0.04 dB` 下回った要因（`sd = 0.34` vs `0.28` か評価標本分散か）を確認し、必要なら 4-bit V `ov424` の `sd` を確定する。

---

## 2. 再現スクリプト・ベンチマーク再計測タスク

[sr_kv_benchmarks.md](./sr_kv_benchmarks.md) の監査で検出された計測上の制約・未収録事項を解消する。

- [ ] **`varlock_em` コードブック生成＆机上基準値再現スクリプトの収録**
  - `alpha` / `sd` / `seed = 1103` から仕様 §2.3 の確定テーブル（K-INT8 / V-FP16）を生成し、`sum64` ベースで等方・`7σ` スパイク・非均一 4 分布・死チャネル発火・Attention E2E・ゼロキャリー網羅検証（`exhaustive_diff = 0`）を再現するスクリプトと生 JSON をリポジトリへ追加する。
- [ ] **転置込み $P V$（`f16` WMMA, $T$ 軸縮約）カーネルの実機再計測（最優先）**
  - 既存の $P V$ マイクロベンチマーク値（`36.0〜45.4 TFLOPS`, `DS=10`, `VALU=37`）には `[16_T × 16_D]` タイル転置が含まれていないため、転置ステップ込みの正式 $P V$ カーネル（オンライン Softmax ブロック局所スケーリング $s_{V,\mathrm{blk}}$ 込み）で `gfx1201` の実スループット・VGPR・LDS・Spill (`0 B`) を再計測し、[sr_kv_benchmarks.md](./sr_kv_benchmarks.md) を更新する。
- [ ] **`M=1` Decode（GDDR6 帯域律速）条件の実機ベンチマーク追加**
  - 既存の `M=64, 32K tok` 計測は `gfx1201` 64 MB Infinity Cache（L3）常駐の計算律速条件であるため、多層・多ヘッド（総 KV > 128 MB）・`M=1`（GQA 4〜8）の帯域律速条件で `k4v3` / `k4v4` / `k3v3` vs `rotg4:k4v4` の実レイテンシを計測する。
- [ ] **Encode＋RHT 前処理込み E2E 計測（Prefill & `M=1` Decode）**
  - 単体 Encode ではなく、平均引き・$\sqrt{\sigma}$ 白色化・RHT・`s_vec` 算出・`seed_hi2` 更新まで含めた実 Prefill / Decode レイテンシを計測する。

---

## 3. 実装・テスト・受け入れゲート検証タスク

- [ ] **CPU 参照実装＆ゼロキャリー網羅単体テスト**
  - `sum64` / `sum64_rows` 準拠の CPU 参照 Encode/Decode を実装し、全 6 構成のゼロキャリー網羅検証（`exhaustive_diff = 0`）および `amax == 0` ゼロ入力規約の単体テストを追加する。
- [ ] **`gfx1201` HIP カーネル実装（Encode / $Q K^\top$ `iu8` WMMA / $P V$ `f16` WMMA 転置込み）**
  - CPU 参照デコーダとの一致検証：$Q K^\top$ で **`max_abs_diff = 0`**、転置込み $P V$（$T$ 軸縮約）で **`max_abs_diff ≤ 1e-4`**。
  - 全カーネルで **`Spill = 0 B`**、$Q K^\top$ `LDS ≤ 1 KiB`・`VGPR ≤ 40`、Encode 対 v2.1 SWAR `≥ 0.98×` を満たすこと。
- [ ] **前処理・`Sink-16` 連携・ゼロ統計フォールバック検証**
  - $\mu = 0, d = 1$ 時の純粋 RHT 透過フォールバックを確認する。
  - `Sink-16` と圧縮ページの双方に同一の $(\mu, u, \mathrm{RHT})$ を適用し、$q^\top \mu_K$ 省略による Attention 出力誤差が FP16 丸め誤差の範囲内であることをテストで確認する。
- [ ] **実モデル品質検証（Muse-Glimmer-1.5-30B / Qwen3.5 等）**
  - RoPE / NoPE 層ごとに実モデルの K/V 統計を取得して `sr_kv:k4v3`（主力）・`k4v4`・`k3v3` を評価し、`k4v3` が `rotg4:k4v4`（`KL ≤ 0.05`, `Top-1 ≥ 95%`）を `-13.2%` 省 VRAM のまま上回ることを確認する。
  - 長文脈評価（8K / 32K / 128K RULER）および投機デコード（`verify_pages`）での回帰がないことを確認する。
