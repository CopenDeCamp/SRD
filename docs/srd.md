# SRD（Seeded Residual Dither）＆ SeededResidual-KV（SR-KV）概要

本リポジトリは、AMD RDNA4（`gfx1201` / Wave32）の `iu8` / `f16` WMMA 命令向けに設計された 2 つの共有 Seed 残差量子化ファミリーを定義・実装する。

- **重み量子化：`SRD / SRD-Trellis`（Seeded Residual Dither）** — 4D コードブック＋6-bit 無桁上がり `2-mul24` SWAR **擬似乱数ディザ**＋層化トレリス（Viterbi DP）。
- **KV キャッシュ量子化：`SeededResidual-KV`（略称 `SR-KV` / CLI `sr_kv`）** — 非 Trellis・状態遷移なしの 2D `Quad4x` 基底＋共有 Seed **学習済み 8D 残差テーブル（`Direct8D`、擬似乱数ディザ不使用）**。

---

## コアアイデア：小規模基底コードブック＋ブロック共有 Seed 残差加算

単純な小規模 VQ はコードブック容量の制約から量子化誤差が大きく、重み用の大規模トレリス探索はオンライン KV 符号化には適用できない。本ファミリーは用途に応じて残差項 $r(s)$ を切り替えることで、高速復号と高精度を両立する。

$$\hat{q} = T_p[p] + r(s)$$

1. **小規模多次元コードブック $T_p[p]$（LDS 常駐）**
   - 複数要素（重みは 4 要素 4D、KV キャッシュは 2 要素 2D）を 1 インデックス $p$ でまとめて表現し、多次元 Voronoi 成形利得と一括ロードを両立する。
2. **ブロック／トレリス共有 seed $s$ による残差項 $r(s)$**
   - **重み（`SRD-Trellis`）**：オフライン Viterbi 探索で `65,536` 状態（16〜24-bit 窓）を探索できるため、追加テーブル `0 B` の `2-mul24` SWAR **擬似乱数ディザ** $d(s)$ を用いる。
   - **KV（`SeededResidual-KV` / `SR-KV`）**：オンライン毎トークン並列 `argmin`（32〜64 候補）で即座に閉じる必要があるため、狭い候補空間でハズレ率の大きい乱数ディザを廃し、`varlock_em` で最適配置した **学習済み 8D 残差テーブル $T_d[s]$（`Direct8D`）** を LDS / `__constant__` から直接引く。
3. **無桁上がり（Zero-Carry）並列復号＆WMMA 直結**
   - バイアス調整により $T_p[p] + r(s)$ がバイト境界を跨ぐ桁上がりを一切起こさない安全域に設計され、**1〜2 命令の整数／FP16 加算だけで複数要素を同時復元**し、`iu8` / `f16` WMMA オペランドへ直結できる。
4. **用途別前処理**
   - 重み（`SRDT-v3.2`）ではデータフリー純直交バランシング（出力 `sv_row_balance` ＋ 入力 `h128_2pass`）、KV（`SR-KV v3.0`）ではチャネル平均引き（$\mu$）・死チャネル保護付き $\sqrt{\sigma}$ 白色化・正規直交 RHT-256/128 を適用する。

---

## 適用領域と詳細ドキュメント

### 1. 重み量子化（`docs/weight/`：`SRD / SRD-Trellis`, `src/srdt/`）
単一入れ子 16 KiB `Tp[4096]` ＋ `2-mul24` SWAR ディザ ＋ 非対称トレリス窓（`3b/4b` 16b-Moore, `5b` 24b-Mealy）＋ 純直交 `sv_row_balance` / `h128_2pass` による **`SRD-Trellis` v3.2（`srdt_v3`）**、低ビット帯用の **Mode A（`1.5〜2.5 bpw`）**、およびレガシー v1 ステートレス `SRD-4b` を定義。

- **コア仕様書（`SRD-Trellis` v3.2・`srdt_v3` 形式）**: [docs/weight/srd_spec.md](weight/srd_spec.md)
- **量子化手順（中立スキャン・動的配分・純直交 PTQ・クリーン QAD・DFlash2 Drafter）**: [docs/weight/srd_process.md](weight/srd_process.md)
- **計測・ベンチマーク記録**: [docs/weight/srd_benchmark.md](weight/srd_benchmark.md)
- **残作業・ロードマップ（TODO）**: [docs/weight/srd_todo.md](weight/srd_todo.md)

### 2. KV キャッシュ量子化（`docs/kv/`：`SeededResidual-KV` / `SR-KV`）
2 要素 2D `Quad4x` 基底＋共有 Seed 学習済み 8D 残差テーブル（`Direct8D`）による非対称 **K-INT8（`iu8` WMMA）／V-FP16（`f16` WMMA）** オンライン並列 KV 量子化（主力 `sr_kv:k4v3` `3.688 bpc` / `k4v4` / `k3v3`）を定義。

- **仕様書（`SeededResidual-KV` / `SR-KV` v3.0）**: [docs/kv/sr_kv_spec.md](kv/sr_kv_spec.md)
- **机上検証・`gfx1201` マイクロベンチマーク記録**: [docs/kv/sr_kv_benchmarks.md](kv/sr_kv_benchmarks.md)
- **残作業・実装前確定事項（TODO）**: [docs/kv/sr_kv_todo.md](kv/sr_kv_todo.md)

### 3. 過去レポート・アーカイブ（`docs/old/`）
- 初期 PoC 設計経緯・`shelf` 実機最適化・モデル別比較レポート：[docs/old/](old/)
