# SRD（Seeded Residual Dither）概要

**SRD（Seeded Residual Dither）** は、AMD RDNA4（`gfx1201` / Wave32）の WMMA 命令向けに設計された、**非 Trellis・状態遷移なし** の低ビットベクトル量子化（VQ）方式である。

---

## コアアイデア：Seeded Residual Dither VQ

従来の格子量子化（Trellis / Viterbi 系）は逐次状態遷移と高コストな復号命令を必要とし、単純な小規模 VQ はコードブック容量の制約から量子化誤差が大きい。SRD はこのトレードオフを **「小規模コードブック＋ブロック共有 seed による残差ディザ加算」** で解消する。

$$\hat{q} = T_p[p] + d(s)$$

1. **小規模多次元コードブック $T_p[p]$（LDS 常駐）**
   - 複数要素（重みは 4 要素 4D、KV キャッシュは 2 要素 2D）を 1 インデックス $p$ でまとめて表現し、多次元 Voronoi 成形利得と一括 DWORD ロードを両立する。
2. **ブロック共有 seed $s$ による残差ディザ $d(s)$**
   - ブロック内の複数要素が共有するシード $s$ から、要素ごとの残差オフセット $d(s)$（SWAR 乗算ハッシュまたは学習済み 8D テーブル）を生成して加算することで、実効的な表現空間を大幅に拡張する。
3. **無桁上がり（Zero-Carry）並列復号＆WMMA 直結**
   - バイアス調整により $T_p[p] + d(s)$ がバイト／ニブル境界を跨ぐ桁上がりを一切起こさない安全域に設計され、**状態遷移ゼロ・1〜2 命令の整数／FP16 加算だけで複数要素を同時復元**し、`iu8` / `iu4` / `f16` WMMA オペランドへ直結できる。
4. **共通前処理による分布均一化**
   - チャネル平均引き（$\mu$）・死んだチャネル保護付き $\sqrt{\sigma}$ 白色化・正規直交ブロック Hadamard 回転（RHT / FWHT）を組み合わせ、外れ値・非均一分散を持つ実 LLM の重みおよび KV 活性化を等方ガウス分布へ近づけてから VQ を適用する。

---

## 適用領域と詳細ドキュメント

### 1. 重み量子化（`docs/weight/`）
4 要素 4D VQ（`Tp[4096]` = 16 KiB LDS）＋ 6-bit SWAR ディザによる **`SRD-4b`（厳密 `4.000 payload bpw` / `signed B` `iu8` WMMA）**、および中盤〜後半 MLP を `iu4` WMMA 2× 加速する **ハイブリッド W4A4 / W8A8（`Raw-INT4` / `SRD-3b` + `SRD-4b`）** を定義。

- **コア仕様書（SRD-4b・共通前処理・`srd_v1` 形式）**: [docs/weight/srd_spec.md](weight/srd_spec.md)
- **W4A4 ハイブリッド拡張仕様（`Raw-INT4` / `SRD-3b`・Epilogue 契約）**: [docs/weight/srd_w4a4_spec.md](weight/srd_w4a4_spec.md)
- **量子化手順（2-Pass 構築・N-banding・Plan A・STE）**: [docs/weight/srd_process.md](weight/srd_process.md)
- **計測・ベンチマーク記録**: [docs/weight/srd_benchmark.md](weight/srd_benchmark.md)
- **残作業・ロードマップ（TODO）**: [docs/weight/srd_todo.md](weight/srd_todo.md)

### 2. KV キャッシュ量子化（`docs/kv/`：`SRD-KV`）
2 要素 2D `Quad4x` 基底＋学習済み 8D 残差テーブル（`Direct8D`）による非対称 **K-INT8（`iu8` WMMA）／V-FP16（`f16` WMMA）** オンライン並列 KV 量子化（主力 `k4v3` `3.688 bpc` / `k4v4` / `k3v3`）を定義。

- **仕様書（`SRD-KV` v3.0）**: [docs/kv/srd_kv_spec.md](kv/srd_kv_spec.md)
- **机上検証・`gfx1201` マイクロベンチマーク記録**: [docs/kv/srd_kv_benchmarks.md](kv/srd_kv_benchmarks.md)
- **残作業・実装前確定事項（TODO）**: [docs/kv/srd_kv_todo.md](kv/srd_kv_todo.md)

### 3. 実装ガイド・詳細レポート（`docs/miscs/`）
- 推論ランタイム実装ガイド：[docs/miscs/srd_impl_guide.md](miscs/srd_impl_guide.md)
- PoC 設計経緯・`shelf` 実機最適化・モデル別比較レポート：[docs/miscs/](miscs/)
