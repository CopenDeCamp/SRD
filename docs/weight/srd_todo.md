# SRD / SRD-Trellis 重み量子化 残作業・ロードマップ（TODO）

- **仕様書**: [srd_spec.md](./srd_spec.md)（`SRD-Trellis` v3.2 / `srdt_v3`、`src/srdt/`）
- **量子化手順**: [srd_process.md](./srd_process.md)
- **計測・ベンチマーク記録**: [srd_benchmark.md](./srd_benchmark.md)

---

## 1. 完了済みマイルストーン（Stage 1a〜Stage 4・v3.2 本番勝利確定）

| Stage | 内容 | 状況・確定結果（R9700 / `gfx1201`） |
|---|---|---|
| **Stage 1a–2** | `srdt3b/4b/5b` SWAR + 1-Launch 3-Band（GEMV / 1-Step WMMA / Dual-LDS / 2-Step Unpack） | **完了**：全 3 経路 `max_abs_err = 0`、`M=1: 3.95×` / `M=16..128: 1.70–2.85×` / `M=2048: 1.66× BF16`（最大 `200.8 TOPS`）。 |
| **Stage 3** | `src/srdt/` 本番統合＋全 52 層スキャン＋2 階層ラグランジュ動的ビット配分器＋v3.1 コーデック（`2-mul24`・単一入れ子 `Tp[4096]`・`5b` 24b-Mealy `29.47 dB`・Unsigned B・`sv_row_balance`） | **完了**：`tests/test_srdt_trellis.py` `13 passed`、`5b` `29.47 dB`（EXL3-INT8 5b 比 `+0.38 dB`）。 |
| **Stage 4 (v3.2)** | **`h128_2pass` 純直交 A8（`o_proj/down_proj`）＋`Muse-Glimmer-1.5-30B` 本番 `4.1749 bpw` 焼き上げ＋クリーン 512K QAD＋`srdt_v3` エクスポート＋`shelf` (`feat/srd_quant`) 統合＆推論高速化** | **完了・精度＆速度＆VRAM 全面勝利確定**：未接触 `ood_final` **4/4 ドメイン完勝**（`KLD 0.01946` vs EXL3-INT8 `0.02017` / EXL3-W4A16 `0.01970`）、`ood_select_v2` **`0.01045`** vs `0.01092` / `0.01084`。R9700 AB/BA 実測でも **`tg 35.24 tok/s`**（vs EXL3 `33.72`, **`+4.5%`**）・**`pp512 2,563.8 tok/s`**（初版比 `+52.2%`, EXL3 同等）・**`pp2048 3,003.8 tok/s`**（vs EXL3 `2,924.4`, **`+2.7%`**）・**Arena `17.60 GB`**（vs EXL3 `17.89 GB`, `-293 MB`）。 |

---

## 2. 次フェーズ残タスク（横展開・低ビット帯）

### 2.1 `shelf`（`feat/srd_quant`）`srdt_v3` 推論速度の EXL3 超え最適化（完了）
5 項目のシリコン最適化により、`SRDT-v3.2` は精度だけでなく Decode・長文 Prefill・Arena VRAM でも `EXL3-INT8`（永続 `mcu_decode` メガカーネル）を上回った：

- [x] **`srdt_v3` L2/L3 常駐 Producer-Consumer `gemmd` / `splitk` Prefill ＋ レジスタ内 `H32` 融合 ＋ `row_perm` 後段吸収**
  - `Super64` の ~50 GB HBM 往復と `tmp_accum` / `srd_output_unrot_perm_kernel` を全廃し、後段 Norm / SwiGLU LDS で `row_perm` を吸収。`pp512: 1,684.7 → 2,563.8 tok/s` (`+52.2%`)、**`pp2048: 2,353.0 → 3,003.8 tok/s` (`+27.7%`, EXL3 超え)**、実行 WS `-179〜-189 MB`。
- [x] **バンク競合ゼロ（`pad128`, `kBlockStride=130`）・32-Wave・Pass-2 VGPR 直保持 `srd_input_rotate_quant_2pass_kernel`**
  - `B=32/156` の 32-way / 16-way LDS バンク競合と 2 回目の LDS 往復を解消し、CU Wave 占有率を 25% → 100% へ引き上げ。
- [x] **`muse_glimmer` Sandwich `PostNorm + ResAdd + PreNorm + SharedRotateQuant`（`K <= 8192`）＋ Grouped `srdt_v3_decode_m1_kcoop_multi_kernel`（`M <= 4`）**
  - 1 層 12 起動だった Norm/ResAdd/1-pass Quant を 2 起動へ統合し、`q/k/v/gate`（272 CTA）および `mlp.gate/up`（1,248 CTA）を単一 Multi-GEMV へ束ねて KV 小行列尾波を解消（BF16 `lm_head` のまま `tg: 28.30 → 33.06 tok/s`, `+16.8%`）。
- [x] **量子化 `Muse-Glimmer` チェックポイント向け `lm_head` 自動 `Int8W32` 圧縮（`store.is_quantized()`）**
  - GSM8K `KL = 7.11e-6` (`Top-1 100%`)・HumanEval `KL = 1.23e-5` (`Top-1 100%`)・Greedy 64 tok 完全一致を確認のうえ有効化。**`tg: 35.24 tok/s`**（EXL3 `33.72` 比 `+4.5%`）、Arena VRAM **`17.60 GB`**（`-1.26 GB`）。
- [x] **DFlash2 Block Drafter `SRDT-v3.2` 対応（`4.7418 bpw`）＋ `M <= 32` K 協調融合 WMMA（`srdt_v3_wmma_kcoop` / `wmma_kcoop_multi`）**
  - Target `M=16` Verify GPU 時間を `72.15 → 40.45 ms/rnd`（`-43.9%`、永続 MK なしで EXL3 `verify_megakernel` 超え）へ短縮。`Muse-Glimmer-1.5-30B-assistant-SRDT-v3.2-4.74bpw`（`1.673 GiB`, Draft VRAM `5.16 → 1.67 GiB`）は BF16 Drafter に対し **受理劣化 `0.00%`（1,024 tok 全 ID SHA-256 完全一致）** のまま Draft 時間を `-43.0%` 短縮し、単一 R9700 で **`80.99 tok/s`**（非投機 AR 比 **`2.30×`**）を達成。

### 2.2 他モデル展開・低ビット帯・フォーマット整備
- [ ] **125B MoE（`TP=2`, `K_shard = 320`, `had_k = 64`）E2E 検証**
  - `.agents/skills/srdt-bit-allocation` の v3.2 手順を用い、`v2-2.6b-3band` / `v2-3.3b-3band`（および `TP=2` シャード閉包 `h128_2pass`）で 2×R9700 (64 GiB) 上の MoE 推論精度・速度を検証する。
- [ ] **Mode A（`1.5〜2.5 bpw` 2D 共有結合トレリス）の `src/srdt/` 本番実装**（`≤ 2.6 bpw` 需要発生時）
- [ ] **0-LUT CPU 互換デコーダ**（CPU 推論ターゲット必要時のみ）

---

## 3. `docs/old/` 整理（任意）

- [ ] [docs/old/](../old/) 配下の過去 5 レポート（v1 ステートレス SRD 時代）を整理・削除し、関連リンクを除去する。
