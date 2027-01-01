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
| **Stage 4 (v3.2)** | **`h128_2pass` 純直交 A8（`o_proj/down_proj`）＋`Muse-Glimmer-1.5-30B` 本番 `4.1749 bpw` 焼き上げ＋クリーン 512K QAD＋`srdt_v3` エクスポート＋`shelf` (`feat/srd_quant`) 統合＆実機検証** | **完了・完全勝利確定**：未接触 `ood_final` **4/4 ドメイン完勝**（`KLD 0.01946` vs EXL3-INT8 `0.02017` / EXL3-W4A16 `0.01970`）、`ood_select_v2` **`0.01045`** vs `0.01092` / `0.01084`。`shelf` `test_srd_codec` / `test_srd_linear` 全通過、`tg 28.30` / `pp512 1,685` / `pp2048 2,353 tok/s`（`LOGITS argmax=24` 一致）。 |

---

## 2. 次フェーズ残タスク（推論速度の EXL3 超え＆横展開）

### 2.1 `shelf`（`feat/srd_quant`）`srdt_v3` 推論速度の EXL3 超え最適化
現在 `SRDT-v3.2` は精度で `EXL3-W4A16` すら上回ったが、R9700 E2E 速度は `EXL3-INT8`（専用 `mcu_decode.hip` メガカーネル＋L2 常駐 `gemmd`＋`Int8W32 lm_head`）に対し `tg 28.30 vs 33.72 tok/s`・`pp512 1,685 vs 2,568 tok/s` の伸びしろがある：

- [ ] **`srdt_v3` L2 常駐 Producer-Consumer `gemmd` Prefill（`srdt_v3_prefill_gemmd_kernel`）**
  - 現行 `Super64` の `wshuf` HBM 書き戻し＋再読込（30B で計 ~50 GB 余分な HBM トラフィック）を廃止し、`srd_prefill_gemmd_kernel` 同様の L2 キャッシュ内 128 行タイル展開へ移行して `pp512 >= 2,600 tok/s` / `pp2048 >= 3,000 tok/s` を狙う。
- [ ] **`srdt_v3` 向け `muse_glimmer` Fused Norm+QKV / GateUp（`direct_forward.hip` / `mcu_decode.hip`）**
  - 同一 `su` を共有する `q/k/v/gate`（4 射影）と `mlp.gate/up`（2 射影）の入力量子化を 1 回へ集約＋RMSNorm 融合し、1 層あたりカーネル起動数を大幅削減する。
- [ ] **任意：`lm_head` の `Int8W32` 量子化オプション**
  - `shelf` ロード時（`--quantize-lm-head-int8-w32`）での適用により `-1.3 GB` VRAM ＆ `-2.1 ms/tok` Decode 短縮を確認し、KLD 劣化ゼロの範囲で有効化する。

### 2.2 他モデル展開・低ビット帯・フォーマット整備
- [ ] **125B MoE（`TP=2`, `K_shard = 320`, `had_k = 64`）E2E 検証**
  - `.agents/skills/srdt-bit-allocation` の v3.2 手順を用い、`v2-2.6b-3band` / `v2-3.3b-3band`（および `TP=2` シャード閉包 `h128_2pass`）で 2×R9700 (64 GiB) 上の MoE 推論精度・速度を検証する。
- [ ] **Mode A（`1.5〜2.5 bpw` 2D 共有結合トレリス）の `src/srdt/` 本番実装**（`≤ 2.6 bpw` 需要発生時）
- [ ] **0-LUT CPU 互換デコーダ**（CPU 推論ターゲット必要時のみ）

---

## 3. `docs/old/` 整理（任意）

- [ ] [docs/old/](../old/) 配下の過去 5 レポート（v1 ステートレス SRD 時代）を整理・削除し、関連リンクを除去する。
