# Qwen3.8-27B SRD 推論ランタイム最適化・実測レポート（shelf / R9700 vs EXL3-INT8）

本ドキュメントは、SRD 形式で量子化した `Qwen3.8-27B-SRD` を推論ランタイム `shelf`（AMD RDNA4 / gfx1201 向け）上で高速化した際の最適化設計、アブレーション結果（採否判定を含む）、および対照モデル `Qwen3.8-27B-EXL3-INT8` との速度・VRAM・出力品質の AB/BA 実測結果を記録する。

---

## 1. 結論（サマリー）

- **全 3 速度指標で `Qwen3.8-27B-EXL3-INT8` を逆転・上回った**（AMD Radeon AI PRO R9700 単独・GPU 3・`--kv-cache-dtype bf16`・4-run AB/BA 計測、`shelf` コミット `0f0fe79b`）：
  - **`tg`（decode, ctx=128, 64 tok）**: p50 **`35.38 tok/s`** (`28.269 ms/tok`) vs EXL3-INT8 `34.19 tok/s` (`29.250 ms/tok`) → **`+3.5%`（`-0.98 ms/tok`）**。mean も **`34.79 tok/s`** vs `33.63 tok/s` → **`+3.4%`（`-0.99 ms/tok`）**。
  - **`pp512`（prefill 512 tok）**: median **`2,538.5 tok/s`** (`201.70 ms`) vs EXL3-INT8 `2,476.6 tok/s` (`206.74 ms`) → **`+2.5%`（`-5.04 ms`）**。
  - **`pp2048`（prefill 2048 tok）**: median **`2,806.2 tok/s`** (`729.80 ms`) vs EXL3-INT8 `2,698.8 tok/s` (`758.87 ms`) → **`+4.0%`（`-29.06 ms`）**。
- **出力は非融合 SRD ベースラインと完全 bit 一致**：
  - `ctx=128, pos=256` および `ctx=512, pos=256` の teacher-forced 評価で、すべての融合を無効化した SRD と **`PPL_DELTA=0%`、`NLL_DELTA_MEAN=0`、`KL_MEAN=0`、`TOP1=1.0`、`TOP5=1.0`、`LOGIT_MAX_ABS_DELTA=0`** を確認。
- **量子化品質でも EXL3-INT8 を大きく上回る**：
  - 同一トークン列（BetterBench, `positions=256`）に対する PPL は `ctx=128` で **`18.825`** vs `22.670`（**`-16.96%`**）、`ctx=512` で **`13.550`** vs `21.703`（**`-37.56%`**）。
- **VRAM 使用量はベースラインから増加なし**：
  - `tg` 時の `rank0_arena_used_bytes` は `14,210,619,392 B`（`13.23 GiB`）で最適化前後で完全に同一（EXL3-INT8 は `14,177,439,232 B` = `13.20 GiB`）。
- **採否判断**：
  - `shelf` 側のランタイム最適化 6 件（Iteration A / B / B2 / C / D / E）を採用。
  - Iteration F（`out_proj` / `o_proj` の 64-CTA / 32-wave 分割）は AB/BA 実測で `-0.16 ms/tok` の退行を確認し、却下・リバートした。

---

## 2. 計測環境・対象モデル・`shelf` コミット履歴

### 2.1 ハードウェア・実行条件

| 項目 | 条件 |
|---|---|
| GPU | AMD Radeon AI PRO R9700（RDNA4 / `gfx1201`, 64 CU, GDDR6 640 GB/s） |
| 割り当て | 物理 GPU 3 単独（`ROCR_VISIBLE_DEVICES=3`, `--tensor-parallel 1 --expert-parallel 1`） |
| 排他制御・事前確認 | `flock /tmp/r9700.lock` で直列実行し、各計測前に GPU 3 空き状態（VRAM 使用量 `< 200 MB`）を確認 |
| KV キャッシュ | `--kv-cache-dtype bf16`, `--page-tokens 16` |
| 比較順序 | 温度・クロック変動の影響を相殺するため、全主要計測を対称 AB/BA 順（例：`EXL3 → SRD → SRD → EXL3`）で実施 |

### 2.2 比較対象モデル

| 項目 | `Qwen3.8-27B-SRD` | `Qwen3.8-27B-EXL3-INT8` |
|---|---|---|
| チェックポイント | `models/kusuriya-labs/Qwen3.8-27B-SRD` | HF snapshot `366cadfbb78e90b579b32302a345e474d9c0e32f` |
| アーキテクチャ | 64 層ハイブリッド（GDN `linear_attn` 48 層 + Full `self_attn` 16 層） | 同左 |
| 量子化対象層 | Trunk 400 Linear 層（計 `24,326,963,200` パラメータ） | Trunk 400 Linear 層 |
| 平均ビット幅 | 加重平均 **`4.0952 bpw`**（層別 `4.0881〜4.1469 bpw`、Dense INT8 行比率 `2.20%`） | EXL3-INT8 (`mul24`) 4.x bpw（`self_attn` 保護含む） |
| 量子化設定 | SRD (`dmode=0`, `had_k=128`, `had_n=16`, `scale_mode=per_channel`, N-banding + LDLQ + local sensitivity) | EXL3-INT8 (`mul24`) |
| 非量子化・周辺層 | `embed_tokens` / `lm_head` (`[248320, 5120]`) / `in_proj_a` / `in_proj_b` はチェックポイント上 BF16。`shelf` ロード時は `embed_tokens` を pinned host memory、`lm_head` を既定の `INT8 W32`（`--lm-head-int8 1`）で保持 | `embed_tokens` + 6-bpw EXL3 `lm_head` + `head_screen` |

### 2.3 `shelf` リポジトリ（`srd` ブランチ）の進捗

| コミット | 概要 | `tg` p50 | `pp512` median | `pp2048` median |
|---|---|---:|---:|---:|
| `86ed15b4` | Qwen3.8-27B 向け SRD 量子化ローダ・RDNA4 HIP カーネル初期実装 | — | — | — |
| `b407bb8c` | decode / prefill カーネルと producer 融合（前段ベースライン） | `33.86 tok/s` (`29.53 ms`) | `2,467.0 tok/s` (`207.54 ms`) | `2,773.3 tok/s` (`738.46 ms`) |
| **`0f0fe79b`** | **本レポート対象：Iteration A / B / B2 / C / D / E 実装** | **`35.38 tok/s`** (`28.27 ms`) | **`2,538.5 tok/s`** (`201.70 ms`) | **`2,806.2 tok/s`** (`729.80 ms`) |

---

## 3. 実装したランタイム最適化と採否判定

### 3.1 採否一覧

| Iteration | 判定 | 対象フェーズ | 制御環境変数（無効化スイッチ） | 内容と効果 |
|---|---|---|---|---|
| **A** | **採用** | Decode (`M=1`) | `SHELF_DISABLE_SRD_NORM_M1=1` | `RESIDUAL_ADD + RMS_NORM + LINEAR_SRD` を `srd_fused_decode_m1_kernel`（`IN_MODE == 4`）へ単一融合。`rmsnorm_device.h` と同一の 8-wave 簡約順を維持し完全 bit 一致。 |
| **B** | **採用** | Prefill (`M >= 64`) | `SHELF_DISABLE_SRD_NORM_PF=1` | `RESIDUAL_ADD(b_row_perm) + RMS_NORM + multi-plane 回転量子化`（`srd_norm_rotate_quant_multi_kernel<256, 6>`）を融合し、`out_proj` / `o_proj` の `row_perm` を MLP 側へ、`gate+up` の `row_perm` を `SwiGLU+down` 側へ遅延吸収。`pp512` で `-7.23 ms`（`+3.58%`）。 |
| **B2** | **採用** | Prefill (`M >= 64`) | `SHELF_DISABLE_SRD_B2=1` | MLP `down_proj` の `row_perm` を次層の `RESIDUAL_ADD + input_norm + 入力射影` へ 1-hop 連鎖遅延（`execute_srd_norm_prefill_multi`, `allow_down_tail`）。63 層 × `N=5120` の Row-LDS permute を削除。 |
| **C** | **採用** | Prefill (`M >= 64`) | `SHELF_DISABLE_SRD_C=1` | GDN `in_proj_z`（`N=6144`）の `row_perm` を `out_proj` の `GdnNormGate` S1（`srd_input_rotate_quant_gdn_perm_kernel<512, 3>`）へ遅延吸収（`HostExecutionContext::srd_deferred_z_slot/perm`）。48 層 × `N=6144` の Row-LDS permute を削除。 |
| **D** | **採用** | Decode (`M=1`) | `SHELF_DISABLE_SRD_M1_MULTI=1` | 同一正規化入力を共有する複数射影（`gate+up`, `q+k+v`, GDN 入力射影群）を 1 カーネルで並列処理する `srd_fused_decode_m1_multi_kernel<DMODE, COUNT>`（`COUNT=2, 3`）。144 launch/tok を削減し **`-1.11 ms/tok`** の最大改善を獲得。 |
| **E** | **採用** | Decode (`M=1`) | `SHELF_DISABLE_SRD_M1_RES_EPI=1` | `out_proj`（`GdnNormGate`）・`o_proj`（`AttnGate`）・`down_proj`（`SWIGLU`）のエピローグに `RESIDUAL_ADD` を直接融合（`SrdLinearParams::residual_add_input`, `try_prepare_srd_m1_residual_epilogue`）。128 `RESIDUAL_ADD` launch/tok を削減し **`-0.17 ms/tok`** を上乗せ。 |
| **F** | **却下・リバート** | Decode (`M=1`) | （コード削除済み） | `out_proj` / `o_proj`（`[5120, 6144]`）の 64-CTA / 32-wave 分割（`use_bal64`）。単体テスト（58/58 PASS・bit 一致）通過後、AB/BA 実測で `-0.16 ms/tok` の退行が確定しリバート。 |

### 3.2 主要設計ポイント

1. **Iteration D のレジスタ・LDS 占有率維持（`24.6 KB LDS / 2 CTAs/CU`）**
   - `RMS_NORM` の 8-wave 厳密簡約後、正規化済み入力を `uint2 norm_bf16[6]` として VGPR に保持することで LDS 消費を `24.6 KB` に抑え、R9700 の 2 CTAs/CU 占有率を維持した。
   - `tile_shift` により `gate+up` や `q+k+v` の末尾ウェーブ負荷を均等化し、後続で `norm_out` を参照しない排他ケースではグローバルメモリへの `norm_out` 書き出し自体を省略した。
2. **Iteration E の race-free in-place 残差加算**
   - `row_perm` は出力行インデックスの全単射であるため、各出力行を担当する単一ウェーブが自身の担当する `out_row = perm[logical_row]` のみを読み書きする構成となり、`output == residual_add_input` の in-place 実行でもデータ競合なしで `RESIDUAL_ADD` をエピローグ融合できる。
3. **Iteration F が退行した原因**
   - `[5120, 6144]` に対し 64 CTA × 32 wave（1 CTA/CU）へ拡大すると、1 wave あたりの `k_blocks` が `12 → 6` へ半減し、CU 内で別 CTA の wave によってバリア待ち・メモリアクセス遅延を隠蔽できなくなる。結果として 2 CTAs/CU（`12 k_blocks/wave`）の方が実測で `-0.16 ms/tok` 速かった。

### 3.3 `shelf` 側の変更ファイル（コミット `0f0fe79b`）

- `include/shelf/inference/execution/program_executor.h`（`+2`）
- `include/shelf/kernels/optimized/linear/srd.h`（`+65`）
- `src/shelf/inference/execution/optimized_dispatch.hip`（`+971`）
- `src/shelf/inference/execution/program_executor.hip`（`+2`）
- `src/shelf/kernels/optimized/linear/srd.hip`（`+1153`）
- `tests/kernels/linear/test_srd_linear.hip`（`+802`）

---

## 4. SRD 内部 AB/BA アブレーション結果（GPU 3）

### 4.1 Decode（`tg`: `--context 128 --tokens 64 --warmup 8 --kv-cache-dtype bf16`）

#### Stage 0: `BASE` vs `A` vs `A+D`

| 構成 | 無効化スイッチ | `tg` p50 (Run 1 / Run 2) | `tg` p50 平均 | 平均レイテンシ | 差（vs `BASE`） |
|---|---|---|---:|---:|---:|
| `BASE` | `NORM_M1=1` | `33.87` / `33.89` tok/s | `33.88 tok/s` | `29.517 ms/tok` | — |
| `A` | `M1_MULTI=1` | `33.88` / `34.08` tok/s | `33.98 tok/s` | `29.426 ms/tok` | `-0.091 ms/tok` |
| **`A+D`** | （A, D 有効） | `35.20` / `35.20` tok/s | **`35.20 tok/s`** | **`28.412 ms/tok`** | **`-1.105 ms/tok` (`+3.90%`)** |

#### Stage 1: `AD` vs `ADE` vs `ADEF`（6-run AB/BA）

| 構成 | 判定 | `tg` mean (Run 1 / Run 2) | `tg` mean 平均 | `tg` p50 (Run 1 / Run 2) | `tg` p50 平均 | 差（vs `AD`） |
|---|---|---|---:|---|---:|---:|
| `AD` (`M1_RES_EPI=1 M1_BAL64=1`) | 対照 | `34.48` / `34.44` tok/s | `34.46 tok/s` (`29.020 ms`) | `35.11` / `35.00` tok/s | `35.06 tok/s` (`28.529 ms`) | — |
| **`ADE`（採用）** | **ADOPT** | `34.66` / `34.68` tok/s | **`34.67 tok/s` (`28.847 ms`)** | `35.28` / `35.24` tok/s | **`35.26 tok/s` (`28.364 ms`)** | **mean `-0.173 ms` / p50 `-0.165 ms`** |
| `ADEF`（Iter F） | **REJECT** | `34.45` / `34.50` tok/s | `34.48 tok/s` (`29.006 ms`) | `35.08` / `35.15` tok/s | `35.12 tok/s` (`28.475 ms`) | vs `ADE`: **`+0.159 ms`（退行）** |

### 4.2 Prefill 512（`pp512`: `--prompt-tokens 512 --kv-cache-dtype bf16`, 8-run AB/BA）

実行順：`BASE → B → BB2 → BB2C → BB2C → BB2 → B → BASE`

| 構成 | 無効化スイッチ | median (Run 1 / Run 2) | median 平均 | スループット | 差（vs `BASE`） |
|---|---|---|---:|---:|---:|
| `BASE` | `NORM_PF=1` | `209.10` / `209.45 ms` | `209.28 ms` | `2,446.5 tok/s` | — |
| `B` | `B2=1 C=1` | `201.93` / `202.17 ms` | `202.05 ms` | `2,534.0 tok/s` | `-7.23 ms` (`+3.58%`) |
| `BB2` | `C=1` | `201.95` / `202.20 ms`（min `201.01` / `201.46 ms`） | `202.08 ms`（min `201.24 ms`） | `2,533.7 tok/s` | `-7.20 ms` (`+3.56%`) |
| **`BB2C`（採用）** | なし（全 ON） | `201.71` / `201.81 ms`（min `201.28` / `200.79 ms`） | **`201.76 ms`**（min `201.03 ms`） | **`2,537.7 tok/s`**（min `2,546.9 tok/s`） | **`-7.52 ms` (`+3.73%`)** |

### 4.3 Prefill 2048（`pp2048`: `--prompt-tokens 2048 --kv-cache-dtype bf16`, 4-run AB/BA）

実行順：`BASE → BB2C → BB2C → BASE`

| 構成 | 無効化スイッチ | median (Run 1 / Run 2) | median 平均 | スループット | 差（vs `BASE`） |
|---|---|---|---:|---:|---:|
| `BASE` | `NORM_PF=1` | `744.52` / `745.04 ms` | `744.78 ms` | `2,749.8 tok/s` | — |
| **`BB2C`（採用）** | なし（全 ON） | `728.93` / `729.38 ms`（min `727.80` / `727.78 ms`） | **`729.16 ms`** | **`2,808.7 tok/s`** | **`-15.62 ms` (`+2.14%`)** |

---

## 5. 最終 AB/BA 比較 vs `Qwen3.8-27B-EXL3-INT8`（GPU 3）

Iteration F をリバート・再ビルドした最終バイナリ（コミット `0f0fe79b`）で、全項目を `EXL3 → SRD → SRD → EXL3` の 4-run AB/BA 順で計測した。

### 5.1 速度比較

| 計測 | 指標 | `Qwen3.8-27B-EXL3-INT8` (Run 1 / Run 2 → 平均) | **`Qwen3.8-27B-SRD`（最終）** (Run 1 / Run 2 → 平均) | SRD 優位幅 |
|---|---|---|---|---:|
| **`tg`** (`ctx=128, tok=64, warmup=8`) | p50 | `34.23` / `34.15` → `34.19 tok/s` (`29.250 ms/tok`) | `35.34` / `35.41` → **`35.38 tok/s` (`28.269 ms/tok`)** | **`+3.5%` (`-0.98 ms/tok`)** |
| **`tg`** (`ctx=128, tok=64, warmup=8`) | mean | `33.66` / `33.60` → `33.63 tok/s` (`29.734 ms/tok`) | `34.79` / `34.79` → **`34.79 tok/s` (`28.744 ms/tok`)** | **`+3.4%` (`-0.99 ms/tok`)** |
| **`pp512`** (`prompt=512`) | median | `206.96` / `206.52 ms` → `206.74 ms` (`2,476.6 tok/s`) | `201.33` / `202.07 ms` → **`201.70 ms` (`2,538.5 tok/s`)** | **`+2.5%` (`-5.04 ms`)** |
| **`pp2048`** (`prompt=2048`) | median | `758.01` / `759.72 ms` → `758.87 ms` (`2,698.8 tok/s`) | `729.28` / `730.33 ms` → **`729.80 ms` (`2,806.2 tok/s`)** | **`+4.0%` (`-29.06 ms`)** |

- `tg` 時の先頭出力 logits 確認：
  - **SRD**: `LOGITS argmax=271 max=13.364772 sum=-732465.250`
  - **EXL3-INT8**: `LOGITS argmax=271 max=13.057023 sum=-703423.562`（argmax 一致）

### 5.2 VRAM 使用量（`rank0_arena_used_bytes`）

| 計測条件 | `Qwen3.8-27B-EXL3-INT8` | `Qwen3.8-27B-SRD` | 差（SRD − EXL3） |
|---|---:|---:|---:|
| `tg` (`ctx=128, tok=64`) | `14,177,439,232 B` (`13.20 GiB`) | `14,210,619,392 B` (`13.23 GiB`) | `+31.6 MiB` (`+0.23%`) |
| `pp512` (`prompt=512`) | `13,772,651,008 B` (`12.83 GiB`) | `14,336,484,352 B` (`13.35 GiB`) | `+537.7 MiB` (`+4.09%`) |
| `pp2048` (`prompt=2048`) | `14,237,805,568 B` (`13.26 GiB`) | `14,856,721,920 B` (`13.84 GiB`) | `+590.2 MiB` (`+4.35%`) |

---

## 6. 出力一致・品質検証（`shelf-bench quality`）

BetterBench トークン列を用い、`--kv-cache-dtype bf16`・`positions=256` で teacher-forced 評価を実施した。

### 6.1 最適化 SRD vs 非融合 SRD（回帰ゼロ検証）

非融合基準は `SHELF_DISABLE_SRD_NORM_M1=1 SHELF_DISABLE_SRD_NORM_PF=1 SHELF_DISABLE_SRD_M1_RES_EPI=1` で全融合を無効化して取得した。

| 条件 | 最適化 SRD PPL | 非融合 SRD PPL | `PPL_DELTA` | `NLL_DELTA_MEAN` | `KL_MEAN` | `TOP1` | `TOP5` | `LOGIT_MAX_ABS_DELTA` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ctx=128, pos=256` | `18.8250944` | `18.8250944` | **`0%`** | **`0`** | **`0`** | **`1.0000`** | **`1.0000`** | **`0`** |
| `ctx=512, pos=256` | `13.5502617` | `13.5502617` | **`0%`** | **`0`** | **`0`** | **`1.0000`** | **`1.0000`** | **`0`** |

両条件とも **完全 bit 一致** であり、採用した全 6 件のランタイム最適化による数値劣化はゼロである。

### 6.2 最適化 SRD vs `Qwen3.8-27B-EXL3-INT8`

| 条件 | SRD PPL | EXL3-INT8 PPL | PPL 差（vs EXL3） | `NLL_DELTA_MEAN` | `KL_MEAN` | `TOP1` 一致率 | `TOP5` 一致率 | `LOGIT_MAX_ABS_DELTA` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ctx=128, pos=256` | **`18.8250944`** | `22.6698518` | **`-16.96%`** | `-0.1858` | `0.04106` | `0.9414` | `0.8930` | `7.368` |
| `ctx=512, pos=256` | **`13.5502617`** | `21.7025468` | **`-37.56%`** | `-0.4710` | `0.07887` | `0.8789` | `0.8859` | `10.678` |

---

## 7. ユニットテスト・再現コマンド

### 7.1 最終バイナリでのテスト結果

| テストスイート | 実行環境 | 結果 | 備考 |
|---|---|---|---|
| `test_srd_linear` | GPU 3 (`ROCR_VISIBLE_DEVICES=3`) | **58/58 PASS** | Iter D / E ケースは `rel_l2=0.000e+00`, `max_abs=0.000e+00`（`5120x6144` の GDN / Attn 残差エピローグ含む） |
| `test_srd_codec` | CPU | **PASS** | 復号・フォーマット契約 |
| `test_quant_spec` | CPU | **45/45 PASS** | 量子化仕様契約 |
| `test_manifest_v4` | CPU | **37/37 PASS** | マニフェスト契約 |
| `test_linear_quant_contract` | CPU | **51/51 PASS** | Linear 量子化契約 |
| `test_program_quant_contract` | CPU | **65/65 PASS** | Program 量子化契約 |

### 7.2 再現コマンド（`shelf` リポジトリルートで実行）

```bash
# GPU 3 ユニットテスト
ROCR_VISIBLE_DEVICES=3 ./build/tests/test_srd_linear

# Decode (tg) ベンチマーク
ROCR_VISIBLE_DEVICES=3 flock /tmp/r9700.lock   ./build/shelf-bench tg   --model-dir models/kusuriya-labs/Qwen3.8-27B-SRD   --context 128 --tokens 64 --warmup 8   --kv-cache-dtype bf16 --page-tokens 16

# Prefill (pp512 / pp2048) ベンチマーク
ROCR_VISIBLE_DEVICES=3 flock /tmp/r9700.lock   ./build/shelf-bench pp   --model-dir models/kusuriya-labs/Qwen3.8-27B-SRD   --prompt-tokens 512 --kv-cache-dtype bf16 --page-tokens 16

ROCR_VISIBLE_DEVICES=3 flock /tmp/r9700.lock   ./build/shelf-bench pp   --model-dir models/kusuriya-labs/Qwen3.8-27B-SRD   --prompt-tokens 2048 --kv-cache-dtype bf16 --page-tokens 16

# 非融合 SRD との bit 一致検証（例: ctx=128, pos=256）
ROCR_VISIBLE_DEVICES=3 flock /tmp/r9700.lock   env SHELF_DISABLE_SRD_NORM_M1=1 SHELF_DISABLE_SRD_NORM_PF=1 SHELF_DISABLE_SRD_M1_RES_EPI=1   ./build/shelf-bench quality   --model-dir models/kusuriya-labs/Qwen3.8-27B-SRD   --tokens-file <PSKLDTOK_FILE> --context 128 --positions 256   --kv-cache-dtype bf16 --dump /tmp/srd_unfused.bin

ROCR_VISIBLE_DEVICES=3 flock /tmp/r9700.lock   ./build/shelf-bench quality   --model-dir models/kusuriya-labs/Qwen3.8-27B-SRD   --tokens-file <PSKLDTOK_FILE> --context 128 --positions 256   --kv-cache-dtype bf16 --compare /tmp/srd_unfused.bin
```

---

## 8. 残余の構造的課題と今後の検討項目

1. **`lm_head` のデータ量とスクリーニング差**
   - 現行 `Qwen3.8-27B-SRD` チェックポイントは `lm_head`（`[248320, 5120]`）を非量子化 BF16（約 2.54 GB）として格納しており、`shelf` ロード時に既定の `INT8 W32`（約 1.27 GB＋スケール、約 8.5 bpw 相当）へ変換して実行している。一方 EXL3-INT8 側は 6-bpw EXL3 `lm_head`（約 0.95 GB）＋ `head_screen` を持つ。
   - この不利を抱えた状態でも今回 `tg` で `+3.5%` のリードを達成できたが、チェックポイント側で `lm_head` への 6-bpw 量子化または `head_screen` 相当を導入できれば、`tg` と VRAM の双方でさらなる上積みが見込める。
2. **MTP（Multi-Token Prediction）投機デコード**
   - `axioq` 側（コミット `59f038b`）で `mtp.safetensors` の非量子化分離エクスポートまでは実装済みだが、`shelf` 側での SRD チェックポイントに対する MTP ドラフタ統合は構造上の課題が残るため本フェーズでは対象外とした。
