# SRD — Seeded Residual Dither

AMD RDNA4（`gfx1201` / Radeon AI PRO R9700）の Packed INT8 WMMA（`v_wmma_i32_16x16x16_iu8`）向けに設計された、非 Trellis・状態遷移なし・厳密 `4.000 payload bpw` の 4-bit 量子化方式 **SRD（Seeded Residual Dither）** の実装・評価リポジトリです。

仕様書は [`docs/srd.md`](docs/srd.md)、PoC 実測レポートは [`docs/miscs/srd_poc_report.md`](docs/miscs/srd_poc_report.md) を参照してください。

## 特徴

- **厳密 `4.000 payload bpw`・状態遷移なし並列復号**
  - 32 重み（4 重み × 8 グループ）を 16 バイト（`4 × uint32` 対称 WMMA 配置）に格納。
  - 16 KiB の 4D コードブック `Tp[4096, 4]`（`[-95, +95]` を `+97` バイアスした `uint8x4`）を LDS に常駐させ、1 回の `ds_load_b32` で 4 重みを一括取得（`0.25 DS/w`）。
  - 共有 32-bit seed `U`（`local_a 10b | shared_g 12b | local_b 10b`）から `v_mul_u32_u24` 1 命令で 4 バイト分の 6-bit SWAR ディザ $d \in [0, 63]^4$ を生成し、桁上がりゼロで加算：
    - `u8x4 = Tp_biased[p_g] + d`（値域 `[2, 255]`、無桁上がり中間表現）
    - `i8x4 = u8x4 ^ 0x80808080`（符号付き INT8 `[-126, +127]`、WMMA `signed B` へ直結・`row_sum_A` 補正不要）
- **`gfx1201` 復号性能（実測・`max_diff = 0` bit 完全一致）**
  - 静的復号 ISA：`SRD-raw0-i8` で **`2.125 inst/w`**（`1.875 VALU/w + 0.250 DS/w`）。手最適化 EXL3-INT8（`6.000 inst/w`）の **約 1/2.8**、Overlap32-G12（`7.625 inst/w`）の **約 1/3.6**。
  - 計算律速復号プロキシ：**`0.3092 ps/w`**（EXL3-INT8 比 **`2.19x`**、G12 比 **`3.59x`**）。
  - 融合 WMMA GEMM（`K=5120, N=10240`）：`M=16` で **`56.7 TOPS`**（EXL3-i8 比 **`2.11x`**、非圧縮 Dense INT8 比 **`1.58x`**）、`M=512` で **`66.5 TOPS`**（EXL3-i8 比 **`1.73x`**）。
- **高速・100% 決定論的 GPU オフラインエンコーダ（`srd_encode_fast_kernel`）**
  - 非一様 `32^4` 4D LUT（シフト索引・乗算ゼロ、`k=1` 4 MiB / `k=2` 8 MiB）＋純 LDS `16^4` 2-bit 厳密下界ビットマップ（48 KiB LDS）＋Wave32 圧縮＋1024 スレッド（32 waves/CU、`VGPR=80, spill=0`）。
  - 単一スレッド `TA` 二分探索・bitonic sort・ラウンド同期 Half B 探索・上位 `M=4` 候補の厳密 4,096 点 FP32 再評価により、**再実行差分 `0`（100% bit-exact 決定性）** と **デコーダ 4 経路（Python 参照 / NumPy / HIP 単独 / Fused WMMA）完全一致** を保証。
  - スカラー `scale` に加え、per-block / per-row `scale`（`(B, 1)`）および `batch_blocks` チャンク分割にネイティブ対応。
- **自己完結 AMD Quark プラグイン（`src/srd_quark_plugin/`）**
  - `SRDConfig`（`BaseAlgoConfig` 継承）・`SRDProcessor`（`BaseAlgoProcessor` 継承）・`QuarkAlgorithm` / `ALGORITHM_REGISTRY` 自動登録を提供（Quark 非導入環境でもスタンドアロン動作）。
  - 既定の **`per_channel`**（`s_out[N]` ＋任意の活性化対応 `s_in[K]` バランシング）、**`per_128`**（`4.125 bpw`）、**`fixed`** の 3 スケール方式を切替可能。
  - 量子化後モデル表現は **`mode="offline"`**（逆量子化重みを `nn.Linear` へ書き戻し、Quark/HF 評価へ直結）と **`mode="packed"`**（4.000 payload bpw の `SRDLinear` へ置換＋任意で融合 `gfx1201` WMMA 実行）の両方をサポートし、`safetensors` 形式でエクスポート／復元可能。
  - 順序固定 FP64 昇順和／GEMM カーネル（`numeric.py`, `ordered_sum_cpu.py`, `ordered_sum_hip.py`, `ordered_gemm_cpu.py`）および LLM キャリブレーション・teacher-forced 評価基盤（`corpus.py`, `hf_model.py`, `capture.py`, `teacher.py`, `evaluate.py`）を同梱。
- **EXL3-INT8（`mul24`）対照実装・統計比較ツール（`research/exl3_int8/`, `scripts/compare_srd_vs_exl3.py`）**
  - `exl3-int8`（`EXL3_MUL1_MULT=0x00DCD12D`, `S_FIX=4*887/131072`）の HIP Viterbi 量子化・パック・参照復号・Hadamard＋LDLQ 実装を自己完結移植し、同一入力・順序固定 FP64 集約で SRD と量子化誤差統計（MSE / NMSE / SQNR / MAE / P99 / MaxAbs / 出力空間誤差 / 対応のある 95% CI・勝率）を比較可能。

## 精度・エンコード速度ベンチマーク（`gfx1201` 1 GPU）

独立ホールドアウト 2,048 ブロック（65,536 重み、`seed=202612045` 1,024b + `seed=202612046` 1,024b、`N(0,1)` 固定 FP16 scale、順序固定 `sum64` 集計）での精度と、エンドツーエンド Python API 経由の GPU 符号化スループット（8,192 ブロック、LUT 構築は初回 1 回のみ `k=2: ~0.35s / k=1: ~0.18s`）：

| 方式 / プリセット | モード | ホールドアウト MSE (±95% CI) | vs Exact SRD | vs G12 (`0.004571`) | スループット (1 GPU) | 倍率 | 7B / 1GPU | 27B / 4GPU |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Exact（厳密全探索） | `raw0` | `0.00461539 ±0.000061` | `0.00%` | `+0.98%` | `375 w/s` | `1.0x` | ~216 日 | ~185 日 |
| **`quality`** (`k=2, Kg=768`) | `raw0` | `0.00463468 ±0.000061` | **`+0.42%`** | `+1.40%` | `546,400 w/s` | **`1,456x`** | 214 分 | 183 分 |
| **`balanced`**（既定, `k=2, Kg=512`） | `raw0` | `0.00464230 ±0.000062` | **`+0.58%`** | `+1.57%` | `583,400 w/s` | **`1,555x`** | 200 分 | 171 分 |
| **`fast`** (`k=1, Kg=256`) | `raw0` | `0.00468588 ±0.000062` | **`+1.53%`** | `+2.52%` | `745,015 w/s` | **`1,986x`** | 157 分 | 134 分 |
| Exact（厳密全探索） | `raw2` | `0.00460450 ±0.000057` | `0.00%` | `+0.74%` | `375 w/s` | `1.0x` | ~216 日 | ~185 日 |
| **`quality`** (`k=2, Kg=768`) | `raw2` | `0.00462384 ±0.000058` | **`+0.42%`** | `+1.16%` | `548,703 w/s` | **`1,462x`** | 213 分 | 182 分 |
| **`balanced`**（既定, `k=2, Kg=512`） | `raw2` | `0.00463069 ±0.000058` | **`+0.57%`** | `+1.31%` | `585,980 w/s` | **`1,562x`** | 199 分 | 171 分 |
| **`fast`** (`k=1, Kg=256`) | `raw2` | `0.00467521 ±0.000059` | **`+1.54%`** | `+2.29%` | `740,524 w/s` | **`1,974x`** | 158 分 | 135 分 |

* 参考：QTIP 1MAD 相当点は `0.004717`（`balanced` / `quality` / `fast` いずれも QTIP 1MAD を下回る MSE）。
* プリセット選定は検証 `seed=2207`（256 ブロック）のみで行い、ホールドアウト 2,048 ブロックでは一切調整していません。

## レイアウト

```text
src/srd_quark_plugin/          SRD AMD Quark プラグイン（完全自己完結）
  config.py                     SRDConfig（BaseAlgoConfig 継承・per_channel / per_128 / fixed・offline / packed）
  codec.py                      16B 対称 pack/unpack・4D k-means・LUT 構築・高速 GPU エンコーダ・復号・WMMA・ISA カウンタ
  scaling.py                    順序固定 sum64 による s_in / s_out / per_128 スケール計算と層量子化
  module.py                     SRDLinear（4.000 payload bpw パック済み線形層・厳密復号 / 融合 WMMA 推論）
  processor.py                  SRDProcessor（BaseAlgoProcessor 継承・CaptureResult / ライブ収集・offline/packed 変換）
  export.py                     safetensors チェックポイントのエクスポート / ロード
  plugin.py                     Quark ALGORITHM_REGISTRY 自動登録とモデル別既定設定マップ
  numeric.py                    順序固定 FP32/FP64 算術（sum64 / sum64_rows / dot64 / mm64 / mv64 / Blocked）
  ordered_sum_cpu.py            CPU 昇順和 OpenMP バックエンド（非ベクトル化・非アンロール）
  ordered_sum_hip.py            HIP GPU 昇順和バックエンド
  ordered_gemm_cpu.py           CPU 昇順 FP64 GEMM バックエンド（実行時 AVX-512 判定）
  metrics.py                    順序固定 FP64 層評価指標（MSE / NMSE / SQNR / paired_difference）
  corpus.py                     JSONL キャリブレーション／評価コーパス読込・split_hash
  hf_model.py                   HuggingFace 非量子化 BF16 モデル・トークナイザ読込
  capture.py                    実モデル Linear 入力活性化キャプチャ（s_in 較正・保存／復元）
  teacher.py                    キャッシュ無し 1 パス teacher logprobs 生成・SHA-256 検証
  evaluate.py                   teacher-forced 評価（KLD / Top1 / Top5 / PPL / NMSE、順序固定 sum64_rows）
  kernels/
    srd.hip                    gfx1201 SRD 復号・高速エンコード・融合 WMMA HIP カーネル
    ordered_sum_kernel_cpu.cpp  CPU 昇順 FP64 行和 C++ カーネル
    ordered_sum_kernel.hip      GPU 昇順 FP64 行和 HIP カーネル
    ordered_gemm_kernel_cpu.cpp CPU 昇順 FP64 GEMM C++ カーネル

tests/
  test_srd_quark_plugin.py     プラグイン・順序和/GEMM・capture/teacher/evaluate・WMMA・safetensors・Quark 統合テスト
  test_exl3_int8_compare.py     EXL3-INT8 (mul24) カーネル／パック／復号一致・LDLQ・SRD 統計比較テスト

scripts/                        評価・比較・キャプチャスクリプト
  compare_srd_vs_exl3.py       SRD vs EXL3-INT8 (mul24) 量子化誤差統計比較（Gaussian / 合成層 / HF モデル）
  cache_teacher.py              キャッシュ無し 1 パス teacher 生成
  capture_activations.py        実モデル Linear 入力活性化キャプチャ
  eval_bf16.py                  BF16 対照点評価

tools/                          PTQ コーパス取得・作成ツール
  get_datasets.py               データセット Parquet 取得
  create_corpus.py              キャリブレーション／評価 JSONL コーパス作成

research/exl3_int8/             EXL3-INT8 (mul24) 対照実装（shelf/tools/quantize/exl3_int8 より移植）
  exl3_int8_ref.py              厳密 INT8 格子・ビットストリーム参照復号（S_FIX / MUL24 / decode_q）
  quantizer.py                  Hadamard 回転・Viterbi・pack_trellis・LDLQ 層量子化ラッパ
  kernels/exl3_int8.hip         Python.h 非依存 HIP 共有ライブラリ（Viterbi 量子化・Trellis パック）
  results/                      比較ベンチマーク結果 JSON

docs/srd.md                    SRD 仕様書（ペイロード・SWAR 復号・回転・N-banding・srd_v1 形式）
docs/miscs/srd_poc_report.md   SRD PoC レポート・ベンチマーク実測結果
vendor/Quark/                   AMD Quark 参照ツリー
```

## クイックスタート（AMD Quark プラグイン）

```python
import torch
from srd_quark_plugin import (
    SRDConfig,
    SRDProcessor,
    load_srd_safetensors,
)

# 1. per-channel (s_out + 任意の s_in) 設定でモデルを量子化
cfg = SRDConfig(
    dmode=0,                     # 0: raw0 (1.875 inst/w)
    preset="balanced",           # "quality" | "balanced" | "fast"
    scale_mode="per_channel",    # "per_channel" | "per_128" | "fixed"
    use_s_in=True,               # calib_data（DataLoader / Document list / CaptureResult）があれば活性化 RMS も併用
    mode="packed",               # "offline" (nn.Linear 書き戻し) | "packed" (SRDLinear)
    use_wmma=False,              # True で gfx1201 融合 INT8 WMMA 経路を有効化
    exclude_layers=["*lm_head*", "*embed*"],
    export_dir="./out_srd",     # srd_model.safetensors + srd_config.json を出力
)
processor = SRDProcessor(model, cfg, calib_data=calib_loader)
processor.apply()

# 2. 保存済み safetensors チェックポイントの復元
load_srd_safetensors("./out_srd", fresh_model, device="cuda:0")
```

AMD Quark 環境では `import srd_quark_plugin` だけで `ALGORITHM_REGISTRY` に `"srd"` が自動登録されます（明示呼び出しは `register_srd_plugin()`）。

## テストと再現コマンド

テスト実行時は `AGENTS.md` の取り決めに従い `-q` / `-v` を付けずに実行します。

```bash
# SRD Quark プラグイン総合テスト（単体・順序和/GEMM・capture/teacher/evaluate・GPU・WMMA・safetensors・Quark 統合）
HIP_VISIBLE_DEVICES=1 PYTHONPATH=src python tests/test_srd_quark_plugin.py

# EXL3-INT8 (mul24) 対照実装・SRD 比較パイプラインテスト
HIP_VISIBLE_DEVICES=1 PYTHONPATH=src:research python tests/test_exl3_int8_compare.py

# SRD vs EXL3-INT8 (mul24) 量子化誤差統計比較（N(0,1) 2,048 ブロック + 合成 4 分布層）
HIP_VISIBLE_DEVICES=1 PYTHONPATH=src:research python scripts/compare_srd_vs_exl3.py --mode all

# 実 HuggingFace モデル重み（＋任意の活性化キャプチャ）での SRD vs EXL3-INT8 比較
HIP_VISIBLE_DEVICES=1 PYTHONPATH=src:research python scripts/compare_srd_vs_exl3.py \
  --mode hf-model --model /path/to/hf_model --capture /path/to/capture.pt --max-layers 8

# 全テストスイート実行（pytest）
HIP_VISIBLE_DEVICES=0,1 PYTHONPATH=src:research python -m pytest -p no:cacheprovider
```

### 数値規約

- 浮動小数の評価指標・スケール・キャリブレーション集約には必ず順序固定の昇順和（`srd_quark_plugin.numeric.sum64` / `sum64_rows` / `dot64` / `mm64`）を使用し、`Tensor.sum()` / `.mean()` / `@` / バッチ `cumsum` による非決定的集約は使いません。

## 開発ステータス・次のステップ

- [x] SRD フォーマット・SWAR 4 重み復号（`1.875 inst/w`）・融合 WMMA GEMM 実測
- [x] 高速決定論的 GPU オフラインエンコーダ（`1,460x〜1,990x` 高速化、`+0.42%〜+0.58%` MSE、`per-block scale` 対応）
- [x] 完全自己完結 AMD Quark プラグイン `src/srd_quark_plugin/`（`per_channel` (`s_out`/`s_in`) / `per_128` / `fixed`、`offline` / `packed`、`safetensors` 入出力、`ALGORITHM_REGISTRY` 統合、順序固定 FP64 基盤、capture/teacher/evaluate 基盤）
- [x] EXL3-INT8（`mul24`）対照実装移植と SRD との量子化誤差統計比較基盤（`research/exl3_int8/`, `scripts/compare_srd_vs_exl3.py`）
- [ ] 実 LLM 重み（Qwen3 等）での KLD / PPL 評価と `s_in` / `per_channel` / `per_128` 精度比較
- [ ] 本番融合 WMMA GEMM カーネル（`A` の LDS ダブルバッファリング＋per-channel / per-block epilogue 融合）

## ライセンス

本プロジェクトは [Apache License 2.0](LICENSE) の下で公開されています。
