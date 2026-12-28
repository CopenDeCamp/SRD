# Provenance — `research/exl3_int8`

`~/work/shelf/tools/quantize/exl3_int8`（由来：`jyohukuchan/rocm_exl3_forme` commit `b922ccbd558237b13cc2e3bb25b87bc7cb2cbfe3`、元ライセンス [EXLLAMAV3-LICENSE.txt](EXLLAMAV3-LICENSE.txt)）から、SRD との量子化誤差統計比較に必要な EXL3-INT8（`mul24` 固定 INT8 グリッド、`EXL3_MUL1_MULT = 0x00DCD12D`）の量子化・パック・復号コアを抽出・移植したものです。

## 構成
- `exl3_int8_ref.py`: `exllamav3/util/exl3_int8_ref.py` のそのままのコピー（`S_FIX = 4 * 887 / 131072`, `MUL24 = 0x00DCD12D`, `decode_q`）。
- `kernels/exl3_int8.hip`: `rocm/quant/{codebook_rdna.hip.h, quantize_tiles_kernel_rdna.hip.h}`、`rocm/hip_compat.hip.h`、`quant/pack.cu` から抽出した純 HIP 共有ライブラリ（`hipcc -shared` コンパイル、`Python.h` / ATen 非依存、`ctypes` 呼び出し）。
- `quantizer.py`: `modules/quant/exl3_lib/quantize.py` の Hadamard 128×128・`_perm_frag`・`regularize`・`g_scale_search_batch`・`block_ldl`・`ldlq`・`fallback_quant`・`pack_trellis`・`decode_q` 復号を忠実に移植した量子化 API。
