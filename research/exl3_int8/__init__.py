"""EXL3-INT8 (mul24 fixed-grid INT8) reference and GPU quantizer for SRD comparisons."""
from __future__ import annotations

from .exl3_int8_ref import MUL1, MUL24, S_FIX, byte_sum, decode_q, states, tile_positions
from .quantizer import (
    CODEBOOK_SCALE,
    HAD_K,
    HAD_N,
    EXL3Int8Result,
    build_exl3_int8_kernel,
    decode_trellis_int8,
    load_exl3_int8_lib,
    pack_trellis_exl3_int8,
    quantize_linear_exl3_int8,
    quantize_tiles_exl3_int8,
    quantize_unit_blocks_exl3_int8,
    sylvester_hadamard,
    tensor_core_perm,
    tensor_core_perm_i,
)

__all__ = [
    "CODEBOOK_SCALE",
    "HAD_K",
    "HAD_N",
    "MUL1",
    "MUL24",
    "S_FIX",
    "EXL3Int8Result",
    "build_exl3_int8_kernel",
    "byte_sum",
    "decode_q",
    "decode_trellis_int8",
    "load_exl3_int8_lib",
    "pack_trellis_exl3_int8",
    "quantize_linear_exl3_int8",
    "quantize_tiles_exl3_int8",
    "quantize_unit_blocks_exl3_int8",
    "states",
    "sylvester_hadamard",
    "tensor_core_perm",
    "tensor_core_perm_i",
    "tile_positions",
]
