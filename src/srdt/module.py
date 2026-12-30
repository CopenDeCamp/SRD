"""Packed SRD Linear and 3D MoE Experts modules (4.000 payload bpw + metadata)."""
from __future__ import annotations

import ctypes
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .codec import (
    BLOCK_WEIGHTS,
    CODEBOOK_SIZE,
    decode_srd_gpu,
    decode_srd_numpy,
    pack_biased_tp_u32,
    pack_wmma_tiles,
    wmma_gemm_srd,
)
from .config import SRDConfig
from .rotation import apply_input_rotation, apply_output_unrotation, unrotate_weight
from .scaling import (
    QuantizedSRDWeight,
    dequantize_scaled_codes,
    quantize_linear_weight,
)

__all__ = ["SRDExperts", "SRDLinear", "SRDStackedLinear"]


def _resolve_activation_fn(act_name: str) -> Callable[[torch.Tensor], torch.Tensor]:
    key = str(act_name).lower()
    if key in ("silu", "swish"):
        return F.silu
    if key == "gelu":
        return F.gelu
    if key == "gelu_pytorch_tanh":
        return lambda x: F.gelu(x, approximate="tanh")
    if key == "relu":
        return F.relu
    try:
        from transformers.activations import ACT2FN

        if key in ACT2FN:
            return ACT2FN[key]
    except Exception:
        pass
    raise ValueError(f"Unsupported activation function name: {act_name!r}")


class SRDLinear(nn.Module):
    """Packed ``nn.Linear`` replacement storing 16 B / 32 weights (4.000 payload bpw).

    Buffers:
        * ``weight_payload``: ``[N_srd, in_features // 32, 4]`` ``int32``
          (little-endian ``uint32`` view of packed SRD blocks).
        * ``tp_biased``: ``[4096]`` ``int32`` (16 KiB packed biased 4D codebook).
        * ``scales``: ``[N_srd]`` (``per_channel``), ``[N_srd, K // group_size]``
          (``per_128``), or ``[1]`` (``fixed``) in FP16 or FP32.
        * ``s_in``: optional ``[in_features]`` ``float32`` per-input-channel
          balancing vector (``x_bal = x / s_in``).
        * ``su`` / ``sv``: optional Hadamard + RMS rotation vectors
          (``[in_features]`` / ``[out_features]`` in FP16 by default, or FP32).
        * ``dense_q_i8`` / ``dense_scales``: optional per-row Dense INT8 top rows
          (``[N_dense, in_features]`` ``int8`` and ``[N_dense]`` fp16/fp32).
        * ``inv_row_perm``: optional ``[out_features]`` ``int64`` inverse row
          permutation restoring original output channel order after banded GEMM.
    """

    weight_payload: torch.Tensor
    tp_biased: torch.Tensor
    scales: torch.Tensor
    s_in: Optional[torch.Tensor]
    su: Optional[torch.Tensor]
    sv: Optional[torch.Tensor]
    dense_q_i8: Optional[torch.Tensor]
    dense_scales: Optional[torch.Tensor]
    inv_row_perm: Optional[torch.Tensor]
    act_mu: Optional[torch.Tensor]
    mean_bias: Optional[torch.Tensor]

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        dmode: int = 0,
        scale_mode: str = "per_channel",
        scale_dtype: str = "fp16",
        rot_scale_dtype: Optional[str] = None,
        group_size: int = 128,
        use_s_in: bool = False,
        bias: bool = True,
        use_wmma: bool = False,
        had_k: int = 1,
        had_n: int = 1,
        has_su: bool = False,
        has_sv: bool = False,
        dense_rows: int = 0,
        has_inv_row_perm: bool = False,
        band_meta: Optional[List[Dict[str, Any]]] = None,
        band_align: Optional[int] = None,
        heterogeneous_bands: bool = False,
        has_act_mu: bool = False,
        has_mean_bias: bool = False,
    ) -> None:
        super().__init__()
        if in_features <= 0 or in_features % BLOCK_WEIGHTS != 0:
            raise ValueError(f"in_features must be a positive multiple of {BLOCK_WEIGHTS}, got {in_features}")
        if out_features <= 0:
            raise ValueError(f"out_features must be positive, got {out_features}")
        if dmode not in (0, 1):
            raise ValueError(f"dmode must be 0 or 1, got {dmode}")
        if scale_mode not in ("per_channel", "per_128", "fixed"):
            raise ValueError(f"Unknown scale_mode={scale_mode!r}")
        if scale_mode == "per_128" and (group_size <= 0 or in_features % group_size != 0):
            raise ValueError(f"in_features={in_features} must be divisible by group_size={group_size}")
        if dense_rows < 0 or dense_rows > out_features:
            raise ValueError(f"Invalid dense_rows={dense_rows} for out_features={out_features}")

        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.dmode = int(dmode)
        self.scale_mode = str(scale_mode)
        self.group_size = int(group_size)
        self.use_wmma = bool(use_wmma)
        self.had_k = int(had_k)
        self.had_n = int(had_n)
        self.dense_rows = int(dense_rows)
        self.srd_rows = int(out_features - dense_rows)
        self.band_meta: Optional[List[Dict[str, Any]]] = (
            [dict(b) for b in band_meta] if band_meta is not None else None
        )
        self.band_align: Optional[int] = int(band_align) if band_align is not None else None
        self.heterogeneous_bands = bool(heterogeneous_bands)

        s_torch_dtype = torch.float16 if scale_dtype == "fp16" else torch.float32
        r_dtype_str = scale_dtype if rot_scale_dtype is None else str(rot_scale_dtype)
        rot_torch_dtype = torch.float16 if r_dtype_str == "fp16" else torch.float32
        if self.srd_rows == 0:
            scale_shape: Tuple[int, ...] = (0,)
        elif self.heterogeneous_bands:
            # Per-band scales live in `band_scales_{i}`; keep a tiny placeholder for `scales`.
            scale_shape = (1,)
        elif scale_mode == "per_channel":
            scale_shape = (self.srd_rows,)
        elif scale_mode == "per_128":
            scale_shape = (self.srd_rows, self.in_features // self.group_size)
        else:
            scale_shape = (1,)

        self.register_buffer(
            "weight_payload",
            torch.zeros((self.srd_rows, self.in_features // BLOCK_WEIGHTS, 4), dtype=torch.int32),
        )
        self.register_buffer("tp_biased", torch.zeros((CODEBOOK_SIZE,), dtype=torch.int32))
        self.register_buffer("scales", torch.ones(scale_shape, dtype=s_torch_dtype))

        if use_s_in:
            self.register_buffer("s_in", torch.ones((self.in_features,), dtype=torch.float32))
        else:
            self.register_buffer("s_in", None)

        if has_su:
            self.register_buffer("su", torch.ones((self.in_features,), dtype=rot_torch_dtype))
        else:
            self.register_buffer("su", None)

        if has_sv:
            self.register_buffer("sv", torch.ones((self.out_features,), dtype=rot_torch_dtype))
        else:
            self.register_buffer("sv", None)

        if self.dense_rows > 0:
            self.register_buffer("dense_q_i8", torch.zeros((self.dense_rows, self.in_features), dtype=torch.int8))
            self.register_buffer("dense_scales", torch.ones((self.dense_rows,), dtype=s_torch_dtype))
        else:
            self.register_buffer("dense_q_i8", None)
            self.register_buffer("dense_scales", None)

        if has_inv_row_perm:
            self.register_buffer("inv_row_perm", torch.arange(self.out_features, dtype=torch.int64))
        else:
            self.register_buffer("inv_row_perm", None)

        if has_act_mu:
            self.register_buffer("act_mu", torch.zeros((self.in_features,), dtype=torch.float32))
        else:
            self.register_buffer("act_mu", None)

        if has_mean_bias:
            self.register_buffer("mean_bias", torch.zeros((self.out_features,), dtype=torch.float32))
        else:
            self.register_buffer("mean_bias", None)

        self._srd_band_count = 0
        if self.heterogeneous_bands and self.band_meta is not None:
            rd_idx = 0
            for b in self.band_meta:
                if b.get("is_dense_int8", False):
                    continue
                b_rows = int(b["end"]) - int(b["start"])
                b_mode = str(b["scale_mode"])
                if b_mode == "per_channel":
                    b_shape: Tuple[int, ...] = (b_rows,)
                elif b_mode == "per_128":
                    b_shape = (b_rows, self.in_features // self.group_size)
                else:
                    b_shape = (1,)
                self.register_buffer(f"band_scales_{rd_idx}", torch.ones(b_shape, dtype=s_torch_dtype))
                rd_idx += 1
            self._srd_band_count = rd_idx

        if bias:
            self.bias = nn.Parameter(torch.zeros((self.out_features,), dtype=torch.float32))
        else:
            self.register_parameter("bias", None)

        # Non-persistent lazy WMMA tile cache ([N_srd//16, K//32, 16, 4] int32).
        self._wmma_tiles: Optional[torch.Tensor] = None
        self._wmma_tiles_device: Optional[torch.device] = None

    @classmethod
    def from_quantized(
        cls,
        q: QuantizedSRDWeight,
        tp_biased_u32: np.ndarray | torch.Tensor,
        *,
        bias: Optional[torch.Tensor] = None,
        use_wmma: bool = False,
    ) -> "SRDLinear":
        """Construct an :class:`SRDLinear` directly from :class:`QuantizedSRDWeight`."""
        pay_np = np.asarray(q.payloads)
        if pay_np.ndim != 3 or pay_np.shape[2] != 4:
            raise ValueError(f"Expected payloads [N_srd, K//32, 4], got {pay_np.shape}")
        N_srd, K32, _ = pay_np.shape
        K = K32 * BLOCK_WEIGHTS
        dense_rows = int(q.dense_q_i8.shape[0]) if q.dense_q_i8 is not None else 0
        N = N_srd + dense_rows

        scales_np = np.asarray(q.scales)
        if q.band_scales is not None and len(q.band_scales) > 0:
            scale_dtype = "fp16" if np.asarray(q.band_scales[0]).dtype == np.float16 else "fp32"
        elif q.dense_scales is not None and scales_np.size == 0:
            scale_dtype = "fp16" if np.asarray(q.dense_scales).dtype == np.float16 else "fp32"
        else:
            scale_dtype = "fp16" if scales_np.dtype == np.float16 else "fp32"

        rot_scale_dtype = scale_dtype
        if q.su is not None:
            rot_scale_dtype = "fp16" if np.asarray(q.su).dtype == np.float16 else "fp32"
        elif q.sv is not None:
            rot_scale_dtype = "fp16" if np.asarray(q.sv).dtype == np.float16 else "fp32"

        het_bands = q.band_scales is not None
        mod = cls(
            in_features=K,
            out_features=N,
            dmode=q.dmode,
            scale_mode=q.scale_mode,
            scale_dtype=scale_dtype,
            rot_scale_dtype=rot_scale_dtype,
            group_size=q.group_size,
            use_s_in=(q.s_in is not None),
            bias=(bias is not None),
            use_wmma=use_wmma,
            had_k=q.had_k,
            had_n=q.had_n,
            has_su=(q.su is not None),
            has_sv=(q.sv is not None),
            dense_rows=dense_rows,
            has_inv_row_perm=(q.inv_row_perm is not None),
            band_meta=q.band_meta,
            band_align=q.band_align,
            heterogeneous_bands=het_bands,
            has_act_mu=(q.act_mu is not None),
            has_mean_bias=(q.mean_bias is not None),
        )
        if N_srd > 0:
            pay_i32 = torch.from_numpy(np.ascontiguousarray(pay_np).view(np.int32).copy())
            mod.weight_payload.copy_(pay_i32)

        if isinstance(tp_biased_u32, torch.Tensor):
            tp_i32 = tp_biased_u32.detach().to(device="cpu", dtype=torch.int32).reshape(CODEBOOK_SIZE)
        else:
            tp_i32 = torch.from_numpy(
                np.ascontiguousarray(tp_biased_u32).view(np.int32).reshape(CODEBOOK_SIZE).copy()
            )
        mod.tp_biased.copy_(tp_i32)

        if not het_bands and N_srd > 0:
            mod.scales.copy_(torch.from_numpy(np.ascontiguousarray(scales_np).copy()))
        elif het_bands and q.band_scales is not None:
            for idx, bs in enumerate(q.band_scales):
                buf = getattr(mod, f"band_scales_{idx}")
                buf.copy_(torch.from_numpy(np.ascontiguousarray(bs).copy()))

        if q.s_in is not None and mod.s_in is not None:
            mod.s_in.copy_(torch.from_numpy(np.ascontiguousarray(q.s_in, dtype=np.float32).copy()))
        if q.su is not None and mod.su is not None:
            mod.su.copy_(torch.from_numpy(np.ascontiguousarray(q.su).copy()))
        if q.sv is not None and mod.sv is not None:
            mod.sv.copy_(torch.from_numpy(np.ascontiguousarray(q.sv).copy()))
        if q.dense_q_i8 is not None and mod.dense_q_i8 is not None:
            mod.dense_q_i8.copy_(torch.from_numpy(np.ascontiguousarray(q.dense_q_i8, dtype=np.int8).copy()))
        if q.dense_scales is not None and mod.dense_scales is not None:
            mod.dense_scales.copy_(torch.from_numpy(np.ascontiguousarray(q.dense_scales).copy()))
        if q.inv_row_perm is not None and mod.inv_row_perm is not None:
            mod.inv_row_perm.copy_(torch.from_numpy(np.ascontiguousarray(q.inv_row_perm, dtype=np.int64).copy()))
        if q.act_mu is not None and mod.act_mu is not None:
            mod.act_mu.copy_(torch.from_numpy(np.ascontiguousarray(q.act_mu, dtype=np.float32).copy()))
        if q.mean_bias is not None and mod.mean_bias is not None:
            mod.mean_bias.copy_(torch.from_numpy(np.ascontiguousarray(q.mean_bias, dtype=np.float32).copy()))

        if bias is not None and mod.bias is not None:
            mod.bias = nn.Parameter(bias.detach().to(device="cpu").clone())

        return mod

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        tp_i8: np.ndarray,
        cfg: SRDConfig,
        *,
        act_rms: Optional[torch.Tensor] = None,
        act_sample: Optional[torch.Tensor] = None,
        act_mean: Optional[torch.Tensor] = None,
        act_std: Optional[torch.Tensor] = None,
        hessian: Optional[torch.Tensor] = None,
        hessian_is_centered: bool = False,
        row_sensitivity: Optional[torch.Tensor] = None,
        layer_name: str = "",
        lut_cache: Optional[Dict[str, Any]] = None,
        tp_biased_d: Optional[torch.Tensor] = None,
        tp_biased_u32: Optional[np.ndarray] = None,
        lib: Optional[ctypes.CDLL] = None,
    ) -> Tuple["SRDLinear", QuantizedSRDWeight]:
        """Quantize ``nn.Linear`` and return ``(SRDLinear, QuantizedSRDWeight)``."""
        q = quantize_linear_weight(
            linear.weight,
            tp_i8,
            cfg,
            act_rms=act_rms,
            act_sample=act_sample,
            act_mean=act_mean,
            act_std=act_std,
            hessian=hessian,
            hessian_is_centered=hessian_is_centered,
            row_sensitivity=row_sensitivity,
            layer_name=layer_name,
            lut_cache=lut_cache,
            tp_biased_d=tp_biased_d,
            lib=lib,
        )
        if tp_biased_u32 is None:
            tp_biased_u32 = pack_biased_tp_u32(tp_i8)
        mod = cls.from_quantized(
            q,
            tp_biased_u32,
            bias=linear.bias,
            use_wmma=cfg.use_wmma,
        )
        return mod.to(linear.weight.device), q

    def invalidate_wmma_cache(self) -> None:
        """Clear cached WMMA tile layout (call after in-place payload mutation)."""
        self._wmma_tiles = None
        self._wmma_tiles_device = None

    def _apply(self, fn: Callable[[torch.Tensor], torch.Tensor], recurse: bool = True) -> "SRDLinear":
        # Clear cached GPU WMMA tiles on device/dtype transforms (e.g. .to("cpu")) to avoid VRAM leaks.
        self.invalidate_wmma_cache()
        return super()._apply(fn, recurse=recurse)

    def _get_wmma_tiles(self, device: torch.device) -> torch.Tensor:
        if self._wmma_tiles is None or self._wmma_tiles_device != device:
            self._wmma_tiles = pack_wmma_tiles(self.weight_payload.to(device=device))
            self._wmma_tiles_device = device
        return self._wmma_tiles

    def dequantize_codes(self, *, lib: Optional[ctypes.CDLL] = None) -> torch.Tensor:
        """Decode packed SRD payloads into exact ``[srd_rows, in_features]`` INT8 codes."""
        if self.srd_rows == 0:
            return torch.empty((0, self.in_features), dtype=torch.int8, device=self.weight_payload.device)
        if self.weight_payload.is_cuda:
            q_i8 = decode_srd_gpu(self.weight_payload, self.tp_biased, self.dmode, lib=lib)
            return q_i8.reshape(self.srd_rows, self.in_features)
        pay_u32 = self.weight_payload.detach().cpu().numpy().view(np.uint32)
        tp_u32 = self.tp_biased.detach().cpu().numpy().view(np.uint32)
        q_np = decode_srd_numpy(pay_u32, tp_u32, self.dmode).reshape(self.srd_rows, self.in_features)
        return torch.from_numpy(q_np).to(device=self.weight_payload.device)

    def _dequantize_srd_rows(
        self,
        *,
        dtype: torch.dtype = torch.float32,
        lib: Optional[ctypes.CDLL] = None,
    ) -> torch.Tensor:
        if self.srd_rows == 0:
            return torch.empty((0, self.in_features), dtype=dtype, device=self.weight_payload.device)
        q_i8 = self.dequantize_codes(lib=lib)
        if not self.heterogeneous_bands or self.band_meta is None:
            return dequantize_scaled_codes(
                q_i8,
                self.scales,
                self.scale_mode,
                self.group_size,
                s_in=None,
                dtype=dtype,
            )
        parts: List[torch.Tensor] = []
        rd_idx = 0
        for b in self.band_meta:
            if b.get("is_dense_int8", False):
                continue
            s = int(b["start"]) - self.dense_rows
            e = int(b["end"]) - self.dense_rows
            b_scales = getattr(self, f"band_scales_{rd_idx}")
            parts.append(
                dequantize_scaled_codes(
                    q_i8[s:e],
                    b_scales,
                    str(b["scale_mode"]),
                    self.group_size,
                    s_in=None,
                    dtype=dtype,
                )
            )
            rd_idx += 1
        return torch.cat(parts, dim=0)

    def _dequantize_perm_inner(
        self,
        *,
        dtype: torch.dtype = torch.float32,
        lib: Optional[ctypes.CDLL] = None,
    ) -> torch.Tensor:
        """Dequantize inner weights in stored (permuted, rotated) order."""
        parts: List[torch.Tensor] = []
        if self.dense_rows > 0 and self.dense_q_i8 is not None and self.dense_scales is not None:
            w_dense = (
                self.dense_q_i8.to(dtype=torch.float32)
                * self.dense_scales.to(device=self.dense_q_i8.device, dtype=torch.float32).reshape(-1, 1)
            )
            parts.append(w_dense)
        if self.srd_rows > 0:
            parts.append(self._dequantize_srd_rows(dtype=torch.float32, lib=lib))
        w_perm_rot = torch.cat(parts, dim=0) if len(parts) > 1 else parts[0]
        return w_perm_rot.to(dtype=dtype)

    def dequantize_weight(
        self,
        *,
        dtype: torch.dtype = torch.float32,
        include_s_in: bool = False,
        include_rotation: bool = False,
        lib: Optional[ctypes.CDLL] = None,
    ) -> torch.Tensor:
        """Dequantize weights to ``[out_features, in_features]``.

        Args:
            dtype: Output floating-point dtype.
            include_s_in: When ``True``, divides by ``s_in`` to map out of the
                balanced domain.
            include_rotation: When ``True`` (and ``had_k > 1`` or ``had_n > 1``),
                unrotates back into the original (pre-Hadamard) domain before
                applying ``inv_row_perm``.
        """
        w = self._dequantize_perm_inner(dtype=torch.float32, lib=lib)

        if include_rotation and (self.had_k > 1 or self.had_n > 1):
            dev = w.device
            w = unrotate_weight(w, self.su, self.sv, self.had_k, self.had_n).to(device=dev)

        if self.inv_row_perm is not None:
            w = w.index_select(0, self.inv_row_perm.to(device=w.device))

        if include_s_in and self.s_in is not None:
            w = w / self.s_in.to(device=w.device, dtype=torch.float32).reshape(1, self.in_features)

        return w.to(dtype=dtype)

    def effective_bpw(self) -> float:
        """Exact bits per weight including payloads, dense rows, scales, and rotation vectors."""
        total_weights = float(self.out_features * self.in_features)
        payload_bits = 4.0 * float(self.srd_rows * self.in_features) + 8.0 * float(
            self.dense_rows * self.in_features
        )
        if self.heterogeneous_bands:
            scale_bits = sum(
                getattr(self, f"band_scales_{i}").numel() * getattr(self, f"band_scales_{i}").element_size() * 8
                for i in range(self._srd_band_count)
            )
        else:
            scale_bits = self.scales.numel() * self.scales.element_size() * 8

        if self.dense_scales is not None:
            scale_bits += self.dense_scales.numel() * self.dense_scales.element_size() * 8

        extra_bits = 0
        for vec in (self.s_in, self.su, self.sv, self.act_mu, self.mean_bias):
            if vec is not None:
                extra_bits += vec.numel() * vec.element_size() * 8
        return (payload_bits + float(scale_bits + extra_bits)) / total_weights

    def _can_use_wmma_srd(self, x: torch.Tensor) -> bool:
        return (
            self.use_wmma
            and not self.heterogeneous_bands
            and self.srd_rows > 0
            and x.is_cuda
            and self.weight_payload.is_cuda
            and self.scale_mode in ("per_channel", "fixed")
            and (self.srd_rows % 16 == 0)
            and (self.in_features % BLOCK_WEIGHTS == 0)
        )

    def _can_use_wmma(self, x: torch.Tensor) -> bool:
        return self._can_use_wmma_srd(x) and self.dense_rows == 0

    def _run_wmma_srd(self, x_2d_f32: torch.Tensor) -> torch.Tensor:
        M = int(x_2d_f32.shape[0])
        amax = x_2d_f32.abs().amax(dim=1).clamp_min(1e-8)
        scale_a = amax / 127.0
        A_i8 = torch.round(x_2d_f32 / scale_a[:, None]).clamp(-127.0, 127.0).to(torch.int8)

        M_pad = ((M + 15) // 16) * 16
        if M_pad != M:
            A_pad = torch.zeros((M_pad, self.in_features), dtype=torch.int8, device=x_2d_f32.device)
            A_pad[:M] = A_i8
        else:
            A_pad = A_i8

        tiles = self._get_wmma_tiles(x_2d_f32.device)
        C_i32 = wmma_gemm_srd(A_pad, tiles, self.tp_biased, self.dmode)[:M]
        out = C_i32.to(torch.float32) * scale_a[:, None]
        s_f32 = self.scales.to(device=x_2d_f32.device, dtype=torch.float32)
        if self.scale_mode == "per_channel":
            out = out * s_f32.reshape(1, self.srd_rows)
        else:
            out = out * s_f32.reshape(1, 1)
        return out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        orig_shape = x.shape

        if self.act_mu is not None:
            x = x - self.act_mu.to(device=x.device, dtype=x.dtype)

        if self.s_in is not None:
            x = x / self.s_in.to(device=x.device, dtype=x.dtype)

        if self.had_k > 1 and self.su is not None:
            x = apply_input_rotation(x, self.su, self.had_k, use_fast_gpu=x.is_cuda)

        if self._can_use_wmma_srd(x):
            x_2d = x.reshape(-1, self.in_features).to(dtype=torch.float32)
            M = int(x_2d.shape[0])
            if M == 0:
                return torch.empty((*orig_shape[:-1], self.out_features), dtype=orig_dtype, device=x.device)

            out_srd = self._run_wmma_srd(x_2d)
            if self.dense_rows > 0 and self.dense_q_i8 is not None and self.dense_scales is not None:
                w_dense = (
                    self.dense_q_i8.to(dtype=torch.float32)
                    * self.dense_scales.to(device=x.device, dtype=torch.float32).reshape(-1, 1)
                )
                out_dense = F.linear(x_2d, w_dense, None)
                out_perm = torch.cat((out_dense, out_srd), dim=1)
            else:
                out_perm = out_srd

            out = out_perm.reshape(*orig_shape[:-1], self.out_features)
        else:
            # Inner weight in stored (permuted, rotated) order; unrotate before inv_row_perm.
            W_perm_rot = self._dequantize_perm_inner(dtype=orig_dtype)
            out = F.linear(x, W_perm_rot, None)

        if self.had_n > 1 and self.sv is not None:
            out = apply_output_unrotation(out, self.sv, self.had_n, use_fast_gpu=out.is_cuda)

        if self.inv_row_perm is not None:
            out = out.index_select(-1, self.inv_row_perm.to(device=out.device))

        if self.mean_bias is not None:
            out = out + self.mean_bias.to(device=out.device, dtype=out.dtype)

        if self.bias is not None:
            out = out + self.bias.to(device=out.device, dtype=out.dtype)

        return out.to(dtype=orig_dtype)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"dmode={self.dmode}, scale_mode={self.scale_mode!r}, "
            f"use_s_in={self.s_in is not None}, had=({self.had_k},{self.had_n}), "
            f"whitening={self.act_mu is not None}, "
            f"dense_rows={self.dense_rows}, bias={self.bias is not None}, "
            f"use_wmma={self.use_wmma}, bpw={self.effective_bpw():.4f}"
        )


class SRDStackedLinear(nn.Module):
    """Packed 3D bank of ``num_experts`` SRD linear projections ``[E, N, K]``.

    All ``E`` experts share the same structural layout (``in_features``, ``out_features``,
    ``band_meta``, ``had_k``, ``had_n``, ``dense_rows``) and shared codebook ``tp_biased``,
    so every per-expert payload / scale / rotation / permutation buffer stacks cleanly
    along axis 0 without key proliferation in checkpoints.
    """

    weight_payload: torch.Tensor
    tp_biased: torch.Tensor
    scales: torch.Tensor
    s_in: Optional[torch.Tensor]
    su: Optional[torch.Tensor]
    sv: Optional[torch.Tensor]
    dense_q_i8: Optional[torch.Tensor]
    dense_scales: Optional[torch.Tensor]
    inv_row_perm: Optional[torch.Tensor]

    def __init__(
        self,
        num_experts: int,
        in_features: int,
        out_features: int,
        *,
        dmode: int = 0,
        scale_mode: str = "per_channel",
        scale_dtype: str = "fp16",
        rot_scale_dtype: Optional[str] = None,
        group_size: int = 128,
        use_s_in: bool = False,
        had_k: int = 1,
        had_n: int = 1,
        has_su: bool = False,
        has_sv: bool = False,
        dense_rows: int = 0,
        has_inv_row_perm: bool = False,
        band_meta: Optional[List[Dict[str, Any]]] = None,
        band_align: Optional[int] = None,
        heterogeneous_bands: bool = False,
    ) -> None:
        super().__init__()
        if num_experts <= 0:
            raise ValueError(f"num_experts must be positive, got {num_experts}")
        if in_features <= 0 or in_features % BLOCK_WEIGHTS != 0:
            raise ValueError(f"in_features must be a positive multiple of {BLOCK_WEIGHTS}, got {in_features}")
        if out_features <= 0:
            raise ValueError(f"out_features must be positive, got {out_features}")
        if dmode not in (0, 1):
            raise ValueError(f"dmode must be 0 or 1, got {dmode}")
        if scale_mode not in ("per_channel", "per_128", "fixed"):
            raise ValueError(f"Unknown scale_mode={scale_mode!r}")
        if scale_mode == "per_128" and (group_size <= 0 or in_features % group_size != 0):
            raise ValueError(f"in_features={in_features} must be divisible by group_size={group_size}")
        if dense_rows < 0 or dense_rows > out_features:
            raise ValueError(f"Invalid dense_rows={dense_rows} for out_features={out_features}")

        self.num_experts = int(num_experts)
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.dmode = int(dmode)
        self.scale_mode = str(scale_mode)
        self.group_size = int(group_size)
        self.had_k = int(had_k)
        self.had_n = int(had_n)
        self.dense_rows = int(dense_rows)
        self.srd_rows = int(out_features - dense_rows)
        self.band_meta: Optional[List[Dict[str, Any]]] = (
            [dict(b) for b in band_meta] if band_meta is not None else None
        )
        self.band_align: Optional[int] = int(band_align) if band_align is not None else None
        self.heterogeneous_bands = bool(heterogeneous_bands)

        E = self.num_experts
        s_torch_dtype = torch.float16 if scale_dtype == "fp16" else torch.float32
        r_dtype_str = scale_dtype if rot_scale_dtype is None else str(rot_scale_dtype)
        rot_torch_dtype = torch.float16 if r_dtype_str == "fp16" else torch.float32

        if self.srd_rows == 0:
            scale_shape: Tuple[int, ...] = (E, 0)
        elif self.heterogeneous_bands:
            scale_shape = (E, 1)
        elif scale_mode == "per_channel":
            scale_shape = (E, self.srd_rows)
        elif scale_mode == "per_128":
            scale_shape = (E, self.srd_rows, self.in_features // self.group_size)
        else:
            scale_shape = (E, 1)

        self.register_buffer(
            "weight_payload",
            torch.zeros((E, self.srd_rows, self.in_features // BLOCK_WEIGHTS, 4), dtype=torch.int32),
        )
        self.register_buffer("tp_biased", torch.zeros((CODEBOOK_SIZE,), dtype=torch.int32))
        self.register_buffer("scales", torch.ones(scale_shape, dtype=s_torch_dtype))

        if use_s_in:
            self.register_buffer("s_in", torch.ones((E, self.in_features), dtype=torch.float32))
        else:
            self.register_buffer("s_in", None)

        if has_su:
            self.register_buffer("su", torch.ones((E, self.in_features), dtype=rot_torch_dtype))
        else:
            self.register_buffer("su", None)

        if has_sv:
            self.register_buffer("sv", torch.ones((E, self.out_features), dtype=rot_torch_dtype))
        else:
            self.register_buffer("sv", None)

        if self.dense_rows > 0:
            self.register_buffer(
                "dense_q_i8", torch.zeros((E, self.dense_rows, self.in_features), dtype=torch.int8)
            )
            self.register_buffer("dense_scales", torch.ones((E, self.dense_rows), dtype=s_torch_dtype))
        else:
            self.register_buffer("dense_q_i8", None)
            self.register_buffer("dense_scales", None)

        if has_inv_row_perm:
            self.register_buffer(
                "inv_row_perm",
                torch.arange(self.out_features, dtype=torch.int64).unsqueeze(0).expand(E, -1).clone(),
            )
        else:
            self.register_buffer("inv_row_perm", None)

        self._srd_band_count = 0
        if self.heterogeneous_bands and self.band_meta is not None:
            rd_idx = 0
            for b in self.band_meta:
                if b.get("is_dense_int8", False):
                    continue
                b_rows = int(b["end"]) - int(b["start"])
                b_mode = str(b["scale_mode"])
                if b_mode == "per_channel":
                    b_shape: Tuple[int, ...] = (E, b_rows)
                elif b_mode == "per_128":
                    b_shape = (E, b_rows, self.in_features // self.group_size)
                else:
                    b_shape = (E, 1)
                self.register_buffer(f"band_scales_{rd_idx}", torch.ones(b_shape, dtype=s_torch_dtype))
                rd_idx += 1
            self._srd_band_count = rd_idx

    @classmethod
    def from_quantized_list(
        cls,
        q_list: Sequence[QuantizedSRDWeight],
        tp_biased_u32: np.ndarray | torch.Tensor,
    ) -> "SRDStackedLinear":
        """Stack ``E`` homogeneous :class:`QuantizedSRDWeight` objects into one 3D bank."""
        E = len(q_list)
        if E == 0:
            raise ValueError("q_list must be non-empty")
        q0 = q_list[0]
        pay0 = np.asarray(q0.payloads)
        N_srd, K32, _ = pay0.shape
        K = K32 * BLOCK_WEIGHTS
        dense_rows = int(q0.dense_q_i8.shape[0]) if q0.dense_q_i8 is not None else 0
        N = N_srd + dense_rows

        scales0 = np.asarray(q0.scales)
        if q0.band_scales is not None and len(q0.band_scales) > 0:
            scale_dtype = "fp16" if np.asarray(q0.band_scales[0]).dtype == np.float16 else "fp32"
        elif q0.dense_scales is not None and scales0.size == 0:
            scale_dtype = "fp16" if np.asarray(q0.dense_scales).dtype == np.float16 else "fp32"
        else:
            scale_dtype = "fp16" if scales0.dtype == np.float16 else "fp32"

        rot_scale_dtype = scale_dtype
        if q0.su is not None:
            rot_scale_dtype = "fp16" if np.asarray(q0.su).dtype == np.float16 else "fp32"
        elif q0.sv is not None:
            rot_scale_dtype = "fp16" if np.asarray(q0.sv).dtype == np.float16 else "fp32"

        het_bands = q0.band_scales is not None
        mod = cls(
            num_experts=E,
            in_features=K,
            out_features=N,
            dmode=q0.dmode,
            scale_mode=q0.scale_mode,
            scale_dtype=scale_dtype,
            rot_scale_dtype=rot_scale_dtype,
            group_size=q0.group_size,
            use_s_in=(q0.s_in is not None),
            had_k=q0.had_k,
            had_n=q0.had_n,
            has_su=(q0.su is not None),
            has_sv=(q0.sv is not None),
            dense_rows=dense_rows,
            has_inv_row_perm=(q0.inv_row_perm is not None),
            band_meta=q0.band_meta,
            band_align=q0.band_align,
            heterogeneous_bands=het_bands,
        )

        if isinstance(tp_biased_u32, torch.Tensor):
            tp_i32 = tp_biased_u32.detach().to(device="cpu", dtype=torch.int32).reshape(CODEBOOK_SIZE)
        else:
            tp_i32 = torch.from_numpy(
                np.ascontiguousarray(tp_biased_u32).view(np.int32).reshape(CODEBOOK_SIZE).copy()
            )
        mod.tp_biased.copy_(tp_i32)

        for e, q in enumerate(q_list):
            if N_srd > 0:
                pay_e = np.ascontiguousarray(q.payloads).view(np.int32)
                mod.weight_payload[e].copy_(torch.from_numpy(pay_e))
            if not het_bands and N_srd > 0:
                mod.scales[e].copy_(torch.from_numpy(np.ascontiguousarray(q.scales)))
            elif het_bands and q.band_scales is not None:
                for b_idx, bs in enumerate(q.band_scales):
                    getattr(mod, f"band_scales_{b_idx}")[e].copy_(torch.from_numpy(np.ascontiguousarray(bs)))
            if q.s_in is not None and mod.s_in is not None:
                mod.s_in[e].copy_(torch.from_numpy(np.ascontiguousarray(q.s_in, dtype=np.float32)))
            if q.su is not None and mod.su is not None:
                mod.su[e].copy_(torch.from_numpy(np.ascontiguousarray(q.su)))
            if q.sv is not None and mod.sv is not None:
                mod.sv[e].copy_(torch.from_numpy(np.ascontiguousarray(q.sv)))
            if q.dense_q_i8 is not None and mod.dense_q_i8 is not None:
                mod.dense_q_i8[e].copy_(torch.from_numpy(np.ascontiguousarray(q.dense_q_i8, dtype=np.int8)))
            if q.dense_scales is not None and mod.dense_scales is not None:
                mod.dense_scales[e].copy_(torch.from_numpy(np.ascontiguousarray(q.dense_scales)))
            if q.inv_row_perm is not None and mod.inv_row_perm is not None:
                mod.inv_row_perm[e].copy_(torch.from_numpy(np.ascontiguousarray(q.inv_row_perm, dtype=np.int64)))

        return mod

    def dequantize_codes_expert(self, expert_idx: int, *, lib: Optional[ctypes.CDLL] = None) -> torch.Tensor:
        if self.srd_rows == 0:
            return torch.empty((0, self.in_features), dtype=torch.int8, device=self.weight_payload.device)
        pay_e = self.weight_payload[expert_idx]
        if pay_e.is_cuda:
            q_i8 = decode_srd_gpu(pay_e.contiguous(), self.tp_biased, self.dmode, lib=lib)
            return q_i8.reshape(self.srd_rows, self.in_features)
        pay_u32 = pay_e.detach().cpu().numpy().view(np.uint32)
        tp_u32 = self.tp_biased.detach().cpu().numpy().view(np.uint32)
        q_np = decode_srd_numpy(pay_u32, tp_u32, self.dmode).reshape(self.srd_rows, self.in_features)
        return torch.from_numpy(q_np).to(device=self.weight_payload.device)

    def _dequantize_srd_rows_expert(
        self,
        expert_idx: int,
        *,
        dtype: torch.dtype = torch.float32,
        lib: Optional[ctypes.CDLL] = None,
    ) -> torch.Tensor:
        if self.srd_rows == 0:
            return torch.empty((0, self.in_features), dtype=dtype, device=self.weight_payload.device)
        q_i8 = self.dequantize_codes_expert(expert_idx, lib=lib)
        if not self.heterogeneous_bands or self.band_meta is None:
            return dequantize_scaled_codes(
                q_i8,
                self.scales[expert_idx],
                self.scale_mode,
                self.group_size,
                s_in=None,
                dtype=dtype,
            )
        parts: List[torch.Tensor] = []
        rd_idx = 0
        for b in self.band_meta:
            if b.get("is_dense_int8", False):
                continue
            s = int(b["start"]) - self.dense_rows
            e = int(b["end"]) - self.dense_rows
            b_scales = getattr(self, f"band_scales_{rd_idx}")[expert_idx]
            parts.append(
                dequantize_scaled_codes(
                    q_i8[s:e],
                    b_scales,
                    str(b["scale_mode"]),
                    self.group_size,
                    s_in=None,
                    dtype=dtype,
                )
            )
            rd_idx += 1
        return torch.cat(parts, dim=0)

    def _dequantize_perm_inner_expert(
        self,
        expert_idx: int,
        *,
        dtype: torch.dtype = torch.float32,
        lib: Optional[ctypes.CDLL] = None,
    ) -> torch.Tensor:
        parts: List[torch.Tensor] = []
        if self.dense_rows > 0 and self.dense_q_i8 is not None and self.dense_scales is not None:
            w_dense = (
                self.dense_q_i8[expert_idx].to(dtype=torch.float32)
                * self.dense_scales[expert_idx].to(device=self.dense_q_i8.device, dtype=torch.float32).reshape(-1, 1)
            )
            parts.append(w_dense)
        if self.srd_rows > 0:
            parts.append(self._dequantize_srd_rows_expert(expert_idx, dtype=torch.float32, lib=lib))
        w_perm_rot = torch.cat(parts, dim=0) if len(parts) > 1 else parts[0]
        return w_perm_rot.to(dtype=dtype)

    def dequantize_expert(
        self,
        expert_idx: int,
        *,
        dtype: torch.dtype = torch.float32,
        include_s_in: bool = True,
        include_rotation: bool = True,
        lib: Optional[ctypes.CDLL] = None,
    ) -> torch.Tensor:
        """Dequantize expert ``expert_idx`` into ``[out_features, in_features]``."""
        w = self._dequantize_perm_inner_expert(expert_idx, dtype=torch.float32, lib=lib)
        if include_rotation and (self.had_k > 1 or self.had_n > 1):
            dev = w.device
            su_e = self.su[expert_idx] if self.su is not None else None
            sv_e = self.sv[expert_idx] if self.sv is not None else None
            w = unrotate_weight(w, su_e, sv_e, self.had_k, self.had_n).to(device=dev)
        if self.inv_row_perm is not None:
            w = w.index_select(0, self.inv_row_perm[expert_idx].to(device=w.device))
        if include_s_in and self.s_in is not None:
            w = w / self.s_in[expert_idx].to(device=w.device, dtype=torch.float32).reshape(1, self.in_features)
        return w.to(dtype=dtype)

    def forward_expert(self, expert_idx: int, x: torch.Tensor) -> torch.Tensor:
        """Apply packed expert ``expert_idx`` to activations ``x [..., in_features]``."""
        orig_dtype = x.dtype
        if self.s_in is not None:
            x = x / self.s_in[expert_idx].to(device=x.device, dtype=x.dtype)
        if self.had_k > 1 and self.su is not None:
            x = apply_input_rotation(x, self.su[expert_idx], self.had_k, use_fast_gpu=x.is_cuda)
        W_perm_rot = self._dequantize_perm_inner_expert(expert_idx, dtype=orig_dtype)
        out = F.linear(x, W_perm_rot, None)
        if self.had_n > 1 and self.sv is not None:
            out = apply_output_unrotation(out, self.sv[expert_idx], self.had_n, use_fast_gpu=out.is_cuda)
        if self.inv_row_perm is not None:
            out = out.index_select(-1, self.inv_row_perm[expert_idx].to(device=out.device))
        return out.to(dtype=orig_dtype)

    def effective_bpw(self) -> float:
        total_weights = float(self.num_experts * self.out_features * self.in_features)
        payload_bits = 4.0 * float(self.num_experts * self.srd_rows * self.in_features) + 8.0 * float(
            self.num_experts * self.dense_rows * self.in_features
        )
        if self.heterogeneous_bands:
            scale_bits = sum(
                getattr(self, f"band_scales_{i}").numel() * getattr(self, f"band_scales_{i}").element_size() * 8
                for i in range(self._srd_band_count)
            )
        else:
            scale_bits = self.scales.numel() * self.scales.element_size() * 8
        if self.dense_scales is not None:
            scale_bits += self.dense_scales.numel() * self.dense_scales.element_size() * 8
        extra_bits = 0
        for vec in (self.s_in, self.su, self.sv):
            if vec is not None:
                extra_bits += vec.numel() * vec.element_size() * 8
        return (payload_bits + float(scale_bits + extra_bits)) / total_weights

    def extra_repr(self) -> str:
        return (
            f"num_experts={self.num_experts}, in_features={self.in_features}, "
            f"out_features={self.out_features}, dmode={self.dmode}, "
            f"scale_mode={self.scale_mode!r}, had=({self.had_k},{self.had_n}), "
            f"dense_rows={self.dense_rows}, bpw={self.effective_bpw():.4f}"
        )


class SRDExperts(nn.Module):
    """Drop-in packed SRD replacement for 3D fused MoE expert banks.

    Stores logically split ``gate_proj [E, I, H]``, ``up_proj [E, I, H]``, and
    ``down_proj [E, H, I]`` as three :class:`SRDStackedLinear` submodules so
    Hadamard rotation and N-banding never mix SiLU gate vs linear up statistics.
    """

    def __init__(
        self,
        gate_proj: SRDStackedLinear,
        up_proj: SRDStackedLinear,
        down_proj: SRDStackedLinear,
        *,
        act_name: str = "silu",
        act_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    ) -> None:
        super().__init__()
        if not (gate_proj.num_experts == up_proj.num_experts == down_proj.num_experts):
            raise ValueError("gate_proj, up_proj, and down_proj must have matching num_experts")
        self.num_experts = int(gate_proj.num_experts)
        self.hidden_dim = int(gate_proj.in_features)
        self.intermediate_dim = int(gate_proj.out_features)
        self.act_name = str(act_name)
        self.act_fn = act_fn if act_fn is not None else _resolve_activation_fn(self.act_name)
        self.gate_proj = gate_proj
        self.up_proj = up_proj
        self.down_proj = down_proj

    @classmethod
    def from_quantized_lists(
        cls,
        gate_list: Sequence[QuantizedSRDWeight],
        up_list: Sequence[QuantizedSRDWeight],
        down_list: Sequence[QuantizedSRDWeight],
        tp_biased_u32: np.ndarray | torch.Tensor,
        *,
        act_name: str = "silu",
        act_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    ) -> "SRDExperts":
        return cls(
            SRDStackedLinear.from_quantized_list(gate_list, tp_biased_u32),
            SRDStackedLinear.from_quantized_list(up_list, tp_biased_u32),
            SRDStackedLinear.from_quantized_list(down_list, tp_biased_u32),
            act_name=act_name,
            act_fn=act_fn,
        )

    def effective_bpw(self) -> float:
        w_g = float(self.gate_proj.num_experts * self.gate_proj.out_features * self.gate_proj.in_features)
        w_u = float(self.up_proj.num_experts * self.up_proj.out_features * self.up_proj.in_features)
        w_d = float(self.down_proj.num_experts * self.down_proj.out_features * self.down_proj.in_features)
        return (
            w_g * self.gate_proj.effective_bpw()
            + w_u * self.up_proj.effective_bpw()
            + w_d * self.down_proj.effective_bpw()
        ) / (w_g + w_u + w_d)

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        final_hidden_states = torch.zeros_like(hidden_states)
        with torch.no_grad():
            expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1)
            expert_mask = expert_mask.permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

        for expert_idx_t in expert_hit:
            expert_idx = int(expert_idx_t[0].item())
            if expert_idx == self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
            current_state = hidden_states[token_idx]
            gate = self.gate_proj.forward_expert(expert_idx, current_state)
            up = self.up_proj.forward_expert(expert_idx, current_state)
            current_hidden_states = self.act_fn(gate) * up
            current_hidden_states = self.down_proj.forward_expert(expert_idx, current_hidden_states)
            current_hidden_states = current_hidden_states * top_k_weights[token_idx, top_k_pos, None]
            final_hidden_states.index_add_(0, token_idx, current_hidden_states.to(final_hidden_states.dtype))

        return final_hidden_states

    def extra_repr(self) -> str:
        return (
            f"num_experts={self.num_experts}, hidden_dim={self.hidden_dim}, "
            f"intermediate_dim={self.intermediate_dim}, act={self.act_name!r}, "
            f"bpw={self.effective_bpw():.4f}"
        )
