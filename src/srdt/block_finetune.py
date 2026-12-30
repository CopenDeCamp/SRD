"""PoC 1: Block-output-MSE continuous parameter finetuning for SRD.

Fixes all discrete codes (``weight_payload`` / ``q_i8`` / ``dense_q_i8`` and
``inv_row_perm``) and optimizes only the continuous scale parameters
(``scales`` / ``band_scales``, ``dense_scales``, and optional ``su`` / ``sv``)
via scale-invariant log-multiplier parameterization
(``param_eff = param_init * exp(delta)``, initialized at ``delta = 0``) against
the FP decoder-block output using Adam + CosineAnnealingLR, guarded by a strict
post-rounding ``sum64`` non-degradation check.
"""
from __future__ import annotations

import ctypes
import math
from dataclasses import replace
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .codec import decode_srd_gpu, decode_srd_numpy
from .config import SRDConfig
from .metrics import layer_mse, layer_nmse, sqnr_db, sum64
from .rotation import _cast_rot_scale, sylvester_hadamard, unrotate_weight
from .scaling import QuantizedSRDWeight, _cast_scale_dtype, dequantize_scaled_codes

__all__ = [
    "finetune_decoder_block",
]

# Bound log-multiplier delta into [-2.0, 2.0] (~[0.135x, 7.39x] of initial scale)
# so multiplicative scales stay well-conditioned and finite in FP16/FP32.
_MAX_LOG_MULT = 2.0


def _set_submodule(root: nn.Module, dotted_name: str, new_module: nn.Module) -> None:
    parts = dotted_name.split(".")
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], new_module)


def _clamp_rot_preserving_sign_and_zero(
    val: torch.Tensor,
    orig: torch.Tensor,
) -> torch.Tensor:
    """Clamp magnitude into ``[1e-4, 65504]`` while preserving original sign & exact zeros."""
    zero_mask = orig.abs() < 1e-30
    sign = torch.where(orig >= 0.0, torch.ones_like(orig), -torch.ones_like(orig))
    clamped = sign * val.abs().clamp(min=1e-4, max=65504.0)
    return torch.where(zero_mask, torch.zeros_like(clamped), clamped)


class _TunableSRDLinear(nn.Module):
    """Differentiable wrapper over a fixed-code ``QuantizedSRDWeight``.

    All tunable continuous scales use log-multiplier parameterization:
    ``effective = orig * exp(delta)`` with ``delta`` initialized to zero.
    This makes Adam ``lr`` scale-invariant across ``scales`` (~1e-4..1e-2) and
    ``su``/``sv`` (~1.0), preserves exact signs and exact zeros of ``su``/``sv``,
    and makes ``weight_decay`` regularize toward the initial LDLQ/scale-refit
    values instead of shrinking scales toward zero.
    """

    def __init__(
        self,
        q: QuantizedSRDWeight,
        tp_biased_u32: np.ndarray,
        *,
        bias: Optional[torch.Tensor],
        tune_rot_scales: bool,
        device: torch.device,
        lib: Optional[ctypes.CDLL] = None,
    ) -> None:
        super().__init__()
        N, K = int(q.w_hat.shape[0]), int(q.w_hat.shape[1])
        self.out_features = N
        self.in_features = K
        self.scale_mode = str(q.scale_mode)
        self.group_size = int(q.group_size)
        self.had_k = int(q.had_k)
        self.had_n = int(q.had_n)
        self.dmode = int(q.dmode)
        self.tune_rot_scales = bool(tune_rot_scales)
        self.heterogeneous_bands = q.band_scales is not None
        self.band_meta = q.band_meta

        self.dense_rows = int(q.dense_q_i8.shape[0]) if q.dense_q_i8 is not None else 0
        self.srd_rows = N - self.dense_rows

        # Decode fixed SRD payloads once into an int8 buffer on `device`.
        if self.srd_rows > 0:
            pay_np = np.ascontiguousarray(q.payloads, dtype=np.uint32)
            if device.type == "cuda":
                pay_d = torch.from_numpy(pay_np.view(np.int32).copy()).to(device=device).contiguous()
                tp_d = torch.from_numpy(
                    np.ascontiguousarray(tp_biased_u32, dtype=np.uint32).view(np.int32).copy()
                ).to(device=device).contiguous()
                q_i8 = decode_srd_gpu(pay_d, tp_d, self.dmode, lib=lib).reshape(self.srd_rows, K)
            else:
                q_np = decode_srd_numpy(pay_np, tp_biased_u32, self.dmode).reshape(self.srd_rows, K)
                q_i8 = torch.from_numpy(q_np.copy()).to(device=device)
            self.register_buffer("q_i8", q_i8.contiguous())
        else:
            self.register_buffer("q_i8", torch.empty((0, K), dtype=torch.int8, device=device))

        if self.dense_rows > 0 and q.dense_q_i8 is not None and q.dense_scales is not None:
            dq_t = torch.from_numpy(np.ascontiguousarray(q.dense_q_i8, dtype=np.int8).copy()).to(device)
            self.register_buffer("dense_q_i8", dq_t)
            ds_t = torch.from_numpy(np.asarray(q.dense_scales, dtype=np.float32).copy()).to(device)
            self.register_buffer("orig_dense_scales", ds_t)
            self.dense_scale_delta: Optional[nn.Parameter] = nn.Parameter(torch.zeros_like(ds_t))
        else:
            self.register_buffer("dense_q_i8", None)
            self.register_buffer("orig_dense_scales", None)
            self.dense_scale_delta = None

        self._orig_band_scales: List[torch.Tensor] = []
        if self.heterogeneous_bands and q.band_scales is not None:
            self.register_buffer("orig_scales", None)
            self.scale_delta: Optional[nn.Parameter] = None
            deltas: List[nn.Parameter] = []
            for idx, bs in enumerate(q.band_scales):
                bs_t = torch.from_numpy(np.asarray(bs, dtype=np.float32).copy()).to(device)
                self.register_buffer(f"orig_band_scale_{idx}", bs_t)
                self._orig_band_scales.append(bs_t)
                deltas.append(nn.Parameter(torch.zeros_like(bs_t)))
            self.band_scale_deltas: Optional[nn.ParameterList] = nn.ParameterList(deltas)
        elif self.srd_rows > 0:
            sc_t = torch.from_numpy(np.asarray(q.scales, dtype=np.float32).copy()).to(device)
            self.register_buffer("orig_scales", sc_t)
            self.scale_delta = nn.Parameter(torch.zeros_like(sc_t))
            self.band_scale_deltas = None
        else:
            self.register_buffer("orig_scales", None)
            self.scale_delta = None
            self.band_scale_deltas = None

        if q.s_in is not None:
            self.register_buffer(
                "s_in",
                torch.from_numpy(np.asarray(q.s_in, dtype=torch.float32).copy()).to(device),
            )
        else:
            self.register_buffer("s_in", None)

        if q.inv_row_perm is not None:
            self.register_buffer(
                "inv_row_perm",
                torch.from_numpy(np.asarray(q.inv_row_perm, dtype=np.int64).copy()).to(device),
            )
        else:
            self.register_buffer("inv_row_perm", None)

        if q.act_mu is not None:
            self.register_buffer(
                "act_mu",
                torch.from_numpy(np.asarray(q.act_mu, dtype=np.float32).copy()).to(device),
            )
        else:
            self.register_buffer("act_mu", None)

        if q.mean_bias is not None:
            self.register_buffer(
                "mean_bias",
                torch.from_numpy(np.asarray(q.mean_bias, dtype=np.float32).copy()).to(device),
            )
        else:
            self.register_buffer("mean_bias", None)

        if bias is not None:
            self.register_buffer("bias_buf", bias.detach().to(device=device, dtype=torch.float32).clone())
        else:
            self.register_buffer("bias_buf", None)

        if q.su is not None:
            su_t = torch.from_numpy(np.asarray(q.su, dtype=np.float32).copy()).to(device)
            self.register_buffer("orig_su", su_t)
            if self.tune_rot_scales:
                self.su_delta: Optional[nn.Parameter] = nn.Parameter(torch.zeros_like(su_t))
            else:
                self.su_delta = None
        else:
            self.register_buffer("orig_su", None)
            self.su_delta = None

        if q.sv is not None:
            sv_t = torch.from_numpy(np.asarray(q.sv, dtype=np.float32).copy()).to(device)
            self.register_buffer("orig_sv", sv_t)
            if self.tune_rot_scales:
                self.sv_delta: Optional[nn.Parameter] = nn.Parameter(torch.zeros_like(sv_t))
            else:
                self.sv_delta = None
        else:
            self.register_buffer("orig_sv", None)
            self.sv_delta = None

        if self.had_k > 1:
            self.register_buffer(
                "h_k",
                sylvester_hadamard(self.had_k).to(device=device, dtype=torch.float32).contiguous(),
            )
        else:
            self.register_buffer("h_k", None)

        if self.had_n > 1:
            self.register_buffer(
                "h_n",
                sylvester_hadamard(self.had_n).to(device=device, dtype=torch.float32).contiguous(),
            )
        else:
            self.register_buffer("h_n", None)

    def _effective_dense_scales(self) -> Optional[torch.Tensor]:
        if self.orig_dense_scales is None or self.dense_scale_delta is None:
            return None
        return self.orig_dense_scales * torch.exp(self.dense_scale_delta)

    def _effective_scales(self) -> Optional[torch.Tensor]:
        if self.orig_scales is None or self.scale_delta is None:
            return None
        return self.orig_scales * torch.exp(self.scale_delta)

    def _effective_band_scale(self, rd_idx: int) -> torch.Tensor:
        assert self.band_scale_deltas is not None
        return self._orig_band_scales[rd_idx] * torch.exp(self.band_scale_deltas[rd_idx])

    def _effective_su(self) -> Optional[torch.Tensor]:
        if self.orig_su is None:
            return None
        if self.su_delta is None:
            return self.orig_su
        return self.orig_su * torch.exp(self.su_delta)

    def _effective_sv(self) -> Optional[torch.Tensor]:
        if self.orig_sv is None:
            return None
        if self.sv_delta is None:
            return self.orig_sv
        return self.orig_sv * torch.exp(self.sv_delta)

    def _assemble_srd_weight(self) -> torch.Tensor:
        if self.srd_rows == 0:
            return torch.empty((0, self.in_features), dtype=torch.float32, device=self.q_i8.device)

        q_f = self.q_i8.to(dtype=torch.float32)
        if not self.heterogeneous_bands or self.band_meta is None or self.band_scale_deltas is None:
            sc = self._effective_scales()
            assert sc is not None
            return self._apply_scale_mode(q_f, sc, self.scale_mode)

        parts: List[torch.Tensor] = []
        rd_idx = 0
        for b in self.band_meta:
            if b.get("is_dense_int8", False):
                continue
            s = int(b["start"]) - self.dense_rows
            e = int(b["end"]) - self.dense_rows
            parts.append(self._apply_scale_mode(q_f[s:e], self._effective_band_scale(rd_idx), str(b["scale_mode"])))
            rd_idx += 1
        return torch.cat(parts, dim=0)

    def _apply_scale_mode(self, q_f: torch.Tensor, scale: torch.Tensor, mode: str) -> torch.Tensor:
        rows, K = int(q_f.shape[0]), int(q_f.shape[1])
        if mode == "fixed":
            return q_f * scale.reshape(1, 1)
        if mode == "per_channel":
            return q_f * scale.reshape(rows, 1)
        if mode == "per_128":
            n_g = K // self.group_size
            return (q_f.reshape(rows, n_g, self.group_size) * scale.reshape(rows, n_g, 1)).reshape(rows, K)
        raise ValueError(f"Unknown scale_mode={mode!r}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        orig_dtype = x.dtype
        K = self.in_features
        N = self.out_features

        xf = x.reshape(-1, K).to(dtype=torch.float32)
        if self.act_mu is not None:
            xf = xf - self.act_mu.reshape(1, K)
        if self.s_in is not None:
            xf = xf / self.s_in.reshape(1, K)
        su_eff = self._effective_su()
        if su_eff is not None and self.had_k > 1 and self.h_k is not None:
            xf = (xf * su_eff.reshape(1, K)).reshape(-1, K // self.had_k, self.had_k)
            xf = F.linear(xf, self.h_k).reshape(-1, K)

        parts: List[torch.Tensor] = []
        ds_eff = self._effective_dense_scales()
        if self.dense_rows > 0 and self.dense_q_i8 is not None and ds_eff is not None:
            parts.append(self.dense_q_i8.to(dtype=torch.float32) * ds_eff.reshape(self.dense_rows, 1))
        if self.srd_rows > 0:
            parts.append(self._assemble_srd_weight())
        w_perm_rot = torch.cat(parts, dim=0) if len(parts) > 1 else parts[0]

        y = F.linear(xf, w_perm_rot)

        sv_eff = self._effective_sv()
        if sv_eff is not None and self.had_n > 1 and self.h_n is not None:
            y = F.linear(y.reshape(-1, N // self.had_n, self.had_n), self.h_n).reshape(-1, N)
            y = y * sv_eff.reshape(1, N)

        if self.inv_row_perm is not None:
            y = y.index_select(-1, self.inv_row_perm)

        if self.mean_bias is not None:
            y = y + self.mean_bias.reshape(1, N)

        if self.bias_buf is not None:
            y = y + self.bias_buf.reshape(1, N)

        return y.reshape(*orig_shape[:-1], N).to(dtype=orig_dtype)

    @torch.no_grad()
    def clamp_parameters_(self) -> None:
        if self.scale_delta is not None:
            self.scale_delta.data.clamp_(-_MAX_LOG_MULT, _MAX_LOG_MULT)
        if self.band_scale_deltas is not None:
            for p in self.band_scale_deltas:
                p.data.clamp_(-_MAX_LOG_MULT, _MAX_LOG_MULT)
        if self.dense_scale_delta is not None:
            self.dense_scale_delta.data.clamp_(-_MAX_LOG_MULT, _MAX_LOG_MULT)
        if self.su_delta is not None:
            self.su_delta.data.clamp_(-_MAX_LOG_MULT, _MAX_LOG_MULT)
        if self.sv_delta is not None:
            self.sv_delta.data.clamp_(-_MAX_LOG_MULT, _MAX_LOG_MULT)

    @torch.no_grad()
    def build_rounded_quantized(
        self,
        orig_q: QuantizedSRDWeight,
        *,
        scale_dtype: str,
        orig_w_cpu_f32: Optional[torch.Tensor],
        device: torch.device,
        math_mode: str,
    ) -> Optional[QuantizedSRDWeight]:
        """Round continuous parameters to ``scale_dtype`` and rebuild ``QuantizedSRDWeight``."""
        new_scales_np = orig_q.scales
        new_band_scales_np = orig_q.band_scales
        new_dense_scales_np = orig_q.dense_scales
        new_su_np = orig_q.su
        new_sv_np = orig_q.sv

        parts_cpu: List[torch.Tensor] = []

        ds_eff = self._effective_dense_scales()
        if self.dense_rows > 0 and self.dense_q_i8 is not None and ds_eff is not None:
            ds_raw = ds_eff.detach().to(device="cpu", dtype=torch.float32).clamp_min(1e-7)
            if not bool(torch.isfinite(ds_raw).all()):
                return None
            ds_cast = _cast_scale_dtype(ds_raw, scale_dtype)
            new_dense_scales_np = ds_cast.numpy().copy()
            dq_cpu = self.dense_q_i8.detach().cpu()
            parts_cpu.append(
                dq_cpu.to(dtype=torch.float32) * ds_cast.to(dtype=torch.float32).reshape(self.dense_rows, 1)
            )

        if self.srd_rows > 0:
            q_i8_cpu = self.q_i8.detach().cpu()
            if self.heterogeneous_bands and self.band_meta is not None and self.band_scale_deltas is not None:
                bs_np_list: List[np.ndarray] = []
                rd_parts: List[torch.Tensor] = []
                rd_idx = 0
                for b in self.band_meta:
                    if b.get("is_dense_int8", False):
                        continue
                    s_raw = self._effective_band_scale(rd_idx).detach().to(device="cpu", dtype=torch.float32).clamp_min(1e-7)
                    if not bool(torch.isfinite(s_raw).all()):
                        return None
                    s_cast = _cast_scale_dtype(s_raw, scale_dtype)
                    bs_np_list.append(s_cast.numpy().copy())
                    s0 = int(b["start"]) - self.dense_rows
                    s1 = int(b["end"]) - self.dense_rows
                    rd_parts.append(
                        dequantize_scaled_codes(
                            q_i8_cpu[s0:s1],
                            s_cast,
                            str(b["scale_mode"]),
                            self.group_size,
                            s_in=None,
                            dtype=torch.float32,
                        )
                    )
                    rd_idx += 1
                new_band_scales_np = bs_np_list
                if bs_np_list:
                    new_scales_np = bs_np_list[0].copy()
                parts_cpu.append(torch.cat(rd_parts, dim=0))
            else:
                sc_eff = self._effective_scales()
                if sc_eff is not None:
                    s_raw = sc_eff.detach().to(device="cpu", dtype=torch.float32).clamp_min(1e-7)
                    if not bool(torch.isfinite(s_raw).all()):
                        return None
                    s_cast = _cast_scale_dtype(s_raw, scale_dtype)
                    new_scales_np = s_cast.numpy().copy()
                    parts_cpu.append(
                        dequantize_scaled_codes(
                            q_i8_cpu,
                            s_cast,
                            self.scale_mode,
                            self.group_size,
                            s_in=None,
                            dtype=torch.float32,
                        )
                    )

        w_hat_work = torch.cat(parts_cpu, dim=0) if len(parts_cpu) > 1 else parts_cpu[0]

        su_cast_t: Optional[torch.Tensor] = None
        if self.orig_su is not None:
            if self.tune_rot_scales and self.su_delta is not None:
                su_raw = self._effective_su().detach().to(device="cpu", dtype=torch.float32)  # type: ignore[union-attr]
                if not bool(torch.isfinite(su_raw).all()):
                    return None
                su_clamped = _clamp_rot_preserving_sign_and_zero(su_raw, self.orig_su.detach().cpu())
                su_cast_t = _cast_rot_scale(su_clamped, scale_dtype)
                new_su_np = su_cast_t.numpy().copy()
            else:
                su_cast_t = torch.from_numpy(np.ascontiguousarray(orig_q.su).copy())

        sv_cast_t: Optional[torch.Tensor] = None
        if self.orig_sv is not None:
            if self.tune_rot_scales and self.sv_delta is not None:
                sv_raw = self._effective_sv().detach().to(device="cpu", dtype=torch.float32)  # type: ignore[union-attr]
                if not bool(torch.isfinite(sv_raw).all()):
                    return None
                sv_clamped = _clamp_rot_preserving_sign_and_zero(sv_raw, self.orig_sv.detach().cpu())
                sv_cast_t = _cast_rot_scale(sv_clamped, scale_dtype)
                new_sv_np = sv_cast_t.numpy().copy()
            else:
                sv_cast_t = torch.from_numpy(np.ascontiguousarray(orig_q.sv).copy())

        if self.had_k > 1 or self.had_n > 1:
            w_hat_perm = unrotate_weight(
                w_hat_work,
                su_cast_t,
                sv_cast_t,
                self.had_k,
                self.had_n,
                device=device if device.type == "cuda" else None,
                math_mode=math_mode,
            )
        else:
            w_hat_perm = w_hat_work

        if orig_q.inv_row_perm is not None:
            inv_perm_cpu = torch.from_numpy(np.asarray(orig_q.inv_row_perm, dtype=np.int64))
            w_hat_bal = w_hat_perm.index_select(0, inv_perm_cpu).contiguous()
        else:
            w_hat_bal = w_hat_perm.contiguous()

        if orig_q.s_in is not None:
            s_in_cpu = torch.from_numpy(np.asarray(orig_q.s_in, dtype=np.float32)).reshape(1, self.in_features)
            w_hat_cpu = (w_hat_bal / s_in_cpu).contiguous()
        else:
            w_hat_cpu = w_hat_bal.contiguous()

        if not bool(torch.isfinite(w_hat_cpu).all()):
            return None

        if orig_w_cpu_f32 is not None:
            mse_v = layer_mse(orig_w_cpu_f32, w_hat_cpu)
            nmse_v = layer_nmse(orig_w_cpu_f32, w_hat_cpu)
            sqnr_v = sqnr_db(orig_w_cpu_f32, w_hat_cpu)
        else:
            mse_v = float(orig_q.mse)
            nmse_v = float(orig_q.nmse)
            sqnr_v = float(orig_q.sqnr_db)

        return replace(
            orig_q,
            scales=new_scales_np,
            band_scales=new_band_scales_np,
            dense_scales=new_dense_scales_np,
            su=new_su_np,
            sv=new_sv_np,
            w_hat=w_hat_cpu,
            mse=mse_v,
            nmse=nmse_v,
            sqnr_db=sqnr_v,
        )


def _measure_block_output_mse(
    block: nn.Module,
    hiddens: Sequence[torch.Tensor],
    kwargs_list: Sequence[Mapping[str, Any]],
    fp_outputs: Sequence[torch.Tensor],
    call_block_fn: Callable[[nn.Module, torch.Tensor, Mapping[str, Any], torch.device], torch.Tensor],
    device: torch.device,
) -> float:
    """Measure decoder-block output MSE using strict deterministic ``sum64``."""
    total_se = 0.0
    total_elems = 0
    with torch.no_grad():
        for hs, kw, fp_y in zip(hiddens, kwargs_list, fp_outputs):
            y_q = call_block_fn(block, hs, kw, device)
            if not bool(torch.isfinite(y_q).all()):
                return float("inf")
            diff = (
                y_q.detach().to(device="cpu", dtype=torch.float64)
                - fp_y.detach().to(device="cpu", dtype=torch.float64)
            )
            total_se += float(sum64(diff * diff))
            total_elems += int(diff.numel())
    return total_se / float(max(1, total_elems))


def finetune_decoder_block(
    block: nn.Module,
    block_linears: Sequence[Tuple[str, str, nn.Linear]],
    quantized_weights: Mapping[str, QuantizedSRDWeight],
    hiddens: Sequence[torch.Tensor],
    kwargs_list: Sequence[Mapping[str, Any]],
    fp_outputs: Sequence[torch.Tensor],
    cfg: SRDConfig,
    device: torch.device,
    *,
    tp_biased_u32: np.ndarray,
    call_block_fn: Callable[[nn.Module, torch.Tensor, Mapping[str, Any], torch.device], torch.Tensor],
    orig_weights: Optional[Mapping[str, torch.Tensor]] = None,
    lib: Optional[ctypes.CDLL] = None,
) -> Tuple[Dict[str, QuantizedSRDWeight], Dict[str, Any]]:
    """Optimize continuous scales of quantized linears inside one decoder block.

    Returns ``(updated_quantized_weights, diagnostics)``. Always enforces a strict
    post-``scale_dtype``-rounding ``sum64`` non-degradation guard (rolls back if
    ``mse_after >= mse_before`` or any non-finite value occurs).
    """
    out_q: Dict[str, QuantizedSRDWeight] = dict(quantized_weights)
    target_linears = [
        (full_name, local_name, lin_mod)
        for full_name, local_name, lin_mod in block_linears
        if full_name in quantized_weights
    ]
    if not target_linears or not hiddens:
        return out_q, {"accepted": False, "mse_before": 0.0, "mse_after": 0.0, "gain_db": 0.0}

    # Optional deterministic evenly-strided batch subsampling for large calibration sets.
    if cfg.block_finetune_max_batches is not None and int(cfg.block_finetune_max_batches) < len(hiddens):
        k_sub = int(cfg.block_finetune_max_batches)
        n_all = len(hiddens)
        sub_idx = [int((i * n_all) // k_sub) for i in range(k_sub)]
        hiddens = [hiddens[i] for i in sub_idx]
        kwargs_list = [kwargs_list[i] for i in sub_idx]
        fp_outputs = [fp_outputs[i] for i in sub_idx]

    # 1. Measure baseline quantized block output MSE via strict sum64.
    mse_before = _measure_block_output_mse(block, hiddens, kwargs_list, fp_outputs, call_block_fn, device)
    if (not math.isfinite(mse_before)) or mse_before <= 0.0:
        return out_q, {
            "accepted": False,
            "mse_before": float(mse_before),
            "mse_after": float(mse_before),
            "gain_db": 0.0,
        }

    # 2. Freeze existing block parameters and install differentiable wrappers.
    saved_req_grad: List[Tuple[nn.Parameter, bool]] = [(p, bool(p.requires_grad)) for p in block.parameters()]
    for p, _ in saved_req_grad:
        p.requires_grad_(False)

    tunables: List[Tuple[str, str, nn.Linear, _TunableSRDLinear]] = []
    trainable_params: List[nn.Parameter] = []
    aborted = False

    try:
        for full_name, local_name, lin_mod in target_linears:
            tmod = _TunableSRDLinear(
                quantized_weights[full_name],
                tp_biased_u32,
                bias=lin_mod.bias,
                tune_rot_scales=cfg.block_finetune_tune_rot_scales,
                device=device,
                lib=lib,
            )
            _set_submodule(block, local_name, tmod)
            tunables.append((full_name, local_name, lin_mod, tmod))
            for p in tmod.parameters():
                if p.requires_grad:
                    trainable_params.append(p)

        if not trainable_params:
            return out_q, {
                "accepted": False,
                "mse_before": float(mse_before),
                "mse_after": float(mse_before),
                "gain_db": 0.0,
            }

        # 3. Adam + CosineAnnealingLR optimization over all calibration batches.
        steps = int(cfg.block_finetune_steps)
        opt = torch.optim.Adam(
            trainable_params,
            lr=float(cfg.block_finetune_lr),
            weight_decay=float(cfg.block_finetune_weight_decay),
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
        inv_n = 1.0 / float(len(hiddens))
        grad_clip = float(cfg.block_finetune_grad_clip)

        best_loss = float("inf")
        best_params: Optional[List[torch.Tensor]] = None

        for _step in range(steps):
            opt.zero_grad(set_to_none=True)
            step_ok = True
            step_loss_val = 0.0
            for hs, kw, fp_y in zip(hiddens, kwargs_list, fp_outputs):
                y_q = call_block_fn(block, hs, kw, device)
                target = fp_y.to(device=y_q.device, dtype=torch.float32)
                loss = F.mse_loss(y_q.to(dtype=torch.float32), target) * inv_n
                loss_v = float(loss.detach().item())
                if not math.isfinite(loss_v):
                    step_ok = False
                    break
                step_loss_val += loss_v
                loss.backward()
            if not step_ok:
                aborted = True
                break
            if step_loss_val < best_loss:
                best_loss = step_loss_val
                best_params = [p.detach().clone() for p in trainable_params]
            if grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(trainable_params, grad_clip)
            opt.step()
            sched.step()
            for _, _, _, tmod in tunables:
                tmod.clamp_parameters_()

        # Check final post-step loss and restore best iterate if final step overshot.
        if not aborted:
            final_loss_val = 0.0
            final_ok = True
            with torch.no_grad():
                for hs, kw, fp_y in zip(hiddens, kwargs_list, fp_outputs):
                    y_q = call_block_fn(block, hs, kw, device)
                    target = fp_y.to(device=y_q.device, dtype=torch.float32)
                    lv = float((F.mse_loss(y_q.to(dtype=torch.float32), target) * inv_n).item())
                    if not math.isfinite(lv):
                        final_ok = False
                        break
                    final_loss_val += lv
            if best_params is not None and ((not final_ok) or final_loss_val > best_loss):
                with torch.no_grad():
                    for p, bp in zip(trainable_params, best_params):
                        p.data.copy_(bp)

        # 4. Extract rounded QuantizedSRDWeight candidates while wrappers are still alive.
        cand_q: Dict[str, QuantizedSRDWeight] = {}
        if not aborted:
            for full_name, _local_name, _lin_mod, tmod in tunables:
                orig_w = orig_weights.get(full_name) if orig_weights is not None else None
                built = tmod.build_rounded_quantized(
                    quantized_weights[full_name],
                    scale_dtype=cfg.scale_dtype,
                    orig_w_cpu_f32=orig_w,
                    device=device,
                    math_mode=cfg.math_mode,
                )
                if built is None:
                    aborted = True
                    break
                cand_q[full_name] = built
    finally:
        # Always restore original nn.Linear modules and requires_grad flags.
        for _full_name, local_name, lin_mod, _tmod in tunables:
            _set_submodule(block, local_name, lin_mod)
        for p, rg in saved_req_grad:
            p.requires_grad_(rg)
        tunables.clear()

    if aborted or not cand_q:
        return out_q, {
            "accepted": False,
            "mse_before": float(mse_before),
            "mse_after": float(mse_before),
            "gain_db": 0.0,
        }

    # 5. Strict post-rounding non-degradation guard using sum64 MSE.
    with torch.no_grad():
        for full_name, _local_name, lin_mod in target_linears:
            q_new = cand_q[full_name]
            lin_mod.weight.data.copy_(q_new.w_hat.to(device=lin_mod.weight.device, dtype=lin_mod.weight.dtype))

    mse_after = _measure_block_output_mse(block, hiddens, kwargs_list, fp_outputs, call_block_fn, device)
    if math.isfinite(mse_after) and mse_after < mse_before:
        out_q.update(cand_q)
        gain_db = 10.0 * math.log10(mse_before / max(mse_after, 1e-30))
        return out_q, {
            "accepted": True,
            "mse_before": float(mse_before),
            "mse_after": float(mse_after),
            "gain_db": float(gain_db),
        }

    # Roll back to original quantized w_hat if not strictly improved.
    with torch.no_grad():
        for full_name, _local_name, lin_mod in target_linears:
            q_old = quantized_weights[full_name]
            lin_mod.weight.data.copy_(q_old.w_hat.to(device=lin_mod.weight.device, dtype=lin_mod.weight.dtype))

    return out_q, {
        "accepted": False,
        "mse_before": float(mse_before),
        "mse_after": float(mse_after),
        "gain_db": 0.0,
    }
