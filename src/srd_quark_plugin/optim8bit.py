"""Memory-efficient optimizers for full-parameter STE QAD on 32 GB GPUs.

Provides two zero-dependency, ROCm/HIP-native PyTorch optimizers:
  * :class:`Blockwise8BitAdamW` (first choice): blockwise 8-bit quantized first
    moment ``m`` (signed ``int8``, per-2048-element absmax) and sqrt-compressed
    second moment ``v`` (``uint8`` on ``sqrt(v)``, 1:65,025 dynamic range),
    updated in fixed-size FP32 chunks (bounded transient VRAM) with unbiased
    IEEE-754 stochastic rounding when writing back to BF16 parameters.
    Static optimizer state footprint is **~2.004 bytes/param** (vs 8 bytes/param
    for FP32 AdamW, saving ~75 GB across 12.6B parameters).
  * :class:`MemoryEfficientAdafactor` (fallback): factored row/column second
    moment with RMS-scaled step clipping and BF16 stochastic rounding
    (**~0.01 bytes/param** for 2D matrices).
"""
from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Optional, Tuple

import torch
from torch.optim import Optimizer

__all__ = [
    "Blockwise8BitAdamW",
    "MemoryEfficientAdafactor",
    "stochastic_round_bf16_",
]


def _fp32_to_bf16_stochastic(src_f32: torch.Tensor) -> torch.Tensor:
    """Round FP32 tensor to BF16 using unbiased IEEE-754 stochastic rounding.

    Adding a uniform 16-bit integer in ``[0, 65535]`` to the FP32 bit pattern
    and truncating the lower 16 bits preserves exact expectation ``E[sr(x)] = x``
    so sub-ULP BF16 optimizer steps (e.g. ``lr=2e-5`` on ``|w| ~ 0.02``) do not
    stall to zero. Finite-only clamp guards against Inf/NaN bit overflow.
    """
    x = src_f32.contiguous()
    if x.numel() == 0:
        return x.to(dtype=torch.bfloat16)
    bits = x.view(torch.int32)
    # Uniform random integer in [0, 65535]
    rand16 = torch.randint(0, 1 << 16, bits.shape, device=bits.device, dtype=torch.int32)
    # Guard against exponent=0xFE carrying into Inf (0xFF) as well as existing Inf/NaN.
    is_safe = (bits & 0x7F800000) < 0x7F000000
    rounded_bits = torch.where(is_safe, (bits + rand16) & -65536, bits)
    return rounded_bits.view(torch.float32).to(dtype=torch.bfloat16)


@torch.no_grad()
def stochastic_round_bf16_(dst_bf16: torch.Tensor, src_f32: torch.Tensor) -> torch.Tensor:
    """In-place stochastic rounding copy from FP32 ``src_f32`` into BF16 ``dst_bf16``."""
    dst_bf16.copy_(_fp32_to_bf16_stochastic(src_f32))
    return dst_bf16


class Blockwise8BitAdamW(Optimizer):
    """Blockwise 8-bit AdamW with chunked FP32 updates and BF16 stochastic rounding.

    Parameters
    ----------
    params:
        Iterable of parameters or param-group dicts.
    lr:
        Learning rate (default ``2e-5``).
    betas:
        Adam momentum coefficients ``(beta1, beta2)`` (default ``(0.9, 0.95)``).
    eps:
        Numerical denominator epsilon (default ``1e-8``).
    weight_decay:
        Decoupled weight decay coefficient (default ``0.0``).
    block_size:
        Quantization block size for per-block absmax scaling (default ``2048``).
    chunk_blocks:
        Number of blocks processed at once in FP32 during ``step()`` (default
        ``2048`` blocks = ``4,194,304`` elements ≈ 32 MB transient scratch).
    min_8bit_numel:
        Parameters with fewer elements than this threshold (e.g., 1D norms,
        scales, biases) keep exact FP32 AdamW states for zero quantization noise
        at negligible memory cost (default ``65536``).
    stochastic_rounding:
        When ``True`` (default), BF16 parameters are updated via unbiased
        stochastic rounding so sub-ULP steps accumulate accurately.
    """

    def __init__(
        self,
        params: Iterable[Any],
        lr: float = 2e-5,
        betas: Tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        *,
        block_size: int = 256,
        chunk_blocks: int = 16384,
        min_8bit_numel: int = 65536,
        stochastic_rounding: bool = True,
        state_on_cpu: bool = False,
        fp32_master_on_cpu: bool = False,
    ) -> None:
        if lr < 0.0:
            raise ValueError(f"Invalid lr: {lr}")
        if not (0.0 <= betas[0] < 1.0 and 0.0 <= betas[1] < 1.0):
            raise ValueError(f"Invalid betas: {betas}")
        if eps <= 0.0:
            raise ValueError(f"Invalid eps: {eps}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay: {weight_decay}")
        if block_size <= 0 or chunk_blocks <= 0:
            raise ValueError("block_size and chunk_blocks must be positive")
        defaults = dict(
            lr=float(lr),
            betas=(float(betas[0]), float(betas[1])),
            eps=float(eps),
            weight_decay=float(weight_decay),
            block_size=int(block_size),
            chunk_blocks=int(chunk_blocks),
            min_8bit_numel=int(min_8bit_numel),
            stochastic_rounding=bool(stochastic_rounding),
            state_on_cpu=bool(state_on_cpu),
            fp32_master_on_cpu=bool(fp32_master_on_cpu),
        )
        super().__init__(params, defaults)

    def state_bytes(self) -> Dict[str, int]:
        """Return total optimizer state bytes grouped by device string."""
        totals: Dict[str, int] = {}
        for st in self.state.values():
            for v in st.values():
                if isinstance(v, torch.Tensor):
                    key = str(v.device)
                    totals[key] = totals.get(key, 0) + v.numel() * v.element_size()
        return totals

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = float(group["lr"])
            beta1, beta2 = group["betas"]
            eps = float(group["eps"])
            wd = float(group["weight_decay"])
            bs = int(group["block_size"])
            chunk_blocks = int(group["chunk_blocks"])
            min_8bit = int(group["min_8bit_numel"])
            use_sr = bool(group["stochastic_rounding"])
            state_on_cpu = bool(group["state_on_cpu"])
            fp32_master_on_cpu = bool(group["fp32_master_on_cpu"])

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                if grad.is_sparse:
                    raise RuntimeError("Blockwise8BitAdamW does not support sparse gradients")

                state = self.state[p]
                numel = int(p.numel())
                use_8bit = numel >= min_8bit
                state_dev = torch.device("cpu") if (state_on_cpu and use_8bit) else p.device
                use_bf16_master = bool(fp32_master_on_cpu and use_8bit and p.dtype == torch.bfloat16)

                if len(state) == 0:
                    state["step"] = 0
                    state["is_8bit"] = use_8bit
                    if use_8bit:
                        n_blocks = (numel + bs - 1) // bs
                        state["m_q"] = torch.zeros((numel,), dtype=torch.int8, device=state_dev)
                        state["m_s"] = torch.zeros((n_blocks,), dtype=torch.float32, device=state_dev)
                        # Store sqrt(v) in uint8 [0..255] -> squares dynamic range to ~65,025x
                        state["v_sqrt_q"] = torch.zeros((numel,), dtype=torch.uint8, device=state_dev)
                        state["v_sqrt_s"] = torch.zeros((n_blocks,), dtype=torch.float32, device=state_dev)
                        if use_bf16_master:
                            # Scaled FP16 arithmetic residual ((w_f32 - w_bf16) * 1024) on CPU:
                            # 2 B/param, 0 GPU VRAM, full ~23-bit precision across +/-/0 crossings, 0 SR noise.
                            state["master_res_f16"] = torch.zeros((numel,), dtype=torch.float16, device="cpu")
                    else:
                        state["exp_avg"] = torch.zeros((numel,), dtype=torch.float32, device=p.device)
                        state["exp_avg_sq"] = torch.zeros((numel,), dtype=torch.float32, device=p.device)

                state["step"] += 1
                step_t = int(state["step"])
                bc1 = 1.0 - (beta1 ** step_t)
                bc2 = 1.0 - (beta2 ** step_t)
                step_size = lr / bc1
                inv_sqrt_bc2 = 1.0 / math.sqrt(bc2)

                p_flat = p.view(-1)
                g_flat = grad.reshape(-1)

                if not state["is_8bit"]:
                    m = state["exp_avg"]
                    v = state["exp_avg_sq"]
                    g32 = g_flat.to(dtype=torch.float32)
                    m.mul_(beta1).add_(g32, alpha=1.0 - beta1)
                    v.mul_(beta2).addcmul_(g32, g32, value=1.0 - beta2)
                    denom = (v.sqrt() * inv_sqrt_bc2).add_(eps)
                    w32 = p_flat.to(dtype=torch.float32)
                    if wd != 0.0:
                        w32.mul_(1.0 - lr * wd)
                    w32.addcdiv_(m, denom, value=-step_size)
                    if p.dtype == torch.bfloat16 and use_sr:
                        stochastic_round_bf16_(p_flat, w32)
                    else:
                        p_flat.copy_(w32.to(dtype=p.dtype))
                    continue

                m_q: torch.Tensor = state["m_q"]
                m_s: torch.Tensor = state["m_s"]
                v_q: torch.Tensor = state["v_sqrt_q"]
                v_s: torch.Tensor = state["v_sqrt_s"]
                master_res: Optional[torch.Tensor] = state.get("master_res_f16")
                on_fp32_chunk = getattr(p, "_on_fp32_chunk", None)
                n_blocks = int(m_s.shape[0])

                for b0 in range(0, n_blocks, chunk_blocks):
                    b1 = min(n_blocks, b0 + chunk_blocks)
                    e0 = b0 * bs
                    e1 = min(numel, b1 * bs)
                    n_cur = e1 - e0
                    nb = b1 - b0

                    # Pad tail chunk to whole blocks only if e1 != b1 * bs
                    pad = nb * bs - n_cur

                    g_c = g_flat[e0:e1].to(dtype=torch.float32)
                    if master_res is not None:
                        res_f32 = master_res[e0:e1].to(device=p.device, dtype=torch.float32) * (1.0 / 1024.0)
                        w_c = p_flat[e0:e1].to(dtype=torch.float32) + res_f32
                        del res_f32
                    else:
                        w_c = p_flat[e0:e1].to(dtype=torch.float32)

                    if pad == 0:
                        ms_c = m_s[b0:b1].to(device=p.device).unsqueeze(1)
                        vs_c = v_s[b0:b1].to(device=p.device).unsqueeze(1)
                        mq_f = m_q[e0:e1].to(device=p.device, dtype=torch.float32).view(nb, bs) * (1.0 / 127.0)
                        # Inverse signed-sqrt companding: m = sign(q) * q^2 * m_amax
                        m_c = (mq_f * mq_f.abs() * ms_c).view(n_cur)
                        vq_f = v_q[e0:e1].to(device=p.device, dtype=torch.float32).view(nb, bs) * (1.0 / 255.0)
                        # Inverse 4th-root companding: sqrt(v) = q^2 * sqrt_v_amax
                        v_sqrt_c = (vq_f * vq_f * vs_c).view(n_cur)
                        del mq_f, vq_f
                    else:
                        ms_c = m_s[b0:b1].to(device=p.device).repeat_interleave(bs)[:n_cur]
                        vs_c = v_s[b0:b1].to(device=p.device).repeat_interleave(bs)[:n_cur]
                        mq_f = m_q[e0:e1].to(device=p.device, dtype=torch.float32) * (1.0 / 127.0)
                        m_c = mq_f * mq_f.abs() * ms_c
                        vq_f = v_q[e0:e1].to(device=p.device, dtype=torch.float32) * (1.0 / 255.0)
                        v_sqrt_c = vq_f * vq_f * vs_c
                        del mq_f, vq_f

                    v_c = v_sqrt_c * v_sqrt_c
                    del v_sqrt_c

                    # Exact FP32 AdamW update in chunk
                    m_c.mul_(beta1).add_(g_c, alpha=1.0 - beta1)
                    v_c.mul_(beta2).addcmul_(g_c, g_c, value=1.0 - beta2)
                    v_sqrt_new = v_c.clamp_min(0.0).sqrt_()
                    del v_c

                    denom = (v_sqrt_new * inv_sqrt_bc2).add_(eps)
                    if wd != 0.0:
                        w_c.mul_(1.0 - lr * wd)
                    w_c.addcdiv_(m_c, denom, value=-step_size)
                    del denom

                    if on_fp32_chunk is not None:
                        on_fp32_chunk(e0, e1, w_c)

                    if master_res is not None:
                        # Deterministic round-to-nearest BF16 on GPU + scaled FP16 arithmetic residual on CPU
                        w_bf16 = w_c.to(dtype=torch.bfloat16)
                        p_flat[e0:e1].copy_(w_bf16)
                        res_scaled = ((w_c - w_bf16.to(dtype=torch.float32)) * 1024.0).clamp(-65504.0, 65504.0)
                        master_res[e0:e1] = res_scaled.to(dtype=torch.float16).to(device="cpu")
                        del w_bf16, res_scaled
                    elif p.dtype == torch.bfloat16 and use_sr:
                        stochastic_round_bf16_(p_flat[e0:e1], w_c)
                    else:
                        p_flat[e0:e1].copy_(w_c.to(dtype=p.dtype))
                    del w_c, g_c

                    # Re-quantize m (signed-sqrt int8 [-127, 127]) and sqrt(v) (sqrt uint8 [0, 255]) per block
                    if pad == 0:
                        m_blk = m_c.view(nb, bs)
                        v_blk = v_sqrt_new.view(nb, bs)
                    else:
                        m_blk = torch.zeros((nb * bs,), dtype=torch.float32, device=p.device)
                        m_blk[:n_cur] = m_c
                        m_blk = m_blk.view(nb, bs)
                        v_blk = torch.zeros((nb * bs,), dtype=torch.float32, device=p.device)
                        v_blk[:n_cur] = v_sqrt_new
                        v_blk = v_blk.view(nb, bs)

                    m_amax = m_blk.abs().amax(dim=1)  # [nb]
                    m_inv = 1.0 / m_amax.clamp_min(1e-30).unsqueeze(1)
                    m_norm = (m_blk.abs() * m_inv).clamp(0.0, 1.0).sqrt_()
                    m_q_blk = torch.round(torch.copysign(m_norm, m_blk) * 127.0).clamp(-127.0, 127.0).to(dtype=torch.int8)
                    m_s[b0:b1] = m_amax.to(device=m_s.device)
                    m_q[e0:e1] = m_q_blk.view(-1)[:n_cur].to(device=m_q.device)

                    v_amax = v_blk.amax(dim=1)  # [nb], non-negative
                    v_inv = 1.0 / v_amax.clamp_min(1e-30).unsqueeze(1)
                    v_norm = (v_blk * v_inv).clamp(0.0, 1.0).sqrt_()
                    v_q_blk = torch.round(v_norm * 255.0).clamp(0.0, 255.0).to(dtype=torch.uint8)
                    v_s[b0:b1] = v_amax.to(device=v_s.device)
                    v_q[e0:e1] = v_q_blk.view(-1)[:n_cur].to(device=v_q.device)

                    del m_c, v_sqrt_new, m_blk, v_blk, m_norm, v_norm, m_q_blk, v_q_blk

        return loss


class MemoryEfficientAdafactor(Optimizer):
    """Factored-second-moment Adafactor fallback with BF16 stochastic rounding.

    Uses ``O(N + K)`` optimizer state for 2D weight matrices (instead of ``O(N * K)``),
    requiring ~0.01 bytes/param on GPU. Intended as the low-VRAM fallback if
    :class:`Blockwise8BitAdamW` ever exceeds GPU headroom.
    """

    def __init__(
        self,
        params: Iterable[Any],
        lr: float = 2e-5,
        beta2_decay: float = -0.8,
        eps: Tuple[float, float] = (1e-30, 1e-3),
        clip_threshold: float = 1.0,
        weight_decay: float = 0.0,
        *,
        stochastic_rounding: bool = True,
    ) -> None:
        if lr < 0.0:
            raise ValueError(f"Invalid lr: {lr}")
        defaults = dict(
            lr=float(lr),
            beta2_decay=float(beta2_decay),
            eps=(float(eps[0]), float(eps[1])),
            clip_threshold=float(clip_threshold),
            weight_decay=float(weight_decay),
            stochastic_rounding=bool(stochastic_rounding),
        )
        super().__init__(params, defaults)

    def state_bytes(self) -> Dict[str, int]:
        totals: Dict[str, int] = {}
        for st in self.state.values():
            for v in st.values():
                if isinstance(v, torch.Tensor):
                    key = str(v.device)
                    totals[key] = totals.get(key, 0) + v.numel() * v.element_size()
        return totals

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = float(group["lr"])
            beta2_decay = float(group["beta2_decay"])
            eps1, _eps2 = group["eps"]
            clip_thr = float(group["clip_threshold"])
            wd = float(group["weight_decay"])
            use_sr = bool(group["stochastic_rounding"])

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                state = self.state[p]
                factored = p.ndim >= 2

                if len(state) == 0:
                    state["step"] = 0
                    if factored:
                        state["exp_avg_sq_row"] = torch.zeros(p.shape[:-1], dtype=torch.float32, device=p.device)
                        state["exp_avg_sq_col"] = torch.zeros(
                            p.shape[:-2] + p.shape[-1:], dtype=torch.float32, device=p.device
                        )
                    else:
                        state["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)

                state["step"] += 1
                step_t = int(state["step"])
                beta2 = 1.0 - (step_t ** beta2_decay)
                beta2 = min(max(beta2, 0.0), 0.999)

                g32 = grad.to(dtype=torch.float32)
                g_sq = g32 * g32 + eps1

                if factored:
                    r_sq: torch.Tensor = state["exp_avg_sq_row"]
                    c_sq: torch.Tensor = state["exp_avg_sq_col"]
                    r_sq.mul_(beta2).add_(g_sq.mean(dim=-1), alpha=1.0 - beta2)
                    c_sq.mul_(beta2).add_(g_sq.mean(dim=-2), alpha=1.0 - beta2)
                    r_factor = (r_sq / r_sq.mean(dim=-1, keepdim=True).clamp_min(eps1)).rsqrt_().unsqueeze(-1)
                    c_factor = c_sq.rsqrt().unsqueeze(-2)
                    update = g32 * r_factor * c_factor
                else:
                    v_sq: torch.Tensor = state["exp_avg_sq"]
                    v_sq.mul_(beta2).add_(g_sq, alpha=1.0 - beta2)
                    update = g32 * v_sq.rsqrt()

                rms = float(update.pow(2).mean().sqrt().item())
                if rms > clip_thr:
                    update.div_(rms / clip_thr)

                w32 = p.to(dtype=torch.float32)
                if wd != 0.0:
                    w32.mul_(1.0 - lr * wd)
                w32.add_(update, alpha=-lr)

                if p.dtype == torch.bfloat16 and use_sr:
                    stochastic_round_bf16_(p, w32)
                else:
                    p.copy_(w32.to(dtype=p.dtype))

                del g32, g_sq, update, w32

        return loss
