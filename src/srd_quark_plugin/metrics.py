"""Repository-ordered FP64 aggregations and distortion metrics for SRD.

All floating-point reductions use ascending FP64 order via
:mod:`srd_quark_plugin.numeric` (backed by the bundled compiled OpenMP CPU
kernel ``kernels/ordered_sum_kernel_cpu.cpp``) so results never depend on
vendor BLAS / ``Tensor.sum()`` reduction order.
"""
from __future__ import annotations

import math
from typing import Dict

import numpy as np
import torch

from .numeric import sum64, sum64_rows

__all__ = [
    "sum64",
    "sum64_rows",
    "block_mse",
    "layer_mse",
    "layer_nmse",
    "sqnr_db",
    "effective_bits",
    "paired_difference",
]


def block_mse(x: np.ndarray | torch.Tensor, recon: np.ndarray | torch.Tensor) -> np.ndarray:
    """Per-row MSE using ordered ascending FP64 row sums."""
    xt = torch.as_tensor(x, dtype=torch.float64)
    rt = torch.as_tensor(recon, dtype=torch.float64)
    diff = xt - rt
    row_sums = sum64_rows(diff * diff)
    return (row_sums / float(xt.shape[-1])).cpu().numpy()


def layer_mse(x: np.ndarray | torch.Tensor, recon: np.ndarray | torch.Tensor) -> float:
    """Scalar MSE over all elements using ordered FP64 row sums then outer sum64."""
    xt = torch.as_tensor(x, dtype=torch.float64)
    rt = torch.as_tensor(recon, dtype=torch.float64)
    diff = (xt - rt).reshape(-1, int(xt.shape[-1]))
    row_sums = sum64_rows(diff * diff)
    return sum64(row_sums) / float(xt.numel())


def layer_nmse(x: np.ndarray | torch.Tensor, recon: np.ndarray | torch.Tensor, eps: float = 1e-20) -> float:
    """Normalized MSE ``||x - recon||_2^2 / ||x||_2^2`` via ordered FP64 sums."""
    xt = torch.as_tensor(x, dtype=torch.float64)
    rt = torch.as_tensor(recon, dtype=torch.float64)
    x2d = xt.reshape(-1, int(xt.shape[-1]))
    d2d = (xt - rt).reshape(-1, int(xt.shape[-1]))
    err_energy = sum64(sum64_rows(d2d * d2d))
    sig_energy = sum64(sum64_rows(x2d * x2d))
    return err_energy / max(sig_energy, eps)


def sqnr_db(x: np.ndarray | torch.Tensor, recon: np.ndarray | torch.Tensor, eps: float = 1e-20) -> float:
    """Signal-to-quantization-noise ratio in dB via ordered FP64 sums."""
    nmse = layer_nmse(x, recon, eps=eps)
    if nmse <= 0.0:
        return float("inf")
    return -10.0 * math.log10(nmse)


def effective_bits(mse_value: float) -> float:
    """Gaussian rate-distortion effective bits ``-0.5 * log2(MSE)``."""
    return -0.5 * math.log2(mse_value) if mse_value > 0.0 else float("inf")


def paired_difference(a: np.ndarray, b: np.ndarray) -> Dict[str, float]:
    """Paired difference statistics with 95% CI using ordered FP64 sums."""
    a_f = np.asarray(a, dtype=np.float64)
    b_f = np.asarray(b, dtype=np.float64)
    if a_f.shape != b_f.shape:
        raise ValueError("block counts differ; paired test invalid")
    d = a_f - b_f
    n = d.size
    mean = sum64(d) / n
    var = sum64((d - mean) ** 2) / (n - 1) if n > 1 else 0.0
    se = math.sqrt(var / n)
    return {
        "mean": mean,
        "se": se,
        "ci95_low": mean - 1.96 * se,
        "ci95_high": mean + 1.96 * se,
        "n": int(n),
        "significant": bool(abs(mean) > 1.96 * se),
    }
