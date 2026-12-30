"""Output-sensitivity N-direction banding (lightweight YAQA output side).

Sorts output rows by descending sensitivity ``diag(H_O)[N]`` (deterministically
breaking ties by ascending original row index), aligns band slices to WMMA tile
width (default ``align=16``), and optionally keeps the highest-sensitivity top
slice as per-row Dense INT8 while assigning SRD presets (e.g. ``quality``,
``balanced``, ``fast``) across the remaining rows.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np
import torch

from .numeric import sum64

__all__ = [
    "VALID_SRD_ROW_ORDERS",
    "BandSpec",
    "NBandPlan",
    "build_n_bands",
    "compute_dense_int8_scales",
    "quantize_dense_int8_block",
    "quantize_dense_int8_rows",
    "resolve_n_band_align",
]

VALID_SRD_ROW_ORDERS: Tuple[str, ...] = ("orig", "desc")


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def resolve_n_band_align(
    had_n: int,
    n_band_align: Optional[int] = None,
    *,
    group_mult: Optional[int] = None,
    base_min: int = 16,
) -> int:
    """Resolve N-band grouping width ``a * h`` (integer ``h >= 1``) from lower bound ``a = had_n``.

    When ``had_n > 1`` (Hadamard enabled), the minimum grouping unit is ``a = had_n``
    so every precision band contains an integer multiple of complete ``had_n`` output
    Hadamard blocks. When ``had_n <= 1`` (unrotated), the minimum grouping unit is
    ``base_min`` (default ``16``, the gfx1201 WMMA N-tile width).
    """
    a = int(had_n) if int(had_n) > 1 else int(base_min)
    if a <= 0 or not _is_power_of_two(a):
        raise ValueError(f"Base N-band lower bound a must be a positive power of two, got {a}")
    if group_mult is not None:
        h = int(group_mult)
        if h < 1:
            raise ValueError(f"n_band_group_mult (h) must be an integer >= 1, got {group_mult}")
        align = a * h
        if n_band_align is not None and int(n_band_align) != align:
            raise ValueError(
                f"Conflicting n_band_align={n_band_align} and n_band_group_mult={h} "
                f"for lower bound a={a} (expected a * h = {align})"
            )
        return align
    if n_band_align is None:
        return a
    align = int(n_band_align)
    if align < a or (align % a != 0):
        raise ValueError(
            f"n_band_align={align} must be an integer multiple a * h (h >= 1) of lower bound a={a} "
            f"(e.g. {a}, {a * 2}, {a * 3}, ...)"
        )
    return align


@dataclass(frozen=True)
class BandSpec:
    """One contiguous row slice in sensitivity-sorted (permuted) order."""

    start: int
    end: int
    preset: str
    scale_mode: str
    is_dense_int8: bool = False

    @property
    def num_rows(self) -> int:
        return int(self.end - self.start)


@dataclass(frozen=True)
class NBandPlan:
    """Complete deterministic row permutation and band layout for a layer."""

    row_perm: np.ndarray        # [N] int64: permuted_row -> original_row
    inv_row_perm: np.ndarray    # [N] int64: original_row -> permuted_row
    bands: Tuple[BandSpec, ...]
    dense_rows: int
    align: int

    @property
    def srd_bands(self) -> Tuple[BandSpec, ...]:
        return tuple(b for b in self.bands if not b.is_dense_int8)

    @property
    def has_heterogeneous_scale_modes(self) -> bool:
        modes = {b.scale_mode for b in self.srd_bands}
        return len(modes) > 1

    @property
    def is_identity_perm(self) -> bool:
        n = int(self.row_perm.shape[0])
        return bool(np.array_equal(self.row_perm, np.arange(n, dtype=np.int64)))

    @property
    def needs_runtime_perm(self) -> bool:
        if self.is_identity_perm:
            return False
        return self.dense_rows > 0 or self.has_heterogeneous_scale_modes


def build_n_bands(
    sensitivity: torch.Tensor | np.ndarray,
    ratios: Sequence[float] = (0.15, 0.35, 0.50),
    align: int = 16,
    *,
    presets: Sequence[str] = ("quality", "balanced", "fast"),
    scale_modes: Sequence[str] = ("per_channel", "per_channel", "per_channel"),
    dense_top_frac: float = 0.02,
    band_widths: Optional[Sequence[int]] = None,
    outlier_score: Optional[torch.Tensor | np.ndarray] = None,
    dense_outlier_frac: float = 0.0,
    srd_row_order: str = "orig",
) -> NBandPlan:
    """Build deterministic WMMA-aligned N-direction bands from ``sensitivity``.

    When ``outlier_score`` is provided and ``dense_outlier_frac > 0`` (and
    ``0 < dense_rows < N``), reserves ``round(dense_rows * dense_outlier_frac)``
    slots inside the Dense INT8 top band for the highest data-independent weight
    outlier rows not already chosen by ``sensitivity``.

    ``srd_row_order`` controls the ordering of non-Dense SRD rows ``[dense_rows, N)``:
      * ``"orig"`` (default, Design A): restores original row index order across
        the SRD zone (avoiding clustering correlated/high-kurtosis rows into the
        same ``had_n`` Hadamard block, and producing an identity permutation with
        zero runtime permute when ``dense_rows == 0`` and scale modes are uniform).
        When multiple encoder ``presets`` are configured with a uniform scale mode,
        presets are assigned to ``align``-sized blocks ranked by each block's
        maximum row sensitivity and merged into contiguous :class:`BandSpec` runs.
        When scale modes are heterogeneous, rows are sorted ascending inside each
        scale-mode band.
      * ``"desc"`` (legacy): keeps all SRD rows in strict descending sensitivity
        order.
    """
    sens_t = torch.as_tensor(sensitivity, dtype=torch.float64).detach().cpu().reshape(-1)
    N = int(sens_t.numel())
    if N <= 0:
        raise ValueError(f"sensitivity must be non-empty, got shape {tuple(sens_t.shape)}")
    align = int(align)
    if align <= 0:
        raise ValueError(f"align must be positive, got {align}")
    srd_row_order_s = str(srd_row_order)
    if srd_row_order_s not in VALID_SRD_ROW_ORDERS:
        raise ValueError(
            f"Unknown srd_row_order={srd_row_order!r}; expected one of {VALID_SRD_ROW_ORDERS}"
        )
    dense_outlier_frac = float(dense_outlier_frac)
    if (not math.isfinite(dense_outlier_frac)) or not (0.0 <= dense_outlier_frac <= 1.0):
        raise ValueError(f"dense_outlier_frac must be in [0, 1], got {dense_outlier_frac}")
    if band_widths is not None:
        if not (len(band_widths) == len(presets) == len(scale_modes) >= 1):
            raise ValueError("band_widths, presets, and scale_modes must have equal non-zero length")
        width_vals = [int(w) for w in band_widths]
        for w in width_vals:
            if w < 0 or (w % align != 0):
                raise ValueError(
                    f"Each entry in band_widths must be a non-negative multiple of align={align}, got {width_vals}"
                )
        norm_ratios = []
    else:
        if not (len(ratios) == len(presets) == len(scale_modes) >= 1):
            raise ValueError("ratios, presets, and scale_modes must have equal non-zero length")
        ratio_vals = [float(r) for r in ratios]
        ratio_total = sum64(ratio_vals)
        if ratio_total <= 0.0:
            raise ValueError(f"ratios must sum to a positive number, got {ratios}")
        norm_ratios = [r / ratio_total for r in ratio_vals]
        width_vals = []

    # Stable descending sort: higher sensitivity first; ties broken by ascending original index.
    sens_np = sens_t.numpy()
    orig_idx = np.arange(N, dtype=np.int64)
    sens_order = np.lexsort((orig_idx, -sens_np)).astype(np.int64, copy=False)

    dense_top_frac = float(dense_top_frac)
    if dense_top_frac > 0.0:
        raw_dense = int(math.ceil(N * dense_top_frac))
        aligned_dense = ((raw_dense + align - 1) // align) * align
        dense_rows = min(N, max(align if N >= align else N, aligned_dense))
    else:
        dense_rows = 0

    if outlier_score is not None and dense_outlier_frac > 0.0 and 0 < dense_rows < N:
        out_t = torch.as_tensor(outlier_score, dtype=torch.float64).detach().cpu().reshape(-1)
        if int(out_t.numel()) != N:
            raise ValueError(
                f"outlier_score length {int(out_t.numel())} does not match sensitivity length {N}"
            )
        out_np = out_t.numpy()
        n_out = min(dense_rows, max(1, int(round(float(dense_rows) * dense_outlier_frac))))
        n_sens = dense_rows - n_out
        picked_sens = sens_order[:n_sens]
        picked_mask = np.zeros((N,), dtype=bool)
        picked_mask[picked_sens] = True
        rem_idx = np.flatnonzero(~picked_mask)
        out_rel = np.lexsort((rem_idx, -sens_np[rem_idx], -out_np[rem_idx]))
        picked_out = rem_idx[out_rel[:n_out]].astype(np.int64, copy=False)
        picked_mask[picked_out] = True
        dense_part = np.concatenate((picked_sens, picked_out)).astype(np.int64, copy=False)
        srd_desc = sens_order[~picked_mask[sens_order]]
    else:
        dense_part = sens_order[:dense_rows]
        srd_desc = sens_order[dense_rows:]

    # Compute target row counts per SRD band spec (used by both "desc" and "orig").
    srd_n = N - dense_rows
    if band_widths is not None:
        total_w = int(sum(width_vals))
        if total_w != srd_n:
            raise ValueError(
                f"sum(band_widths)={total_w} must equal N - dense_rows = {N} - {dense_rows} = {srd_n}"
            )
        band_counts = list(width_vals)
    else:
        band_counts = []
        cursor = dense_rows
        cum_ratio = 0.0
        n_bands = len(norm_ratios)
        for idx in range(n_bands):
            cum_ratio += norm_ratios[idx]
            if idx == n_bands - 1:
                end = N
            else:
                target = int(round((cum_ratio * float(N)) / float(align))) * align
                end = max(cursor, min(N, target))
            band_counts.append(int(end - cursor))
            cursor = end
        if cursor < N:
            band_counts[-1] += int(N - cursor)

    active_scale_modes = {str(scale_modes[i]) for i, c in enumerate(band_counts) if c > 0}
    het_scale_modes = len(active_scale_modes) > 1

    bands: list[BandSpec] = []
    if dense_rows > 0:
        bands.append(
            BandSpec(
                start=0,
                end=dense_rows,
                preset="dense_int8",
                scale_mode="per_channel",
                is_dense_int8=True,
            )
        )

    if srd_n == 0:
        row_perm = dense_part.astype(np.int64, copy=False)
    elif srd_row_order_s == "orig" and not het_scale_modes:
        # Design A: keep all SRD rows in original ascending order to prevent Hadamard clustering.
        srd_orig = np.sort(srd_desc).astype(np.int64, copy=False)
        row_perm = np.concatenate((dense_part, srd_orig)).astype(np.int64, copy=False)

        uniform_scale_mode = next(iter(active_scale_modes))
        active_presets = [str(presets[i]) for i, c in enumerate(band_counts) if c > 0]
        if len(set(active_presets)) <= 1:
            bands.append(
                BandSpec(
                    start=dense_rows,
                    end=N,
                    preset=active_presets[0] if active_presets else str(presets[-1]),
                    scale_mode=uniform_scale_mode,
                    is_dense_int8=False,
                )
            )
        else:
            # Assign presets to align-sized blocks by descending block-max sensitivity,
            # preserving original row order inside [dense_rows, N) and merging adjacent runs.
            blk_starts = list(range(0, srd_n, align))
            blk_ends = [min(srd_n, s + align) for s in blk_starts]
            n_blks = len(blk_starts)
            blk_scores = np.array(
                [float(sens_np[srd_orig[s:e]].max()) for s, e in zip(blk_starts, blk_ends)],
                dtype=np.float64,
            )
            blk_order = np.lexsort((np.arange(n_blks, dtype=np.int64), -blk_scores))
            blk_presets: list[str] = [str(presets[-1])] * n_blks

            b_cursor = 0
            for idx, cnt in enumerate(band_counts):
                if cnt <= 0:
                    continue
                if idx == len(band_counts) - 1:
                    take_blks = n_blks - b_cursor
                else:
                    take_blks = min(n_blks - b_cursor, (cnt + align - 1) // align)
                for b_id in blk_order[b_cursor : b_cursor + take_blks]:
                    blk_presets[int(b_id)] = str(presets[idx])
                b_cursor += take_blks

            run_start = 0
            run_preset = blk_presets[0]
            for bi in range(1, n_blks):
                if blk_presets[bi] != run_preset:
                    bands.append(
                        BandSpec(
                            start=dense_rows + blk_starts[run_start],
                            end=dense_rows + blk_ends[bi - 1],
                            preset=run_preset,
                            scale_mode=uniform_scale_mode,
                            is_dense_int8=False,
                        )
                    )
                    run_start = bi
                    run_preset = blk_presets[bi]
            bands.append(
                BandSpec(
                    start=dense_rows + blk_starts[run_start],
                    end=N,
                    preset=run_preset,
                    scale_mode=uniform_scale_mode,
                    is_dense_int8=False,
                )
            )
    else:
        # Either legacy "desc" ordering or heterogeneous scale modes (which keep high-sensitivity
        # rows grouped into their dedicated scale-mode band, sorting ascending within each band for "orig").
        srd_parts: list[np.ndarray] = []
        cursor = dense_rows
        rel = 0
        for idx, cnt in enumerate(band_counts):
            if cnt <= 0:
                continue
            seg = srd_desc[rel : rel + cnt]
            if srd_row_order_s == "orig":
                seg = np.sort(seg)
            srd_parts.append(seg)
            bands.append(
                BandSpec(
                    start=cursor,
                    end=cursor + cnt,
                    preset=str(presets[idx]),
                    scale_mode=str(scale_modes[idx]),
                    is_dense_int8=False,
                )
            )
            cursor += cnt
            rel += cnt
        row_perm = np.concatenate((dense_part, *srd_parts)).astype(np.int64, copy=False)

    inv_row_perm = np.empty((N,), dtype=np.int64)
    inv_row_perm[row_perm] = orig_idx

    return NBandPlan(
        row_perm=row_perm,
        inv_row_perm=inv_row_perm,
        bands=tuple(bands),
        dense_rows=dense_rows,
        align=align,
    )


def compute_dense_int8_scales(
    W_rows: torch.Tensor,
    *,
    scale_dtype: str = "fp16",
    eps: float = 1e-8,
) -> torch.Tensor:
    """Compute per-row symmetric INT8 scales ``amax / 127`` in ``scale_dtype``."""
    w32 = W_rows.detach().to(device="cpu", dtype=torch.float32)
    amax = w32.abs().amax(dim=1).clamp_min(eps)
    s = (amax / 127.0).clamp_min(1e-7)
    if scale_dtype == "fp16":
        return s.to(dtype=torch.float16)
    return s.to(dtype=torch.float32)


def quantize_dense_int8_block(
    W_block: torch.Tensor,
    scales: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantize a ``[M, B]`` weight slice with precomputed per-row INT8 ``scales[M]``."""
    w32 = W_block.detach().to(device="cpu", dtype=torch.float32)
    s32 = scales.detach().to(device="cpu", dtype=torch.float32).reshape(-1, 1)
    q_i8 = torch.round(w32 / s32).clamp(-127.0, 127.0).to(dtype=torch.int8)
    w_hat = q_i8.to(dtype=torch.float32) * s32
    return q_i8, w_hat


def quantize_dense_int8_rows(
    W_rows: torch.Tensor,
    *,
    scale_dtype: str = "fp16",
    eps: float = 1e-8,
) -> Tuple[np.ndarray, np.ndarray, torch.Tensor]:
    """Quantize ``[M, K]`` rows as per-row symmetric INT8 (``q_i8``, ``scales``, ``w_hat``)."""
    scales = compute_dense_int8_scales(W_rows, scale_dtype=scale_dtype, eps=eps)
    q_i8, w_hat = quantize_dense_int8_block(W_rows, scales)
    return q_i8.numpy().copy(), scales.numpy().copy(), w_hat
