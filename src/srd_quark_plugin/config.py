"""Configuration dataclass for SRD Quark algorithm plugin."""
from __future__ import annotations

import fnmatch
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace as dc_replace
from typing import Any, TypeVar

from .banding import VALID_SRD_ROW_ORDERS, resolve_n_band_align
from .numeric import VALID_MATH_MODES, validate_math_mode
from .rotation import validate_hadamard_pair
from .sensitivity import VALID_N_BAND_SENSITIVITY_MODES, VALID_OUTLIER_METRICS

T = TypeVar("T", bound="SRDConfig")


@dataclass(eq=True)
class _ConfigBase:
    name: str = ""

    @classmethod
    def from_dict(cls: type[T], data: dict[str, Any]) -> T:
        return cls(**data)

    def update_from_dict(self, data: dict[str, Any]) -> None:
        for k, v in data.items():
            setattr(self, k, v)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


ALLOWED_LAYER_OVERRIDE_KEYS: frozenset[str] = frozenset(
    {
        "preset",
        "scale_mode",
        "hadamard_k",
        "hadamard_n",
        "use_act_whitening",
        "n_band_ratios",
        "n_band_widths",
        "n_band_presets",
        "n_band_scale_modes",
        "n_band_align",
        "n_band_group_mult",
        "n_band_dense_top_frac",
        "n_band_dense_outlier_frac",
        "n_band_outlier_metric",
        "n_band_sensitivity_mode",
        "n_band_srd_row_order",
        "scale_refit",
        "ldlq_damp",
        "ldlq_scale_grid",
        "ldlq_intra_block_hessian_weight",
        "ldlq_weighted_refine_m",
    }
)


def _normalize_pattern_tuple(raw: Any) -> tuple[str, ...]:
    if isinstance(raw, str):
        pats = (raw,)
    elif isinstance(raw, Sequence) and not isinstance(raw, (bytes, bytearray)):
        pats = tuple(str(p) for p in raw)
    else:
        raise ValueError(f"layer_overrides 'pattern' must be a string or sequence of strings, got {raw!r}")
    if not pats or any(not p.strip() for p in pats):
        raise ValueError(f"layer_overrides 'pattern' must be non-empty string(s), got {raw!r}")
    for p in pats:
        if p.startswith("re:"):
            try:
                re.compile(p[3:])
            except re.error as exc:
                raise ValueError(f"Invalid regex in layer_overrides pattern {p!r}: {exc}") from exc
    return pats


def match_layer_pattern(layer_name: str, pattern: str | Sequence[str]) -> bool:
    """Return ``True`` if ``layer_name`` matches any glob or ``re:<regex>`` pattern."""
    pats = (pattern,) if isinstance(pattern, str) else pattern
    for pat in pats:
        if pat.startswith("re:"):
            if re.search(pat[3:], layer_name) is not None:
                return True
        else:
            if fnmatch.fnmatchcase(layer_name, pat):
                return True
    return False


def _normalize_override_entry(raw_entry: Any) -> dict[str, Any]:
    if not isinstance(raw_entry, Mapping):
        raise ValueError(f"Each entry in layer_overrides must be a mapping, got {type(raw_entry).__name__}")
    if "pattern" not in raw_entry:
        raise ValueError(f"Each entry in layer_overrides must contain a 'pattern' key, got {dict(raw_entry)!r}")
    pats = _normalize_pattern_tuple(raw_entry["pattern"])
    entry: dict[str, Any] = {"pattern": pats}
    for k, v in raw_entry.items():
        if k == "pattern":
            continue
        if k not in ALLOWED_LAYER_OVERRIDE_KEYS:
            raise ValueError(
                f"Unsupported layer_overrides key {k!r}; allowed keys: {sorted(ALLOWED_LAYER_OVERRIDE_KEYS)}"
            )
        if k in ("n_band_ratios", "ldlq_scale_grid") and v is not None:
            entry[k] = tuple(float(x) for x in v)
        elif k == "n_band_widths" and v is not None:
            entry[k] = tuple(int(x) for x in v)
        elif k in ("n_band_presets", "n_band_scale_modes") and v is not None:
            entry[k] = tuple(str(x) for x in v)
        elif k in ("hadamard_k", "hadamard_n", "n_band_align", "n_band_group_mult", "ldlq_weighted_refine_m") and v is not None:
            entry[k] = int(v)
        elif k in ("n_band_dense_top_frac", "n_band_dense_outlier_frac", "ldlq_damp") and v is not None:
            entry[k] = float(v)
        elif k in ("scale_refit", "ldlq_intra_block_hessian_weight", "use_act_whitening") and v is not None:
            entry[k] = bool(v)
        else:
            entry[k] = v
    if len(entry) <= 1:
        raise ValueError(f"layer_overrides entry for {pats!r} specifies no override fields")
    return entry


@dataclass
class SRDConfig(_ConfigBase):
    """Configuration for :class:`~srd_quark_plugin.processor.SRDProcessor`.

    Inherits Quark's ``BaseAlgoConfig`` when Quark is importable so ``QuarkAlgorithm``
    registration and ``QConfig`` JSON serialization work natively.
    """

    name: str = "srd"

    # Codec settings
    dmode: int = 0                  # 0: raw0 (1.875 inst/w, fastest), 1: raw2
    preset: str = "balanced"        # "quality" | "balanced" | "fast"
    base_scale: float | None = None  # Defaults to PRESETS[raw0|raw2]["scale_fp16"]
    sp: float | None = None          # Defaults to PRESETS[raw0|raw2]["sp"]

    # Scaling strategy
    # - "per_channel": per-output-channel FP16/FP32 s_out[N] + optional per-input-channel s_in[K]
    # - "per_128":     per-group FP16 scale[N, K // group_size] (4.125 bpw when group_size=128)
    # - "fixed":       global scalar base_scale
    scale_mode: str = "per_channel"
    scale_dtype: str = "fp16"       # "fp16" | "fp32" for stored s_out / group scales
    group_size: int = 128           # Must be a multiple of 32 when scale_mode == "per_128"

    # Optional per-input-channel balancing s_in[K] (AWQ/SmoothQuant style):
    # W_bal = W * s_in[None, :], runtime divides activation x / s_in (or folds back in offline mode).
    use_s_in: bool = False
    act_scale_alpha: float = 0.5
    s_in_clip_min: float = 0.25
    s_in_clip_max: float = 4.0

    # Phase 1: Hadamard rotation + scale refit / grid / auto-alpha (all opt-in)
    # Allowed active (hadamard_k, hadamard_n) pairs:
    #   (128,128), (128,64), (128,32), (128,16), (64,64), (64,32), (64,16)
    use_hadamard: bool = False
    hadamard_k: int = 128
    hadamard_n: int = 128           # Chosen from the 7 allowed (had_k, had_n) pairs
    hadamard_seed: int = 2026
    hadamard_rms_scale: bool = True  # Fold channel RMS into su/sv (False = {-1,+1} signs only)
    # §2 Activation preprocessing for W4A8: Mean-sub (mu / mean_bias) + clamped sqrt(sigma) whitening
    use_act_whitening: bool = False
    act_whitening_clamp_ratio: float = 0.05
    act_whitening_min_sigma_floor: float = 1e-4
    scale_refit: bool = False
    scale_grid: tuple[float, ...] | None = None
    scale_grid_sample_rows: int | None = None
    s_in_auto_alpha: bool = False
    s_in_alpha_candidates: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75)

    # Phase 2: 32-column block LDLQ (input Hessian H_I error propagation)
    use_ldlq: bool = False
    ldlq_damp: float = 0.01
    ldlq_block_size: int = 32       # Multiple of 32 (default 32)
    # Opt-in GPU rocSOLVER FP64 Cholesky inside block_ldl (~30x faster at K=17408).
    # Parity with CPU LAPACK Cholesky is empirical (~1e-16 / 1 ULP, not bit-exact),
    # so this defaults to False. All ordered mm64/sum64 GPU paths remain bit-exact
    # and active automatically whenever device is CUDA/HIP.
    ldlq_gpu_cholesky: bool = False
    # PoC 2: LDLQ pre-scale grid search + intra-block diagonal Hessian weighted encode (opt-in)
    ldlq_scale_grid: tuple[float, ...] | None = None
    ldlq_scale_grid_sample_rows: int = 64
    ldlq_intra_block_hessian_weight: bool = False
    ldlq_weighted_refine_m: int = 8

    # Linear-algebra math mode (defaults to strict bit-exact ascending FP64):
    # - "exact":     (default) 0-ULP bit-exact ascending non-FMA FP64 reductions/GEMMs
    #                via ordered_sum_{cpu,hip} / ordered_gemm_{cpu,hip}.
    # - "fast_fp64": (opt-in, empirical parity ~1e-14) order-relaxed native BLAS/rocBLAS
    #                FP64 FMA/Split-K GEMM, batched bmm, native sum, and GPU FP64 Cholesky.
    # - "fast_fp32": (opt-in, empirical parity ~1e-6, ~50x faster on RDNA 4) order-relaxed
    #                native BLAS/rocBLAS FP32 GEMM/bmm/Cholesky (with automatic FP64 fallback
    #                on Cholesky failure and FP64 scalar/streaming accumulators).
    math_mode: str = "exact"

    # Phase 3: Output sensitivity diag(H_O) N-direction banding (lightweight YAQA)
    # Grouping unit is a * h (integer h >= 1) with lower bound a = hadamard_n
    # (or 16 when use_hadamard=False). Specify either n_band_group_mult (h) or
    # n_band_align (a * h); leaving both None defaults to a (h = 1).
    use_n_banding: bool = False
    n_band_ratios: tuple[float, ...] = (0.15, 0.35, 0.50)
    n_band_widths: tuple[int, ...] | None = None
    n_band_presets: tuple[str, ...] = ("quality", "balanced", "fast")
    n_band_scale_modes: tuple[str, ...] = ("per_channel", "per_channel", "per_channel")
    n_band_align: int | None = None
    n_band_group_mult: int | None = None
    n_band_dense_top_frac: float = 0.02
    n_band_dense_outlier_frac: float = 0.0
    n_band_outlier_metric: str = "kurtosis_max"
    n_band_sensitivity_mode: str = "yaqa_loss"
    n_band_srd_row_order: str = "orig"
    sensitivity_path: str | None = None

    # Optional per-layer overrides matched in order (last match wins per key).
    # Each entry is a dict with "pattern" (glob or "re:<regex>", string or tuple of strings)
    # plus one or more keys from ALLOWED_LAYER_OVERRIDE_KEYS.
    layer_overrides: tuple[dict[str, Any], ...] = ()

    # PoC 1: Block output MSE continuous-parameter finetuning (opt-in)
    use_block_finetune: bool = False
    block_finetune_steps: int = 40
    block_finetune_lr: float = 1e-3
    block_finetune_tune_rot_scales: bool = True
    block_finetune_weight_decay: float = 0.0
    block_finetune_grad_clip: float = 1.0
    block_finetune_max_batches: int | None = None

    # Codebook management
    codebook_path: str | None = None
    codebook_seed: int = 1103
    codebook_samples: int = 4_000_000
    codebook_iters: int = 60

    # Post-quantization model representation
    # - "offline": write dequantized weights back into nn.Linear (Quark/HF drop-in)
    # - "packed":  replace nn.Linear with packed SRDLinear (4.000 payload bpw)
    mode: str = "offline"
    use_wmma: bool = False          # Enable fused gfx1201 WMMA INT8 path inside SRDLinear.forward

    # Layer selection & calibration
    include_layers: list[str] | None = None
    exclude_layers: list[str] | None = None
    calib_batches: int | None = 8
    max_calib_tokens: int = 4096

    # Execution & export
    device: str = "cuda:0"
    batch_blocks: int = 65536
    export_dir: str | None = None
    verbose: bool = False

    def __post_init__(self) -> None:
        # Normalize tuple fields deserialized from JSON lists.
        if self.scale_grid is not None:
            self.scale_grid = tuple(float(v) for v in self.scale_grid)
        if self.ldlq_scale_grid is not None:
            self.ldlq_scale_grid = tuple(float(v) for v in self.ldlq_scale_grid)
        self.s_in_alpha_candidates = tuple(float(v) for v in self.s_in_alpha_candidates)
        self.n_band_ratios = tuple(float(v) for v in self.n_band_ratios)
        if self.n_band_widths is not None:
            self.n_band_widths = tuple(int(v) for v in self.n_band_widths)
        self.n_band_presets = tuple(str(v) for v in self.n_band_presets)
        self.n_band_scale_modes = tuple(str(v) for v in self.n_band_scale_modes)
        if self.layer_overrides:
            self.layer_overrides = tuple(_normalize_override_entry(e) for e in self.layer_overrides)
        else:
            self.layer_overrides = ()

        if self.dmode not in (0, 1):
            raise ValueError(f"dmode must be 0 (raw0) or 1 (raw2), got {self.dmode}")
        if self.preset not in ("quality", "balanced", "fast"):
            raise ValueError(f"Unknown preset={self.preset!r}")
        if self.scale_mode not in ("per_channel", "per_128", "fixed"):
            raise ValueError(f"Unknown scale_mode={self.scale_mode!r}")
        if self.scale_dtype not in ("fp16", "fp32"):
            raise ValueError(f"scale_dtype must be 'fp16' or 'fp32', got {self.scale_dtype!r}")
        if self.scale_mode == "per_128" and (self.group_size <= 0 or self.group_size % 32 != 0):
            raise ValueError(f"group_size must be a positive multiple of 32, got {self.group_size}")
        if self.mode not in ("offline", "packed"):
            raise ValueError(f"mode must be 'offline' or 'packed', got {self.mode!r}")
        if not (0.0 <= self.act_scale_alpha <= 1.0):
            raise ValueError(f"act_scale_alpha must be in [0, 1], got {self.act_scale_alpha}")
        if not (0.0 < self.s_in_clip_min <= self.s_in_clip_max):
            raise ValueError(
                f"Invalid s_in clip bounds [{self.s_in_clip_min}, {self.s_in_clip_max}]"
            )
        if self.batch_blocks < 1:
            raise ValueError(f"batch_blocks must be >= 1, got {self.batch_blocks}")
        self.math_mode = validate_math_mode(self.math_mode)

        # Phase 1 validations
        if not _is_power_of_two(int(self.hadamard_k)):
            raise ValueError(f"hadamard_k must be a positive power of two, got {self.hadamard_k}")
        if not _is_power_of_two(int(self.hadamard_n)):
            raise ValueError(f"hadamard_n must be a positive power of two, got {self.hadamard_n}")
        if self.use_hadamard:
            validate_hadamard_pair(int(self.hadamard_k), int(self.hadamard_n))
        if not (0.0 < float(self.act_whitening_clamp_ratio) <= 1.0):
            raise ValueError(
                f"act_whitening_clamp_ratio must be in (0, 1], got {self.act_whitening_clamp_ratio}"
            )
        if float(self.act_whitening_min_sigma_floor) <= 0.0:
            raise ValueError(
                f"act_whitening_min_sigma_floor must be > 0, got {self.act_whitening_min_sigma_floor}"
            )
        if self.scale_grid is not None:
            if len(self.scale_grid) == 0 or any((not math.isfinite(v)) or v <= 0.0 for v in self.scale_grid):
                raise ValueError(f"scale_grid must contain positive finite floats, got {self.scale_grid}")
        if self.scale_grid_sample_rows is not None and int(self.scale_grid_sample_rows) < 1:
            raise ValueError(f"scale_grid_sample_rows must be >= 1, got {self.scale_grid_sample_rows}")
        if len(self.s_in_alpha_candidates) == 0 or any(
            (not math.isfinite(v)) or not (0.0 <= v <= 1.0) for v in self.s_in_alpha_candidates
        ):
            raise ValueError(
                f"s_in_alpha_candidates must be values in [0, 1], got {self.s_in_alpha_candidates}"
            )

        # Phase 2 validations
        if (not math.isfinite(float(self.ldlq_damp))) or float(self.ldlq_damp) < 0.0:
            raise ValueError(f"ldlq_damp must be finite and >= 0, got {self.ldlq_damp}")
        if int(self.ldlq_block_size) <= 0 or int(self.ldlq_block_size) % 32 != 0:
            raise ValueError(f"ldlq_block_size must be a positive multiple of 32, got {self.ldlq_block_size}")
        if self.ldlq_scale_grid is not None:
            if len(self.ldlq_scale_grid) == 0 or any(
                (not math.isfinite(v)) or v <= 0.0 for v in self.ldlq_scale_grid
            ):
                raise ValueError(
                    f"ldlq_scale_grid must contain positive finite floats, got {self.ldlq_scale_grid}"
                )
        if int(self.ldlq_scale_grid_sample_rows) < 1:
            raise ValueError(
                f"ldlq_scale_grid_sample_rows must be >= 1, got {self.ldlq_scale_grid_sample_rows}"
            )
        if not (1 <= int(self.ldlq_weighted_refine_m) <= 8):
            raise ValueError(
                f"ldlq_weighted_refine_m must be in [1, 8], got {self.ldlq_weighted_refine_m}"
            )

        # PoC 1 validations
        if int(self.block_finetune_steps) < 1:
            raise ValueError(f"block_finetune_steps must be >= 1, got {self.block_finetune_steps}")
        if (not math.isfinite(float(self.block_finetune_lr))) or float(self.block_finetune_lr) <= 0.0:
            raise ValueError(f"block_finetune_lr must be positive finite, got {self.block_finetune_lr}")
        if (not math.isfinite(float(self.block_finetune_weight_decay))) or float(self.block_finetune_weight_decay) < 0.0:
            raise ValueError(
                f"block_finetune_weight_decay must be finite and >= 0, got {self.block_finetune_weight_decay}"
            )
        if (not math.isfinite(float(self.block_finetune_grad_clip))) or float(self.block_finetune_grad_clip) < 0.0:
            raise ValueError(
                f"block_finetune_grad_clip must be finite and >= 0, got {self.block_finetune_grad_clip}"
            )
        if self.block_finetune_max_batches is not None and int(self.block_finetune_max_batches) < 1:
            raise ValueError(
                f"block_finetune_max_batches must be >= 1 or None, got {self.block_finetune_max_batches}"
            )

        # Phase 3 validations
        base_had_n = int(self.hadamard_n) if self.use_hadamard else 1
        resolved_align = resolve_n_band_align(
            base_had_n, self.n_band_align, group_mult=self.n_band_group_mult
        )
        if (not math.isfinite(float(self.n_band_dense_top_frac))) or not (
            0.0 <= float(self.n_band_dense_top_frac) <= 1.0
        ):
            raise ValueError(
                f"n_band_dense_top_frac must be in [0, 1], got {self.n_band_dense_top_frac}"
            )
        if (not math.isfinite(float(self.n_band_dense_outlier_frac))) or not (
            0.0 <= float(self.n_band_dense_outlier_frac) <= 1.0
        ):
            raise ValueError(
                f"n_band_dense_outlier_frac must be in [0, 1], got {self.n_band_dense_outlier_frac}"
            )
        if str(self.n_band_outlier_metric) not in VALID_OUTLIER_METRICS:
            raise ValueError(
                f"Unknown n_band_outlier_metric={self.n_band_outlier_metric!r}; "
                f"expected one of {VALID_OUTLIER_METRICS}"
            )
        if str(self.n_band_sensitivity_mode) not in VALID_N_BAND_SENSITIVITY_MODES:
            raise ValueError(
                f"Unknown n_band_sensitivity_mode={self.n_band_sensitivity_mode!r}; "
                f"expected one of {VALID_N_BAND_SENSITIVITY_MODES}"
            )
        if str(self.n_band_srd_row_order) not in VALID_SRD_ROW_ORDERS:
            raise ValueError(
                f"Unknown n_band_srd_row_order={self.n_band_srd_row_order!r}; "
                f"expected one of {VALID_SRD_ROW_ORDERS}"
            )
        if self.n_band_widths is not None:
            if not (len(self.n_band_widths) == len(self.n_band_presets) == len(self.n_band_scale_modes) >= 1):
                raise ValueError(
                    "n_band_widths, n_band_presets, and n_band_scale_modes must have equal non-zero length"
                )
            for w in self.n_band_widths:
                if w < 0 or (w % resolved_align != 0):
                    raise ValueError(
                        f"Each entry in n_band_widths must be a non-negative multiple of "
                        f"band_align={resolved_align} (a * h), got {self.n_band_widths}"
                    )
        else:
            if not (len(self.n_band_ratios) == len(self.n_band_presets) == len(self.n_band_scale_modes) >= 1):
                raise ValueError(
                    "n_band_ratios, n_band_presets, and n_band_scale_modes must have equal non-zero length"
                )
            if any((not math.isfinite(r)) or r <= 0.0 for r in self.n_band_ratios):
                raise ValueError(f"n_band_ratios must be positive finite floats, got {self.n_band_ratios}")
        for p in self.n_band_presets:
            if p not in ("quality", "balanced", "fast"):
                raise ValueError(f"Unknown preset {p!r} in n_band_presets")
        for sm in self.n_band_scale_modes:
            if sm not in ("per_channel", "per_128", "fixed"):
                raise ValueError(f"Unknown scale_mode {sm!r} in n_band_scale_modes")
            if sm == "per_128" and (self.group_size <= 0 or self.group_size % 32 != 0):
                raise ValueError(f"group_size must be a positive multiple of 32 for per_128 band, got {self.group_size}")

        # Eagerly validate every per-layer override rule against this base config.
        for ov in self.layer_overrides:
            ov_fields = {k: v for k, v in ov.items() if k != "pattern"}
            dc_replace(self, layer_overrides=(), **ov_fields)

    def resolve_for_layer(self, layer_name: str) -> SRDConfig:
        """Return effective :class:`SRDConfig` for ``layer_name`` after applying matching ``layer_overrides``."""
        if not self.layer_overrides or not layer_name:
            return self
        merged: dict[str, Any] = {}
        for ov in self.layer_overrides:
            if match_layer_pattern(layer_name, ov["pattern"]):
                for k, v in ov.items():
                    if k != "pattern":
                        merged[k] = v
        if not merged:
            return self
        return dc_replace(self, layer_overrides=(), **merged)

    def all_referenced_presets(self) -> tuple[str, ...]:
        """Return all encoder presets referenced by this config and any ``layer_overrides``."""
        seen: list[str] = []

        def _add(p: str) -> None:
            ps = str(p)
            if ps not in seen:
                seen.append(ps)

        _add(self.preset)
        if self.use_n_banding:
            for p in self.n_band_presets:
                _add(p)
        for ov in self.layer_overrides:
            if "preset" in ov and ov["preset"] is not None:
                _add(ov["preset"])
            if "n_band_presets" in ov and ov["n_band_presets"] is not None:
                for p in ov["n_band_presets"]:
                    _add(p)
        return tuple(seen)

    def resolved_base_scale(self) -> float:
        from .codec import PRESETS

        if self.base_scale is not None:
            return float(self.base_scale)
        return float(PRESETS["raw0" if self.dmode == 0 else "raw2"]["scale_fp16"])

    def resolved_sp(self) -> float:
        from .codec import PRESETS

        if self.sp is not None:
            return float(self.sp)
        return float(PRESETS["raw0" if self.dmode == 0 else "raw2"]["sp"])

    def resolved_n_band_align(self, had_n: int | None = None) -> int:
        """Return resolved N-band grouping alignment ``a * h`` (integer ``h >= 1``, lower bound ``a = had_n``)."""
        eff_had_n = (int(self.hadamard_n) if self.use_hadamard else 1) if had_n is None else int(had_n)
        return resolve_n_band_align(eff_had_n, self.n_band_align, group_mult=self.n_band_group_mult)

    def with_precision_preset(self, preset_name: str, **overrides: Any) -> SRDConfig:
        """Return a copy with an opt-in precision preset applied (``"base"`` or ``"fidelity"``).

        - ``"base"``:     No-op (keeps balanced SRD Base defaults; fastest & best overall PPL/KLD balance).
        - ``"fidelity"``: Opt-in PoC 1+2 preset (LDLQ pre-scale grid + diagonal Hessian weighted refinement
          + block output MSE continuous-parameter finetuning; maximizes teacher KLD / logit fidelity at zero
          inference overhead).
        """
        if preset_name not in PRECISION_PRESETS:
            raise ValueError(
                f"Unknown precision preset {preset_name!r}; expected one of {tuple(PRECISION_PRESETS.keys())}"
            )
        merged = dict(PRECISION_PRESETS[preset_name])
        for k, v in overrides.items():
            if v is not None:
                merged[k] = v
        if not merged:
            return dc_replace(self)
        return dc_replace(self, **merged)


# Opt-in precision presets (none add fields to SRDConfig or change default behavior).
PRECISION_PRESETS: dict[str, dict[str, Any]] = {
    "base": {},
    "fidelity": {
        "ldlq_scale_grid": (0.96, 1.00, 1.04, 1.08),
        "ldlq_scale_grid_sample_rows": 32,
        "ldlq_intra_block_hessian_weight": True,
        "ldlq_weighted_refine_m": 4,
        "use_block_finetune": True,
        "block_finetune_steps": 30,
        "block_finetune_lr": 3e-3,
        "block_finetune_max_batches": 16,
    },
}


__all__ = [
    "ALLOWED_LAYER_OVERRIDE_KEYS",
    "PRECISION_PRESETS",
    "SRDConfig",
    "VALID_MATH_MODES",
    "match_layer_pattern",
]
