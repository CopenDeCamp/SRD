"""AMD Quark ``ALGORITHM_REGISTRY`` integration for SRD."""
from __future__ import annotations

from typing import Any, Dict

from .config import SRDConfig
from .processor import SRDProcessor

__all__ = [
    "SRD_ALGO_NAME",
    "SRD_ALGO_CONFIG_MAP",
    "build_default_algo_config_map",
    "register_srd_plugin",
]

SRD_ALGO_NAME = "srd"
_DEFAULT_EXCLUDE = ["*lm_head*", "*embed_tokens*", "*embed*"]


def build_default_algo_config_map() -> Dict[str, SRDConfig]:
    """Return fresh per-architecture default :class:`SRDConfig` entries."""
    return {
        arch: SRDConfig(
            name=SRD_ALGO_NAME,
            dmode=0,
            preset="balanced",
            scale_mode="per_channel",
            scale_dtype="fp16",
            use_s_in=False,
            mode="offline",
            exclude_layers=list(_DEFAULT_EXCLUDE),
        )
        for arch in ("llama", "qwen2", "qwen3", "mistral")
    }


SRD_ALGO_CONFIG_MAP: Dict[str, SRDConfig] = build_default_algo_config_map()
_SRD_ALGORITHM: Any = None


def register_srd_plugin(*, strict: bool = False) -> Any:
    """Register SRD into AMD Quark's ``ALGORITHM_REGISTRY``.

    Safe to call multiple times (idempotent). When AMD Quark is not installed or
    its optional dependencies are missing, returns ``None`` unless ``strict=True``.
    """
    global _SRD_ALGORITHM

    try:
        from quark.torch.algorithm.algorithm import QuarkAlgorithm
        from quark.torch.algorithm.registry import ALGORITHM_REGISTRY
    except Exception:
        if strict:
            raise
        return None

    if _SRD_ALGORITHM is None:
        _SRD_ALGORITHM = QuarkAlgorithm(
            name=SRD_ALGO_NAME,
            algo_config=SRDConfig,
            algo_processor=SRDProcessor,
            algo_config_map=build_default_algo_config_map(),
        )

    ALGORITHM_REGISTRY.register(_SRD_ALGORITHM)
    return _SRD_ALGORITHM
