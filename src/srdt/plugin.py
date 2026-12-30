"""Default architecture configuration presets for SRD."""
from __future__ import annotations

from typing import Dict

from .config import SRDConfig

__all__ = [
    "SRD_ALGO_NAME",
    "SRD_ALGO_CONFIG_MAP",
    "build_default_algo_config_map",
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
