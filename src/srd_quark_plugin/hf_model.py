"""Load unquantized HuggingFace BF16 models and tokenizers across visible GPUs."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import torch

__all__ = [
    "load_unquantized_model",
    "load_tokenizer_and_processor",
    "resolve_model_class",
]


def resolve_model_class(config):
    """Pick the architecture class declared in ``config.auto_map``."""
    auto_map = getattr(config, "auto_map", None) or {}
    if isinstance(auto_map, dict):
        if "AutoModelForImageTextToText" in auto_map:
            from transformers import AutoModelForImageTextToText

            return AutoModelForImageTextToText, "AutoModelForImageTextToText"
        if "AutoModelForMultimodalLM" in auto_map:
            from transformers import AutoModelForMultimodalLM

            return AutoModelForMultimodalLM, "AutoModelForMultimodalLM"
        if "AutoModelForCausalLM" in auto_map:
            from transformers import AutoModelForCausalLM

            return AutoModelForCausalLM, "AutoModelForCausalLM"
    if getattr(config, "vision_config", None) is not None:
        from transformers import AutoModelForImageTextToText

        return AutoModelForImageTextToText, "AutoModelForImageTextToText"
    from transformers import AutoModelForCausalLM

    return AutoModelForCausalLM, "AutoModelForCausalLM"


def _max_memory(max_memory_gib: Optional[float]) -> Dict[Any, str]:
    memory: Dict[Any, str] = {}
    if torch.cuda.is_available():
        for index in range(torch.cuda.device_count()):
            total = torch.cuda.get_device_properties(index).total_memory / 2**30
            cap = float(max_memory_gib) if max_memory_gib is not None else total * 0.85
            memory[index] = f"{int(cap)}GiB"
    memory["cpu"] = "32GiB"
    return memory


def load_unquantized_model(
    model_path: str | Path,
    *,
    dtype: torch.dtype = torch.bfloat16,
    max_memory_gib: Optional[float] = None,
    attn_implementation: str = "sdpa",
    log=None,
):
    """Load the original unquantized model sharded across visible GPUs."""
    log = log or (lambda message: None)
    from transformers import AutoConfig

    model_path = Path(model_path)
    config = AutoConfig.from_pretrained(str(model_path), trust_remote_code=True)
    model_class, class_name = resolve_model_class(config)
    kwargs: Dict[str, Any] = {
        "trust_remote_code": True,
        "dtype": dtype,
        "low_cpu_mem_usage": True,
    }
    if torch.cuda.is_available():
        kwargs["device_map"] = "auto"
        kwargs["max_memory"] = _max_memory(max_memory_gib)
        kwargs["attn_implementation"] = attn_implementation
    log(f"loading unquantized model via {class_name} on {torch.cuda.device_count()} device(s)")
    model = model_class.from_pretrained(str(model_path), **kwargs)
    model.eval()
    return model


def load_tokenizer_and_processor(model_path: str | Path):
    from transformers import AutoProcessor, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(model_path), trust_remote_code=True)
    processor: Optional[object]
    try:
        processor = AutoProcessor.from_pretrained(str(model_path), trust_remote_code=True)
    except Exception:
        processor = None
    return tokenizer, processor
