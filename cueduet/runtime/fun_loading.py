from __future__ import annotations
from typing import Any
import torch
from torch import nn
from transformers import AutoConfig, AutoModelForSeq2SeqLM
from transformers.utils import is_flash_attn_2_available
from funaudiochat.register import register_funaudiochat

LORA_SUFFIXES = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)


def _configure_attention(config: Any, implementation: str) -> str:
    selected = implementation
    if selected == "flash_attention_2" and (not is_flash_attn_2_available()):
        selected = "sdpa"
    if selected not in {"flash_attention_2", "sdpa", "eager"}:
        raise ValueError(f"Unsupported attention implementation: {selected}")
    config._attn_implementation = selected
    config.text_config._attn_implementation = selected
    config.audio_config._attn_implementation = selected
    if isinstance(config.audio_config.crq_transformer_config, dict):
        config.audio_config.crq_transformer_config["_attn_implementation"] = selected
    return selected


def load_base_model(
    model_path: str, *, dtype: torch.dtype, attn_implementation: str = "flash_attention_2"
) -> tuple[nn.Module, str]:
    from cueduet.compat import fun_compat

    fun_compat()
    register_funaudiochat()
    config = AutoConfig.from_pretrained(model_path)
    selected = _configure_attention(config, attn_implementation)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        model_path, config=config, dtype=dtype, low_cpu_mem_usage=True
    )
    return (model, selected)


def lora_target_names(model: nn.Module, layer_start: int, layer_end: int) -> list[str]:
    n_layers = int(model.config.text_config.num_hidden_layers)
    if not 0 <= layer_start <= layer_end < n_layers:
        raise ValueError(
            f"LoRA layer range must be within 0..{n_layers - 1}, got {layer_start}..{layer_end}"
        )
    available = dict(model.named_modules())
    targets = [
        f"language_model.model.layers.{layer}.{suffix}"
        for layer in range(layer_start, layer_end + 1)
        for suffix in LORA_SUFFIXES
    ]
    missing = [name for name in targets if name not in available]
    if missing:
        raise ValueError(f"Missing expected Qwen3 LoRA targets: {missing[:5]}")
    return targets
