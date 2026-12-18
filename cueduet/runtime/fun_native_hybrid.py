import os
from pathlib import Path
import torch
from types import MethodType
from safetensors import safe_open
from transformers import GenerationConfig
from accelerate import init_empty_weights
from cueduet.runtime.fun_native_paged import NativePagedQwen, LanguageProxy
from cueduet.runtime.fun_native_crq import install_fused_crq


def load_hybrid(worker, base_path, batch, max_tokens):
    from funaudiochat.configuration_funaudiochat import FunAudioChatConfig
    from funaudiochat.modeling_funaudiochat import FunAudioChatForConditionalGeneration
    from cueduet.runtime.fun_online_model import patch_transformers_generation_compat
    from cueduet.runtime.fun_generation_state import install_batch_safe_generation_runtime
    from cueduet.runtime.fun_padding import install_crq_padding_correction
    from cueduet.runtime.fun_native_host_overhead import (
        install_tensor_any,
        install_last_speech_head,
    )

    install_tensor_any(FunAudioChatForConditionalGeneration)
    cfg = FunAudioChatConfig.from_pretrained(base_path)
    cfg._attn_implementation = "sdpa"
    cfg.text_config._attn_implementation = "sdpa"
    cfg.audio_config._attn_implementation = "sdpa"
    if not getattr(FunAudioChatForConditionalGeneration, "_native_tie_compat", False):

        def compatible_tie(self, **kwargs):
            if self.audio_invert_tower is not None:
                self.audio_invert_tower.lm_head.weight = self.audio_tower.embed_tokens.weight
            return self.language_model.tie_weights()

        FunAudioChatForConditionalGeneration.tie_weights = compatible_tie
        FunAudioChatForConditionalGeneration._native_tie_compat = True
    with init_empty_weights(include_buffers=False):
        model = FunAudioChatForConditionalGeneration(cfg)
    engine = NativePagedQwen(worker, batch, 4096, True)
    model.language_model = LanguageProxy(engine)
    state = {}
    from cueduet.runtime.fun_native_weights import warmup_tensor

    for p in sorted(Path(base_path).glob("model*.safetensors")):
        with safe_open(p, framework="pt", device="cpu") as f:
            for name in f.keys():
                if not name.startswith("language_model."):
                    state[name] = warmup_tensor(
                        name, f.get_tensor(name), os.environ.get("FUN_S2S_STATIC_WARMUP")
                    ).to(device="cuda", dtype=torch.bfloat16)
    model.load_state_dict(state, strict=True, assign=True)
    del state
    model.audio_invert_tower.lm_head.weight = model.audio_tower.embed_tokens.weight
    model.to(device="cuda", dtype=torch.bfloat16).eval().requires_grad_(False)
    model.generation_config = GenerationConfig.from_pretrained(base_path)
    patch_transformers_generation_compat(model)
    if not hasattr(model, "_get_initial_cache_position"):

        def init_cache(self, length, device, kwargs):
            return kwargs

        model._get_initial_cache_position = MethodType(init_cache, model)
        original_prepare = model.prepare_inputs_for_generation

        def prepare(self, input_ids, **kwargs):
            mask = kwargs["attention_mask"]
            pos = (mask.long().cumsum(-1) - 1).masked_fill(mask.eq(0), 0)
            kwargs.update(
                position_ids=pos,
                next_sequence_length=input_ids.shape[1] if self.is_prefill else 1,
                is_first_iteration=self.is_prefill,
            )
            return original_prepare(input_ids, **kwargs)

        model.prepare_inputs_for_generation = MethodType(prepare, model)
    install_crq_padding_correction(model)
    install_last_speech_head(model)
    install_fused_crq(model, max_tokens)
    install_batch_safe_generation_runtime(
        model, text_eos_token_id=151645, speech_eos_token_id=6562, speech_pad_token_id=6563
    )
    if any((p.is_meta for p in model.parameters())):
        raise RuntimeError("Uninitialized model parameters")
    return (model, engine)
