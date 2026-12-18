"""Process-local official-model API bridges; never edit downloaded model code."""

import functools
import importlib


def transformers5():
    import transformers

    return int(transformers.__version__.split(".")[0]) >= 5


def fun_compat():
    from funaudiochat.register import register_funaudiochat

    register_funaudiochat()
    if not transformers5():
        return
    from funaudiochat import modeling_funaudiochat as m
    from funaudiochat.processing_funaudiochat import FunAudioChatProcessor

    if not getattr(FunAudioChatProcessor, "_cueduet_processor_compat", False):
        original = FunAudioChatProcessor._get_arguments_from_pretrained.__func__

        @classmethod
        def arguments(cls, path, processor_dict=None, **kwargs):
            return original(cls, path, **kwargs)

        FunAudioChatProcessor._get_arguments_from_pretrained = arguments
        FunAudioChatProcessor._cueduet_processor_compat = True

    m.FunAudioChatPreTrainedModel._supports_flash_attn = True
    cls = m.FunAudioChatForConditionalGeneration
    if not getattr(cls, "_cueduet_tie_compat", False):

        def tie(self, **kwargs):
            if self.audio_invert_tower is not None:
                self.audio_invert_tower.lm_head.weight = self.audio_tower.embed_tokens.weight
            return self.language_model.tie_weights(**kwargs)

        cls.tie_weights = tie
        cls._cueduet_tie_compat = True


def minicpm_class(path, config):
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    cls = get_class_from_dynamic_module(config.auto_map["AutoModel"], str(path))
    if not transformers5():
        return cls
    module = importlib.import_module(cls.__module__)
    # HF5 removed generation defaults from PretrainedConfig. Restore only the
    # three constructor attributes consumed by the official speech module.
    for key, value in {"top_p": 1.0, "top_k": 50, "repetition_penalty": 1.0}.items():
        if not hasattr(config.tts_config, key):
            setattr(config.tts_config, key, value)
    for model_class in (module.MiniCPMTTS, cls):
        if getattr(model_class, "_cueduet_post_init", False):
            continue
        original = model_class.__init__

        @functools.wraps(original)
        def initialize(self, *args, _original=original, **kwargs):
            _original(self, *args, **kwargs)
            if not hasattr(self, "all_tied_weights_keys"):
                self.post_init()

        model_class.__init__ = initialize
        model_class._cueduet_post_init = True
    return cls
