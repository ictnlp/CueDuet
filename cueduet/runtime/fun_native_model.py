from vllm.model_executor.models.funaudiochat import FunAudioChatForConditionalGeneration
from vllm.model_executor.models.interfaces import SupportsLoRA
from vllm.model_executor.models.qwen3 import Qwen3ForCausalLM


class FunS2SRollout(FunAudioChatForConditionalGeneration, SupportsLoRA):
    packed_modules_mapping = Qwen3ForCausalLM.packed_modules_mapping
    embedding_modules = Qwen3ForCausalLM.embedding_modules

    def load_weights(self, weights):
        import os
        from cueduet.runtime.fun_native_weights import warmup_tensor

        path = os.environ.get("FUN_S2S_STATIC_WARMUP")
        return super().load_weights(
            (
                (n, warmup_tensor(n, w, path) if n.startswith("language_model.") else w)
                for (n, w) in weights
            )
        )
