from __future__ import annotations
from typing import Any, Optional
import torch
from cueduet.runtime.base_model import CrossModalOPDModel
from cueduet.runtime.topk_projection import VLLMTopKTeacherClient


class FunAudioChatOPDModel(CrossModalOPDModel):
    """Avoid Fun's S2S-only custom ``generate`` path.

    The upstream sampler initializes the speech decoder even when speech output
    is disabled.  S2T OPD removes that decoder and performs an equivalent
    cache-based text rollout directly, which saves both parameters and hidden
    state retention.
    """

    def __init__(
        self,
        *args: Any,
        remote_teacher_client: Optional[VLLMTopKTeacherClient] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        object.__setattr__(self, "_opd_remote_teacher", remote_teacher_client)
        self.fun_endoftext_token_id = 151643
        thinking_ids = tuple(
            (
                int(self.student_tokenizer.convert_tokens_to_ids(token))
                for token in ("<think>", "</think>")
            )
        )
        if len(set(thinking_ids)) != 2 or any(
            (token_id < 0 or token_id >= self.ordinary_vocab_size for token_id in thinking_ids)
        ):
            raise ValueError(f"invalid Fun thinking control-token IDs: {thinking_ids}")
        self.student_thinking_token_ids = thinking_ids

    @property
    def remote_teacher_client(self) -> Optional[VLLMTopKTeacherClient]:
        return object.__getattribute__(self, "_opd_remote_teacher")

    def _canonical(self, logits: torch.Tensor) -> torch.Tensor:
        if logits.shape[-1] < self.ordinary_vocab_size:
            raise ValueError(
                f"vocabulary {logits.shape[-1]} is smaller than shared support {self.ordinary_vocab_size}"
            )
        return logits[..., : self.ordinary_vocab_size]
