from __future__ import annotations
from dataclasses import dataclass
from typing import Any
import torch
from peft import PeftModel
from torch import nn
from cueduet.runtime.divergence import validate_divergence_mode


@dataclass
class OPDForwardOutput:
    loss: torch.Tensor
    metrics: dict[str, torch.Tensor]
    rollout_token_count: torch.Tensor
    ended_with_eos: torch.Tensor


def tokenizer_audit(
    student_tokenizer: Any,
    teacher_tokenizer: Any,
    *,
    ordinary_vocab_size: int,
    eos_token_id: int,
    exhaustive: bool = True,
) -> dict[str, Any]:
    probes = [
        "A concise, helpful spoken answer.",
        "I can hear that this really matters to you.",
        "中文、English，数字 123 and punctuation!?",
    ]
    details = []
    for text in probes:
        student = list(student_tokenizer.encode(text, add_special_tokens=False))
        teacher = list(teacher_tokenizer.encode(text, add_special_tokens=False))
        details.append({"text": text, "student_ids": student, "teacher_ids": teacher})
        if student != teacher:
            raise ValueError(f"student/teacher token IDs differ for {text!r}")
    if int(student_tokenizer.convert_tokens_to_ids("<|im_end|>")) != eos_token_id:
        raise ValueError("student <|im_end|> ID mismatch")
    if int(teacher_tokenizer.convert_tokens_to_ids("<|im_end|>")) != eos_token_id:
        raise ValueError("teacher <|im_end|> ID mismatch")
    mismatch: list[dict[str, Any]] = []
    if exhaustive:
        for token_id in range(ordinary_vocab_size):
            left = student_tokenizer.convert_ids_to_tokens(token_id)
            right = teacher_tokenizer.convert_ids_to_tokens(token_id)
            if left != right:
                mismatch.append({"id": token_id, "student": left, "teacher": right})
                if len(mismatch) == 10:
                    break
        if mismatch:
            raise ValueError(f"ordinary vocabulary mismatch: {mismatch}")
    return {
        "ordinary_vocab_size": ordinary_vocab_size,
        "eos_token_id": eos_token_id,
        "probe_ids_equal": True,
        "exhaustive": exhaustive,
        "exhaustive_mismatch_count": len(mismatch),
        "details": details,
    }


def _move_nested(value: Any, device: torch.device, dtype: torch.dtype) -> Any:
    if isinstance(value, torch.Tensor):
        if value.is_floating_point():
            return value.to(device=device, dtype=dtype, non_blocking=True)
        return value.to(device=device, non_blocking=True)
    if isinstance(value, dict):
        return {key: _move_nested(item, device, dtype) for (key, item) in value.items()}
    return value


class CrossModalOPDModel(nn.Module):
    """Base wrapper shared by Qwen2.5-Omni and Fun-Audio-Chat.

    Subclasses only customize how ``generate`` returns sequences.  Both models
    otherwise expose standard causal text logits over the same Qwen vocabulary.
    """

    def __init__(
        self,
        *,
        policy: nn.Module,
        teacher: nn.Module,
        student_tokenizer: Any,
        ordinary_vocab_size: int = 151643,
        text_eos_token_id: int = 151645,
        divergence: str = "reverse_kl",
        distill_temperature: float = 1.0,
        rollout_temperature: float = 1.0,
        rollout_top_k: int = 0,
        rollout_top_p: float = 1.0,
        rollout_repetition_penalty: float = 1.0,
        min_new_tokens: int = 0,
        max_new_tokens: int = 256,
        anchor_weight: float = 0.0,
        support_mass_weight: float = 0.1,
    ) -> None:
        super().__init__()
        self.policy = policy
        teacher.requires_grad_(False)
        teacher.eval()
        object.__setattr__(self, "_opd_teacher", teacher)
        object.__setattr__(self, "_student_tokenizer", student_tokenizer)
        self.ordinary_vocab_size = int(ordinary_vocab_size)
        self.text_eos_token_id = int(text_eos_token_id)
        self.divergence = validate_divergence_mode(str(divergence))
        self.distill_temperature = float(distill_temperature)
        self.rollout_temperature = float(rollout_temperature)
        self.rollout_top_k = int(rollout_top_k)
        self.rollout_top_p = float(rollout_top_p)
        self.rollout_repetition_penalty = float(rollout_repetition_penalty)
        self.min_new_tokens = int(min_new_tokens)
        self.max_new_tokens = int(max_new_tokens)
        self.anchor_weight = float(anchor_weight)
        self.support_mass_weight = float(support_mass_weight)
        if not 0 <= self.min_new_tokens <= self.max_new_tokens or self.max_new_tokens <= 0:
            raise ValueError("invalid rollout token limits")
        if self.rollout_temperature < 0 or self.rollout_top_k < 0:
            raise ValueError("invalid rollout sampling configuration")
        if not 0 < self.rollout_top_p <= 1 or self.rollout_repetition_penalty < 1:
            raise ValueError("invalid top_p or repetition_penalty")
        if self.anchor_weight < 0 or self.support_mass_weight < 0:
            raise ValueError("loss weights must be nonnegative")

    @property
    def teacher(self) -> nn.Module:
        return object.__getattribute__(self, "_opd_teacher")

    @property
    def student_tokenizer(self) -> Any:
        return object.__getattribute__(self, "_student_tokenizer")

    def adapter_model(self) -> PeftModel:
        if not isinstance(self.policy, PeftModel):
            raise TypeError("OPD policy must be a PEFT model")
        return self.policy

    def train(self, mode: bool = True) -> "CrossModalOPDModel":
        super().train(mode)
        self.teacher.eval()
        return self

    def _student_vocab_size(self) -> int:
        return int(self.policy.get_output_embeddings().weight.shape[0])

    @staticmethod
    def _canonical_mass(full: torch.Tensor, canonical: torch.Tensor) -> torch.Tensor:
        return (
            torch.logsumexp(canonical.float(), dim=-1) - torch.logsumexp(full.float(), dim=-1)
        ).exp()
