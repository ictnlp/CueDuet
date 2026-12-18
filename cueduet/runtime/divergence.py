from __future__ import annotations
from dataclasses import dataclass
import torch

SUPPORTED_DIVERGENCES = ("reverse_kl", "forward_kl", "jsd")


def validate_divergence_mode(mode: str) -> str:
    """Validate the public OPD divergence name and return it unchanged.

    The names follow the existing training-code convention:

    - ``reverse_kl``: ``KL(student || teacher)``
    - ``forward_kl``: ``KL(teacher || student)``
    - ``jsd``: symmetric Jensen--Shannon divergence

    Keeping the formulas here is intentional because some papers name the two
    KL directions from the opposite argument ordering.
    """
    if mode not in SUPPORTED_DIVERGENCES:
        choices = ", ".join(SUPPORTED_DIVERGENCES)
        raise ValueError(f"unsupported divergence {mode!r}; choose one of: {choices}")
    return mode


@dataclass
class DistributionLossOutput:
    loss: torch.Tensor
    token_losses: torch.Tensor
    student_entropy: torch.Tensor
    teacher_entropy: torch.Tensor
    top1_agreement: torch.Tensor


def distribution_matching_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    *,
    mode: str = "reverse_kl",
    temperature: float = 1.0,
) -> DistributionLossOutput:
    """Match a student policy to a teacher policy on a shared token support.

    ``reverse_kl`` computes ``KL(student || teacher)``; ``forward_kl`` computes
    ``KL(teacher || student)``; and ``jsd`` computes the standard symmetric
    Jensen--Shannon divergence. The frozen/no-grad teacher contract is enforced
    by the caller so this function remains useful in standalone numerical tests.
    """
    if student_logits.ndim != 2 or teacher_logits.ndim != 2:
        raise ValueError("student_logits and teacher_logits must be [tokens, vocab]")
    if student_logits.shape != teacher_logits.shape or student_logits.shape[0] == 0:
        raise ValueError(
            f"invalid student/teacher shapes: {student_logits.shape}, {teacher_logits.shape}"
        )
    mode = validate_divergence_mode(mode)
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    student_logp = torch.log_softmax(student_logits.float() / temperature, dim=-1)
    teacher_logp = torch.log_softmax(teacher_logits.float() / temperature, dim=-1)
    student_p = student_logp.exp()
    teacher_p = teacher_logp.exp()
    if mode == "reverse_kl":
        token_losses = (student_p * (student_logp - teacher_logp)).sum(dim=-1)
    elif mode == "forward_kl":
        token_losses = (teacher_p * (teacher_logp - student_logp)).sum(dim=-1)
    else:
        log_mix = torch.logaddexp(student_logp, teacher_logp) - 0.6931471805599453
        token_losses = 0.5 * (
            (student_p * (student_logp - log_mix)).sum(dim=-1)
            + (teacher_p * (teacher_logp - log_mix)).sum(dim=-1)
        )
    scale = temperature * temperature
    return DistributionLossOutput(
        loss=token_losses.mean() * scale,
        token_losses=token_losses * scale,
        student_entropy=-(student_p * student_logp).sum(dim=-1).mean(),
        teacher_entropy=-(teacher_p * teacher_logp).sum(dim=-1).mean(),
        top1_agreement=(student_logits.argmax(dim=-1) == teacher_logits.argmax(dim=-1))
        .float()
        .mean(),
    )
