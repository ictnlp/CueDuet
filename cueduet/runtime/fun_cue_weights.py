from __future__ import annotations
from typing import Any
import torch
from cueduet.runtime.topk_projection import (
    RemoteTopKBank,
    VLLMTopKTeacherClient,
    densify_topk_policy,
)
from cueduet.runtime.fun_text_support import FunAudioChatOPDModel


@torch.no_grad()
def label_sensitivity_weights(
    sensitivity: torch.Tensor,
    *,
    alpha: float,
    r_max: float,
    eps: float,
    mode: str = "ls",
    hard_top_ratio: float = 0.2,
) -> torch.Tensor:
    if mode == "naive":
        return torch.ones_like(sensitivity).detach()
    if mode != "ls":
        raise ValueError("Release supports only standard OPD and CueDuet")
    a = sensitivity.detach().float()
    if not torch.isfinite(a).all() or (a < 0).any():
        raise ValueError("Sensitivity must be finite and nonnegative")
    maximum = a.max()
    nonzero = maximum > 0
    scaled = a / torch.where(nonzero, maximum, torch.ones_like(maximum))
    weights = scaled / scaled.mean().clamp_min(torch.finfo(scaled.dtype).tiny)
    return torch.where(nonzero, weights, torch.ones_like(weights)).detach()


class FunAudioChatLSOPDModel(FunAudioChatOPDModel):
    """Plain OPD with detached q+/q0 label-sensitivity token weighting."""

    def __init__(
        self,
        *args: Any,
        remote_teacher_client: VLLMTopKTeacherClient,
        sensitivity_alpha: float = 1.0,
        sensitivity_r_max: float = 5.0,
        sensitivity_eps: float = 1e-06,
        alpha_warmup_ratio: float = 0.1,
        token_weight_mode: str = "ls",
        hard_top_ratio: float = 0.2,
        internalization_gap_floor: float = 0.25,
        internalization_gap_power: float = 1.0,
        internalization_redistribution_ratio: float = 0.5,
        internalization_ramp_start_ratio: float = 0.0,
        internalization_ramp_end_ratio: float = 0.0,
        **kwargs: Any,
    ) -> None:
        if remote_teacher_client is None:
            raise ValueError("LS-OPD requires the batched vLLM Top-K teacher")
        super().__init__(*args, remote_teacher_client=remote_teacher_client, **kwargs)
        self.sensitivity_alpha = float(sensitivity_alpha)
        self.sensitivity_r_max = float(sensitivity_r_max)
        self.sensitivity_eps = float(sensitivity_eps)
        self.alpha_warmup_ratio = float(alpha_warmup_ratio)
        self.token_weight_mode = str(token_weight_mode)
        self.hard_top_ratio = float(hard_top_ratio)
        self.internalization_gap_floor = float(internalization_gap_floor)
        self.internalization_gap_power = float(internalization_gap_power)
        label_sensitivity_weights(
            torch.ones(1),
            alpha=sensitivity_alpha,
            r_max=sensitivity_r_max,
            eps=sensitivity_eps,
            mode=token_weight_mode,
            hard_top_ratio=hard_top_ratio,
        )

    def _effective_alpha(self, progress: float) -> float:
        progress = min(max(float(progress), 0.0), 1.0)
        if self.alpha_warmup_ratio <= 0:
            return self.sensitivity_alpha
        return self.sensitivity_alpha * min(progress / self.alpha_warmup_ratio, 1.0)

    @torch.no_grad()
    def _teacher_views(
        self,
        teacher_prompt_ids: torch.Tensor,
        teacher_prompt_mask: torch.Tensor,
        response_ids: torch.Tensor,
        response_mask: torch.Tensor,
        student_canonical: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, RemoteTopKBank]:
        if teacher_prompt_ids.ndim != 3 or teacher_prompt_ids.shape[1] != 2:
            raise ValueError("LS-OPD teacher prompts must be [batch,2,width]")
        if teacher_prompt_mask.shape != teacher_prompt_ids.shape:
            raise ValueError("LS-OPD teacher prompt mask mismatch")
        bank = self.remote_teacher_client.score_bank(
            teacher_prompt_ids=teacher_prompt_ids.detach().cpu(),
            teacher_prompt_mask=teacher_prompt_mask.detach().cpu(),
            response_ids=response_ids.detach().cpu(),
            response_mask=response_mask.detach().cpu(),
        )
        (plus_teacher, plus_mass) = densify_topk_policy(
            student_logits=student_canonical,
            token_ids=bank.token_ids[:, 0],
            teacher_logprobs=bank.logprobs[:, 0],
        )
        return (plus_teacher, plus_mass, bank)
