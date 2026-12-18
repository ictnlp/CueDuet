from __future__ import annotations
from dataclasses import dataclass
import torch


@dataclass(frozen=True)
class BatchGenerationState:
    """Stop events captured inside the generation loop before token overwrite."""

    text_ended: torch.Tensor
    speech_ended: torch.Tensor
    max_length_stopped: torch.Tensor
    text_stop_steps: torch.Tensor
    speech_stop_groups: torch.Tensor
    max_stop_steps: torch.Tensor


@dataclass(frozen=True)
class BatchSafeS2SOutput:
    """Official generated tensors plus per-row, standalone-equivalent masks."""

    text_ids: torch.Tensor
    speech_ids: torch.Tensor
    speech_group_mask: torch.Tensor
    valid_speech_group_counts: torch.Tensor
    content_speech_group_counts: torch.Tensor
    speech_ended: torch.Tensor
    text_ended: torch.Tensor
    max_length_stopped: torch.Tensor
    text_stop_steps: torch.Tensor
    speech_stop_groups: torch.Tensor
    stop_reason: tuple[str, ...]


def _first_true(values: torch.Tensor) -> int | None:
    positions = torch.where(values)[0]
    return int(positions[0].item()) if positions.numel() else None


def make_batch_safe_s2s_output(
    *,
    generated_text_ids: torch.Tensor,
    generated_speech_ids: torch.Tensor,
    prompt_width: int,
    group_size: int,
    text_eos_token_id: int,
    speech_eos_token_id: int,
    speech_pad_token_id: int,
    generation_state: BatchGenerationState | None = None,
) -> BatchSafeS2SOutput:
    """Mask codec tails that exist only because another batch row is active.

    The official loop selects one text token and then one codec group.  If the
    selected text token is EOS, a standalone call still emits that same step's
    codec group before the outer loop exits.  Therefore a visible text EOS at
    response position ``k`` permits exactly ``k`` codec groups: response
    position zero is the forced audio BOS and positions ``1..k`` correspond to
    codec groups ``0..k-1``.

    A speech EOS group is a boundary rather than content.  When it occurs
    before text EOS, it is kept once and all later rectangular batch storage is
    padded.  When visible text EOS occurs first, a later speech EOS belongs to
    the batch-only tail and is discarded.
    """
    if generated_text_ids.ndim != 2 or generated_speech_ids.ndim != 2:
        raise ValueError("generated text and speech IDs must be rank-2")
    if generated_text_ids.shape[0] != generated_speech_ids.shape[0]:
        raise ValueError("generated text/speech batch mismatch")
    if not 0 <= int(prompt_width) < generated_text_ids.shape[1]:
        raise ValueError("prompt_width leaves no generated response")
    if group_size <= 0 or generated_speech_ids.shape[1] % group_size:
        raise ValueError("speech width must be divisible by group_size")
    batch = int(generated_text_ids.shape[0])
    if generation_state is not None:
        for value in (
            generation_state.text_ended,
            generation_state.speech_ended,
            generation_state.max_length_stopped,
            generation_state.text_stop_steps,
            generation_state.speech_stop_groups,
            generation_state.max_stop_steps,
        ):
            if value.ndim != 1 or int(value.numel()) != batch:
                raise ValueError("generation state has an invalid batch shape")
    response = generated_text_ids[:, int(prompt_width) :]
    raw_groups = generated_speech_ids.view(batch, -1, int(group_size))
    total_groups = int(raw_groups.shape[1])
    safe_groups = torch.full_like(raw_groups, int(speech_pad_token_id))
    group_mask = torch.zeros(
        (batch, total_groups), dtype=torch.bool, device=generated_speech_ids.device
    )
    valid_counts: list[int] = []
    content_counts: list[int] = []
    speech_ended: list[bool] = []
    text_ended: list[bool] = []
    max_length_stopped: list[bool] = []
    text_stop_steps: list[int] = []
    speech_stop_groups: list[int] = []
    reasons: list[str] = []
    for sample_index in range(batch):
        visible_text_end = _first_true(response[sample_index].eq(int(text_eos_token_id)))
        tracked_text_end = None
        tracked_speech_end = None
        tracked_max = False
        if generation_state is not None:
            value = int(generation_state.text_stop_steps[sample_index].item())
            tracked_text_end = value if value >= 0 else None
            value = int(generation_state.speech_stop_groups[sample_index].item())
            tracked_speech_end = value if value >= 0 else None
            tracked_max = bool(generation_state.max_length_stopped[sample_index].item())
        text_end = tracked_text_end if tracked_text_end is not None else visible_text_end
        text_limit = total_groups if text_end is None else min(text_end, total_groups)
        visible_speech_end = _first_true(
            raw_groups[sample_index].eq(int(speech_eos_token_id)).any(dim=-1)
        )
        speech_end = tracked_speech_end if tracked_speech_end is not None else visible_speech_end
        speech_first = speech_end is not None and speech_end < text_limit
        if speech_first:
            content_count = int(speech_end)
            valid_count = min(total_groups, content_count + 1)
            ended = True
            reason = "speech_eos"
        elif text_end is not None:
            content_count = int(text_limit)
            valid_count = int(text_limit)
            ended = False
            reason = "text_eos"
        elif speech_end is not None:
            content_count = int(speech_end)
            valid_count = min(total_groups, content_count + 1)
            ended = True
            reason = "speech_eos"
        elif tracked_max or (text_end is None and speech_end is None):
            content_count = total_groups
            valid_count = total_groups
            ended = False
            reason = "max_tokens"
        else:
            raise RuntimeError("unclassified S2S stop state")
        if valid_count:
            safe_groups[sample_index, :valid_count] = raw_groups[sample_index, :valid_count]
            group_mask[sample_index, :valid_count] = True
        if ended:
            safe_groups[sample_index, content_count] = int(speech_eos_token_id)
        valid_counts.append(valid_count)
        content_counts.append(content_count)
        speech_ended.append(
            bool(generation_state.speech_ended[sample_index].item())
            if generation_state is not None
            else ended
        )
        text_ended.append(
            bool(generation_state.text_ended[sample_index].item())
            if generation_state is not None
            else text_end is not None
        )
        max_length_stopped.append(tracked_max)
        text_stop_steps.append(-1 if text_end is None else int(text_end))
        speech_stop_groups.append(-1 if speech_end is None else int(speech_end))
        reasons.append(reason)
    return BatchSafeS2SOutput(
        text_ids=generated_text_ids,
        speech_ids=safe_groups.reshape_as(generated_speech_ids),
        speech_group_mask=group_mask,
        valid_speech_group_counts=torch.tensor(
            valid_counts, dtype=torch.long, device=generated_text_ids.device
        ),
        content_speech_group_counts=torch.tensor(
            content_counts, dtype=torch.long, device=generated_text_ids.device
        ),
        speech_ended=torch.tensor(speech_ended, dtype=torch.bool, device=generated_text_ids.device),
        text_ended=torch.tensor(text_ended, dtype=torch.bool, device=generated_text_ids.device),
        max_length_stopped=torch.tensor(
            max_length_stopped, dtype=torch.bool, device=generated_text_ids.device
        ),
        text_stop_steps=torch.tensor(
            text_stop_steps, dtype=torch.long, device=generated_text_ids.device
        ),
        speech_stop_groups=torch.tensor(
            speech_stop_groups, dtype=torch.long, device=generated_text_ids.device
        ),
        stop_reason=tuple(reasons),
    )
