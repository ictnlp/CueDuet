import torch
from cueduet.runtime.fun_prefetch import FastS2SModel


def semantic_boundary_metrics(rollout):
    last = rollout.semantic_group_indices.masked_fill(~rollout.semantic_mask, -1).amax(-1) + 1
    valid = rollout.speech_ended & rollout.semantic_mask.any(-1)
    gap = rollout.speech_stop_groups - last
    denominator = valid.sum().clamp_min(1)
    result = {
        "boundary/speech_eos_rows": valid.sum().float(),
        "boundary/all_rows": valid.new_tensor(len(valid), dtype=torch.float32),
        "boundary/semantic_before_rows": (valid & gap.gt(0)).sum().float(),
        "boundary/semantic_adjacent_rows": (valid & gap.eq(0)).sum().float(),
        "boundary/semantic_after_rows": (valid & gap.lt(0)).sum().float(),
        "boundary/post_speech_semantic_tokens": (
            rollout.semantic_mask
            & rollout.speech_ended[:, None]
            & (rollout.semantic_group_indices + 1).gt(rollout.speech_stop_groups[:, None])
        )
        .sum()
        .float(),
    }
    for tag in ("before", "adjacent", "after"):
        result[f"boundary/semantic_{tag}_rate_among_speech_eos"] = (
            result[f"boundary/semantic_{tag}_rows"] / denominator
        )
    return result


class RepairedS2SModel(FastS2SModel):
    def _rollout_s2s(self, prompt_inputs):
        from cueduet.runtime.fun_native_rollout import NativeRolloutS2SModel

        return NativeRolloutS2SModel._rollout_s2s(self, prompt_inputs)

    def _joint_student_logits(self, prompt_inputs, rollout):
        width = prompt_inputs["input_ids"].shape[1]
        length = sum((x.shape[1] for x in rollout._exact_tape.lm_inputs))
        positions = rollout.semantic_group_indices + width
        valid = positions[rollout.semantic_mask]
        if not bool(((valid >= width) & (valid < length)).all()):
            raise RuntimeError("Semantic target has no exact live replay position")
        return super()._joint_student_logits(prompt_inputs, rollout)

    def forward(self, **kwargs):
        output = super().forward(**kwargs)
        output.metrics.update({k: v.detach() for (k, v) in self._boundary_metrics.items()})
        return output
