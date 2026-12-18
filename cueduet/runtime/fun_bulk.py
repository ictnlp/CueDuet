from dataclasses import fields
import time
import torch
from cueduet.runtime.fun_native_replay import RepairedS2SModel, semantic_boundary_metrics
from cueduet.runtime.fun_replay import RolloutTape
from cueduet.runtime.fun_online_model import _move_nested


def replay_inputs(inputs, start, end):
    """Slice batch-major IDs only; flattened audio has already been encoded."""
    result = {
        key: inputs[key][start:end]
        for key in ("teacher_prompt_ids", "teacher_prompt_mask", "sample_weights")
    }
    result["prompt_inputs"] = {
        key: inputs["prompt_inputs"][key][start:end] for key in ("input_ids", "attention_mask")
    }
    if inputs.get("anchor_inputs") is not None:
        raise ValueError("Bulk S2S does not support anchors")
    if inputs.get("speech_style_instructions") is not None:
        result["speech_style_instructions"] = inputs["speech_style_instructions"][start:end]
    return result


def slice_rollout(rollout, start, end):
    batch = rollout.semantic_ids.shape[0]
    if not 0 <= start < end <= batch:
        raise ValueError("Invalid rollout slice")
    values = {}
    for field in fields(rollout):
        value = getattr(rollout, field.name)
        if not torch.is_tensor(value) or value.shape[0] != batch:
            raise ValueError(f"Unexpected rollout field: {field.name}")
        values[field.name] = value[start:end]
    result = type(rollout)(**values)
    tape = rollout._exact_tape
    result._exact_tape = RolloutTape(
        **{field.name: [x[start:end] for x in getattr(tape, field.name)] for field in fields(tape)}
    )
    return result


class BulkS2SModel(RepairedS2SModel):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._bulk_pending = None
        self._bulk_charge = 0.0
        self._bulk_versions = None
        self._bulk_prompt = None

    def parameter_versions(self):
        return tuple((p._version for p in self.policy.parameters() if p.requires_grad))

    @torch.no_grad()
    def prepare_bulk(self, prompt_inputs):
        if self._bulk_pending is not None or self._bulk_versions is not None:
            raise RuntimeError("Previous rollout update was not completely consumed")
        parameter = next(self.policy.parameters())
        prompt_inputs = _move_nested(prompt_inputs, parameter.device, parameter.dtype)
        torch.cuda.synchronize()
        start = time.perf_counter()
        rollout = super()._rollout_s2s(prompt_inputs)
        torch.cuda.synchronize()
        self._bulk_versions = self.parameter_versions()
        self._bulk_prompt = prompt_inputs
        return (rollout, time.perf_counter() - start)

    def queue_slice(self, rollout, start, end, charge):
        if self._bulk_pending is not None or self._bulk_versions is None:
            raise RuntimeError("Invalid same-update replay lifecycle")
        if self.parameter_versions() != self._bulk_versions:
            raise RuntimeError("Weights changed between rollout and replay")
        self._bulk_pending = slice_rollout(rollout, start, end)
        self._bulk_expected = (start, end)
        self._bulk_charge = float(charge)

    def clear_bulk(self):
        self._bulk_pending = self._bulk_versions = self._bulk_prompt = None
        self._bulk_charge = 0.0

    def _rollout_s2s(self, prompt_inputs):
        if self._bulk_pending is None:
            if self._bulk_versions is not None:
                raise RuntimeError("A cached training slice was not queued")
            return super()._rollout_s2s(prompt_inputs)
        (start, end) = self._bulk_expected
        for key in ("input_ids", "attention_mask"):
            if not torch.equal(prompt_inputs[key], self._bulk_prompt[key][start:end]):
                raise RuntimeError("Rollout prompt and replay prompt differ")
        (rollout, self._bulk_pending) = (self._bulk_pending, None)
        self._boundary_metrics = semantic_boundary_metrics(rollout)
        self._phase_seconds["rollout"] = self._bulk_charge
        return rollout

    def forward(self, **kwargs):
        cached = self._bulk_pending is not None
        output = super().forward(**kwargs)
        if cached:
            output.metrics["timing/forward_sec"] += self._bulk_charge
            output.metrics["bulk/rollout_batch_size"] = output.loss.new_tensor(
                self._bulk_prompt["input_ids"].shape[0]
            )
            output.metrics["bulk/replay_batch_size"] = output.loss.new_tensor(
                kwargs["sample_weights"].numel()
            )
        return output
