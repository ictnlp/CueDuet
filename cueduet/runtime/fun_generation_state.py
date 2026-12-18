from __future__ import annotations
from dataclasses import dataclass
from types import MethodType
from typing import Any
import torch
from torch import nn
from cueduet.runtime.fun_boundaries import BatchGenerationState


@dataclass
class _GenerationTracker:
    batch_size: int
    prompt_width: int
    text_eos_token_id: int
    speech_eos_token_id: int
    speech_pad_token_id: int
    group_size: int
    device: torch.device

    def __post_init__(self) -> None:
        self.text_ended = torch.zeros(self.batch_size, dtype=torch.bool, device=self.device)
        self.speech_ended = torch.zeros_like(self.text_ended)
        self.max_length_stopped = torch.zeros_like(self.text_ended)
        self.seen_text_stop = torch.zeros_like(self.text_ended)
        self.pending_text_stop = torch.zeros_like(self.text_ended)
        self.text_stop_steps = torch.full(
            (self.batch_size,), -1, dtype=torch.long, device=self.device
        )
        self.speech_stop_groups = torch.full_like(self.text_stop_steps, -1)
        self.max_stop_steps = torch.full_like(self.text_stop_steps, -1)

    def record_text_stop(self, input_ids: torch.Tensor, stop_mask: torch.Tensor) -> None:
        stop_mask = stop_mask.to(device=self.device, dtype=torch.bool).reshape(-1)
        if stop_mask.numel() == 1 and self.batch_size != 1:
            stop_mask = stop_mask.expand(self.batch_size)
        if stop_mask.numel() != self.batch_size:
            raise RuntimeError("stopping criteria returned an invalid batch mask")
        new_stop = stop_mask & ~self.seen_text_stop
        if not bool(new_stop.any()):
            return
        response_step = int(input_ids.shape[1]) - self.prompt_width - 1
        sampled_eos = input_ids[:, -1].eq(self.text_eos_token_id)
        new_eos = new_stop & sampled_eos
        new_max = new_stop & ~sampled_eos
        self.text_ended |= new_eos
        self.max_length_stopped |= new_max
        self.text_stop_steps.masked_fill_(new_eos, response_step)
        self.max_stop_steps.masked_fill_(new_max, response_step)
        self.pending_text_stop |= new_stop
        self.seen_text_stop |= new_stop

    def deactivate_text_finished_speech(self, model: nn.Module) -> None:
        if not bool(self.pending_text_stop.any()):
            return
        generate_speech = getattr(model, "generate_speech", None)
        if torch.is_tensor(generate_speech):
            model.generate_speech = generate_speech & ~self.pending_text_stop
        self.pending_text_stop.zero_()

    def mask_and_record_speech(
        self, model: nn.Module, tokens: torch.Tensor, previous_speech_width: int
    ) -> torch.Tensor:
        active = getattr(model, "generate_speech", None)
        if not torch.is_tensor(active):
            return tokens
        active = active.to(device=tokens.device, dtype=torch.bool)
        raw_eos = tokens.eq(self.speech_eos_token_id).any(dim=-1)
        new_eos = active & raw_eos & ~self.speech_ended
        if bool(new_eos.any()):
            group_index = int(previous_speech_width) // self.group_size
            self.speech_ended |= new_eos
            self.speech_stop_groups.masked_fill_(new_eos, group_index)
        return torch.where(
            active[:, None], tokens, tokens.new_full(tokens.shape, self.speech_pad_token_id)
        )

    def finalize(self) -> BatchGenerationState:
        return BatchGenerationState(
            text_ended=self.text_ended.detach().clone(),
            speech_ended=self.speech_ended.detach().clone(),
            max_length_stopped=self.max_length_stopped.detach().clone(),
            text_stop_steps=self.text_stop_steps.detach().clone(),
            speech_stop_groups=self.speech_stop_groups.detach().clone(),
            max_stop_steps=self.max_stop_steps.detach().clone(),
        )


class _TrackingStoppingCriteria(list):
    def __init__(self, original: Any, tracker: _GenerationTracker) -> None:
        super().__init__(original)
        self.original = original
        self.tracker = tracker

    def __call__(self, input_ids: torch.Tensor, scores: Any, **kwargs: Any) -> torch.Tensor:
        stopped = self.original(input_ids, scores, **kwargs)
        self.tracker.record_text_stop(input_ids, stopped)
        return stopped


def install_batch_safe_generation_runtime(
    model: nn.Module, *, text_eos_token_id: int, speech_eos_token_id: int, speech_pad_token_id: int
) -> bool:
    """Install one idempotent, instance-local correction around official S2S."""
    if bool(getattr(model, "_batch_safe_runtime_installed", False)):
        return False
    tower = model.audio_invert_tower
    if tower is None:
        raise ValueError("batch-safe S2S runtime requires audio_invert_tower")
    group_size = int(model.config.audio_config.group_size)
    model_class = type(model)
    if not bool(model_class.__dict__.get("_batch_safe_sample_dispatch_installed", False)):
        original_sample = model_class._sample

        def safe_sample_dispatch(
            self: nn.Module,
            input_ids: torch.LongTensor,
            logits_processor: Any,
            stopping_criteria: Any,
            generation_config: Any,
            synced_gpus: bool = False,
            streamer: Any = None,
            **model_kwargs: Any,
        ) -> Any:
            config = getattr(self, "_batch_safe_runtime_config", None)
            if config is None:
                return original_sample(
                    self,
                    input_ids,
                    logits_processor,
                    stopping_criteria,
                    generation_config,
                    synced_gpus=synced_gpus,
                    streamer=streamer,
                    **model_kwargs,
                )
            tracker = _GenerationTracker(
                batch_size=int(input_ids.shape[0]),
                prompt_width=int(input_ids.shape[1]),
                text_eos_token_id=int(config["text_eos_token_id"]),
                speech_eos_token_id=int(config["speech_eos_token_id"]),
                speech_pad_token_id=int(config["speech_pad_token_id"]),
                group_size=int(config["group_size"]),
                device=input_ids.device,
            )
            self._active_batch_generation_tracker = tracker
            tracked_stopping = _TrackingStoppingCriteria(stopping_criteria, tracker)
            try:
                return original_sample(
                    self,
                    input_ids,
                    logits_processor,
                    tracked_stopping,
                    generation_config,
                    synced_gpus=synced_gpus,
                    streamer=streamer,
                    **model_kwargs,
                )
            finally:
                self._batch_safe_generation_state = tracker.finalize()
                self._active_batch_generation_tracker = None

        model_class._sample = safe_sample_dispatch
        model_class._batch_safe_sample_dispatch_installed = True
    original_prepare = model.prepare_inputs_for_generation
    original_crq_forward = tower.crq_generate_forward

    def safe_prepare(self: nn.Module, *args: Any, **kwargs: Any) -> Any:
        tracker = getattr(self, "_active_batch_generation_tracker", None)
        if tracker is not None:
            tracker.deactivate_text_finished_speech(self)
        return original_prepare(*args, **kwargs)

    def safe_crq_forward(self: nn.Module, *args: Any, **kwargs: Any) -> Any:
        previous_width = int(getattr(self, "crq_speech_ids").shape[-1])
        output = original_crq_forward(*args, **kwargs)
        tracker = getattr(model, "_active_batch_generation_tracker", None)
        if tracker is not None:
            self.crq_generate_tokens = tracker.mask_and_record_speech(
                model, self.crq_generate_tokens, previous_width
            )
        return output

    model.prepare_inputs_for_generation = MethodType(safe_prepare, model)
    tower.crq_generate_forward = MethodType(safe_crq_forward, tower)
    model._batch_safe_runtime_config = {
        "text_eos_token_id": int(text_eos_token_id),
        "speech_eos_token_id": int(speech_eos_token_id),
        "speech_pad_token_id": int(speech_pad_token_id),
        "group_size": int(group_size),
    }
    model._batch_safe_runtime_installed = True
    return True
