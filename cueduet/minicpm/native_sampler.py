"""Exact native nonstreaming Talker logit transforms for vLLM V1."""

import torch
from vllm.v1.sample.logits_processor.interface import LogitsProcessor, MoveDirectionality
from .sampling_math import transform_batch


class NativeSpeechProcessor(LogitsProcessor):
    def __init__(self, vllm_config, device, is_pin_memory):
        self.requests = {}

    def is_argmax_invariant(self):
        return False

    def update_state(self, batch_update):
        if batch_update is None:
            return
        for idx in batch_update.removed:
            self.requests.pop(idx, None)
        for idx, params, prompt, output in batch_update.added:
            self.requests[idx] = (bool((params.extra_args or {}).get("native_speech")), output)
        for src, dst, direction in batch_update.moved:
            if direction == MoveDirectionality.SWAP:
                (self.requests[src], self.requests[dst]) = (self.requests[dst], self.requests[src])
            else:
                self.requests[dst] = self.requests.pop(src)

    def apply(self, logits):
        active = [(idx, history) for (idx, (enabled, history)) in self.requests.items() if enabled]
        if active:
            assert all((t >= 0 for (_, h) in active for t in h[-16:])), (
                "Unresolved asynchronous sampled token"
            )
            indices = torch.tensor([i for (i, h) in active], device=logits.device)
            logits[indices] = transform_batch(logits[indices], [h for (i, h) in active])
        return logits
