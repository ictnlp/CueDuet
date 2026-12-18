import os
import time
import torch
from cueduet.runtime.fun_replay import ExactReplayS2SModel
from cueduet.runtime.fun_padding import install_crq_padding_correction


class FastS2SModel(ExactReplayS2SModel):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        base = self.policy.get_base_model()
        install_crq_padding_correction(base)
        if os.environ.get("S2S_CRQ_GRAPH", "0") == "1":
            from cueduet.runtime.fun_decode_graph import install_crq_decode_graph

            install_crq_decode_graph(base, self.max_new_tokens)
        if os.environ.get("S2S_LANGUAGE_GRAPH", "0") == "1":
            from cueduet.runtime.fun_decode_graph import install_language_decode_graph

            install_language_decode_graph(base, self.max_new_tokens)
        self._teacher_context = None
        self._phase_seconds = {}

    def _joint_student_logits(self, prompt_inputs, rollout):
        if self._teacher_context is not None:
            (ids, mask, styles) = self._teacher_context
            self.remote_teacher_client.begin_score(
                teacher_prompt_ids=ids,
                teacher_prompt_mask=mask,
                response_ids=rollout.semantic_ids,
                response_mask=rollout.semantic_mask,
            )
            self.remote_speech_teacher_client.begin_score(
                response_texts=self._decode_rollout_text(rollout),
                speech_ids=rollout.speech_policy_ids,
                speech_mask=rollout.speech_policy_mask,
                style_instructions=styles,
            )
        torch.cuda.synchronize()
        t = time.perf_counter()
        result = super()._joint_student_logits(prompt_inputs, rollout)
        torch.cuda.synchronize()
        self._phase_seconds["replay"] = time.perf_counter() - t
        return result

    def forward(self, **kwargs):
        if self._teacher_context is not None:
            raise RuntimeError("Concurrent forward on a student is unsupported")
        self._teacher_context = (
            kwargs["teacher_prompt_ids"],
            kwargs["teacher_prompt_mask"],
            kwargs.get("speech_style_instructions"),
        )
        self._phase_seconds = {}
        torch.cuda.synchronize()
        start = time.perf_counter()
        try:
            output = super().forward(**kwargs)
            torch.cuda.synchronize()
            for k, v in self._phase_seconds.items():
                output.metrics[f"timing/{k}_sec"] = output.loss.new_tensor(v)
            output.metrics["timing/forward_sec"] = output.loss.new_tensor(
                time.perf_counter() - start
            )
            output.metrics["pure_ls/alpha_ignored"] = output.loss.new_tensor(1.0)
            output.metrics["pure_ls/constant_weight"] = output.loss.new_tensor(0.0)
            return output
        finally:
            self._teacher_context = None
            for client in (self.remote_teacher_client, self.remote_speech_teacher_client):
                client.clear_pending()
