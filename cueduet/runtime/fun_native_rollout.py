import os, time
from pathlib import Path
import torch
from cueduet.runtime.fun_prefetch import FastS2SModel
from cueduet.runtime.fun_replay import RolloutTape, restore_actual_speech_decisions
from cueduet.runtime.fun_token_boundary import make_token_kinds
from cueduet.runtime.fun_online_model import extract_s2s_text_rollout
from cueduet.runtime.fun_generation_state import BatchGenerationState
from cueduet.runtime.fun_native_client import NativeRolloutClient


def unpack_rollout(model, inputs, value):
    device = inputs["input_ids"].device
    tape = RolloutTape(**{k: [x.to(device) for x in v] for (k, v) in value["tape"].items()})
    state = BatchGenerationState(**{k: v.to(device) for (k, v) in value["state"].items()})
    result = extract_s2s_text_rollout(
        generated_text_ids=value["text"].to(device),
        generated_speech_ids=value["speech"].to(device),
        prompt_width=inputs["input_ids"].shape[1],
        generation_state=state,
        semantic_stop_at_speech_boundary=False,
        **{
            name: getattr(model, name)
            for name in (
                "group_size",
                "ordinary_vocab_size",
                "audio_bos_token_id",
                "audio_eos_token_id",
                "speech_eos_token_id",
                "speech_pad_token_id",
                "text_eos_token_id",
                "text_pad_token_id",
                "sil_token_id",
                "excluded_text_token_ids",
            )
        },
    )
    restore_actual_speech_decisions(
        result, tape, model.group_size, model.speech_eos_token_id, model.speech_pad_token_id
    )
    result._exact_tape = tape
    return result


class NativeRolloutS2SModel(FastS2SModel):
    def init_native(self):
        if hasattr(self, "native_client"):
            return
        if (
            self.rollout_temperature not in (0.0, 1.0)
            or self.rollout_top_k
            or self.rollout_top_p != 1.0
            or (self.rollout_repetition_penalty != 1.0)
        ):
            raise ValueError("Native worker only supports the audited OPD sampler")
        rank = int(os.environ.get("LOCAL_RANK", "0"))
        urls = os.environ["FUN_NATIVE_URLS"].split(",")
        dirs = os.environ["FUN_NATIVE_WORK_DIRS"].split(",")
        if len(urls) != int(os.environ.get("LOCAL_WORLD_SIZE", "1")) or len(dirs) != len(urls):
            raise ValueError("One isolated rollout worker per local training rank is required")
        if len(set(urls)) != len(urls) or len({str(Path(d).resolve()) for d in dirs}) != len(dirs):
            raise ValueError(
                "Rollout workers and private IPC directories cannot be shared between ranks"
            )
        self.native_client = NativeRolloutClient(urls[rank], dirs[rank])
        self.native_token_kinds = make_token_kinds(
            self.student_tokenizer, self.ordinary_vocab_size, self.excluded_text_token_ids, "cpu"
        )

    @torch.no_grad()
    def _rollout_s2s(self, prompt_inputs):
        NativeRolloutS2SModel.init_native(self)
        start = time.perf_counter()
        (value, audit) = self.native_client.rollout(
            self.policy,
            prompt_inputs,
            self.native_token_kinds,
            self.max_new_tokens,
            self.min_new_tokens,
            self.rollout_temperature > 0,
            self.capture_probability_audit,
        )
        result = unpack_rollout(self, prompt_inputs, value)
        from cueduet.runtime.fun_native_replay import semantic_boundary_metrics

        self._boundary_metrics = semantic_boundary_metrics(result)
        self._phase_seconds["rollout"] = time.perf_counter() - start
        self._phase_seconds["native_generate"] = audit["generation_seconds"]
        self._phase_seconds["native_sync"] = audit["sync"].get("seconds", 0.0)
        return result
