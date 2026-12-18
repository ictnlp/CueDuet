from concurrent.futures import ThreadPoolExecutor
import json
import os
import urllib.request
import numpy as np
import torch
from cueduet.runtime.topk_projection import VLLMTopKTeacherClient
from cueduet.runtime.speech_client_base import CosyVoice3TopKTeacherClient, SpeechTopKBank
from cueduet.runtime.text_rpc import entries_from_tensors, to_bank, post
from cueduet.runtime.text_protocol import request_hash
from cueduet.runtime.speech_protocol_base import DEFAULT_PREFIX, unpack_bank


def snapshot(kwargs):
    return {k: v.detach().cpu().clone() if torch.is_tensor(v) else v for (k, v) in kwargs.items()}


def signature(kwargs):
    return request_hash({k: v.tolist() if torch.is_tensor(v) else v for (k, v) in kwargs.items()})


class SameStepPrefetch:
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.pending = None

    def begin_score(self, **kwargs):
        if self.pending is not None:
            raise RuntimeError("Unconsumed previous-step teacher request")
        frozen = snapshot(kwargs)
        self.pending = (signature(frozen), self.pool.submit(self.calculate, **frozen))

    def score_bank(self, **kwargs):
        if self.pending is None:
            return self.calculate(**snapshot(kwargs))
        (expected, future) = self.pending
        self.pending = None
        if signature(snapshot(kwargs)) != expected:
            raise RuntimeError("Prefetched teacher policy is stale/reordered")
        return future.result(timeout=600)

    def clear_pending(self):
        if self.pending is not None:
            (_, future) = self.pending
            self.pending = None
            future.cancel()


class FastTextClient(SameStepPrefetch, VLLMTopKTeacherClient):
    def calculate(
        self,
        *,
        teacher_prompt_ids,
        teacher_prompt_mask,
        response_ids,
        response_mask,
        condition_mask=None,
    ):
        if condition_mask is not None:
            raise ValueError("Exactly two teacher views required")
        if (self.top_k, self.ordinary_vocab_size, self.text_eos_token_id) != (64, 151669, 151645):
            raise ValueError("Unexpected text teacher support")
        rank = int(os.environ.get("RANK", "0"))
        entries = entries_from_tensors(
            teacher_prompt_ids, teacher_prompt_mask, response_ids, response_mask, rank
        )
        raw = post(
            self.base_url.removesuffix("/v1"),
            "/score",
            dict(
                entries=entries,
                reply_only=True,
                ordinary_vocab_size=self.ordinary_vocab_size,
                text_eos_token_id=self.text_eos_token_id,
            ),
            True,
        )
        (bank, self.last_metadata) = to_bank(
            raw, entries, len(response_ids), response_ids.shape[1], rank
        )
        return bank


class FastSpeechClient(SameStepPrefetch, CosyVoice3TopKTeacherClient):
    def healthcheck(self):
        health = super().healthcheck()
        if health.get("default_prefix") != DEFAULT_PREFIX:
            raise RuntimeError("Uncorrected speech teacher conditioning")
        return health

    def calculate(self, *, response_texts, speech_ids, speech_mask, style_instructions=None):
        (batch, width) = speech_ids.shape
        valid = speech_mask.bool() & (
            speech_ids.ge(0) & speech_ids.lt(self.speech_content_vocab_size)
            | speech_ids.eq(self.speech_eos_token_id)
        )
        positions = [torch.where(v)[0].numpy() for v in valid]
        request = dict(
            response_texts=list(response_texts),
            speech_token_ids=[speech_ids[i, valid[i]].tolist() for i in range(batch)],
            style_instructions=list(style_instructions)
            if style_instructions is not None
            else [""] * batch,
            use_style_instruction=self.use_style_instruction,
            style_prompt_template=self.style_prompt_template,
            top_k=self.top_k,
        )
        req = urllib.request.Request(
            self.base_url + "/score_binary",
            data=json.dumps(request).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=self.timeout_seconds) as response:
            (ids, lp, lengths, self.last_metadata) = unpack_bank(response.read(), request)
        result_ids = np.full((batch, width, self.top_k), -1, np.int64)
        result_lp = np.full(result_ids.shape, -np.inf, np.float32)
        for i, pos in enumerate(positions):
            result_ids[i, pos] = ids[i, : lengths[i]]
            result_lp[i, pos] = lp[i, : lengths[i]]
        return SpeechTopKBank(torch.from_numpy(result_ids), torch.from_numpy(result_lp))
