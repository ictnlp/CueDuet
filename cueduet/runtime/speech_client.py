from dataclasses import dataclass
import json
import time
import urllib.request
import torch
from cueduet.runtime.speech_client_contract import RepairedSpeechClient
from cueduet.runtime.speech_protocol import CONTRACT, unpack


@dataclass(frozen=True)
class FullSpeechBank:
    rows: list
    positions: list
    metadata: dict


class FullSpeechClient(RepairedSpeechClient):
    def healthcheck(self):
        health = super().healthcheck()
        if health.get("distribution") != CONTRACT or not health.get("no_topk"):
            raise RuntimeError("Refusing non-full speech teacher")
        return health

    def calculate(self, *, response_texts, speech_ids, speech_mask, style_instructions=None):
        valid = speech_mask.bool() & (speech_ids.ge(0) & speech_ids.lt(6561) | speech_ids.eq(6562))
        positions = [torch.where(v)[0] for v in valid]
        request = dict(
            response_texts=list(response_texts),
            speech_token_ids=[speech_ids[i, valid[i]].tolist() for i in range(len(valid))],
            style_instructions=list(style_instructions)
            if style_instructions is not None
            else [""] * len(valid),
            use_style_instruction=self.use_style_instruction,
            style_prompt_template=self.style_prompt_template,
            distribution=CONTRACT,
        )
        req = urllib.request.Request(
            self.base_url + "/score_binary",
            data=json.dumps(request).encode(),
            headers={"Content-Type": "application/json"},
        )
        for attempt in range(self.max_retries):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_seconds) as response:
                    (rows, self.last_metadata) = unpack(response.read(), request)
                return FullSpeechBank(
                    [torch.from_numpy(r) for r in rows], positions, self.last_metadata
                )
            except OSError:
                if attempt + 1 == self.max_retries:
                    raise
                time.sleep(min(8, 2**attempt))
