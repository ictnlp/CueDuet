from __future__ import annotations
import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Sequence
import torch


@dataclass(frozen=True)
class SpeechTopKBank:
    """Sparse speech policy atoms shaped ``[batch, time, top_k]``."""

    token_ids: torch.Tensor
    logprobs: torch.Tensor


class CosyVoice3TopKTeacherClient:
    """Score a sampled Fun codec trajectory under CosyVoice3.

    The server consumes the decoded student response text and performs one
    teacher-forced CosyVoice3 LLM pass over the sampled codec tokens.  Common
    content IDs plus the shared EOS decision are returned; BOS/Pad/Task remain
    outside the OPD support.
    """

    def __init__(
        self,
        *,
        base_url: str,
        top_k: int = 64,
        timeout_seconds: float = 240.0,
        max_retries: int = 3,
        speech_content_vocab_size: int = 6561,
        speech_eos_token_id: int = 6562,
        use_style_instruction: bool = False,
        style_prompt_template: str = "You are a helpful assistant. {instruction}<|endofprompt|>",
    ) -> None:
        if top_k < 1 or timeout_seconds <= 0 or max_retries < 1:
            raise ValueError("invalid CosyVoice3 teacher client configuration")
        if "{instruction}" not in style_prompt_template:
            raise ValueError("style_prompt_template must contain {instruction}")
        self.base_url = base_url.rstrip("/")
        self.top_k = int(top_k)
        self.timeout_seconds = float(timeout_seconds)
        self.max_retries = int(max_retries)
        self.speech_content_vocab_size = int(speech_content_vocab_size)
        self.speech_eos_token_id = int(speech_eos_token_id)
        self.use_style_instruction = bool(use_style_instruction)
        self.style_prompt_template = str(style_prompt_template)

    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        request = urllib.request.Request(
            f"{self.base_url}{path}",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        last_error: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                    result = json.loads(response.read())
                if not isinstance(result, dict):
                    raise TypeError("speech teacher returned no JSON object")
                return result
            except urllib.error.HTTPError as error:
                body = error.read().decode("utf-8", errors="replace")
                last_error = RuntimeError(f"HTTP {error.code} {error.reason}: {body}")
            except (OSError, ValueError) as error:
                last_error = error
            if attempt + 1 < self.max_retries:
                time.sleep(min(8.0, 2.0**attempt))
        raise RuntimeError(f"speech teacher request failed: {last_error!r}")

    def healthcheck(self) -> dict[str, Any]:
        try:
            with urllib.request.urlopen(
                f"{self.base_url}/health", timeout=min(self.timeout_seconds, 10.0)
            ) as response:
                payload = json.loads(response.read())
        except Exception as error:
            raise RuntimeError(
                f"CosyVoice3 teacher is not ready at {self.base_url}: {error!r}"
            ) from error
        if int(payload.get("speech_content_vocab_size", -1)) != self.speech_content_vocab_size:
            raise RuntimeError(
                f"CosyVoice3 teacher content vocabulary does not match Fun: server={payload.get('speech_content_vocab_size')} client={self.speech_content_vocab_size}"
            )
        if int(payload.get("speech_eos_token_id", -1)) != self.speech_eos_token_id:
            raise RuntimeError(
                f"CosyVoice3 teacher EOS does not match Fun: server={payload.get('speech_eos_token_id')} client={self.speech_eos_token_id}"
            )
        return payload

    @staticmethod
    def _unpadded(values: torch.Tensor, mask: torch.Tensor) -> list[int]:
        return [int(value) for value in values[mask.bool()].detach().cpu().tolist()]

    def score_bank(
        self,
        *,
        response_texts: Sequence[str],
        speech_ids: torch.Tensor,
        speech_mask: torch.Tensor,
        style_instructions: Sequence[str] | None = None,
    ) -> SpeechTopKBank:
        if speech_ids.ndim != 2 or speech_mask.shape != speech_ids.shape:
            raise ValueError("speech IDs/mask must have shape [batch,time]")
        (batch, width) = speech_ids.shape
        if len(response_texts) != batch:
            raise ValueError("response_texts batch mismatch")
        if style_instructions is None:
            style_instructions = [""] * batch
        if len(style_instructions) != batch:
            raise ValueError("style_instructions batch mismatch")
        policy_mask = speech_mask.bool() & (
            speech_ids.ge(0) & speech_ids.lt(self.speech_content_vocab_size)
            | speech_ids.eq(self.speech_eos_token_id)
        )
        policy_positions = [
            torch.where(policy_mask[index])[0].detach().cpu().tolist() for index in range(batch)
        ]
        trajectories = [
            self._unpadded(speech_ids[index], policy_mask[index]) for index in range(batch)
        ]
        if any((not values for values in trajectories)):
            raise ValueError("every sample must contain at least one speech token")
        payload = self._post(
            "/score",
            {
                "response_texts": [str(value) for value in response_texts],
                "speech_token_ids": trajectories,
                "style_instructions": [str(value) for value in style_instructions],
                "use_style_instruction": self.use_style_instruction,
                "style_prompt_template": self.style_prompt_template,
                "top_k": self.top_k,
            },
        )
        raw_ids = payload.get("token_ids")
        raw_logprobs = payload.get("logprobs")
        if not isinstance(raw_ids, list) or not isinstance(raw_logprobs, list):
            raise RuntimeError("speech teacher response omitted policy atoms")
        if len(raw_ids) != batch or len(raw_logprobs) != batch:
            raise RuntimeError("speech teacher response batch mismatch")
        token_ids = torch.full((batch, width, self.top_k), -1, dtype=torch.long)
        logprobs = torch.full((batch, width, self.top_k), float("-inf"), dtype=torch.float32)
        for sample_index, (sample_ids, sample_logprobs, expected, positions) in enumerate(
            zip(raw_ids, raw_logprobs, trajectories, policy_positions, strict=True)
        ):
            if len(sample_ids) != len(expected) or len(sample_logprobs) != len(expected):
                raise RuntimeError(f"speech teacher length mismatch for sample {sample_index}")
            for original_position, ids, values in zip(
                positions, sample_ids, sample_logprobs, strict=True
            ):
                if len(ids) != len(values):
                    raise RuntimeError("speech teacher atom ID/logprob mismatch")
                for rank, (token_id, logprob) in enumerate(
                    zip(ids[: self.top_k], values[: self.top_k], strict=True)
                ):
                    token_id = int(token_id)
                    if token_id == self.speech_eos_token_id:
                        token_id = self.speech_content_vocab_size
                    elif not 0 <= token_id < self.speech_content_vocab_size:
                        continue
                    token_ids[sample_index, original_position, rank] = token_id
                    logprobs[sample_index, original_position, rank] = float(logprob)
        return SpeechTopKBank(token_ids=token_ids, logprobs=logprobs)
