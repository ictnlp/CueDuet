from __future__ import annotations
import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any
import torch


@dataclass(frozen=True)
class RemoteTopKBank:
    """Teacher log-prob atoms for [batch, conditions, response, top_k]."""

    token_ids: torch.Tensor
    logprobs: torch.Tensor


def densify_topk_policy(
    *, student_logits: torch.Tensor, token_ids: torch.Tensor, teacher_logprobs: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Project a sparse teacher policy onto the student's full vocabulary.

    Top-K atoms retain the exact probabilities returned by vLLM.  The missing
    mass is distributed over the remaining vocabulary in proportion to the
    detached student policy.  Thus the unobserved tail supplies only a total
    mass constraint, not an invented uniform or zero-probability target.
    """
    device = student_logits.device
    token_ids = token_ids.to(device=device, dtype=torch.long)
    teacher_logprobs = teacher_logprobs.to(device=device, dtype=torch.float32)
    if (
        token_ids.shape != teacher_logprobs.shape
        or token_ids.shape[:-1] != student_logits.shape[:-1]
    ):
        raise ValueError("remote Top-K policy shape mismatch")
    vocabulary = int(student_logits.shape[-1])
    valid = token_ids.ge(0) & token_ids.lt(vocabulary) & teacher_logprobs.isfinite()
    safe_ids = token_ids.masked_fill(~valid, 0)
    values = teacher_logprobs.exp().masked_fill(~valid, 0.0)
    raw_known_mass = values.sum(dim=-1)
    known_mass = raw_known_mass.clamp(0.0, 1.0)
    values = values * (known_mass / raw_known_mass.clamp_min(1e-12))[..., None]
    teacher_probability = torch.softmax(student_logits.detach().float(), dim=-1)
    flat_probability = teacher_probability.view(-1, vocabulary)
    flat_ids = safe_ids.view(-1, safe_ids.shape[-1])
    flat_valid = valid.view(-1, valid.shape[-1])
    flat_rows = torch.arange(flat_probability.shape[0], device=device)[:, None].expand_as(flat_ids)
    flat_probability[flat_rows[flat_valid], flat_ids[flat_valid]] = 0.0
    del flat_probability, flat_ids, flat_valid, flat_rows
    teacher_probability.div_(teacher_probability.sum(dim=-1, keepdim=True).clamp_min(1e-12))
    teacher_probability.mul_((1.0 - known_mass)[..., None])
    teacher_probability.scatter_add_(dim=-1, index=safe_ids, src=values)
    teacher_probability.div_(teacher_probability.sum(dim=-1, keepdim=True).clamp_min(1e-12))
    teacher_probability.clamp_min_(1e-30).log_()
    return (teacher_probability, known_mass)


class VLLMTopKTeacherClient:
    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        top_k: int = 64,
        timeout_seconds: float = 120.0,
        max_retries: int = 3,
        ordinary_vocab_size: int = 151643,
        text_eos_token_id: int = 151645,
    ) -> None:
        if top_k < 1 or timeout_seconds <= 0 or max_retries < 1:
            raise ValueError("invalid remote teacher client configuration")
        self.base_url = base_url.rstrip("/")
        self.model = str(model)
        self.top_k = int(top_k)
        self.timeout_seconds = float(timeout_seconds)
        self.max_retries = int(max_retries)
        self.ordinary_vocab_size = int(ordinary_vocab_size)
        self.text_eos_token_id = int(text_eos_token_id)

    def _canonical_id(self, token_id: int) -> int | None:
        if 0 <= token_id < self.ordinary_vocab_size:
            return token_id
        if token_id == self.text_eos_token_id:
            return self.ordinary_vocab_size
        return None

    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        request = urllib.request.Request(
            f"{self.base_url}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        last_error: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                    result = json.loads(response.read())
                if not isinstance(result, dict):
                    raise TypeError("remote teacher returned no JSON object")
                return result
            except urllib.error.HTTPError as error:
                body = error.read().decode("utf-8", errors="replace")
                last_error = RuntimeError(f"HTTP {error.code} {error.reason}: {body}")
                if attempt + 1 < self.max_retries:
                    time.sleep(min(8.0, 2.0**attempt))
            except (OSError, ValueError) as error:
                last_error = error
                if attempt + 1 < self.max_retries:
                    time.sleep(min(8.0, 2.0**attempt))
        raise RuntimeError(f"remote teacher request failed: {last_error!r}")

    def healthcheck(self) -> None:
        try:
            with urllib.request.urlopen(
                f"{self.base_url}/models", timeout=min(self.timeout_seconds, 10.0)
            ) as response:
                payload = json.loads(response.read())
        except Exception as error:
            raise RuntimeError(
                f"remote teacher is not ready at {self.base_url}: {error!r}"
            ) from error
        names = {str(item.get("id")) for item in payload.get("data", []) if isinstance(item, dict)}
        if self.model not in names:
            raise RuntimeError(
                f"served teacher {self.model!r} not in /models response: {sorted(names)}"
            )

    @staticmethod
    def _unpadded(values: torch.Tensor, mask: torch.Tensor) -> list[int]:
        return [int(value) for value in values[mask.bool()].tolist()]

    def score_bank(
        self,
        *,
        teacher_prompt_ids: torch.Tensor,
        teacher_prompt_mask: torch.Tensor,
        response_ids: torch.Tensor,
        response_mask: torch.Tensor,
        condition_mask: torch.Tensor | None = None,
    ) -> RemoteTopKBank:
        if teacher_prompt_ids.ndim != 3:
            raise ValueError("teacher_prompt_ids must be [batch,conditions,width]")
        if teacher_prompt_mask.shape != teacher_prompt_ids.shape:
            raise ValueError("teacher prompt mask shape mismatch")
        (batch, conditions, _) = teacher_prompt_ids.shape
        if response_ids.shape != response_mask.shape or response_ids.shape[0] != batch:
            raise ValueError("response tensors have incompatible shapes")
        if condition_mask is None:
            condition_mask = torch.ones(batch, conditions, dtype=torch.bool)
        else:
            condition_mask = torch.as_tensor(condition_mask, dtype=torch.bool).cpu()
            if condition_mask.shape != (batch, conditions):
                raise ValueError("condition_mask must be [batch,conditions]")
        if not condition_mask.any(dim=-1).all():
            raise ValueError("every example must select at least one condition")
        prompts: list[list[int]] = []
        prompt_lengths: list[int] = []
        response_lengths: list[int] = []
        locations: list[tuple[int, int]] = []
        for batch_index in range(batch):
            response = self._unpadded(response_ids[batch_index], response_mask[batch_index])
            for condition in range(conditions):
                if not bool(condition_mask[batch_index, condition]):
                    continue
                prefix = self._unpadded(
                    teacher_prompt_ids[batch_index, condition],
                    teacher_prompt_mask[batch_index, condition],
                )
                prompts.append([*prefix, *response])
                prompt_lengths.append(len(prefix))
                response_lengths.append(len(response))
                locations.append((batch_index, condition))
        payload = self._post(
            "/completions",
            {
                "model": self.model,
                "prompt": prompts,
                "max_tokens": 1,
                "temperature": 0.0,
                "top_p": 1.0,
                "prompt_logprobs": self.top_k,
                "return_token_ids": True,
                "add_special_tokens": False,
            },
        )
        choices = sorted(payload.get("choices", []), key=lambda item: item["index"])
        if len(choices) != len(prompts):
            raise RuntimeError(
                f"remote teacher returned {len(choices)} choices for {len(prompts)} prompts"
            )
        response_width = int(response_ids.shape[1])
        token_ids = torch.full(
            (batch, conditions, response_width, self.top_k), -1, dtype=torch.long
        )
        logprobs = torch.full(
            (batch, conditions, response_width, self.top_k), float("-inf"), dtype=torch.float32
        )
        for flat_index, choice in enumerate(choices):
            prompt_logprobs = choice.get("prompt_logprobs")
            if not isinstance(prompt_logprobs, list):
                raise RuntimeError("vLLM response omitted prompt_logprobs")
            start = prompt_lengths[flat_index]
            length = response_lengths[flat_index]
            if len(prompt_logprobs) < start + length:
                raise RuntimeError("vLLM prompt_logprobs are shorter than the response")
            (batch_index, condition) = locations[flat_index]
            for position, values in enumerate(prompt_logprobs[start : start + length]):
                if not isinstance(values, dict):
                    raise RuntimeError("missing prompt log-prob dictionary")
                atoms = []
                for raw_token_id, record in values.items():
                    canonical_id = self._canonical_id(int(raw_token_id))
                    if canonical_id is None:
                        continue
                    value = (
                        record.get("logprob")
                        if isinstance(record, dict)
                        else getattr(record, "logprob", None)
                    )
                    if value is not None:
                        atoms.append((canonical_id, float(value)))
                atoms.sort(key=lambda item: item[1], reverse=True)
                for rank, (canonical_id, value) in enumerate(atoms[: self.top_k]):
                    token_ids[batch_index, condition, position, rank] = canonical_id
                    logprobs[batch_index, condition, position, rank] = value
        return RemoteTopKBank(token_ids=token_ids, logprobs=logprobs)
