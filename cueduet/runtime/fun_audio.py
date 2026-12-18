from __future__ import annotations
import math
import re
from typing import Any, Optional
import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

IGNORE_INDEX = -100
AUDIO_TEMPLATE = "<|audio_bos|><|AUDIO|><|audio_eos|>"
DEFAULT_SYSTEM_PROMPT = "You are asked to generate text tokens. You are an empathetic spoken chatbot. Please provide a helpful response with empathy toward the user's emotional tone."
LEADING_THINK_BLOCK = re.compile("^\\s*<think>.*?</think>\\s*", re.DOTALL)


def _nonempty(value: Any, field: str) -> str:
    if isinstance(value, str) and value.strip():
        return value.strip()
    raise ValueError(f"Missing non-empty field: {field}")


def clean_assistant_answer(value: Any) -> str:
    """Remove teacher-side thinking wrappers before they reach Fun labels."""
    answer = _nonempty(value, "answer")
    while True:
        match = LEADING_THINK_BLOCK.match(answer)
        if match is None:
            break
        answer = answer[match.end() :].lstrip()
    if answer.lstrip().startswith("<think>"):
        raise ValueError("assistant answer starts with an unclosed <think> block")
    return _nonempty(answer, "answer after removing leading thinking block")


class FunAudioBatchBuilder:
    """Create labels that supervise assistant text only."""

    def __init__(
        self,
        processor: Any,
        *,
        max_length: int = 2048,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        sampling_rate: int = 16000,
    ) -> None:
        self.processor = processor
        self.max_length = int(max_length)
        self.system_prompt = _nonempty(system_prompt, "system_prompt")
        self.sampling_rate = int(sampling_rate)
        self.processor.tokenizer.padding_side = "right"

    def load_audio(self, path: str) -> np.ndarray:
        (waveform, sample_rate) = sf.read(path, dtype="float32", always_2d=True)
        waveform = waveform.mean(axis=1, dtype=np.float32)
        if waveform.size == 0:
            raise ValueError(f"Empty waveform: {path}")
        if int(sample_rate) != self.sampling_rate:
            divisor = math.gcd(int(sample_rate), self.sampling_rate)
            waveform = resample_poly(
                waveform, self.sampling_rate // divisor, int(sample_rate) // divisor
            ).astype(np.float32, copy=False)
        return np.asarray(waveform, dtype=np.float32)

    def _messages(self, answer: Optional[str]) -> list[dict[str, str]]:
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": AUDIO_TEMPLATE},
        ]
        if answer is not None:
            messages.append({"role": "assistant", "content": answer})
        return messages

    def _text(self, answer: Optional[str]) -> str:
        prompt = self.processor.apply_chat_template(
            self._messages(None), add_generation_prompt=True, tokenize=False
        )
        if answer is None:
            return prompt
        return prompt + clean_assistant_answer(answer) + "<|im_end|>\n"

    def build(self, waveforms: list[np.ndarray], answers: list[str]) -> dict[str, torch.Tensor]:
        if len(waveforms) != len(answers) or not answers:
            raise ValueError("waveforms and answers must have equal non-zero length")
        full_texts = [self._text(answer) for answer in answers]
        prompt_texts = [self._text(None) for _ in answers]
        common = {
            "audio": waveforms,
            "return_tensors": "pt",
            "padding": True,
            "return_token_type_ids": False,
        }
        full = self.processor(text=full_texts, **common)
        prompt = self.processor(text=prompt_texts, **common)
        if full["input_ids"].shape[1] > self.max_length:
            raise ValueError(
                f"Fun-Audio-Chat sequence length {full['input_ids'].shape[1]} exceeds max_length={self.max_length}; audio tokens are never truncated"
            )
        labels = full["input_ids"].clone()
        labels[full["attention_mask"] == 0] = IGNORE_INDEX
        prompt_lengths = prompt["attention_mask"].sum(dim=1)
        for index, length in enumerate(prompt_lengths.tolist()):
            labels[index, : int(length)] = IGNORE_INDEX
        token_counts = (labels[:, 1:] != IGNORE_INDEX).sum(dim=1)
        if (token_counts <= 0).any():
            raise ValueError("At least one branch has no assistant supervision tokens")
        result = {key: value for (key, value) in full.items() if torch.is_tensor(value)}
        result["labels"] = labels
        result["assistant_token_counts"] = token_counts
        return result
