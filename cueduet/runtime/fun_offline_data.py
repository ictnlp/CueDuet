from __future__ import annotations
import json
from typing import Any, Sequence
import soundfile as sf
import torch

IGNORE_INDEX = -100
AUDIO_TEMPLATE = "<|audio_bos|><|AUDIO|><|audio_eos|>"
AUDIO_PAD_TOKEN = "<|audio_pad|>"
AUDIO_BOS_TOKEN = "<|audio_bos|>"
DEFAULT_SYSTEM_PROMPT = "You are asked to generate both text and speech tokens at the same time. You are an empathetic spoken chatbot. Please provide a helpful response with empathy toward the user's emotional tone."


def _nonempty(value: Any, field: str) -> str:
    if isinstance(value, str) and value.strip():
        return value.strip()
    raise ValueError(f"Missing non-empty field: {field}")


class FunS2SBatchBuilder:
    """Build official dual-resolution targets while masking all user-audio labels."""

    def __init__(
        self,
        processor: Any,
        *,
        max_length: int = 2048,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        delay_tokens: int = 10,
        token_fps: int = 25,
    ) -> None:
        self.processor = processor
        self.max_length = int(max_length)
        self.system_prompt = _nonempty(system_prompt, "system_prompt")
        self.delay_tokens = int(delay_tokens)
        self.token_fps = int(token_fps)
        self.group_size = int(processor.audio_group_size)
        self.processor.tokenizer.padding_side = "right"
        if self.delay_tokens < 0:
            raise ValueError("delay_tokens must be non-negative")

    def _messages(self) -> list[dict[str, str]]:
        return [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": AUDIO_TEMPLATE},
            {"role": "assistant", "content": AUDIO_TEMPLATE},
        ]

    def _input_audio(self, path: str) -> str:
        info = sf.info(path)
        if info.frames <= 0 or info.samplerate <= 0:
            raise ValueError(f"Invalid input waveform: {path}")
        frames = max(1, int(info.frames / info.samplerate * self.token_fps))
        return json.dumps(
            {"path": path, "text": "", "token": AUDIO_PAD_TOKEN * frames}, ensure_ascii=False
        )

    def _target_audio(self, answer: str, tokens: Sequence[int]) -> str:
        token_text = AUDIO_BOS_TOKEN * self.delay_tokens + "".join(
            (f"[AU{int(token):04d}]" for token in tokens)
        )
        return json.dumps({"path": "", "text": answer, "token": token_text}, ensure_ascii=False)

    def build(self, rows: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        if not rows:
            raise ValueError("Cannot build an empty batch")
        rendered = self.processor.apply_chat_template(
            self._messages(), add_generation_prompt=False, tokenize=False
        )
        texts = [rendered] * len(rows)
        audios: list[str] = []
        target_groups = []
        for row in rows:
            tokens = row["response_tokens"]
            audios.extend(
                (self._input_audio(row["input_audio"]), self._target_audio(row["answer"], tokens))
            )
            target_groups.append(
                (self.delay_tokens + len(tokens) + self.group_size - 1) // self.group_size
            )
            if target_groups[-1] < len(
                self.processor.tokenizer.encode(row["answer"], add_special_tokens=False)
            ):
                raise ValueError("Native speech-aligned text capacity would truncate the answer")
        batch = self.processor(
            text=texts, audio=audios, return_tensors="pt", padding=True, return_token_type_ids=False
        )
        # The public processor expands codec placeholders but does not consume
        # the JSON transcript. Supply the same separate transcript tensors used
        # by the training collator, never the user's transcript.
        width = batch["speech_ids"].shape[1] // self.group_size
        text_ids = torch.full((2 * len(rows), width), 151645, dtype=torch.long)
        text_mask = torch.zeros(2 * len(rows), dtype=torch.bool)
        for i, row in enumerate(rows):
            ids = self.processor.tokenizer.encode(row["answer"], add_special_tokens=False)
            text_ids[2 * i + 1, : len(ids)] = torch.tensor(ids, dtype=torch.long)
            text_mask[2 * i + 1] = True
        batch["text_ids"] = text_ids
        batch["text_attention_mask"] = text_mask
        if batch["input_ids"].shape[1] > self.max_length:
            raise ValueError(
                f"Sequence length {batch['input_ids'].shape[1]} exceeds max_length={self.max_length}"
            )
        labels = torch.full_like(batch["input_ids"], IGNORE_INDEX)
        audio_token_id = int(self.processor.audio_token_id)
        audio_eos_id = int(
            self.processor.tokenizer.convert_tokens_to_ids(self.processor.audio_eos_token)
        )
        for index, groups in enumerate(target_groups):
            positions = torch.where(batch["input_ids"][index] == audio_token_id)[0]
            if len(positions) < groups:
                raise ValueError(
                    f"Sample {index}: only {len(positions)} audio positions for {groups} target groups"
                )
            target_positions = positions[-groups:]
            labels[index, target_positions] = batch["input_ids"][index, target_positions]
            eos_position = int(target_positions[-1]) + 1
            if (
                eos_position >= labels.shape[1]
                or int(batch["input_ids"][index, eos_position]) != audio_eos_id
            ):
                raise ValueError(
                    f"Sample {index}: target audio EOS is not adjacent to target placeholders"
                )
            labels[index, eos_position] = audio_eos_id
            # Supervise the complete assistant span, including text stop. Omitting
            # im_end trains no semantic EOS and makes fixed-trajectory KD invalid.
            bos_position = int(target_positions[0]) - 1
            text_end = eos_position + 1
            if int(
                batch["input_ids"][index, bos_position]
            ) != self.processor.tokenizer.convert_tokens_to_ids(AUDIO_BOS_TOKEN):
                raise ValueError("Missing native assistant audio BOS")
            if text_end >= labels.shape[1] or int(batch["input_ids"][index, text_end]) != 151645:
                raise ValueError("Missing native assistant im_end")
            labels[index, bos_position : text_end + 1] = batch["input_ids"][
                index, bos_position : text_end + 1
            ]
        result = {key: value for (key, value) in batch.items() if torch.is_tensor(value)}
        result["labels"] = labels
        return result
