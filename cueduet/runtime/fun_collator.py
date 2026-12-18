from __future__ import annotations
from typing import Any
import torch
from cueduet.runtime.prompt_format import (
    DEFAULT_TEACHER_SYSTEM_PROMPT,
    DEFAULT_TEACHER_USER_TEMPLATE,
    build_teacher_prompt_text,
)
from cueduet.runtime.fun_audio import (
    AUDIO_TEMPLATE,
    DEFAULT_SYSTEM_PROMPT,
    IGNORE_INDEX,
    FunAudioBatchBuilder,
)

DEFAULT_UNKNOWN_TEACHER_SYSTEM_PROMPT = "You are a spoken chatbot. Reply to the user's spoken query in a helpful, specific, concise, and natural conversational style. Address the user's actual request directly."
DEFAULT_UNKNOWN_TEACHER_USER_TEMPLATE = (
    "Speech transcript:\n{query}\n\nRespond to the user directly."
)


class FunLSOPDCollator:
    """Build one student view and two matched text-teacher views.

    Teacher condition 0 contains the ground-truth label and is the only policy
    target. Condition 1 retains the same helpful/spoken-response contract but
    omits both the emotion label and every instruction to use emotion. It is
    used exclusively to compute detached label-sensitivity weights.
    """

    def __init__(
        self,
        processor: Any,
        teacher_tokenizer: Any,
        *,
        max_length: int = 2048,
        max_new_tokens: int = 256,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        teacher_system_prompt: str = DEFAULT_TEACHER_SYSTEM_PROMPT,
        teacher_user_template: str = DEFAULT_TEACHER_USER_TEMPLATE,
        unknown_teacher_system_prompt: str = DEFAULT_UNKNOWN_TEACHER_SYSTEM_PROMPT,
        unknown_teacher_user_template: str = DEFAULT_UNKNOWN_TEACHER_USER_TEMPLATE,
        include_anchor: bool = False,
    ) -> None:
        self.processor = processor
        self.teacher_tokenizer = teacher_tokenizer
        self.max_length = int(max_length)
        self.max_new_tokens = int(max_new_tokens)
        self.system_prompt = str(system_prompt)
        self.teacher_system_prompt = str(teacher_system_prompt)
        self.teacher_user_template = str(teacher_user_template)
        self.unknown_teacher_system_prompt = str(unknown_teacher_system_prompt)
        self.unknown_teacher_user_template = str(unknown_teacher_user_template)
        self.include_anchor = bool(include_anchor)
        if "{query}" not in self.unknown_teacher_user_template:
            raise ValueError("unknown teacher template must contain {query}")
        if "{emotion}" in self.unknown_teacher_user_template:
            raise ValueError("unknown teacher template must not contain {emotion}")
        self.audio_builder = FunAudioBatchBuilder(
            processor, max_length=max_length, system_prompt=system_prompt
        )
        self.teacher_tokenizer.padding_side = "left"

    def _prompt_text(self) -> str:
        return self.processor.apply_chat_template(
            [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": AUDIO_TEMPLATE},
            ],
            add_generation_prompt=True,
            tokenize=False,
        )

    @staticmethod
    def _tensor_dict(batch: Any) -> dict[str, torch.Tensor]:
        return {key: value for (key, value) in batch.items() if torch.is_tensor(value)}

    def _positive_teacher_text(self, row: dict[str, Any]) -> str:
        return build_teacher_prompt_text(
            self.teacher_tokenizer,
            query=row["query"],
            emotion=row["emotion"],
            system_prompt=self.teacher_system_prompt,
            user_template=self.teacher_user_template,
        )

    def _unknown_teacher_text(self, row: dict[str, Any]) -> str:
        user = self.unknown_teacher_user_template.format(query=row["query"])
        return self.teacher_tokenizer.apply_chat_template(
            [
                {"role": "system", "content": self.unknown_teacher_system_prompt},
                {"role": "user", "content": user},
            ],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )

    def __call__(self, rows: list[dict[str, Any]]) -> dict[str, Any]:
        if not rows:
            raise ValueError("empty Fun LS-OPD batch")
        waveforms = [self.audio_builder.load_audio(row["audio"]) for row in rows]
        prompt = self.processor(
            text=[self._prompt_text()] * len(rows),
            audio=waveforms,
            return_tensors="pt",
            padding=True,
            padding_side="left",
            return_token_type_ids=False,
        )
        prompt_width = int(prompt["input_ids"].shape[1])
        if prompt_width + self.max_new_tokens > self.max_length:
            raise ValueError(
                f"prompt width {prompt_width} + rollout {self.max_new_tokens} exceeds max_length={self.max_length}"
            )
        teacher_texts: list[str] = []
        for row in rows:
            teacher_texts.append(self._positive_teacher_text(row))
            teacher_texts.append(self._unknown_teacher_text(row))
        teacher = self.teacher_tokenizer(
            teacher_texts, add_special_tokens=False, return_tensors="pt", padding=True
        )
        batch_size = len(rows)
        teacher_width = int(teacher["input_ids"].shape[1])
        teacher_ids = teacher["input_ids"].reshape(batch_size, 2, teacher_width)
        teacher_mask = teacher["attention_mask"].reshape(batch_size, 2, teacher_width)
        if torch.equal(teacher_ids[:, 0], teacher_ids[:, 1]):
            raise RuntimeError("label-aware and label-unknown teacher prompts are identical")
        result: dict[str, Any] = {
            "prompt_inputs": self._tensor_dict(prompt),
            "teacher_prompt_ids": teacher_ids,
            "teacher_prompt_mask": teacher_mask,
            "sample_weights": torch.tensor(
                [row["effective_weight"] for row in rows], dtype=torch.float32
            ),
            "sample_ids": [row["sample_id"] for row in rows],
            "emotions": [row["emotion"] for row in rows],
        }
        if self.include_anchor:
            full = self.audio_builder.build(waveforms, [row["answer"] for row in rows])
            anchor = {
                key: value
                for (key, value) in full.items()
                if torch.is_tensor(value) and key != "assistant_token_counts"
            }
            if ((anchor["labels"][:, 1:] != IGNORE_INDEX).sum(dim=1) == 0).any():
                raise ValueError("anchor answer has no supervised tokens")
            result["anchor_inputs"] = anchor
        return result
