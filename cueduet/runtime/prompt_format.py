from __future__ import annotations
from typing import Any

DEFAULT_TEACHER_SYSTEM_PROMPT = "You are an empathetic spoken chatbot. Reply to the user's spoken query in a helpful, specific, concise, and natural conversational style. For non-neutral vocal emotions, adapt the response to the user's emotional state without relying on generic sympathy, merely naming the emotion, or neglecting the user's actual request. For neutral speech, focus on helpfulness and conversational naturalness."
DEFAULT_TEACHER_USER_TEMPLATE = "Speech transcript:\n{query}\n\nObserved vocal emotion: {emotion}\n\nRespond to the user directly."


def build_teacher_prompt_text(
    tokenizer: Any,
    *,
    query: str,
    emotion: str,
    system_prompt: str = DEFAULT_TEACHER_SYSTEM_PROMPT,
    user_template: str = DEFAULT_TEACHER_USER_TEMPLATE,
    enable_thinking: bool = False,
) -> str:
    user = user_template.format(query=query, emotion=emotion)
    return tokenizer.apply_chat_template(
        [{"role": "system", "content": system_prompt}, {"role": "user", "content": user}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=bool(enable_thinking),
    )
