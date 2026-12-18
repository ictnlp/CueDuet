"""The student never receives transcripts, cue labels, or reference responses."""

from cueduet.runtime.prompt_format import (
    DEFAULT_TEACHER_SYSTEM_PROMPT,
    DEFAULT_TEACHER_USER_TEMPLATE,
)
from cueduet.runtime.age_prompts import POSITIVE, POSITIVE_USER, NEGATIVE, NEGATIVE_USER

FUN_S2T = "You are asked to generate text tokens."
FUN_S2S = "You are asked to generate both text and speech tokens at the same time. 你的名字是小云。你是一位来自杭州的温柔友善的女孩，声音甜美，举止亲切。你的回复语气自然友好，力求沟通简洁明了。你的回复简短，通常只有一到三句话，避免使用正式的称谓和重复的短语。你能用恰当的声音回复，遵循用户的指示，并能共情他们的情绪。你能用恰当的方言回复，会说四川话和粤语。"


def teacher_prompts(tokenizer, row, tokenize=True):
    (system, user) = (
        (POSITIVE, POSITIVE_USER)
        if row["label_type"] == "age"
        else (DEFAULT_TEACHER_SYSTEM_PROMPT, DEFAULT_TEACHER_USER_TEMPLATE)
    )
    return [
        tokenizer.apply_chat_template(
            [
                {"role": "system", "content": s},
                {"role": "user", "content": u.format(query=row["query"], emotion=row["emotion"])},
            ],
            tokenize=tokenize,
            return_dict=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        for (s, u) in ((system, user), (NEGATIVE, NEGATIVE_USER))
    ]
