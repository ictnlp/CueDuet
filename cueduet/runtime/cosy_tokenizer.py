import ast
import hashlib
import importlib.util
import os
from pathlib import Path
from transformers import AutoTokenizer


def official_text_tokenizer(path):
    source = os.environ.get("CUEDUET_COSY_TOKENIZER_SOURCE")
    if not source:
        spec = importlib.util.find_spec("cosyvoice.tokenizer.tokenizer")
        if spec is None or not spec.origin:
            raise ImportError(
                "Install the official CosyVoice source or set CUEDUET_COSY_TOKENIZER_SOURCE"
            )
        source = spec.origin
    SOURCE = Path(source)
    tree = ast.parse(SOURCE.read_text())
    cls = next(
        (n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "CosyVoice3Tokenizer")
    )
    init = next((n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__init__"))
    assignment = next(
        (
            n
            for n in init.body
            if isinstance(n, ast.Assign)
            and any((isinstance(t, ast.Name) and t.id == "special_tokens" for t in n.targets))
        )
    )
    special = ast.literal_eval(assignment.value)
    tokenizer = AutoTokenizer.from_pretrained(path)
    tokenizer.add_special_tokens(special)
    if tokenizer.encode("<|endofprompt|>", add_special_tokens=False) != [151646]:
        raise RuntimeError("CosyVoice3 endofprompt must be the trained single token 151646")
    tokenizer._cosyvoice3_contract = dict(
        official_special_tokens_source=str(SOURCE),
        source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        endofprompt_id=151646,
        tokenizer_size=len(tokenizer),
        special_token_count=len(special["additional_special_tokens"]),
    )
    return tokenizer
