from contextlib import contextmanager
import unicodedata
import torch
from transformers import StoppingCriteria, StoppingCriteriaList

PREFIX = "overwrite/"
COUNT_NAMES = (
    "rows",
    "active_text_steps",
    "ordinary_text_tokens",
    "speech_eos_events",
    "overwritten_rows",
    "overwritten_tokens",
    "lexical_rows",
    "lexical_tokens",
    "punctuation_rows",
    "punctuation_tokens",
    "other_rows",
    "other_tokens",
)
RATE_DENOMINATORS = {
    "sample_rate": ("overwritten_rows", "rows"),
    "token_rate": ("overwritten_tokens", "ordinary_text_tokens"),
    "step_rate": ("overwritten_tokens", "active_text_steps"),
    "among_speech_eos_rate": ("overwritten_tokens", "speech_eos_events"),
    "lexical_sample_rate": ("lexical_rows", "rows"),
    "punctuation_sample_rate": ("punctuation_rows", "rows"),
    "other_sample_rate": ("other_rows", "rows"),
}


def token_kind(text):
    """1 lexical, 2 punctuation/format symbol, 3 other/undecodable byte piece."""
    if any((c.isalnum() for c in text)):
        return 1
    stripped = text.strip()
    if (
        stripped
        and "�" not in stripped
        and all((c.isspace() or unicodedata.category(c)[0] in ("P", "S") for c in stripped))
    ):
        return 2
    return 3


def make_token_kinds(tokenizer, ordinary_vocab_size, excluded_ids, device):
    byte_values = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    codepoints = byte_values[:]
    n = 0
    for b in range(256):
        if b not in byte_values:
            byte_values.append(b)
            codepoints.append(256 + n)
            n += 1
    inverse = {chr(c): b for (b, c) in zip(byte_values, codepoints)}
    kinds = []
    for i, token in enumerate(tokenizer.convert_ids_to_tokens(list(range(ordinary_vocab_size)))):
        if i in excluded_ids:
            kinds.append(0)
            continue
        if token is None:
            raise ValueError(f"Missing ordinary vocabulary token {i}")
        try:
            text = bytes((inverse[c] for c in token)).decode("utf-8", errors="replace")
        except KeyError:
            text = tokenizer.decode([i], skip_special_tokens=False)
        kinds.append(token_kind(text))
    return torch.tensor(kinds, dtype=torch.long, device=device)


def count_selections(selected, returned, live, speech_eos, kinds, audio_eos_id):
    """Return B x 7 counts; finished-row padding and all special IDs excluded."""
    if not selected.shape == returned.shape == live.shape == speech_eos.shape:
        raise ValueError("Pre/post generation timelines must match exactly")
    inside = selected.ge(0) & selected.lt(kinds.numel())
    kind = kinds[selected.clamp(0, kinds.numel() - 1)]
    ordinary = live & inside & kind.ne(0)
    overwritten = ordinary & speech_eos & returned.eq(audio_eos_id)
    columns = (
        live.sum(-1),
        ordinary.sum(-1),
        (live & speech_eos).sum(-1),
        overwritten.sum(-1),
        (overwritten & kind.eq(1)).sum(-1),
        (overwritten & kind.eq(2)).sum(-1),
        (overwritten & kind.eq(3)).sum(-1),
    )
    return torch.stack(columns, -1).detach()


def tensor_metrics(counts):
    if counts.ndim != 2 or counts.shape[1] != 7:
        raise ValueError("Expected per-row overwrite counters")
    (steps, ordinary, eos, overwritten, lexical, punctuation, other) = counts.unbind(-1)
    values = (
        counts.new_tensor(counts.shape[0]),
        steps.sum(),
        ordinary.sum(),
        eos.sum(),
        overwritten.gt(0).sum(),
        overwritten.sum(),
        lexical.gt(0).sum(),
        lexical.sum(),
        punctuation.gt(0).sum(),
        punctuation.sum(),
        other.gt(0).sum(),
        other.sum(),
    )
    result = {PREFIX + k: v.float() for (k, v) in zip(COUNT_NAMES, values)}
    for name, (numerator, denominator) in RATE_DENOMINATORS.items():
        result[PREFIX + name] = result[PREFIX + numerator] / result[PREFIX + denominator].clamp_min(
            1
        )
    return result


class SelectionObserver(StoppingCriteria):
    def __init__(self, base, speech_eos_id):
        self.base = base
        self.speech_eos_id = speech_eos_id
        self.snapshots = []

    def __call__(self, input_ids, scores, **kwargs):
        del scores, kwargs
        tracker = getattr(self.base, "_active_batch_generation_tracker", None)
        if tracker is None:
            raise RuntimeError("Overwrite monitor requires the audited batch-safe tracker")
        live = ~tracker.seen_text_stop
        codes = self.base.audio_invert_tower.crq_generate_tokens
        eos = self.base.generate_speech & codes.eq(self.speech_eos_id).any(-1)
        self.snapshots.append(torch.stack((input_ids[:, -1], live.long(), eos.long()), -1))
        return torch.zeros_like(live)


@contextmanager
def observe_generation(base, kinds, speech_eos_id, audio_eos_id):
    original = base.generate
    had_instance_value = "generate" in base.__dict__
    instance_value = base.__dict__.get("generate")
    result = []

    def generate(*args, **kwargs):
        if result:
            raise RuntimeError("Expected one generate call per rollout")
        input_ids = kwargs.get("input_ids", args[0] if args else None)
        if input_ids is None:
            raise ValueError("Missing S2S prompt IDs")
        width = input_ids.shape[1]
        observer = SelectionObserver(base, speech_eos_id)
        kwargs["stopping_criteria"] = StoppingCriteriaList(
            list(kwargs.get("stopping_criteria") or []) + [observer]
        )
        output = original(*args, **kwargs)
        if not isinstance(output, tuple) or len(output) != 2 or (not observer.snapshots):
            raise RuntimeError("Unexpected monitored S2S generation result")
        snapshots = torch.stack(observer.snapshots, 1)
        result.append(
            count_selections(
                snapshots[..., 0],
                output[0][:, width:],
                snapshots[..., 1].bool(),
                snapshots[..., 2].bool(),
                kinds,
                audio_eos_id,
            )
        )
        return output

    base.generate = generate
    try:
        yield result
    finally:
        if had_instance_value:
            base.generate = instance_value
        else:
            delattr(base, "generate")
