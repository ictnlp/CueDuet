import json
import struct
import numpy as np
from cueduet.runtime.text_protocol import request_hash

MAGIC = b"SPEECHB1"
DEFAULT_PREFIX = "You are a helpful assistant.<|endofprompt|>"


def unpack_bank(body, request):
    if body[:8] != MAGIC or len(body) < 12:
        raise ValueError("Invalid speech bank header")
    n = struct.unpack("<I", body[8:12])[0]
    if not 0 < n < 10000:
        raise ValueError("Invalid metadata length")
    head = json.loads(body[12 : 12 + n])
    shape = tuple(head["shape"])
    if (
        len(shape) != 3
        or not 1 <= shape[0] <= 32
        or (not 1 <= shape[1] <= 4096)
        or (not 1 <= shape[2] <= 256)
    ):
        raise ValueError("Invalid speech bank dimensions")
    count = int(np.prod(shape))
    offset = 12 + n
    if len(body) != offset + shape[0] * 4 + count * 8:
        raise ValueError("Truncated/oversized speech bank")
    lengths = np.frombuffer(body, dtype="<i4", count=shape[0], offset=offset).copy()
    offset += shape[0] * 4
    ids = np.frombuffer(body, dtype="<i4", count=count, offset=offset).reshape(shape).copy()
    offset += count * 4
    lp = np.frombuffer(body, dtype="<f4", count=count, offset=offset).reshape(shape).copy()
    if head["request_sha256"] != request_hash(request) or head["default_prefix"] != DEFAULT_PREFIX:
        raise ValueError("Speech bank belongs to a different trajectory/prompt")
    if shape[0] != len(request["speech_token_ids"]) or shape[2] != request["top_k"]:
        raise ValueError("Request shape mismatch")
    if lengths.tolist() != [len(r) for r in request["speech_token_ids"]]:
        raise ValueError("Row alignment mismatch")
    if (
        (ids < -1).any()
        or (ids > 6561).any()
        or np.isnan(lp).any()
        or np.isposinf(lp).any()
        or (lp > 0.0001).any()
    ):
        raise ValueError("Invalid atoms/probabilities")
    if not np.array_equal(ids == -1, np.isneginf(lp)):
        raise ValueError("Invalid atom padding")
    for b, length in enumerate(lengths):
        if not (ids[b, length:] == -1).all():
            raise ValueError("Invalid row padding")
        for t in range(length):
            valid = ids[b, t][ids[b, t] >= 0]
            if len(valid) == 0 or len(np.unique(valid)) != len(valid):
                raise ValueError("Empty/duplicate atoms")
    return (ids, lp, lengths, head)
