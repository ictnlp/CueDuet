import json
import struct
import numpy as np
from cueduet.runtime.text_protocol import request_hash

MAGIC = b"SPFULL01"
VOCAB = 6562
CONTRACT = "codec_0_6560_then_eos_6562_conditional_full_v1"


def validate_request(r, *, max_speech_tokens=4096):
    if not 1 <= max_speech_tokens <= 8192:
        raise ValueError("Invalid configured speech token limit")
    (texts, codes) = (r["response_texts"], r["speech_token_ids"])
    if not 1 <= len(texts) == len(codes) <= 32:
        raise ValueError("Invalid speech batch")
    if r.get("distribution") != CONTRACT:
        raise ValueError("Not a full speech distribution request")
    if any((not isinstance(t, str) or not t.strip() or len(t) > 20000 for t in texts)):
        raise ValueError("Invalid response text")
    if any(
        (
            not 1 <= len(row) <= max_speech_tokens
            or any((type(i) != int or not (0 <= i <= 6560 or i == 6562) for i in row))
            for row in codes
        )
    ):
        raise ValueError("Invalid speech trajectory")
    if len(r["style_instructions"]) != len(texts):
        raise ValueError("Style length mismatch")


def pack(rows, request, **metadata):
    validate_request(request)
    lengths = [len(r) for r in request["speech_token_ids"]]
    if len(rows) != len(lengths):
        raise ValueError("Row count mismatch")
    for row, n in zip(rows, lengths, strict=True):
        if row.shape != (n, VOCAB):
            raise ValueError("Probability shape mismatch")
    flat = np.concatenate(rows).astype("<f4", copy=False)
    head = json.dumps(
        dict(
            contract=CONTRACT,
            lengths=lengths,
            request_sha256=request_hash(request),
            dtype="float32",
            **metadata,
        )
    ).encode()
    return MAGIC + struct.pack("<I", len(head)) + head + flat.tobytes()


def unpack(body, request):
    validate_request(request)
    if len(body) < 12 or body[:8] != MAGIC:
        raise ValueError("Bad full-policy header")
    n = struct.unpack("<I", body[8:12])[0]
    if not 1 <= n < 10000:
        raise ValueError("Bad header length")
    meta = json.loads(body[12 : 12 + n])
    lengths = [len(r) for r in request["speech_token_ids"]]
    if (
        meta["contract"] != CONTRACT
        or meta["lengths"] != lengths
        or meta["request_sha256"] != request_hash(request)
        or (meta["dtype"] != "float32")
    ):
        raise ValueError("Stale/reordered/incompatible full teacher response")
    total = sum(lengths)
    if len(body) != 12 + n + total * VOCAB * 4:
        raise ValueError("Truncated/oversized response")
    values = np.frombuffer(body, dtype="<f4", offset=12 + n).reshape(total, VOCAB).copy()
    if not np.isfinite(values).all() or (values > 1e-05).any():
        raise ValueError("Nonfinite/invalid teacher probability")
    mass = np.exp(values).sum(-1)
    error = float(np.abs(mass - 1).max())
    if error > 1e-05:
        raise ValueError(f"Unnormalized full target: {error}")
    offsets = np.cumsum([0, *lengths])
    meta["mass_max_error"] = error
    return ([values[offsets[i] : offsets[i + 1]] for i in range(len(lengths))], meta)
