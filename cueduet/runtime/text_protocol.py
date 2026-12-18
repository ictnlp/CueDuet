import hashlib
import json
import struct
import numpy as np

MAGIC = b"OPDBANK1"


def pack(ids, logprobs, lengths, metadata):
    ids = np.asarray(ids, dtype="<i4")
    logprobs = np.asarray(logprobs, dtype="<f4")
    lengths = np.asarray(lengths, dtype="<i4")
    if ids.ndim != 3 or ids.shape != logprobs.shape or lengths.shape != (ids.shape[0],):
        raise ValueError("Invalid bank shape")
    head = json.dumps(dict(shape=ids.shape, metadata=metadata), allow_nan=False).encode()
    return (
        MAGIC
        + struct.pack("<I", len(head))
        + head
        + lengths.tobytes()
        + ids.tobytes()
        + logprobs.tobytes()
    )


def request_hash(entries):
    return hashlib.sha256(
        json.dumps(entries, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def unpack(body):
    if body[:8] != MAGIC or len(body) < 12:
        raise ValueError("Invalid bank header")
    size = struct.unpack("<I", body[8:12])[0]
    if not 0 < size < 2000000 or 12 + size > len(body):
        raise ValueError("Invalid metadata size")
    head = json.loads(body[12 : 12 + size])
    shape = tuple(head["shape"])
    if (
        len(shape) != 3
        or not 1 <= shape[0] <= 192
        or (not 1 <= shape[1] <= 2048)
        or (shape[2] != 64)
    ):
        raise ValueError("Unsupported bank dimensions")
    n = int(np.prod(shape))
    offset = 12 + size
    if len(body) != offset + shape[0] * 4 + n * 8:
        raise ValueError("Truncated or oversized bank")
    lengths = np.frombuffer(body, dtype="<i4", count=shape[0], offset=offset).copy()
    offset += shape[0] * 4
    ids = np.frombuffer(body, dtype="<i4", count=n, offset=offset).reshape(shape).copy()
    offset += n * 4
    lp = np.frombuffer(body, dtype="<f4", count=n, offset=offset).reshape(shape).copy()
    if (lengths < 1).any() or (lengths > shape[1]).any():
        raise ValueError("Invalid lengths")
    if np.isnan(lp).any() or np.isposinf(lp).any() or (lp > 0.0001).any():
        raise ValueError("Invalid probabilities")
    if ((ids < -1) | (ids > 151669)).any():
        raise ValueError("Invalid canonical token IDs")
    for i, length in enumerate(lengths):
        if not (ids[i, length:] == -1).all() or not np.isneginf(lp[i, length:]).all():
            raise ValueError("Invalid padding")
    return (ids, lp, lengths, head["metadata"])


def canonical_topk(raw_ids, raw_lp, k=64):
    """Match old dictionary dedup, stable logprob sort, vocabulary mapping.

    vLLM puts the actual observed token first and then the top-k, so that
    token may occur twice. Deduplicate BEFORE taking the final top-k.
    Never renormalize the full-vocabulary probabilities here.
    """
    atoms = {}
    for token, value in zip(raw_ids, raw_lp):
        token = int(token)
        if 0 <= token < 151669:
            canonical = token
        elif token == 151645:
            canonical = 151669
        else:
            continue
        atoms[canonical] = float(value)
    chosen = sorted(atoms.items(), key=lambda x: x[1], reverse=True)[:k]
    ids = np.full(k, -1, dtype=np.int32)
    lp = np.full(k, -np.inf, dtype=np.float32)
    for i, (token, value) in enumerate(chosen):
        ids[i] = token
        lp[i] = value
    return (ids, lp)
