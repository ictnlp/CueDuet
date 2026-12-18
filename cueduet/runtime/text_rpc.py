import json
import urllib.request
import numpy as np
import torch
from cueduet.runtime.topk_projection import RemoteTopKBank
from cueduet.runtime.text_protocol import unpack, request_hash


def post(url, path, body, binary=False):
    req = urllib.request.Request(
        url.rstrip("/") + path,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=600) as response:
        data = response.read()
    return unpack(data) if binary else json.loads(data)


def entries_from_tensors(ids, mask, response, response_mask, rank):
    entries = []
    if ids.ndim != 3 or ids.shape[1] != 2 or mask.shape != ids.shape:
        raise ValueError("Expected two teacher conditions")
    for i in range(ids.shape[0]):
        answer = response[i, response_mask[i].bool()].tolist()
        for condition in range(2):
            entries.append(
                dict(
                    key=[rank, i, condition],
                    prefix=ids[i, condition, mask[i, condition].bool()].tolist(),
                    response=answer,
                )
            )
    return entries


def to_bank(raw, entries, batch, width, rank):
    (ids, lp, lengths, metadata) = raw
    expected = sorted(entries, key=lambda x: x["key"])
    if metadata["keys"] != [e["key"] for e in expected] or metadata["entry_hashes"] != [
        request_hash([e]) for e in expected
    ]:
        raise RuntimeError("Teacher bank belongs to different prompts, rollout or sample order")
    result_ids = np.full((batch, 2, width, 64), -1, np.int64)
    result_lp = np.full(result_ids.shape, -np.inf, np.float32)
    for i, e in enumerate(expected):
        (rr, index, condition) = e["key"]
        n = int(lengths[i])
        if rr != rank or n != len(e["response"]) or n > width:
            raise RuntimeError("Response mask/length mismatch")
        result_ids[index, condition, :n] = ids[i, :n]
        result_lp[index, condition, :n] = lp[i, :n]
    return (RemoteTopKBank(torch.from_numpy(result_ids), torch.from_numpy(result_lp)), metadata)
