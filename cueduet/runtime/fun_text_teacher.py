import numpy as np
import torch
from cueduet.runtime.text_protocol import request_hash, canonical_topk


def full_jsd(logp, logq):
    if logp.shape != logq.shape:
        raise ValueError("Paired vocabulary mismatch")
    mix = torch.logaddexp(logp.float(), logq.float()) - __import__("math").log(2.0)
    value = (
        0.5 * ((logp.exp() * (logp - mix)).sum(-1) + (logq.exp() * (logq - mix)).sum(-1))
    ).clamp_min(0)
    return torch.where((logp == logq).all(-1), torch.zeros_like(value), value)


@torch.inference_mode()
def score(model, entries, device):
    entries = sorted(entries, key=lambda e: e["key"])
    assert entries and len(entries) % 2 == 0 and (len(entries) <= 24)
    width = max((len(e["response"]) for e in entries))
    ids = np.full((len(entries), width, 64), -1, np.int32)
    lp = np.full(ids.shape, -np.inf, np.float32)
    lengths = []
    jsds = []
    for offset in range(0, len(entries), 2):
        pair = entries[offset : offset + 2]
        (a, b) = pair
        assert a["key"][:2] == b["key"][:2] and [a["key"][2], b["key"][2]] == [0, 1]
        assert a["response"] == b["response"] and 0 < len(a["response"]) <= 2048
        n = len(a["response"])
        hidden = []
        for e in pair:
            assert e["prefix"] and len(e["prefix"]) + n <= 4096
            x = torch.tensor(e["prefix"] + e["response"], device=device)[None]
            h = model.model(input_ids=x, use_cache=False).last_hidden_state
            hidden.append(h[0, len(e["prefix"]) - 1 : len(e["prefix"]) + n - 1])
        pieces = []
        for start in range(0, n, 32):
            probs = [model.lm_head(h[start : start + 32]).float().log_softmax(-1) for h in hidden]
            pieces.append(full_jsd(*probs).cpu())
            for view, p in enumerate(probs):
                (v, k) = p.topk(64, -1)
                for j in range(len(p)):
                    observed = pair[view]["response"][start + j]
                    rawids = [observed] + k[j].tolist()
                    rawlp = [float(p[j, observed])] + v[j].tolist()
                    (ids[offset + view, start + j], lp[offset + view, start + j]) = canonical_topk(
                        rawids, rawlp
                    )
        values = torch.cat(pieces).tolist()
        jsds.extend([values, values])
        lengths.extend([n, n])
    meta = dict(
        keys=[e["key"] for e in entries],
        entry_hashes=[request_hash([e]) for e in entries],
        full_jsd=jsds,
        jsd_source="full_original_teacher_vocabulary",
        student_independent=True,
        vocabulary_size=model.config.vocab_size,
        parts=[],
    )
    return (ids, lp, np.array(lengths, np.int32), meta)
