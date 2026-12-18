import torch
from cueduet.runtime.teacher_jsd import full_jsd


@torch.inference_mode()
def hidden(model, row):
    ids = row["ids"]
    n = row["n"]
    assert 0 < n < len(ids)
    x = torch.tensor(ids, device="cuda", dtype=torch.long)[None]
    h = model.model(input_ids=x, use_cache=False).last_hidden_state
    return h[0, len(ids) - n - 1 : len(ids) - 1].contiguous()


@torch.inference_mode()
def score(model, sequences):
    assert len(sequences) % 2 == 0
    result = []
    for i in range(0, len(sequences), 2):
        (a, b) = sequences[i : i + 2]
        n = a["n"]
        assert n == b["n"] and a["ids"][-n:] == b["ids"][-n:]
        ha = hidden(model, a)
        hb = ha if a["ids"] == b["ids"] else hidden(model, b)
        banks = [dict(logprobs=[], token_ids=[], topk_mass=[]) for _ in range(2)]
        divergences = []
        for start in range(0, n, 32):
            pa = model.lm_head(ha[start : start + 32]).float().log_softmax(-1)
            pb = pa if hb is ha else model.lm_head(hb[start : start + 32]).float().log_softmax(-1)
            divergences.append(full_jsd(pa, pb).cpu())
            for lp, bank in zip((pa, pb), banks):
                canonical = torch.cat([lp[:, :151643], lp[:, 151645:151646]], -1)
                (v, k) = canonical.topk(64, -1)
                bank["logprobs"].append(v.cpu())
                bank["token_ids"].append(k.cpu())
                bank["topk_mass"].append(v.exp().sum(-1).cpu())
        jsd = torch.cat(divergences)
        result.extend(
            (
                dict(**{k: torch.cat(v) for (k, v) in bank.items()}, full_jsd=jsd.clone())
                for bank in banks
            )
        )
    return result
