"""Strict fixed-trajectory KD cache contract; never reconstruct missing targets."""

import torch
from safetensors.torch import load_file
from cueduet.runtime.offline_kd import sparse_fkl
from cueduet.runtime.bounded_divergence import bounded_distribution


def kd_loss(logits, row, branch, trajectory, ordinary, eos):
    cache = load_file(row["teacher_cache"], device="cpu")
    expected = cache[f"{branch}.trajectory"].long()
    actual = torch.as_tensor(trajectory, dtype=torch.long).cpu()
    if not torch.equal(actual, expected):
        raise ValueError(f"{row['sample_id']}: {branch} teacher/student trajectory mismatch")
    q = cache[f"{branch}.logprobs"].to(logits.device).float()
    if branch == "speech":
        canonical = torch.cat((logits[..., :ordinary], logits[..., eos : eos + 1]), -1)
        if q.shape != canonical.shape or not torch.isfinite(q).all():
            raise ValueError("Invalid full speech teacher target")
        if not torch.allclose(q.exp().sum(-1), torch.ones_like(q[:, 0]), atol=2e-05, rtol=0):
            raise ValueError("Speech targets are not normalized")
        return bounded_distribution(canonical, q, mode="forward_kl").loss
    ids = cache["text.token_ids"].to(logits.device).long()
    if ids.shape != q.shape or ids.shape != (len(actual), 65):
        raise ValueError("KD text requires 64 non-EOS atoms plus explicit EOS")
    if not (ids[:, -1] == eos).all():
        raise ValueError("Missing explicit EOS probability")
    ordered = ids.sort(dim=-1).values
    if (ids < 0).any() or (ordered[:, 1:] == ordered[:, :-1]).any():
        raise ValueError("KD text requires distinct token IDs including exactly one EOS")
    if not torch.isfinite(q).all() or (q > 0).any():
        raise ValueError("Invalid KD text log probabilities")
    return sparse_fkl(logits, ids, q, ordinary, eos)
