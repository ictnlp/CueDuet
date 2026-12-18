import torch
from transformers import TopPLogitsWarper, TopKLogitsWarper


def transform(logits, history):
    z = logits.float() / 0.8
    if history:
        ids = torch.tensor([history[-16:]], device=z.device, dtype=torch.long)
        frequency = torch.nn.functional.one_hot(ids, z.shape[-1]).sum(1)
        alpha = torch.pow(1.05, frequency)
        z = torch.where(z < 0, z * alpha, z / alpha)
        z = TopPLogitsWarper(0.85, min_tokens_to_keep=3)(ids, z)
        z = TopKLogitsWarper(25, min_tokens_to_keep=3)(ids, z)
    if len(history) < 50:
        z[:, 6561] = -torch.inf
    return z


def transform_batch(logits, histories):
    """Same HF top-p THEN top-k rule, vectorized over all active sequences.

    The only history transfer is Bx16 IDs; no Bx16xvocab one-hot allocation.
    Float32 and pow(1.05, integer_count) intentionally match native arithmetic.
    """
    lengths = [len(h) for h in histories]
    recent = [h[-16:] + [-1] * (16 - min(len(h), 16)) for h in histories]
    ids = torch.tensor(recent, device=logits.device, dtype=torch.long)
    valid = ids >= 0
    counts = torch.zeros(logits.shape, device=logits.device, dtype=torch.long)
    counts.scatter_add_(1, ids.clamp_min(0), valid.long())
    z = logits.float() / 0.8
    alpha = torch.pow(1.05, counts)
    penalized = torch.where(z < 0, z * alpha, z / alpha)
    filtered = TopPLogitsWarper(0.85, min_tokens_to_keep=3)(ids, penalized)
    filtered = TopKLogitsWarper(25, min_tokens_to_keep=3)(ids, filtered)
    sizes = torch.tensor(lengths, device=z.device)
    z = torch.where((sizes > 0)[:, None], filtered, z)
    z[:, 6561].masked_fill_(sizes < 50, -torch.inf)
    return z
