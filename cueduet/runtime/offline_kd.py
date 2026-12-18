import torch


def bucket_kl(logits, ids, target_logp, ordinary, eos, mode="forward_kl"):
    if mode not in ("forward_kl", "reverse_kl"):
        raise ValueError(mode)
    # Fun's EOS already lies inside the shared vocabulary. MiniCPM needs an extra slot.
    z = logits[:, :ordinary].float()
    canonical_ids = ids
    if eos >= ordinary:
        z = torch.cat([z, logits[:, eos : eos + 1].float()], -1)
        canonical_ids = torch.where(ids == eos, ordinary, ids)
    valid = ids >= 0
    safe = canonical_ids.clamp_min(0)
    if ((ids >= ordinary) & (ids != eos)).any():
        raise ValueError("KD token outside the shared vocabulary")
    log_z = z.logsumexp(-1)
    known_logp = z.gather(-1, safe) - log_z[:, None]
    q = target_logp.float().exp().masked_fill(~valid, 0.0)
    qsum = q.sum(-1)
    assert (qsum <= 1.00001).all(), qsum.max()
    q = q / qsum.clamp_min(1.0)[:, None]
    tail_q = (1 - q.sum(-1)).clamp_min(0.0)
    tail_z = z.clone()
    rr = torch.arange(len(z), device=z.device)[:, None].expand_as(safe)
    tail_z[rr[valid], safe[valid]] = -torch.inf
    tail_logp = tail_z.logsumexp(-1) - log_z
    if mode == "reverse_kl":
        known_p = known_logp.exp().masked_fill(~valid, 0.0)
        known_logq = (target_logp.float() - qsum.clamp_min(1.0).log()[:, None]).masked_fill(
            ~valid, 0.0
        )
        known = (known_p * (known_logp - known_logq)).sum(-1)
        tail = tail_logp.exp() * (tail_logp - tail_q.clamp_min(1e-30).log())
        return known + tail
    known = (torch.xlogy(q, q) - q * known_logp).sum(-1)
    tail = torch.xlogy(tail_q, tail_q) - tail_q * tail_logp
    return known + tail


class _BoundedKL(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, ids, logp, ordinary, eos, mode):
        ctx.save_for_backward(logits, ids, logp)
        ctx.ordinary = ordinary
        ctx.eos = eos
        ctx.mode = mode
        total = logits.new_zeros((), dtype=torch.float32)
        for start in range(0, len(logits), 64):
            total += bucket_kl(
                logits[start : start + 64],
                ids[start : start + 64],
                logp[start : start + 64],
                ordinary,
                eos,
                mode,
            ).sum()
        return total / len(logits)

    @staticmethod
    def backward(ctx, grad):
        (logits, ids, logp) = ctx.saved_tensors
        result = torch.empty_like(logits)
        with torch.enable_grad():
            for start in range(0, len(logits), 64):
                z = logits[start : start + 64].detach().requires_grad_(True)
                loss = bucket_kl(
                    z,
                    ids[start : start + 64],
                    logp[start : start + 64],
                    ctx.ordinary,
                    ctx.eos,
                    ctx.mode,
                ).sum()
                (g,) = torch.autograd.grad(loss, z)
                result[start : start + 64] = g * (grad / len(logits))
        return (result, None, None, None, None, None)


def sparse_fkl(logits, ids, logp, ordinary, eos):
    return sparse_kl(logits, ids, logp, ordinary, eos, mode="forward_kl")


def sparse_kl(logits, ids, logp, ordinary, eos, *, mode="forward_kl"):
    if mode not in ("forward_kl", "reverse_kl"):
        raise ValueError(mode)
    assert logits.ndim == ids.ndim == logp.ndim == 2 and len(logits) == len(ids) > 0
    assert not logp.requires_grad
    return _BoundedKL.apply(logits, ids, logp, ordinary, eos, mode)
