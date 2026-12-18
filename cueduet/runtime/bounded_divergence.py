import math
import torch
from cueduet.runtime.divergence import (
    DistributionLossOutput,
    distribution_matching_loss as reference,
    validate_divergence_mode,
)


def terms(x, y, temperature, mode):
    lp = torch.log_softmax(x.float() / temperature, -1)
    lq = torch.log_softmax(y.float() / temperature, -1)
    (p, q) = (lp.exp(), lq.exp())
    if mode == "reverse_kl":
        delta = lp - lq
        value = (p * delta).sum(-1)
    elif mode == "forward_kl":
        value = (q * (lq - lp)).sum(-1)
    else:
        mix = torch.logaddexp(lp, lq) - math.log(2.0)
        delta = lp - mix
        mean = (p * delta).sum(-1)
        value = 0.5 * (mean + (q * (lq - mix)).sum(-1))
    return (value, -(p * lp).sum(-1), -(q * lq).sum(-1))


class RecomputedDivergence(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, y, temperature, mode, chunk):
        ctx.save_for_backward(x, y)
        (ctx.temperature, ctx.mode, ctx.chunk) = (temperature, mode, chunk)
        (values, hs, ht) = ([], [], [])
        for start in range(0, len(x), chunk):
            (value, a, b) = terms(
                x[start : start + chunk], y[start : start + chunk], temperature, mode
            )
            values.append(value * temperature**2)
            hs.append(a)
            ht.append(b)
        (hs, ht) = (torch.cat(hs).mean(), torch.cat(ht).mean())
        ctx.mark_non_differentiable(hs, ht)
        return (torch.cat(values), hs, ht)

    @staticmethod
    def backward(ctx, grad_values, grad_hs, grad_ht):
        (x, y) = ctx.saved_tensors
        gradient = torch.empty_like(x)
        for start in range(0, len(x), ctx.chunk):
            end = start + ctx.chunk
            with torch.enable_grad():
                leaf = x[start:end].detach().requires_grad_(True)
                out = reference(leaf, y[start:end], mode=ctx.mode, temperature=ctx.temperature)
                (g,) = torch.autograd.grad(out.token_losses, leaf, grad_values[start:end])
            gradient[start:end] = g
        return (gradient, None, None, None, None)


def bounded_distribution(student_logits, teacher_logits, *, mode="reverse_kl", temperature=1.0):
    mode = validate_divergence_mode(mode)
    if (
        student_logits.ndim != 2
        or student_logits.shape != teacher_logits.shape
        or (not student_logits.shape[0])
        or (temperature <= 0)
    ):
        raise ValueError("Invalid divergence input")
    if teacher_logits.requires_grad:
        return reference(student_logits, teacher_logits, mode=mode, temperature=temperature)
    chunk = max(1, min(256, 4000000 // student_logits.shape[-1]))
    (values, hs, ht) = RecomputedDivergence.apply(
        student_logits, teacher_logits, float(temperature), mode, chunk
    )
    with torch.no_grad():
        agreement = (student_logits.argmax(-1) == teacher_logits.argmax(-1)).float().mean()
    return DistributionLossOutput(
        loss=values.mean(),
        token_losses=values,
        student_entropy=hs,
        teacher_entropy=ht,
        top1_agreement=agreement,
    )
