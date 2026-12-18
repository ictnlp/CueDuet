"""Dual-stream OPD with optional cue-sensitive text weighting."""

import os, time
import torch
from cueduet.runtime.topk_projection import densify_topk_policy
from cueduet.runtime.bounded_divergence import bounded_distribution
from .offline import compute as original_compute
from cueduet.prompts import teacher_prompts


def text_term(full, text_eos, positive):
    student = torch.cat([full[:, :151643], full[:, text_eos : text_eos + 1]], -1)
    (q, _) = densify_topk_policy(
        student_logits=student,
        token_ids=positive["token_ids"],
        teacher_logprobs=positive["logprobs"],
    )
    a = positive["full_jsd"].to(student.device, dtype=torch.float32).detach()
    assert a.shape == student.shape[:1] and torch.isfinite(a).all() and (a >= 0).all()
    mode = os.environ.get("MINICPM_DUAL_TEXT_WEIGHT", "pure_r_uncapped")
    assert mode in ("pure_r_uncapped", "uniform")
    w = torch.ones_like(a) if mode == "uniform" else a / (a.mean() + 1e-06)
    token = bounded_distribution(student, q, mode="jsd").token_losses
    weighted = (w * token).sum() / w.sum().clamp_min(1e-06)
    support = torch.logsumexp(full.float(), -1) - torch.logsumexp(student.float(), -1)
    return (
        weighted + 0.1 * support.mean(),
        dict(
            weighted_kl=float(weighted.detach()),
            support_loss=float(support.mean().detach()),
            full_jsd_mean=float(a.mean()),
            weight_max=float(w.max()),
            weight_min=float(w.min()),
            weight_mean=float(w.mean()),
            weight_above5_fraction=float((w > 5).float().mean()),
            positive_top64_mass=float(positive["topk_mass"].mean()),
        ),
    )


def compute(model, batch, stage, teachers):
    if stage in ("warmup", "sft", "kd"):
        return original_compute(model, batch, stage, teachers)
    begin = time.perf_counter()
    prepared = batch.get("prepared")
    (x, mask) = (prepared["x"], prepared["mask"]) if prepared else model.encode(batch["data"])
    response = prepared["response"] if prepared else model.rollout_text(x, mask)
    lengths = [len(r) - int(r[-1] == model.text_eos) for r in response]
    assert all(lengths), "Empty semantic response"
    (logits, hidden, ids, _) = model.replay_text(x, mask, response)
    prefixes = model.prefixes(hidden, ids, lengths)
    if prepared:
        bank = prepared["text_bank"].result()
    else:
        requests = []
        for row, r in zip(batch["rows"], response):
            mapped = [151645 if t == model.text_eos else t for t in r]
            for prompt in teacher_prompts(teachers["tokenizer"], row):
                requests.append(dict(ids=prompt + mapped, n=len(mapped)))
        bank = teachers["client"].score("text", dict(sequences=requests))
    losses = []
    details = []
    for i, r in enumerate(response):
        (value, stat) = text_term(logits[i, : len(r)], model.text_eos, bank[2 * i])
        losses.append(value)
        details.append(stat)
    text_loss = torch.stack(losses).mean()
    codes = prepared["codes"] if prepared else model.rollout_speech([p.detach() for p in prefixes])
    speech_q = (
        prepared["speech_bank"].result()
        if prepared
        else teachers["client"].score(
            "speech",
            dict(
                sequences=[
                    dict(text=model.tokenizer.decode(r[:n], skip_special_tokens=True), codes=c)
                    for (r, n, c) in zip(response, lengths, codes)
                ]
            ),
        )
    )
    (speech_logits, _, _) = model.replay_speech(prefixes, codes)
    speech_divergence = os.environ.get("MINICPM_DUAL_SPEECH_DIVERGENCE", "jsd")
    assert speech_divergence in ("jsd", "reverse_kl", "forward_kl")
    speech_loss = torch.stack(
        [
            bounded_distribution(
                speech_logits[i, : len(c)], speech_q[i].to(logits.device), mode=speech_divergence
            ).loss
            for (i, c) in enumerate(codes)
        ]
    ).mean()
    loss = text_loss + speech_loss
    assert torch.isfinite(loss)
    stats = {k: sum((r[k] for r in details)) / len(details) for k in details[0]}
    stats.update(
        loss=float(loss.detach()),
        text_loss=float(text_loss.detach()),
        speech_loss=float(speech_loss.detach()),
        text_tokens=sum(map(len, response)) / len(response),
        speech_tokens=sum(map(len, codes)) / len(codes),
        text_eos_rate=sum((model.text_eos in r for r in response)) / len(response),
        speech_eos_rate=sum((c[-1] == 6561 for c in codes)) / len(codes),
        forward_seconds=time.perf_counter() - begin,
    )
    return (loss, stats, text_loss, speech_loss)
