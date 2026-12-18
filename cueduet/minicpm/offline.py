import torch
import torch.nn.functional as F
from cueduet.offline import kd_loss


def compute(model, batch, stage, teachers=None):
    (x, mask) = model.encode(batch["data"])
    answers = [
        model.tokenizer.encode(row["answer"], add_special_tokens=False) for row in batch["rows"]
    ]
    response = [a + [model.text_eos, model.imend] for a in answers]
    lengths = list(map(len, answers))
    (logits, hidden, ids, _) = model.replay_text(x, mask, response)
    prefixes = model.prefixes(hidden, ids, lengths)
    codes = [r["speech_tokens"] + [6561] for r in batch["rows"]]
    (speech, speech_ids, _) = model.replay_speech(prefixes, codes)
    if stage == "kd":
        text_loss = torch.stack(
            [
                kd_loss(logits[i, : len(r) - 1], row, "text", r[:-1], 151643, model.text_eos)
                for (i, (row, r)) in enumerate(zip(batch["rows"], response))
            ]
        ).mean()
        speech_loss = torch.stack(
            [
                kd_loss(speech[i, : len(c)], row, "speech", c, 6561, 6561)
                for (i, (row, c)) in enumerate(zip(batch["rows"], codes))
            ]
        ).mean()
    else:
        text_loss = torch.stack(
            [
                F.cross_entropy(logits[i, : len(r)].float(), ids[i, : len(r)])
                for (i, r) in enumerate(response)
            ]
        ).mean()
        speech_loss = torch.stack(
            [
                F.cross_entropy(speech[i, : len(c)].float(), speech_ids[i, : len(c)])
                for (i, c) in enumerate(codes)
            ]
        ).mean()
    loss = text_loss + speech_loss
    stats = {
        "loss": float(loss.detach()),
        "text_loss": float(text_loss.detach()),
        "speech_loss": float(speech_loss.detach()),
    }
    return (loss, stats, text_loss, speech_loss)
