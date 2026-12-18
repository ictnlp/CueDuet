import os
import torch


def calculate(
    self,
    *,
    teacher_prompt_ids,
    teacher_prompt_mask,
    response_ids,
    response_mask,
    condition_mask=None,
):
    from cueduet.runtime.text_rpc import entries_from_tensors, to_bank, post

    if condition_mask is not None:
        raise ValueError("Two teacher views required")
    rank = int(os.environ.get("RANK", "0"))
    entries = entries_from_tensors(
        teacher_prompt_ids, teacher_prompt_mask, response_ids, response_mask, rank
    )
    raw = post(
        self.base_url.removesuffix("/v1"),
        "/score",
        dict(
            entries=entries, reply_only=True, ordinary_vocab_size=151669, text_eos_token_id=151645
        ),
        True,
    )
    (bank, self.last_metadata) = to_bank(
        raw, entries, len(response_ids), response_ids.shape[1], rank
    )
    meta = raw[-1]
    assert meta["jsd_source"] == "full_original_teacher_vocabulary" and meta["student_independent"]
    a = torch.zeros(response_ids.shape, dtype=torch.float32)
    expected = sorted(entries, key=lambda x: x["key"])
    for i in range(0, len(expected), 2):
        row = expected[i]["key"][1]
        n = len(expected[i]["response"])
        values = torch.tensor(meta["full_jsd"][i])
        assert values.shape == (n,) and torch.isfinite(values).all() and (values >= 0).all()
        assert meta["full_jsd"][i] == meta["full_jsd"][i + 1]
        pos = torch.where(response_mask[row].bool())[0]
        assert len(pos) == n
        a[row, pos] = values
    object.__setattr__(bank, "full_jsd", a)
    return bank
