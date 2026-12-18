"""Whole-step rollout, same-step teacher prefetch, microbatch gradient replay.

Only frozen audio embeddings and sampled actions are cached. Both trainable
branches, including the semantic projector, are recomputed with gradients.
"""

import time
from concurrent.futures import ThreadPoolExecutor
import torch
from .objective import teacher_prompts


class BulkPreparer:
    def __init__(self, model, teachers):
        self.model = model
        self.teachers = teachers
        self.pool = ThreadPoolExecutor(max_workers=4)

    @torch.no_grad()
    def prepare(self, batches):
        m = self.model
        start = time.perf_counter()
        cached = []
        all_prefix = []
        for batch in batches:
            (x, mask) = m.encode(batch["data"])
            cached.append(dict(x=x, mask=mask))
            all_prefix.extend((x[i, mask[i]] for i in range(len(x))))
        encoded = time.perf_counter()
        (x, mask) = m.pad(all_prefix)
        m.bulk_collective = True
        try:
            response = m.rollout_text(x, mask)
            text_end = time.perf_counter()
            speech_prefix = []
            offset = 0
            for batch, c in zip(batches, cached):
                size = len(batch["rows"])
                r = response[offset : offset + size]
                offset += size
                lengths = [len(a) - int(a[-1] == m.text_eos) for a in r]
                assert all(lengths), "Empty rollout semantics"
                requests = []
                for row, rr in zip(batch["rows"], r):
                    mapped = [151645 if t == m.text_eos else t for t in rr]
                    for prompt in teacher_prompts(self.teachers["tokenizer"], row):
                        requests.append(dict(ids=prompt + mapped, n=len(mapped)))
                c.update(
                    response=r,
                    semantic_lengths=lengths,
                    text_bank=self.pool.submit(
                        self.teachers["client"].score, "text", dict(sequences=requests)
                    ),
                )
                (_, hidden, ids, _) = m.replay_text(c["x"], c["mask"], r, return_logits=False)
                speech_prefix.extend((p.detach() for p in m.prefixes(hidden, ids, lengths)))
            prefix_end = time.perf_counter()
            codes = m.rollout_speech(speech_prefix)
        finally:
            m.bulk_collective = False
        speech_end = time.perf_counter()
        offset = 0
        for batch, c in zip(batches, cached):
            size = len(batch["rows"])
            part = codes[offset : offset + size]
            offset += size
            payload = dict(
                sequences=[
                    dict(text=m.tokenizer.decode(r[:n], skip_special_tokens=True), codes=s)
                    for (r, n, s) in zip(c["response"], c["semantic_lengths"], part)
                ]
            )
            c.update(
                codes=part,
                speech_bank=self.pool.submit(self.teachers["client"].score, "speech", payload),
            )
            batch["prepared"] = c
        return dict(
            bulk_encode_seconds=encoded - start,
            bulk_text_rollout_seconds=text_end - encoded,
            bulk_semantic_prefix_seconds=prefix_end - text_end,
            bulk_speech_rollout_seconds=speech_end - prefix_end,
            bulk_prepare_seconds=time.perf_counter() - start,
            bulk_rollout_batch=sum((len(b["rows"]) for b in batches)),
        )

    def finish(self, batches):
        for b in batches:
            c = b.get("prepared")
            if c:
                c["text_bank"].result()
                c["speech_bank"].result()

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)
