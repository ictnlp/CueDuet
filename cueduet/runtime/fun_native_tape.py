from contextlib import contextmanager


@contextmanager
def record_native_tape(base, probabilities=False):
    tape = {
        k: []
        for k in (
            "lm_inputs",
            "lm_positions",
            "speech_text_inputs",
            "speech_decisions",
            "live_text_logits",
            "live_speech_logits",
            "overwrite_counts",
        )
    }

    def lm_pre(module, args, kw):
        tape["lm_inputs"].append(kw["inputs_embeds"].detach().clone())
        tape["lm_positions"].append(kw["position_ids"].detach().clone())

    def base_pre(module, args, kw):
        side = kw.get("text_embeds")
        if side is None:
            if kw.get("text_ids") is not None and kw["text_ids"].numel():
                raise NotImplementedError("Text-conditioned user-audio segments")
            side = base.get_input_embeddings()(kw["input_ids"])
        tape["speech_text_inputs"].append(side.detach().clone())

    def speech_post(module, args, out):
        raw = module._native_raw_crq_tokens.detach().clone()
        tape["speech_decisions"].extend(raw.unbind(1))
        if probabilities:
            tape["live_speech_logits"].extend(out.logits[:, -5:].float().detach().clone().unbind(1))

    def text_post(module, args, out):
        if probabilities:
            tape["live_text_logits"].append(out.logits[:, -1].float().detach().clone())

    handles = [
        base.register_forward_pre_hook(base_pre, with_kwargs=True),
        base.language_model.register_forward_pre_hook(lm_pre, with_kwargs=True),
        base.language_model.register_forward_hook(text_post),
        base.audio_invert_tower.register_forward_hook(speech_post),
    ]
    try:
        yield tape
    finally:
        for handle in handles:
            handle.remove()


def cpu_tape(tape):
    return {name: [x.detach().cpu() for x in values] for (name, values) in tape.items()}
