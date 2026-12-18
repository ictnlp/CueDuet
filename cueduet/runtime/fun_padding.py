def crq_mask_positions(text_mask, query_width, past_width, group_size=5):
    end = past_width + query_width
    expanded = text_mask.repeat_interleave(group_size, dim=1)
    if end > expanded.shape[1] or query_width <= 0:
        raise ValueError("CRQ cache length exceeds live text-condition timeline")
    mask = expanded[:, :end]
    positions = (mask.long().cumsum(-1) - 1).masked_fill(mask.eq(0), 0)
    return (mask, positions[:, -query_width:])


def install_crq_padding_correction(base):
    if getattr(base, "_s2s_crq_padding_corrected", False):
        return
    group_size = int(base.config.audio_config.group_size)

    def capture_mask(module, args, kwargs):
        if getattr(base, "_active_batch_generation_tracker", None) is not None:
            base._s2s_live_text_mask = kwargs["attention_mask"]

    def crq_mask(module, args, kwargs):
        if getattr(base, "_active_batch_generation_tracker", None) is None:
            return
        cache = kwargs.get("past_key_values")
        past = 0 if cache is None else cache.get_seq_length()
        (mask, positions) = crq_mask_positions(
            base._s2s_live_text_mask, kwargs["inputs_embeds"].shape[1], past, group_size
        )
        return (args, dict(kwargs, attention_mask=mask, position_ids=positions))

    base._s2s_crq_padding_handles = [
        base.register_forward_pre_hook(capture_mask, with_kwargs=True),
        base.audio_invert_tower.crq_transformer.register_forward_pre_hook(
            crq_mask, with_kwargs=True
        ),
    ]
    base._s2s_crq_padding_corrected = True
