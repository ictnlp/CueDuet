from dataclasses import dataclass, field
import torch
from cueduet.runtime.fun_online_model import FunAudioChatS2SCosyLSOPDModel
from cueduet.runtime.fun_token_boundary import tensor_metrics


@dataclass
class RolloutTape:
    lm_inputs: list = field(default_factory=list)
    lm_positions: list = field(default_factory=list)
    speech_text_inputs: list = field(default_factory=list)
    speech_decisions: list = field(default_factory=list)
    live_text_logits: list = field(default_factory=list)
    live_speech_logits: list = field(default_factory=list)
    overwrite_counts: list = field(default_factory=list)


def crq_condition_ids(raw_decisions, prefix_width, group_size, bos):
    """Exact teacher-forcing inputs of official CRQ prefill + cached decoding."""
    if prefix_width < 1 or raw_decisions.shape[1] % group_size:
        raise ValueError("Invalid CRQ tape")
    bos_width = prefix_width * group_size - (group_size - 1)
    return torch.cat(
        [raw_decisions.new_full((raw_decisions.shape[0], bos_width), bos), raw_decisions[:, :-1]],
        dim=1,
    )


def restore_actual_speech_decisions(rollout, tape, group_size, eos, pad):
    """Keep the actual EOS slot, including any preceding within-group decisions.

    Official output storage overwrites the entire EOS-containing group. That does
    not mean EOS was sampled in slot zero. Decisions after first EOS are excluded.
    The waveform/aligned content view remains the unmodified official output.
    """
    raw = torch.stack(tape.speech_decisions, dim=1)[:, group_size:]
    rows = []
    for i in range(raw.shape[0]):
        n = int(rollout.content_group_counts[i]) * group_size
        if rollout.speech_ended[i]:
            boundary = raw[i, n : n + group_size]
            hits = torch.where(boundary.eq(eos))[0]
            if not len(hits):
                raise RuntimeError("Effective speech EOS missing from actual sampled group")
            n += int(hits[0]) + 1
        rows.append(raw[i, :n])
    width = max((r.numel() for r in rows))
    ids = raw.new_full((raw.shape[0], width), pad)
    mask = torch.zeros_like(ids, dtype=torch.bool)
    for i, row in enumerate(rows):
        ids[i, : len(row)] = row
        mask[i, : len(row)] = True
    rollout.speech_policy_ids = ids
    rollout.speech_policy_mask = mask
    return rollout


class ExactReplayS2SModel(FunAudioChatS2SCosyLSOPDModel):
    capture_probability_audit = False

    def _joint_student_logits(self, prompt_inputs, rollout):
        tape = rollout._exact_tape
        self._overwrite_metrics = (
            tensor_metrics(tape.overwrite_counts[0]) if tape.overwrite_counts else {}
        )
        base = self.policy.get_base_model()
        embeds = torch.cat(tape.lm_inputs, dim=1)
        positions = torch.cat(tape.lm_positions, dim=1)
        (batch, length) = embeds.shape[:2]
        prefix_width = prompt_inputs["input_ids"].shape[1]
        attention = torch.cat(
            [
                prompt_inputs["attention_mask"],
                prompt_inputs["attention_mask"].new_ones((batch, length - prefix_width)),
            ],
            dim=1,
        )
        language = base.language_model.model(
            inputs_embeds=embeds,
            attention_mask=attention,
            position_ids=positions,
            use_cache=False,
            return_dict=True,
            output_hidden_states=False,
            output_attentions=False,
        ).last_hidden_state
        batch_ids = torch.arange(batch, device=language.device)[:, None]
        text_positions = (rollout.semantic_group_indices + prefix_width).clamp(
            min=0, max=length - 1
        )
        text_logits = base.language_model.lm_head(language[batch_ids, text_positions])
        speech_side = torch.cat(tape.speech_text_inputs, dim=1)
        decoder = base.audio_invert_tower
        speech_inputs = decoder.pre_matching(language.detach() + speech_side)
        speech_inputs = speech_inputs.reshape(batch, length * self.group_size, -1)
        raw = torch.stack(tape.speech_decisions, dim=1)
        cond_ids = crq_condition_ids(raw, prefix_width, self.group_size, self.speech_bos_token_id)
        assert cond_ids.shape[:2] == speech_inputs.shape[:2]
        with torch.no_grad():
            cond = decoder.get_embeddings(cond_ids).detach()
        speech_inputs = decoder.input_matching(speech_inputs + cond)
        crq_kw = {}
        if getattr(base, "_s2s_crq_padding_corrected", False):
            from cueduet.runtime.fun_padding import crq_mask_positions

            (mask, pos) = crq_mask_positions(attention, speech_inputs.shape[1], 0, self.group_size)
            crq_kw.update(attention_mask=mask, position_ids=pos)
        speech_hidden = decoder.crq_transformer(
            inputs_embeds=speech_inputs,
            use_cache=False,
            return_dict=True,
            output_attentions=False,
            output_hidden_states=False,
            **crq_kw,
        ).last_hidden_state
        speech_positions = (
            prefix_width * self.group_size
            + torch.arange(rollout.speech_policy_ids.shape[1], device=language.device)[None, :]
        )
        speech_positions = speech_positions.expand(batch, -1).clamp(max=speech_hidden.shape[1] - 1)
        selected = decoder.output_matching(speech_hidden[batch_ids, speech_positions])
        return (text_logits, decoder.lm_head(selected))

    def forward(self, **kwargs):
        self._overwrite_metrics = {}
        output = super().forward(**kwargs)
        output.metrics.update(self._overwrite_metrics)
        return output
