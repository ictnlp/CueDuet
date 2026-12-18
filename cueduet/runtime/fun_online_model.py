from __future__ import annotations
import inspect
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from torch import nn
from cueduet.runtime.divergence import validate_divergence_mode
from cueduet.runtime.base_model import OPDForwardOutput, _move_nested
from cueduet.runtime.topk_projection import VLLMTopKTeacherClient, densify_topk_policy
from cueduet.runtime.fun_loading import LORA_SUFFIXES, load_base_model, lora_target_names
from cueduet.runtime.fun_cue_weights import FunAudioChatLSOPDModel, label_sensitivity_weights
from cueduet.runtime.fun_boundaries import BatchGenerationState, make_batch_safe_s2s_output
from cueduet.runtime.fun_generation_state import install_batch_safe_generation_runtime
from cueduet.runtime.speech_client_base import CosyVoice3TopKTeacherClient


@dataclass
class S2STextRollout:
    """Aligned views extracted from Fun's parallel text/speech generation."""

    semantic_ids: torch.Tensor
    semantic_mask: torch.Tensor
    semantic_group_indices: torch.Tensor
    aligned_text_ids: torch.Tensor
    aligned_text_mask: torch.Tensor
    aligned_speech_ids: torch.Tensor
    aligned_speech_mask: torch.Tensor
    speech_policy_ids: torch.Tensor
    speech_policy_mask: torch.Tensor
    content_group_counts: torch.Tensor
    speech_ended: torch.Tensor
    text_ended: torch.Tensor
    max_length_stopped: torch.Tensor
    text_stop_steps: torch.Tensor
    speech_stop_groups: torch.Tensor
    raw_text_steps: torch.Tensor
    sil_group_counts: torch.Tensor


def extract_s2s_text_rollout(
    *,
    generated_text_ids: torch.Tensor,
    generated_speech_ids: torch.Tensor,
    prompt_width: int,
    group_size: int,
    ordinary_vocab_size: int,
    audio_bos_token_id: int,
    audio_eos_token_id: int,
    speech_eos_token_id: int,
    speech_pad_token_id: int,
    text_eos_token_id: int,
    text_pad_token_id: int,
    sil_token_id: int,
    excluded_text_token_ids: set[int] | frozenset[int],
    generation_state: BatchGenerationState | None = None,
    semantic_stop_at_speech_boundary: bool = True,
) -> S2STextRollout:
    """Extract semantic tokens while preserving the sampled speech alignment.

    Fun emits one text decision and ``group_size`` codec decisions per S2S step.
    The first text decision is ``audio_bos``.  When a codec EOS group is sampled,
    Fun overwrites that step's text decision with ``audio_eos``; consequently the
    EOS codec group is a boundary decision.  Its first CRQ slot participates in
    the same OPD distribution as content tokens.  The full copied EOS group is
    reconstructed as a target during replay, but it is not inserted into Fun's
    response audio features because ``audio_eos`` has no audio placeholder.
    """
    if generated_text_ids.ndim != 2 or generated_speech_ids.ndim != 2:
        raise ValueError("generated text and speech IDs must both be rank-2")
    batch = int(generated_text_ids.shape[0])
    if generated_speech_ids.shape[0] != batch:
        raise ValueError("generated text/speech batch mismatch")
    if group_size <= 0 or generated_speech_ids.shape[1] % group_size:
        raise ValueError("generated speech width must be divisible by group_size")
    if not 0 <= prompt_width < generated_text_ids.shape[1]:
        raise ValueError("rollout contains no generated text decisions")
    safe = make_batch_safe_s2s_output(
        generated_text_ids=generated_text_ids,
        generated_speech_ids=generated_speech_ids,
        prompt_width=prompt_width,
        group_size=group_size,
        text_eos_token_id=text_eos_token_id,
        speech_eos_token_id=speech_eos_token_id,
        speech_pad_token_id=speech_pad_token_id,
        generation_state=generation_state,
    )
    response = safe.text_ids[:, prompt_width:]
    speech_groups = safe.speech_ids.view(batch, -1, group_size)
    semantic_rows: list[torch.Tensor] = []
    semantic_group_rows: list[torch.Tensor] = []
    text_rows: list[torch.Tensor] = []
    speech_rows: list[torch.Tensor] = []
    speech_policy_rows: list[torch.Tensor] = []
    group_counts: list[int] = []
    speech_ended: list[bool] = []
    text_ended: list[bool] = []
    max_length_stopped: list[bool] = []
    text_stop_steps: list[int] = []
    speech_stop_groups: list[int] = []
    raw_steps: list[int] = []
    sil_counts: list[int] = []
    excluded = {int(value) for value in excluded_text_token_ids}
    for index in range(batch):
        row = response[index]
        if int(row[0].item()) != int(audio_bos_token_id):
            raise RuntimeError(f"sample {index}: S2S rollout did not begin with audio_bos")
        text_end_value = int(safe.text_stop_steps[index].item())
        text_end = text_end_value if text_end_value >= 0 else None
        if text_end is not None:
            raw_step_count = text_end + 1
        elif bool(safe.max_length_stopped[index].item()) and generation_state is not None:
            max_step = int(generation_state.max_stop_steps[index].item())
            raw_step_count = max_step + 1 if max_step >= 0 else len(row)
        else:
            raw_step_count = len(row)
        raw_steps.append(raw_step_count)
        text_ended.append(bool(safe.text_ended[index].item()))
        max_length_stopped.append(bool(safe.max_length_stopped[index].item()))
        text_stop_steps.append(int(safe.text_stop_steps[index].item()))
        speech_stop_groups.append(int(safe.speech_stop_groups[index].item()))
        ended = bool(safe.speech_ended[index].item())
        content_groups = int(safe.content_speech_group_counts[index].item())
        if content_groups <= 0:
            raise RuntimeError(f"sample {index}: S2S rollout has no content groups")
        if ended:
            boundary = 1 + content_groups
            if boundary >= len(row) or int(row[boundary].item()) != int(audio_eos_token_id):
                raise RuntimeError(f"sample {index}: speech EOS is not aligned with text audio_eos")
        aligned_text = row[1 : 1 + content_groups].clone()
        aligned_speech = speech_groups[index, :content_groups].reshape(-1).clone()
        speech_policy = aligned_speech
        if ended:
            boundary_group = speech_groups[index, content_groups]
            if not bool(boundary_group.eq(int(speech_eos_token_id)).all()):
                raise RuntimeError(
                    f"sample {index}: Fun speech EOS boundary is not a full EOS group"
                )
            speech_policy = torch.cat(
                [speech_policy, speech_policy.new_tensor([speech_eos_token_id])]
            )
        semantic_groups = []
        semantic_values = []
        semantic_source = (
            aligned_text if semantic_stop_at_speech_boundary else row[1:raw_step_count]
        )
        for group_index, token in enumerate(semantic_source.tolist()):
            token = int(token)
            if 0 <= token < int(ordinary_vocab_size) and token not in excluded:
                semantic_groups.append(group_index)
                semantic_values.append(token)
        if not semantic_values:
            raise RuntimeError(f"sample {index}: S2S rollout has no semantic text tokens")
        semantic_rows.append(torch.tensor(semantic_values, dtype=torch.long, device=row.device))
        semantic_group_rows.append(
            torch.tensor(semantic_groups, dtype=torch.long, device=row.device)
        )
        text_rows.append(aligned_text)
        speech_rows.append(aligned_speech)
        speech_policy_rows.append(speech_policy)
        group_counts.append(content_groups)
        speech_ended.append(ended)
        sil_counts.append(int((aligned_text == int(sil_token_id)).sum().item()))
    semantic_width = max((row.numel() for row in semantic_rows))
    text_group_width = max(group_counts)
    speech_group_width = max(group_counts)
    speech_policy_width = max((row.numel() for row in speech_policy_rows))
    semantic_ids = generated_text_ids.new_full((batch, semantic_width), int(text_pad_token_id))
    semantic_mask = torch.zeros(
        (batch, semantic_width), dtype=torch.bool, device=generated_text_ids.device
    )
    semantic_group_indices = generated_text_ids.new_full((batch, semantic_width), -1)
    aligned_text_ids = generated_text_ids.new_full(
        (batch, text_group_width), int(text_eos_token_id)
    )
    aligned_text_mask = torch.zeros(
        (batch, text_group_width), dtype=torch.bool, device=generated_text_ids.device
    )
    aligned_speech_ids = generated_speech_ids.new_full(
        (batch, speech_group_width * group_size), int(speech_pad_token_id)
    )
    aligned_speech_mask = torch.zeros(
        (batch, speech_group_width * group_size),
        dtype=torch.bool,
        device=generated_speech_ids.device,
    )
    speech_policy_ids = generated_speech_ids.new_full(
        (batch, speech_policy_width), int(speech_pad_token_id)
    )
    speech_policy_mask = torch.zeros(
        (batch, speech_policy_width), dtype=torch.bool, device=generated_speech_ids.device
    )
    for index, (semantic, semantic_groups, text, speech, speech_policy) in enumerate(
        zip(
            semantic_rows,
            semantic_group_rows,
            text_rows,
            speech_rows,
            speech_policy_rows,
            strict=True,
        )
    ):
        semantic_ids[index, : semantic.numel()] = semantic
        semantic_mask[index, : semantic.numel()] = True
        semantic_group_indices[index, : semantic.numel()] = semantic_groups
        aligned_text_ids[index, : text.numel()] = text
        aligned_text_mask[index, : text.numel()] = True
        aligned_speech_ids[index, : speech.numel()] = speech
        aligned_speech_mask[index, : speech.numel()] = True
        speech_policy_ids[index, : speech_policy.numel()] = speech_policy
        speech_policy_mask[index, : speech_policy.numel()] = True
    return S2STextRollout(
        semantic_ids=semantic_ids,
        semantic_mask=semantic_mask,
        semantic_group_indices=semantic_group_indices,
        aligned_text_ids=aligned_text_ids,
        aligned_text_mask=aligned_text_mask,
        aligned_speech_ids=aligned_speech_ids,
        aligned_speech_mask=aligned_speech_mask,
        speech_policy_ids=speech_policy_ids,
        speech_policy_mask=speech_policy_mask,
        content_group_counts=torch.tensor(
            group_counts, dtype=torch.long, device=generated_text_ids.device
        ),
        speech_ended=torch.tensor(speech_ended, dtype=torch.bool, device=generated_text_ids.device),
        text_ended=torch.tensor(text_ended, dtype=torch.bool, device=generated_text_ids.device),
        max_length_stopped=torch.tensor(
            max_length_stopped, dtype=torch.bool, device=generated_text_ids.device
        ),
        text_stop_steps=torch.tensor(
            text_stop_steps, dtype=torch.long, device=generated_text_ids.device
        ),
        speech_stop_groups=torch.tensor(
            speech_stop_groups, dtype=torch.long, device=generated_text_ids.device
        ),
        raw_text_steps=torch.tensor(raw_steps, dtype=torch.long, device=generated_text_ids.device),
        sil_group_counts=torch.tensor(
            sil_counts, dtype=torch.long, device=generated_text_ids.device
        ),
    )


def speech_lora_target_names(
    model: nn.Module,
    *,
    layer_start: int = 0,
    layer_end: int = 27,
    include_matching_layers: bool = True,
) -> list[str]:
    """Return fully qualified, speech-decoder-only LoRA targets."""
    decoder = model.audio_invert_tower
    if decoder is None:
        raise ValueError("speech LoRA requires audio_invert_tower")
    layer_count = int(decoder.crq_transformer.config.num_hidden_layers)
    if not 0 <= layer_start <= layer_end < layer_count:
        raise ValueError(
            f"speech LoRA layer range must be within 0..{layer_count - 1}, got {layer_start}..{layer_end}"
        )
    targets = [
        f"audio_invert_tower.crq_transformer.layers.{layer}.{suffix}"
        for layer in range(layer_start, layer_end + 1)
        for suffix in LORA_SUFFIXES
    ]
    if include_matching_layers:
        targets.extend(
            [
                "audio_invert_tower.pre_matching",
                "audio_invert_tower.input_matching",
                "audio_invert_tower.output_matching",
            ]
        )
    available = dict(model.named_modules())
    missing = [name for name in targets if name not in available]
    if missing:
        raise ValueError(f"missing expected speech LoRA targets: {missing[:5]}")
    return targets


def patch_transformers_generation_compat(model: nn.Module) -> dict[str, bool]:
    """Adapt the upstream Fun generation hooks to Transformers >=4.57."""
    model_class = type(model)
    patched = {"sample": False, "forward": False}
    original_sample = model_class._sample
    parameters = inspect.signature(original_sample).parameters
    if (
        parameters["synced_gpus"].default is inspect.Parameter.empty
        or parameters["streamer"].default is inspect.Parameter.empty
    ):

        def compatible_sample(
            self: nn.Module,
            input_ids: torch.LongTensor,
            logits_processor: Any,
            stopping_criteria: Any,
            generation_config: Any,
            synced_gpus: bool = False,
            streamer: Any = None,
            **model_kwargs: Any,
        ) -> Any:
            return original_sample(
                self,
                input_ids,
                logits_processor,
                stopping_criteria,
                generation_config,
                synced_gpus,
                streamer,
                **model_kwargs,
            )

        model_class._sample = compatible_sample
        patched["sample"] = True
    original_forward = model_class.forward
    signature = inspect.signature(original_forward)
    if "cache_position" not in signature.parameters:

        def compatible_forward(
            self: nn.Module, *args: Any, cache_position: Any = None, **kwargs: Any
        ) -> Any:
            del cache_position
            return original_forward(self, *args, **kwargs)

        compatible_forward.__signature__ = signature.replace(
            parameters=[
                *signature.parameters.values(),
                inspect.Parameter(
                    "cache_position", kind=inspect.Parameter.KEYWORD_ONLY, default=None
                ),
            ]
        )
        model_class.forward = compatible_forward
        patched["forward"] = True
    return patched


def load_s2s_cosy_policy(
    model_path: str,
    *,
    dtype: torch.dtype,
    trainable: bool,
    initial_adapter_path: Optional[str] = None,
    adapter_path: Optional[str] = None,
    layer_start: int = 0,
    layer_end: int = 35,
    speech_layer_start: int = 0,
    speech_layer_end: int = 27,
    speech_include_matching_layers: bool = True,
    rank: int = 16,
    alpha: int = 32,
    dropout: float = 0.0,
    use_rslora: bool = False,
    gradient_checkpointing: bool = False,
    attn_implementation: str = "flash_attention_2",
) -> tuple[nn.Module, list[str], list[str], str, dict[str, bool]]:
    """Merge S2S warm-up, then add disjoint language and speech LoRA targets."""
    (base, selected_attention) = load_base_model(
        model_path, dtype=dtype, attn_implementation=attn_implementation
    )
    if initial_adapter_path:
        warmup = PeftModel.from_pretrained(
            base, str(Path(initial_adapter_path).expanduser().resolve()), is_trainable=False
        )
        base = warmup.merge_and_unload(safe_merge=True)
        if hasattr(base, "peft_config"):
            delattr(base, "peft_config")
        if hasattr(base, "_hf_peft_config_loaded"):
            base._hf_peft_config_loaded = False
    if base.audio_invert_tower is None:
        raise ValueError("S2S CosyVoice3 OPD requires the full speech decoder")
    patches = patch_transformers_generation_compat(base)
    base.sp_gen_kwargs.update(
        {
            "text_greedy": False,
            "only_crq_sampling": True,
            "disable_speech": False,
            "force_text_abos": True,
        }
    )
    base.config.use_cache = False
    base.config.text_config.use_cache = False
    base.language_model.config.use_cache = False
    for parameter in base.parameters():
        parameter.requires_grad_(False)
    language_targets = lora_target_names(base, layer_start, layer_end)
    speech_targets = speech_lora_target_names(
        base,
        layer_start=speech_layer_start,
        layer_end=speech_layer_end,
        include_matching_layers=speech_include_matching_layers,
    )
    targets = [*language_targets, *speech_targets]
    if adapter_path:
        policy = PeftModel.from_pretrained(
            base, str(Path(adapter_path).expanduser().resolve()), is_trainable=trainable
        )
    else:
        policy = get_peft_model(
            base,
            LoraConfig(
                r=int(rank),
                lora_alpha=int(alpha),
                lora_dropout=float(dropout),
                target_modules=targets,
                bias="none",
                use_rslora=bool(use_rslora),
            ),
        )
    if gradient_checkpointing:
        base.language_model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        if hasattr(base.audio_invert_tower.crq_transformer, "gradient_checkpointing_enable"):
            base.audio_invert_tower.crq_transformer.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        policy.enable_input_require_grads()
    if not trainable:
        policy.requires_grad_(False)
        policy.eval()
    else:
        bad = [
            name
            for (name, parameter) in policy.named_parameters()
            if parameter.requires_grad and "lora_" not in name
        ]
        if bad:
            raise RuntimeError(f"unexpected non-LoRA trainables: {bad[:10]}")
        language_trainables = [
            name
            for (name, parameter) in policy.named_parameters()
            if parameter.requires_grad and "language_model" in name
        ]
        speech_trainables = [
            name
            for (name, parameter) in policy.named_parameters()
            if parameter.requires_grad and "audio_invert_tower" in name
        ]
        unclassified = [
            name
            for (name, parameter) in policy.named_parameters()
            if parameter.requires_grad
            and "language_model" not in name
            and ("audio_invert_tower" not in name)
        ]
        if not language_trainables or not speech_trainables or unclassified:
            raise RuntimeError(
                f"invalid isolated LoRA partition: language={len(language_trainables)} speech={len(speech_trainables)} unclassified={unclassified[:5]}"
            )
    return (policy, language_targets, speech_targets, selected_attention, patches)


def _base_model(policy: nn.Module) -> nn.Module:
    return policy.get_base_model() if isinstance(policy, PeftModel) else policy


class FunAudioChatS2SCosyLSOPDModel(FunAudioChatLSOPDModel):
    """Text LS-OPD plus gradient-isolated CosyVoice3 speech OPD."""

    def __init__(
        self,
        *args: Any,
        remote_teacher_client: VLLMTopKTeacherClient,
        remote_speech_teacher_client: CosyVoice3TopKTeacherClient,
        speech_divergence: str = "reverse_kl",
        speech_distill_temperature: float = 1.0,
        speech_loss_weight: float = 1.0,
        speech_support_mass_weight: float = 0.1,
        speech_content_vocab_size: int = 6561,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, remote_teacher_client=remote_teacher_client, **kwargs)
        if speech_loss_weight < 0 or speech_support_mass_weight < 0:
            raise ValueError("speech loss weights must be non-negative")
        if speech_distill_temperature <= 0:
            raise ValueError("speech_distill_temperature must be positive")
        self.remote_speech_teacher_client = remote_speech_teacher_client
        self.speech_divergence = validate_divergence_mode(str(speech_divergence))
        self.speech_distill_temperature = float(speech_distill_temperature)
        self.speech_loss_weight = float(speech_loss_weight)
        self.speech_support_mass_weight = float(speech_support_mass_weight)
        self.speech_content_vocab_size = int(speech_content_vocab_size)
        base = _base_model(self.policy)
        text_config = base.config.text_config
        audio_config = base.config.audio_config
        tokenizer = self.student_tokenizer
        self.group_size = int(base.audio_tower.group_size)
        self.audio_token_id = int(base.config.audio_token_index)
        self.audio_bos_token_id = int(text_config.audio_bos_index)
        self.audio_eos_token_id = int(text_config.audio_eos_index)
        self.sil_token_id = int(text_config.sil_index)
        self.speech_eos_token_id = int(audio_config.eos_token_id)
        self.speech_pad_token_id = int(audio_config.pad_token_id)
        self.speech_bos_token_id = int(audio_config.bos_token_id)
        self.speech_model_vocab_size = int(audio_config.codebook_size)
        self.ignore_index = int(base.config.ignore_index)
        if self.speech_content_vocab_size != self.speech_bos_token_id:
            raise ValueError(
                f"Fun/Cosy content vocabulary mismatch: expected Fun speech BOS to equal content size, got bos={self.speech_bos_token_id} content={self.speech_content_vocab_size}"
            )
        if self.speech_eos_token_id != self.speech_content_vocab_size + 1:
            raise ValueError(
                f"unexpected Fun speech special-token layout: expected EOS immediately after BOS, got content={self.speech_content_vocab_size} bos={self.speech_bos_token_id} eos={self.speech_eos_token_id}"
            )
        speech_policy_ids = torch.cat(
            [
                torch.arange(self.speech_content_vocab_size, dtype=torch.long),
                torch.tensor([self.speech_eos_token_id], dtype=torch.long),
            ]
        )
        self.register_buffer(
            "speech_policy_token_ids",
            speech_policy_ids.to(next(self.policy.parameters()).device),
            persistent=False,
        )
        self.speech_eos_policy_index = self.speech_content_vocab_size
        self.text_pad_token_id = tokenizer.pad_token_id
        if self.text_pad_token_id is None:
            self.text_pad_token_id = int(tokenizer.convert_tokens_to_ids("<|endoftext|>"))
        self.excluded_text_token_ids = frozenset(
            (int(value) for value in tokenizer.all_special_ids)
        )
        install_batch_safe_generation_runtime(
            base,
            text_eos_token_id=self.text_eos_token_id,
            speech_eos_token_id=self.speech_eos_token_id,
            speech_pad_token_id=self.speech_pad_token_id,
        )

    def _decode_rollout_text(self, rollout: S2STextRollout) -> list[str]:
        texts = []
        for sample_index in range(rollout.semantic_ids.shape[0]):
            token_ids = (
                rollout.semantic_ids[sample_index, rollout.semantic_mask[sample_index]]
                .detach()
                .cpu()
                .tolist()
            )
            text = self.student_tokenizer.decode(
                token_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
            ).strip()
            if not text:
                raise RuntimeError(f"sample {sample_index}: semantic rollout decodes to empty text")
            texts.append(text)
        return texts

    def _speech_teacher_target(self, bank, index, valid_cpu, student_logits):
        """Default sparse policy projection; full-policy subclasses override it."""
        return densify_topk_policy(
            student_logits=student_logits.detach(),
            token_ids=bank.token_ids[index, valid_cpu],
            teacher_logprobs=bank.logprobs[index, valid_cpu],
        )

    def forward(
        self,
        *,
        prompt_inputs: dict[str, torch.Tensor],
        teacher_prompt_ids: torch.Tensor,
        teacher_prompt_mask: torch.Tensor,
        sample_weights: torch.Tensor,
        speech_style_instructions: Optional[list[str]] = None,
        anchor_inputs: Optional[dict[str, torch.Tensor]] = None,
        teacher_audio_paths: Optional[list[str]] = None,
        teacher_emotions: Optional[list[str]] = None,
        training_progress: float = 0.0,
    ) -> OPDForwardOutput:
        del teacher_audio_paths, teacher_emotions
        if anchor_inputs is not None or self.anchor_weight != 0:
            raise ValueError("S2S Cosy LS-OPD currently requires anchor_weight=0")
        device = next(self.policy.parameters()).device
        dtype = next(self.policy.parameters()).dtype
        prompt_inputs = _move_nested(prompt_inputs, device, dtype)
        sample_weights = sample_weights.to(device=device, dtype=torch.float32)
        rollout = self._rollout_s2s(prompt_inputs)
        (student_full, speech_student_full) = self._joint_student_logits(prompt_inputs, rollout)
        student_canonical = self._canonical(student_full)
        (plus_teacher, plus_mass, teacher_bank) = self._teacher_views(
            teacher_prompt_ids,
            teacher_prompt_mask,
            rollout.semantic_ids,
            rollout.semantic_mask,
            student_canonical,
        )
        student_mass = self._canonical_mass(student_full, student_canonical)
        effective_alpha = self._effective_alpha(training_progress)
        speech_student_canonical = speech_student_full.index_select(
            -1, self.speech_policy_token_ids
        )
        speech_student_mass = (
            torch.logsumexp(speech_student_canonical.float(), dim=-1)
            - torch.logsumexp(speech_student_full.float(), dim=-1)
        ).exp()
        response_texts = self._decode_rollout_text(rollout)
        speech_teacher_bank = self.remote_speech_teacher_client.score_bank(
            response_texts=response_texts,
            speech_ids=rollout.speech_policy_ids,
            speech_mask=rollout.speech_policy_mask,
            style_instructions=speech_style_instructions,
        )
        sample_losses = []
        student_entropies = []
        teacher_entropies = []
        agreements = []
        support_penalties = []
        masses_student = []
        masses_plus = []
        masses_unknown = []
        sensitivity_means = []
        sensitivity_maxes = []
        sensitivity_p90s = []
        token_weight_means = []
        token_weight_maxes = []
        top20_weight_shares = []
        speech_sample_losses = []
        speech_support_penalties = []
        speech_student_entropies = []
        speech_teacher_entropies = []
        speech_agreements = []
        speech_teacher_masses = []
        speech_student_masses = []
        for index in range(rollout.semantic_ids.shape[0]):
            valid = rollout.semantic_mask[index]
            valid_cpu = valid.detach().cpu()
            output = distribution_matching_loss(
                student_canonical[index, valid],
                plus_teacher[index, valid],
                mode=self.divergence,
                temperature=self.distill_temperature,
            )
            with torch.no_grad():
                (unknown_teacher, unknown_mass) = densify_topk_policy(
                    student_logits=student_canonical[index, valid].detach(),
                    token_ids=teacher_bank.token_ids[index, 1, valid_cpu],
                    teacher_logprobs=teacher_bank.logprobs[index, 1, valid_cpu],
                )
                sensitivity = (
                    teacher_bank.full_jsd[index, valid_cpu].to(student_canonical.device).detach()
                )
                token_weights = label_sensitivity_weights(
                    sensitivity,
                    alpha=effective_alpha,
                    r_max=self.sensitivity_r_max,
                    eps=self.sensitivity_eps,
                    mode=self.token_weight_mode,
                    hard_top_ratio=self.hard_top_ratio,
                )
                top_count = max(1, int(round(0.2 * sensitivity.numel())))
                top_indices = torch.topk(sensitivity, top_count, largest=True, sorted=False).indices
                top20_weight_shares.append(
                    token_weights[top_indices].sum()
                    / token_weights.sum().clamp_min(self.sensitivity_eps)
                )
            sample_losses.append(
                (output.token_losses * token_weights).sum()
                / token_weights.sum().clamp_min(self.sensitivity_eps)
            )
            student_entropies.append(output.student_entropy)
            teacher_entropies.append(output.teacher_entropy)
            agreements.append(output.top1_agreement)
            masses_student.append(student_mass[index, valid].mean())
            masses_plus.append(plus_mass[index, valid].mean())
            masses_unknown.append(unknown_mass.mean())
            support_penalties.append(-student_mass[index, valid].clamp_min(1e-08).log().mean())
            sensitivity_means.append(sensitivity.mean())
            sensitivity_maxes.append(sensitivity.max())
            sensitivity_p90s.append(torch.quantile(sensitivity.float(), 0.9))
            token_weight_means.append(token_weights.mean())
            token_weight_maxes.append(token_weights.max())
            speech_ids = rollout.speech_policy_ids[index]
            speech_valid = rollout.speech_policy_mask[index] & (
                speech_ids.ge(0) & speech_ids.lt(self.speech_content_vocab_size)
                | speech_ids.eq(self.speech_eos_token_id)
            )
            if not speech_valid.any():
                raise RuntimeError(
                    f"sample {index}: rollout contains no shared speech policy tokens"
                )
            speech_valid_cpu = speech_valid.detach().cpu()
            (speech_teacher, speech_teacher_mass) = self._speech_teacher_target(
                speech_teacher_bank,
                index,
                speech_valid_cpu,
                speech_student_canonical[index, speech_valid],
            )
            speech_output = distribution_matching_loss(
                speech_student_canonical[index, speech_valid],
                speech_teacher,
                mode=self.speech_divergence,
                temperature=self.speech_distill_temperature,
            )
            speech_sample_losses.append(speech_output.token_losses.mean())
            speech_support_penalties.append(
                -speech_student_mass[index, speech_valid].clamp_min(1e-08).log().mean()
            )
            speech_student_entropies.append(speech_output.student_entropy)
            speech_teacher_entropies.append(speech_output.teacher_entropy)
            speech_agreements.append(speech_output.top1_agreement)
            speech_teacher_masses.append(speech_teacher_mass.mean())
            speech_student_masses.append(speech_student_mass[index, speech_valid].mean())
        normalized_sample_weights = sample_weights / sample_weights.sum().clamp_min(1e-08)
        distill = (torch.stack(sample_losses) * normalized_sample_weights).sum()
        support = (torch.stack(support_penalties) * normalized_sample_weights).sum()
        text_objective = distill + self.support_mass_weight * support
        speech_distill = (torch.stack(speech_sample_losses) * normalized_sample_weights).sum()
        speech_support = (torch.stack(speech_support_penalties) * normalized_sample_weights).sum()
        speech_objective = speech_distill + self.speech_support_mass_weight * speech_support
        loss = text_objective + self.speech_loss_weight * speech_objective
        self.component_losses = (text_objective, speech_objective)
        semantic_counts = rollout.semantic_mask.sum(dim=1).float()
        speech_all_counts = rollout.aligned_speech_mask.sum(dim=1).float()
        speech_content_mask = (
            rollout.aligned_speech_mask
            & rollout.aligned_speech_ids.ge(0)
            & rollout.aligned_speech_ids.lt(self.speech_content_vocab_size)
        )
        speech_counts = speech_content_mask.sum(dim=1).float()
        speech_eos_decisions = (
            (rollout.speech_policy_mask & rollout.speech_policy_ids.eq(self.speech_eos_token_id))
            .sum(dim=1)
            .float()
        )
        raw_steps = rollout.raw_text_steps.float()
        near_limit = raw_steps >= max(1, int(0.9 * self.max_new_tokens))
        missing_speech_eos = ~rollout.speech_ended
        max_token_truncation = rollout.max_length_stopped
        text_before_speech_stop = rollout.text_ended & (
            rollout.speech_stop_groups.lt(0)
            | rollout.text_stop_steps.le(rollout.speech_stop_groups)
        )
        last_semantic_groups = rollout.semantic_group_indices.masked_fill(
            ~rollout.semantic_mask, -1
        ).amax(dim=1)
        semantic_to_speech_lag = rollout.speech_stop_groups - (last_semantic_groups + 1)
        semantic_speech_rows = rollout.speech_ended & last_semantic_groups.ge(0)
        semantic_before_speech = semantic_speech_rows & semantic_to_speech_lag.gt(0)
        semantic_lag_mean = torch.where(
            semantic_speech_rows,
            semantic_to_speech_lag.float(),
            torch.zeros_like(semantic_to_speech_lag, dtype=torch.float),
        ).sum() / semantic_speech_rows.sum().clamp_min(1)
        sil_ratio = rollout.sil_group_counts.float() / rollout.content_group_counts.clamp_min(1)
        metrics = {
            "opd/distill_loss": distill.detach(),
            "opd/support_loss": support.detach(),
            "opd/text_objective": text_objective.detach(),
            "opd/total_loss": loss.detach(),
            "opd/student_entropy": torch.stack(student_entropies).mean().detach(),
            "opd/teacher_entropy": torch.stack(teacher_entropies).mean().detach(),
            "opd/top1_agreement": torch.stack(agreements).mean().detach(),
            "opd/student_canonical_mass": torch.stack(masses_student).mean().detach(),
            "opd/teacher_topk_retrieved_mass": torch.stack(masses_plus).mean().detach(),
            "ls/unknown_topk_retrieved_mass": torch.stack(masses_unknown).mean().detach(),
            "ls/effective_alpha": student_full.new_tensor(effective_alpha).float(),
            "ls/sensitivity_mean": torch.stack(sensitivity_means).mean().detach(),
            "ls/sensitivity_max": torch.stack(sensitivity_maxes).mean().detach(),
            "ls/sensitivity_p90": torch.stack(sensitivity_p90s).mean().detach(),
            "ls/token_weight_mean": torch.stack(token_weight_means).mean().detach(),
            "ls/token_weight_max": torch.stack(token_weight_maxes).mean().detach(),
            "ls/top20_weight_share": torch.stack(top20_weight_shares).mean().detach(),
            "speech_opd/distill_loss": speech_distill.detach(),
            "speech_opd/support_loss": speech_support.detach(),
            "speech_opd/objective": speech_objective.detach(),
            "speech_opd/loss_weight": loss.new_tensor(self.speech_loss_weight),
            "speech_opd/student_entropy": torch.stack(speech_student_entropies).mean().detach(),
            "speech_opd/teacher_entropy": torch.stack(speech_teacher_entropies).mean().detach(),
            "speech_opd/top1_agreement": torch.stack(speech_agreements).mean().detach(),
            "speech_opd/student_policy_mass": torch.stack(speech_student_masses).mean().detach(),
            "speech_opd/teacher_topk_retrieved_mass": torch.stack(speech_teacher_masses)
            .mean()
            .detach(),
            "speech_opd/eos_decisions_mean": speech_eos_decisions.mean().detach(),
            "isolation/speech_language_hidden_detached": loss.new_ones(()),
            "anchor/loss": loss.new_zeros(()),
            "rollout/text_semantic_tokens_mean": semantic_counts.mean().detach(),
            "rollout/speech_tokens_mean": speech_counts.mean().detach(),
            "rollout/speech_all_tokens_mean": speech_all_counts.mean().detach(),
            "rollout/speech_control_tokens_mean": (speech_all_counts - speech_counts)
            .mean()
            .detach(),
            "rollout/text_steps_mean": raw_steps.mean().detach(),
            "rollout/speech_groups_mean": rollout.content_group_counts.float().mean().detach(),
            "rollout/speech_eos_rate": rollout.speech_ended.float().mean().detach(),
            "rollout/text_eos_rate": rollout.text_ended.float().mean().detach(),
            "rollout/sil_group_ratio": sil_ratio.mean().detach(),
            "rollout/truncation_rate": missing_speech_eos.float().mean().detach(),
            "rollout/max_token_truncation_rate": max_token_truncation.float().mean().detach(),
            "rollout/text_before_speech_stop_rate": text_before_speech_stop.float().mean().detach(),
            "rollout/semantic_before_speech_eos_rate": (
                semantic_before_speech.float().sum() / semantic_speech_rows.sum().clamp_min(1)
            ).detach(),
            "rollout/semantic_to_speech_eos_lag_groups_mean": semantic_lag_mean.detach(),
            "rollout/near_limit_rate": near_limit.float().mean().detach(),
            "rollout/length_utilization": (raw_steps.mean() / float(self.max_new_tokens)).detach(),
            "data/sample_weight_mean": sample_weights.mean().detach(),
        }
        return OPDForwardOutput(
            loss=loss,
            metrics=metrics,
            rollout_token_count=(semantic_counts + speech_counts).sum().detach(),
            ended_with_eos=rollout.speech_ended.detach(),
        )


from cueduet.runtime.bounded_divergence import bounded_distribution as distribution_matching_loss
