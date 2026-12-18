from __future__ import annotations
import types
from typing import Any
import torch
from transformers.cache_utils import DynamicCache

TEXT_LORA_SUFFIXES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def patch_whisper_attention_compat(model: torch.nn.Module) -> int:
    """Bridge MiniCPM-o's Transformers-4.51 Whisper attention contract.

    MiniCPM-o 4.5's remote encoder calls Whisper attention with the singular
    ``past_key_value`` keyword and always unpacks three return values.  Recent
    Transformers releases renamed the keyword to ``past_key_values`` and may
    return only ``(hidden_states, attention_weights)`` when no cache is used.
    The attention calculation is unchanged; this adapter only normalizes that
    call/return interface inside the newly loaded MiniCPM-o audio encoder.
    """
    apm = getattr(model, "apm", None)
    layers = getattr(apm, "layers", None)
    if layers is None:
        encoder = getattr(apm, "encoder", None)
        layers = getattr(encoder, "layers", None)
    if layers is None:
        raise TypeError("MiniCPM-o APM must expose encoder.layers")
    patched = 0
    for layer in layers:
        attention = getattr(layer, "self_attn", None)
        if attention is None:
            raise TypeError("MiniCPM-o Whisper layer is missing self_attn")
        if getattr(attention, "_minicpmo_ls_opd_compat", False):
            continue
        original_forward = attention.forward

        def compatible_forward(
            self: torch.nn.Module,
            *args: Any,
            _original_forward: Any = original_forward,
            **kwargs: Any,
        ) -> Any:
            if "past_key_value" in kwargs and "past_key_values" not in kwargs:
                kwargs["past_key_values"] = kwargs.pop("past_key_value")
            cache = kwargs.get("past_key_values")
            outputs = _original_forward(*args, **kwargs)
            if isinstance(outputs, tuple) and len(outputs) == 2:
                return outputs + (cache,)
            return outputs

        attention.forward = types.MethodType(compatible_forward, attention)
        attention._minicpmo_ls_opd_compat = True
        patched += 1
    return patched


def patch_dynamic_cache_compat() -> bool:
    """Restore the read-only cache-length alias used by MiniCPM-o 4.5."""
    if hasattr(DynamicCache, "seen_tokens"):
        return False
    DynamicCache.seen_tokens = property(lambda cache: cache.get_seq_length())
    return True


def _replace_offline_audio_embeddings(
    input_embeddings: torch.Tensor,
    audio_embeddings: list[list[torch.Tensor]],
    audio_bounds: list[torch.Tensor],
) -> torch.Tensor:
    """Insert every sample's offline audio embeddings into a batched prompt.

    The MiniCPM-o 4.5 checkpoint released with the model accidentally performs
    this replacement *after* its ``for i in range(batch_size)`` loop.  It
    therefore conditions only the final sample in every offline batch.  Keep
    the correction local to this training package instead of editing the
    downloaded checkpoint's remote-code files in place.
    """
    batch_size = len(input_embeddings)
    if len(audio_embeddings) != batch_size or len(audio_bounds) != batch_size:
        raise ValueError(
            f"offline audio batch mismatch: embeddings={len(audio_embeddings)}, bounds={len(audio_bounds)}, inputs={batch_size}"
        )
    for index in range(batch_size):
        sample_embeddings = audio_embeddings[index]
        sample_bounds = audio_bounds[index]
        one_to_one = len(sample_embeddings) == len(sample_bounds) and all(
            (
                embedding.shape[0] == int(bound[1] - bound[0])
                for (embedding, bound) in zip(sample_embeddings, sample_bounds)
            )
        )
        if one_to_one:
            for embedding, bound in zip(sample_embeddings, sample_bounds):
                input_embeddings[index, bound[0] : bound[1]] = embedding.to(
                    device=input_embeddings.device, dtype=input_embeddings.dtype
                )
            continue
        flat_embeddings = torch.cat(sample_embeddings, dim=0).to(
            device=input_embeddings.device, dtype=input_embeddings.dtype
        )
        total_bound_length = sum((int(bound[1] - bound[0]) for bound in sample_bounds))
        if flat_embeddings.shape[0] != total_bound_length:
            raise ValueError(
                f"audio total length mismatch for batch item {index}: {flat_embeddings.shape[0]} != {total_bound_length}"
            )
        offset = 0
        for bound in sample_bounds:
            audio_length = int(bound[1] - bound[0])
            input_embeddings[index, bound[0] : bound[1]] = flat_embeddings[
                offset : offset + audio_length
            ]
            offset += audio_length
    return input_embeddings


def patch_offline_omni_embedding_batch(model: torch.nn.Module) -> bool:
    """Fix MiniCPM-o's offline batch audio replacement without changing math."""
    if getattr(model, "_minicpmo_offline_audio_batch_fixed", False):
        return False
    original = model.get_omni_embedding

    def fixed_get_omni_embedding(
        self: torch.nn.Module,
        data: dict[str, Any],
        input_embeddings: torch.Tensor,
        chunk_length: int = -1,
        stream_input: bool = False,
    ) -> torch.Tensor:
        if stream_input or bool(getattr(self.config, "stream_input", False)):
            return original(
                data, input_embeddings, chunk_length=chunk_length, stream_input=stream_input
            )
        audio_embeddings = self.get_audio_embedding(data, chunk_length)
        if len(data.get("audio_features", [])) > 0:
            if audio_embeddings:
                return _replace_offline_audio_embeddings(
                    input_embeddings, audio_embeddings, data["audio_bounds"]
                )
            if len(input_embeddings) != 0:
                raise ValueError("audio features were provided but no embeddings were produced")
        elif self.training:
            input_embeddings += audio_embeddings[0].mean() * 0
        return input_embeddings

    model.get_omni_embedding = types.MethodType(fixed_get_omni_embedding, model)
    model._minicpmo_offline_audio_batch_fixed = True
    probe = torch.zeros((2, 5, 4), dtype=torch.float32)
    checked = _replace_offline_audio_embeddings(
        probe,
        [[torch.full((3, 4), 11.0)], [torch.full((3, 4), 22.0)]],
        [torch.tensor([[1, 4]]), torch.tensor([[1, 4]])],
    )
    expected = (132.0, 264.0)
    observed = (float(checked[0, 1:4].sum()), float(checked[1, 1:4].sum()))
    if observed != expected:
        raise RuntimeError(f"MiniCPM-o offline batch audio patch failed: {observed} != {expected}")
    return True
