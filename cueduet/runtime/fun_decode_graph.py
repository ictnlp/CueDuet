import math
import os
import torch
from types import MethodType
from flash_attn import flash_attn_with_kvcache
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.cache_utils import DynamicCache


class Qwen3DecodeGraph:
    def __init__(self, model, batch_size, capacity):
        self.model = model
        self.batch_size = batch_size
        self.capacity = math.ceil(capacity / 256) * 256
        config = model.config
        if config.model_type != "qwen3" or getattr(model, "has_sliding_layers", False):
            raise ValueError("Only non-sliding Qwen3 is audited")
        if config.attention_dropout:
            raise ValueError("Decode graph requires dropout disabled")
        parameter = next(model.parameters())
        self.inputs = parameter.new_zeros((batch_size, 1, config.hidden_size))
        self.positions = torch.zeros((batch_size, 1), device=parameter.device, dtype=torch.long)
        self.lengths = torch.zeros(batch_size, device=parameter.device, dtype=torch.int32)
        shape = (batch_size, self.capacity, config.num_key_value_heads, config.head_dim)
        self.keys = [parameter.new_zeros(shape) for _ in model.layers]
        self.values = [parameter.new_zeros(shape) for _ in model.layers]
        self.graph = None
        self.num_splits = int(os.environ.get("S2S_CRQ_GRAPH_SPLITS", "1"))
        self.debug_steps = 0

    @torch.no_grad()
    def load_prefix(self, cache, attention_mask):
        if attention_mask.shape[0] != self.batch_size:
            raise ValueError("Graph batch cannot silently change")
        lengths = attention_mask.sum(-1)
        if int(lengths.max()) >= self.capacity:
            raise ValueError("KV capacity exhausted")
        for i, layer in enumerate(cache.layers):
            key = layer.keys.transpose(1, 2)
            value = layer.values.transpose(1, 2)
            for b in range(self.batch_size):
                valid = attention_mask[b].bool()
                n = int(lengths[b])
                self.keys[i][b, :n].copy_(key[b, valid])
                self.values[i][b, :n].copy_(value[b, valid])
        self.lengths.copy_(lengths)
        self.positions.copy_(lengths[:, None])

    def forward_hidden(self):
        hidden = self.inputs
        (cos, sin) = self.model.rotary_emb(hidden, self.positions)
        for i, layer in enumerate(self.model.layers):
            residual = hidden
            x = layer.input_layernorm(hidden)
            attn = layer.self_attn
            shape = (self.batch_size, 1, -1, attn.head_dim)
            q = attn.q_norm(attn.q_proj(x).view(shape)).transpose(1, 2)
            k = attn.k_norm(attn.k_proj(x).view(shape)).transpose(1, 2)
            v = attn.v_proj(x).view(shape)
            (q, k) = apply_rotary_pos_emb(q, k, cos, sin)
            attended = flash_attn_with_kvcache(
                q.transpose(1, 2),
                self.keys[i],
                self.values[i],
                k=k.transpose(1, 2),
                v=v,
                cache_seqlens=self.lengths,
                softmax_scale=attn.scaling,
                causal=True,
                num_splits=self.num_splits,
            )
            hidden = residual + attn.o_proj(attended.reshape(self.batch_size, 1, -1))
            hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))
        return self.model.norm(hidden)

    @torch.no_grad()
    def capture(self):
        if self.graph is not None:
            return
        enabled = torch.is_autocast_enabled("cuda")
        dtype = torch.get_autocast_dtype("cuda")
        safe = os.environ.get("S2S_GRAPH_SAFE_AUTOCAST", "1") == "1"
        with torch.autocast(
            "cuda",
            enabled=enabled,
            dtype=dtype,
            cache_enabled=False if safe else torch.is_autocast_cache_enabled(),
        ):
            if safe:
                torch.clear_autocast_cache()
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self.forward_hidden()
            torch.cuda.current_stream().wait_stream(stream)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.hidden = self.forward_hidden()

    @torch.no_grad()
    def step(self, inputs_embeds, position_ids):
        if inputs_embeds.shape != self.inputs.shape or position_ids.shape != self.positions.shape:
            raise ValueError("Only the audited one-token batch shape is supported")
        self.inputs.copy_(inputs_embeds)
        self.positions.copy_(position_ids)
        self.lengths.copy_(position_ids[:, 0])
        if os.environ.get("S2S_GRAPH_DEBUG", "0") == "1":
            lengths = self.lengths.tolist()
            assert min(lengths) >= 0 and max(lengths) < self.capacity, (lengths, self.capacity)
            if self.debug_steps < 3 or self.debug_steps % 50 == 0:
                print(
                    dict(
                        graph_layers=len(self.model.layers),
                        step=self.debug_steps,
                        batch=self.batch_size,
                        capacity=self.capacity,
                        lengths=lengths,
                        dtype=str(self.inputs.dtype),
                    ),
                    flush=True,
                )
            self.debug_steps += 1
        self.capture()
        self.graph.replay()
        return self.hidden


class CRQGraphCache:
    def __init__(self, graph, width):
        self.graph = graph
        self.width = width

    def get_seq_length(self):
        return self.width


class LanguageGraphCache(DynamicCache):
    def __init__(self, graph, width):
        super().__init__()
        self.graph = graph
        self.width = width

    def get_seq_length(self, layer_idx=0):
        return self.width

    @property
    def is_compileable(self):
        return False

    def get_max_cache_shape(self, layer_idx=0):
        return -1


def install_language_decode_graph(base, max_new_tokens=512):
    """Preserve Fun's generated speech conditioning and public generation loop."""
    if getattr(base, "_s2s_language_graph_installed", False):
        return
    model = base.language_model.model
    original = model.forward
    holder = {}

    def forward(self, *args, **kwargs):
        if getattr(base, "_active_batch_generation_tracker", None) is None:
            return original(*args, **kwargs)
        if torch.is_grad_enabled():
            raise RuntimeError("Language graph is no-grad rollout only")
        cache = kwargs.get("past_key_values")
        x = kwargs["inputs_embeds"]
        if cache is None or x.shape[1] != 1 or cache.get_seq_length() == 0:
            return original(*args, **kwargs)
        if kwargs.get("output_attentions"):
            raise ValueError("Attention outputs are not captured")
        mask = kwargs["attention_mask"]
        pos = kwargs["position_ids"]
        if mask.ndim != 2 or pos.shape != (len(x), 1):
            raise ValueError("Language cache mask/position contract")
        if not isinstance(cache, LanguageGraphCache):
            width = cache.get_seq_length()
            max_prefix = int(os.environ.get("S2S_GRAPH_MAX_PROMPT_TOKENS", "2048"))
            if width > max_prefix:
                raise ValueError("Prompt exceeds audited graph prefix bound")
            capacity = max_prefix + max_new_tokens + 8
            graph = holder.get("graph")
            if graph is not None and (graph.batch_size != len(x) or graph.capacity < capacity):
                raise ValueError("Captured S2S session requires a fixed batch and prefix bound")
            if graph is None:
                graph = Qwen3DecodeGraph(self, len(x), capacity)
                holder["graph"] = graph
            graph.load_prefix(cache, mask[:, :width])
            cache = LanguageGraphCache(graph, width)
        if cache.width + 1 >= cache.graph.capacity:
            raise RuntimeError("Language KV capacity exhausted")
        hidden = cache.graph.step(x, pos)
        cache.width += 1
        return BaseModelOutputWithPast(
            last_hidden_state=hidden,
            past_key_values=cache,
            hidden_states=(hidden,) if kwargs.get("output_hidden_states") else None,
        )

    model.forward = MethodType(forward, model)
    base._s2s_language_graph_installed = True
    base._s2s_language_graph_holder = holder


def install_crq_decode_graph(base, max_new_tokens=512):
    """Keep upstream prefill/sampling/row state; replace only cached CRQ math."""
    if getattr(base, "_s2s_crq_graph_installed", False):
        return
    if not getattr(base, "_s2s_crq_padding_corrected", False):
        raise ValueError("Unpadded KV cache requires corrected CRQ padding")
    model = base.audio_invert_tower.crq_transformer
    original = model.forward
    holder = {}

    def forward(self, *args, **kwargs):
        if getattr(base, "_active_batch_generation_tracker", None) is None:
            return original(*args, **kwargs)
        if torch.is_grad_enabled():
            raise RuntimeError("CUDA Graph decoder is rollout-only; never a gradient replay")
        cache = kwargs.get("past_key_values")
        x = kwargs["inputs_embeds"]
        if cache is None or x.shape[1] != 1:
            return original(*args, **kwargs)
        mask = kwargs.get("attention_mask")
        positions = kwargs.get("position_ids")
        if mask is None or positions is None:
            raise RuntimeError("Missing audited CRQ mask/position contract")
        if not isinstance(cache, CRQGraphCache):
            width = cache.get_seq_length()
            max_prefix = int(os.environ.get("S2S_GRAPH_MAX_PROMPT_TOKENS", "2048")) * 5
            if width > max_prefix:
                raise ValueError("CRQ prompt exceeds audited graph prefix bound")
            capacity = max_prefix + 5 * max_new_tokens + 8
            graph = holder.get("graph")
            if graph is not None and (graph.batch_size != len(x) or graph.capacity < capacity):
                raise ValueError("Captured S2S session requires a fixed batch and prefix bound")
            if graph is None:
                graph = Qwen3DecodeGraph(self, len(x), capacity)
                holder["graph"] = graph
            graph.load_prefix(cache, mask[:, :width])
            cache = CRQGraphCache(graph, width)
        if cache.width + 1 >= cache.graph.capacity:
            raise RuntimeError("CRQ graph KV capacity reached; refuse silent truncation")
        hidden = cache.graph.step(x, positions)
        cache.width += 1
        return BaseModelOutputWithPast(last_hidden_state=hidden, past_key_values=cache)

    model.forward = MethodType(forward, model)
    base._s2s_crq_graph_installed = True
    base._s2s_crq_graph_holder = holder
