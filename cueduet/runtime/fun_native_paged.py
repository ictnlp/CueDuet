import math
import time
import torch
from transformers.cache_utils import DynamicCache
from transformers.modeling_outputs import CausalLMOutputWithPast
from vllm.forward_context import set_forward_context
from vllm.v1.attention.backends.flash_attn import FlashAttentionMetadata


class PagedCache(DynamicCache):
    def __init__(self, width):
        super().__init__()
        self.width = width

    def get_seq_length(self, layer_idx=0):
        return self.width

    @property
    def is_compileable(self):
        return False

    def get_max_cache_shape(self, layer_idx=0):
        return -1


class NativePagedQwen:
    def __init__(self, worker, batch, capacity, graph=True):
        if worker.vllm_config.parallel_config.tensor_parallel_size != 1:
            raise ValueError("Initial audited backend is TP=1 only")
        self.worker = worker
        self.config = worker.vllm_config
        self.native = worker.model_runner.get_model()
        self.lm = self.native.language_model
        self.batch = batch
        self.capacity = capacity
        self.graph_enabled = graph
        self.graph = None
        self.layers = {
            n: m
            for (n, m) in self.config.compilation_config.static_forward_context.items()
            if "language_model." in n and hasattr(m, "kv_cache")
        }
        if not self.layers:
            raise RuntimeError("No language paged KV layers")
        first = next(iter(self.layers.values()))
        if first.get_attn_backend().get_name() != "FLASH_ATTN":
            raise ValueError("Only the explicitly selected FLASH_ATTN backend is supported")
        kv = first.kv_cache
        if not torch.is_tensor(kv):
            raise TypeError(type(kv))
        self.block_size = self.config.cache_config.block_size
        self.blocks_per_row = math.ceil(capacity / self.block_size)
        required = batch * self.blocks_per_row
        if kv.shape[0] != 2 or kv.shape[1] < required:
            raise ValueError(("Insufficient private KV", tuple(kv.shape), required))
        self.blocks = torch.arange(required, device="cuda", dtype=torch.int32).view(batch, -1)
        self.qstart = torch.arange(batch + 1, device="cuda", dtype=torch.int32)
        self.positions = torch.zeros(batch, device="cuda", dtype=torch.long)
        self.seqlens = torch.ones(batch, device="cuda", dtype=torch.int32)
        self.slots = torch.zeros(batch, device="cuda", dtype=torch.long)
        self.inputs = torch.empty(
            batch, self.lm.config.hidden_size, device="cuda", dtype=torch.bfloat16
        )
        self.row_offsets = (
            torch.arange(batch, device="cuda") * self.blocks_per_row * self.block_size
        )
        self.meta = self.metadata(batch, 1, self.qstart, capacity, self.seqlens, self.slots)
        self.width = 0
        self.prefill_lengths = None
        self.capture_seconds = 0.0

    def activate_lora(self, n):
        request = getattr(self.worker, "fun_lora_request", None)
        if request is not None:
            signature = (self.batch, n, request.lora_int_id)
            if getattr(self.worker, "_native_lora_mapping", None) == signature:
                return
            self.worker.model_runner._set_active_loras(
                (request.lora_int_id,) * self.batch, (request.lora_int_id,) * n, {request}
            )
            self.worker._native_lora_mapping = signature

    def metadata(self, n, maxq, qstart, maxlen, lengths, slots):
        return FlashAttentionMetadata(
            num_actual_tokens=n,
            max_query_len=maxq,
            query_start_loc=qstart,
            max_seq_len=maxlen,
            seq_lens=lengths,
            block_table=self.blocks,
            slot_mapping=slots,
            use_cascade=False,
            common_prefix_len=0,
            cu_prefix_query_lens=None,
            prefix_kv_lens=None,
            suffix_kv_lens=None,
            max_num_splits=1,
            causal=True,
        )

    def execute(self, x, positions, meta):
        with set_forward_context(
            {n: meta for n in self.layers},
            self.config,
            num_tokens=x.shape[0],
            slot_mapping={n: meta.slot_mapping for n in self.layers},
            skip_compiled=True,
        ):
            return self.lm.model(input_ids=None, positions=positions, inputs_embeds=x.clone())

    def decode_compute(self):
        hidden = self.execute(self.inputs, self.positions, self.meta)
        logits = self.lm.compute_logits(hidden)
        return (hidden, logits)

    @torch.inference_mode()
    def prefill(self, x, mask, positions):
        if x.shape[:2] != mask.shape or x.shape[0] != self.batch:
            raise ValueError("Prefill shape mismatch")
        valid = mask.bool()
        lengths = valid.sum(-1).int()
        if int(lengths.min()) < 1 or int(lengths.max()) >= self.capacity:
            raise ValueError("Invalid prefix capacity")
        expected = (mask.long().cumsum(-1) - 1).masked_fill(~valid, 0)
        if not torch.equal(positions[valid], expected[valid]):
            raise ValueError("Noncanonical prefix positions")
        packed = x[valid].contiguous()
        if len(packed) > self.config.scheduler_config.max_num_batched_tokens:
            raise ValueError("Packed prefix exceeds the vLLM LoRA metadata capacity")
        self.activate_lora(len(packed))
        pos = positions[valid].contiguous()
        row = torch.arange(self.batch, device=x.device)[:, None].expand_as(mask)[valid]
        slots = self.row_offsets[row] + pos
        qstart = torch.cat([lengths.new_zeros(1), lengths.cumsum(0).int()])
        metadata = self.metadata(
            len(packed), int(lengths.max()), qstart, int(lengths.max()), lengths, slots
        )
        hidden = self.execute(packed, pos, metadata)
        full = x.new_zeros(x.shape)
        full[valid] = hidden
        last = hidden[qstart[1:].long() - 1]
        self.width = x.shape[1]
        self.prefill_lengths = lengths
        return (full, self.lm.compute_logits(last))

    @torch.inference_mode()
    def decode(self, x, positions):
        if x.shape != (self.batch, 1, self.inputs.shape[-1]) or positions.shape != (self.batch, 1):
            raise ValueError("Fixed batch, one outer token only")
        self.inputs.copy_(x[:, 0])
        self.positions.copy_(positions[:, 0])
        self.seqlens.copy_(self.positions + 1)
        self.slots.copy_(self.row_offsets + self.positions)
        self.activate_lora(self.batch)
        if self.width >= self.capacity:
            raise RuntimeError("KV capacity exceeded")
        if self.graph_enabled and self.graph is None:
            start = time.perf_counter()
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self.decode_compute()
            torch.cuda.current_stream().wait_stream(stream)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                (self.graph_hidden, self.graph_logits) = self.decode_compute()
            self.capture_seconds += time.perf_counter() - start
        if self.graph_enabled:
            self.graph.replay()
            (hidden, logits) = (self.graph_hidden, self.graph_logits)
        else:
            (hidden, logits) = self.decode_compute()
        self.width += 1
        return (hidden[:, None], logits)


class LanguageProxy(torch.nn.Module):
    """HF-compatible interface around real vLLM computation, not HF decoding."""

    def __init__(self, engine):
        super().__init__()
        object.__setattr__(self, "engine", engine)
        self.config = engine.lm.config

    def get_input_embeddings(self):
        embedding = self.engine.lm.model.embed_tokens
        return getattr(embedding, "base_layer", embedding)

    def get_output_embeddings(self):
        return self.engine.lm.lm_head

    def forward(self, inputs_embeds, attention_mask, position_ids, past_key_values=None, **kwargs):
        if torch.is_grad_enabled():
            raise RuntimeError("vLLM is no-grad rollout only")
        if past_key_values is None or past_key_values.get_seq_length() == 0:
            (hidden, logits) = self.engine.prefill(inputs_embeds, attention_mask, position_ids)
            cache = PagedCache(inputs_embeds.shape[1])
        else:
            (hidden, logits) = self.engine.decode(inputs_embeds, position_ids)
            cache = past_key_values
            cache.width += 1
        return CausalLMOutputWithPast(
            logits=logits[:, None], past_key_values=cache, hidden_states=(hidden,)
        )
