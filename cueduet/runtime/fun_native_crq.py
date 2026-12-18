import math, os
from types import MethodType
import torch
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb
from vllm.vllm_flash_attn import flash_attn_varlen_func


class FusedCRQ:
    def __init__(self, decoder, batch, capacity, sample):
        self.decoder = decoder
        self.model = decoder.crq_transformer
        self.batch = batch
        self.capacity = math.ceil(capacity / 256) * 256
        self.sample = sample
        self.fa_version = 3 if torch.cuda.get_device_capability()[0] >= 9 else 2
        self.group = decoder.group_size
        if self.group != 5:
            raise ValueError("Audited Fun group size must be five")
        p = next(decoder.parameters())
        c = self.model.config
        self.x = p.new_empty((batch, 1, decoder.hidden_size))
        self.audio = p.new_empty((batch, decoder.hidden_size))
        self.lengths = torch.zeros(batch, device=p.device, dtype=torch.int32)
        self.rows = torch.arange(batch, device=p.device, dtype=torch.long)
        self.cu_q = torch.arange(batch + 1, device=p.device, dtype=torch.int32)
        self.cu_k = self.cu_q * self.capacity
        self.block_table = torch.arange(
            batch * (self.capacity // 16), device=p.device, dtype=torch.int32
        ).view(batch, -1)
        shape = (batch, self.capacity, c.num_key_value_heads, c.head_dim)
        self.keys = [p.new_empty(shape) for _ in self.model.layers]
        self.values = [p.new_empty(shape) for _ in self.model.layers]
        self.graph = None
        self.ready = False
        self.packed = None
        if os.environ.get("FUN_NATIVE_PACKED_CRQ", "0") == "1":
            from cueduet.runtime.fun_native_packed import install

            self.packed = install(decoder)

    def load(self, cache, mask, audio):
        valid = mask.bool()
        order = (~valid).long().argsort(dim=1, stable=True)
        width = mask.shape[1]
        if width >= self.capacity:
            raise RuntimeError("CRQ prefix capacity exceeded")
        for i, layer in enumerate(cache.layers):
            (k, v) = (layer.keys.transpose(1, 2), layer.values.transpose(1, 2))
            ix = order[:, :, None, None].expand(-1, -1, k.shape[2], k.shape[3])
            self.keys[i][:, :width].copy_(k.gather(1, ix))
            self.values[i][:, :width].copy_(v.gather(1, ix))
        self.lengths.copy_(valid.sum(-1))
        self.audio.copy_(audio)
        self.ready = True
        self.used_width = width

    def hidden(self, x, positions):
        hidden = x[:, None]
        (cos, sin) = self.model.rotary_emb(hidden, positions[:, None])
        for i, layer in enumerate(self.model.layers):
            residual = hidden
            y = layer.input_layernorm(hidden)
            a = layer.self_attn
            shape = (self.batch, 1, -1, a.head_dim)
            (q, k, v) = (
                self.packed[i][0](y)
                if self.packed is not None
                else (a.q_proj(y), a.k_proj(y), a.v_proj(y))
            )
            q = a.q_norm(q.view(shape)).transpose(1, 2)
            k = a.k_norm(k.view(shape)).transpose(1, 2)
            v = v.view(shape)
            (q, k) = apply_rotary_pos_emb(q, k, cos, sin)
            indices = self.rows * self.capacity + positions
            self.keys[i].flatten(0, 1).index_copy_(0, indices, k[:, :, 0])
            self.values[i].flatten(0, 1).index_copy_(0, indices, v[:, 0])
            kcache = self.keys[i].reshape(-1, 16, self.keys[i].shape[2], self.keys[i].shape[3])
            vcache = self.values[i].reshape_as(kcache)
            attended = flash_attn_varlen_func(
                q[:, :, 0],
                kcache,
                vcache,
                max_seqlen_q=1,
                cu_seqlens_q=self.cu_q,
                max_seqlen_k=self.capacity,
                block_table=self.block_table,
                seqused_k=(positions + 1).int(),
                softmax_scale=a.scaling,
                causal=True,
                num_splits=1,
                fa_version=self.fa_version,
            )
            hidden = residual + a.o_proj(attended.reshape(self.batch, 1, -1))
            y = layer.post_attention_layernorm(hidden)
            if self.packed is None:
                hidden = hidden + layer.mlp(y)
            else:
                (gate, up) = self.packed[i][1](y)
                hidden = hidden + layer.mlp.down_proj(layer.mlp.act_fn(gate) * up)
        return self.model.norm(hidden)[:, 0]

    def compute(self):
        d = self.decoder
        conditions = d.pre_matching(self.x).reshape(self.batch, self.group, -1)
        audio = self.audio
        tokens = []
        logits = []
        for j in range(self.group):
            x = d.input_matching(conditions[:, j] + audio)
            h = self.hidden(x, self.lengths.long() + j)
            score = d.lm_head(d.output_matching(h)).float()
            token = (
                torch.multinomial(score.softmax(-1), 1)[:, 0] if self.sample else score.argmax(-1)
            )
            tokens.append(token)
            logits.append(score)
            audio = d.get_embeddings(token)
        return (torch.stack(tokens, 1), torch.stack(logits, 1), audio)

    @torch.inference_mode()
    def step(self, x):
        if not self.ready:
            raise RuntimeError("CRQ cache not initialized")
        if self.used_width + self.group > self.capacity:
            raise RuntimeError("CRQ decode capacity exceeded")
        self.x.copy_(x)
        if self.graph is None:
            rng = torch.cuda.get_rng_state()
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self.compute()
            torch.cuda.current_stream().wait_stream(stream)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                (self.out_tokens, self.out_logits, self.out_audio) = self.compute()
            torch.cuda.set_rng_state(rng)
        self.graph.replay()
        self.audio.copy_(self.out_audio)
        self.lengths.add_(self.group)
        self.used_width += self.group
        return (self.out_tokens, self.out_logits)


def install_fused_crq(base, max_tokens):
    d = base.audio_invert_tower
    original = d.crq_generate_forward
    holder = {}

    def forward(self, inputs_embeds=None, attention_mask=None, **kw):
        prefix = self.crq_past_key_values is None
        if prefix:
            out = original(inputs_embeds=inputs_embeds, attention_mask=attention_mask, **kw)
            self._native_raw_crq_tokens = self.crq_generate_tokens
            key = (inputs_embeds.shape[0], bool(self.crq_do_sample))
            engine = holder.get(key)
            required = 5 * (inputs_embeds.shape[1] + max_tokens + 8)
            if engine is None or engine.capacity < required:
                previous_capacity = engine.capacity if engine is not None else 0
                del engine
                from cueduet.runtime.fun_native_memory import discard_crq_engine

                discard_crq_engine(self, holder, key)
                torch.cuda.empty_cache()
                engine = FusedCRQ(self, key[0], required, key[1])
                holder[key] = engine
                print(
                    {
                        "event": "crq_capacity",
                        "batch": key[0],
                        "previous": previous_capacity,
                        "capacity": engine.capacity,
                        "allocated_gib": torch.cuda.memory_allocated() / 1024**3,
                    },
                    flush=True,
                )
            live = base._s2s_live_text_mask.repeat_interleave(5, dim=1)
            engine.load(self.crq_past_key_values, live, self.crq_audio_embeds)
            self._native_engine = engine
            return out
        if len(self.crq_logits_processor):
            raise ValueError(
                "Fused CRQ requires the unchanged OPD temp=1/top-p=1/top-k=0/repetition=1 contract"
            )
        engine = self._native_engine
        (tokens, logits) = engine.step(inputs_embeds)
        self.crq_generate_tokens = tokens
        self._native_raw_crq_tokens = tokens
        self.crq_audio_embeds = engine.audio
        from transformers.modeling_outputs import CausalLMOutput

        return CausalLMOutput(logits=logits)

    d.crq_generate_forward = MethodType(forward, d)
    d._native_crq_holders = holder
