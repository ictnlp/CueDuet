import torch
import torch.nn.functional as F
from torch import nn
from cueduet.runtime.mini_audio import MiniCPMOSFTCollator, AUDIO_MARKER
from cueduet.runtime.mini_inputs import _move_minicpmo
from .common import BASE


def positions(mask):
    return (mask.long().cumsum(-1) - 1).clamp_min(0)


class Collator:
    def __init__(self, processor):
        self.p = processor
        self.reader = MiniCPMOSFTCollator(processor)
        self.p.tokenizer.padding_side = "left"
        self.prompt = self.p.tokenizer.apply_chat_template(
            [dict(role="user", content=AUDIO_MARKER)],
            tokenize=False,
            add_generation_prompt=True,
            use_tts_template=True,
            enable_thinking=False,
        )
        assert self.prompt.endswith("<|tts_bos|>")
        self.eos = self.p.tokenizer.convert_tokens_to_ids("<|tts_eos|>")
        self.imend = self.p.tokenizer.convert_tokens_to_ids("<|im_end|>")

    def __call__(self, rows):
        waves = [self.reader._load_audio(r["audio"]) for r in rows]
        data = dict(
            self.p(
                text=[self.prompt] * len(rows),
                images=[[] for _ in rows],
                audios=[[x] for x in waves],
                audio_parts=[[0] for _ in rows],
                stream_input=False,
                max_length=4096,
                return_tensors="pt",
            )
        )
        data.pop("image_sizes", None)
        data["input_ids"] = data["input_ids"].long()
        data["attention_mask"] = data["attention_mask"].bool()
        data["position_ids"] = positions(data["attention_mask"])
        data["vision_hidden_states"] = [[] for _ in rows]
        assert all(
            (
                int(x[-1]) == self.p.tokenizer.convert_tokens_to_ids("<|tts_bos|>")
                for x in data["input_ids"]
            )
        )
        return dict(data=data, rows=rows)


class DualModel(nn.Module):
    def __init__(self, device):
        super().__init__()
        from transformers import AutoConfig, AutoProcessor
        from peft import LoraConfig, get_peft_model
        from cueduet.runtime.mini_compat import (
            patch_whisper_attention_compat,
            patch_dynamic_cache_compat,
            patch_offline_omni_embedding_batch,
            TEXT_LORA_SUFFIXES,
        )

        cfg = AutoConfig.from_pretrained(BASE, trust_remote_code=True)
        cfg.init_vision = False
        cfg.init_audio = True
        cfg.init_tts = True
        cfg.stream_input = False
        from cueduet.compat import minicpm_class

        model_class = minicpm_class(BASE, cfg)
        self.base = model_class.from_pretrained(
            BASE,
            config=cfg,
            trust_remote_code=True,
            dtype=torch.bfloat16,
            attn_implementation="flash_attention_2",
        ).to(device)
        patch_whisper_attention_compat(self.base)
        patch_dynamic_cache_compat()
        patch_offline_omni_embedding_batch(self.base)
        self.processor = AutoProcessor.from_pretrained(BASE, trust_remote_code=True)
        self.tokenizer = self.processor.tokenizer
        self.text_eos = self.tokenizer.convert_tokens_to_ids("<|tts_eos|>")
        self.imend = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
        for p in self.base.parameters():
            p.requires_grad_(False)
        config = dict(
            r=16, lora_alpha=32, lora_dropout=0.0, target_modules=list(TEXT_LORA_SUFFIXES)
        )
        self.base.llm = get_peft_model(self.base.llm, LoraConfig(**config, task_type="CAUSAL_LM"))
        self.base.tts.model = get_peft_model(self.base.tts.model, LoraConfig(**config))
        for p in self.base.tts.projector_semantic.parameters():
            p.requires_grad_(True)
        for m in self.modules():
            if isinstance(m, nn.Dropout):
                m.p = 0.0
        self.checkpointing = (
            __import__("os").environ.get("MINICPM_GRADIENT_CHECKPOINTING", "1") == "1"
        )
        if self.checkpointing:
            self.text_model().gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
            self.base.tts.model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        assert self.base.tts.num_audio_tokens == 6562 and self.base.tts.num_vq == 1
        self.device = device
        self.rollout_version = int(
            __import__("os").environ.get("MINICPM_POLICY_VERSION_OFFSET", "10")
        )
        self.fast_rollout = None
        if __import__("os").environ.get("MINICPM_VLLM_ROLLOUT") == "1":
            from .rollout_client import RolloutClient

            self.fast_rollout = RolloutClient(self)

    def text_model(self):
        return self.base.llm.get_base_model().model

    def train(self, mode=True):
        super().train(mode)
        self.base.apm.eval()
        return self

    def text_params(self):
        return [p for p in self.base.llm.parameters() if p.requires_grad]

    def speech_params(self):
        return [p for p in self.base.tts.parameters() if p.requires_grad]

    @torch.no_grad()
    def encode(self, data):
        data = _move_minicpmo(data, self.device, torch.bfloat16)
        assert all((not v for v in data["vision_hidden_states"]))
        x = self.base.llm.get_input_embeddings()(data["input_ids"])
        x = self.base.get_omni_embedding(
            data,
            input_embeddings=x,
            chunk_length=self.base.config.audio_chunk_length,
            stream_input=False,
        )
        return (x.detach(), data["attention_mask"])

    def replay_text(self, x, mask, responses, return_logits=True):
        lens = [len(r) for r in responses]
        width = max(lens)
        ids = torch.zeros((len(lens), width), dtype=torch.long, device=x.device)
        valid = torch.zeros_like(ids, dtype=torch.bool)
        for i, r in enumerate(responses):
            ids[i, : len(r)] = torch.tensor(r, device=x.device)
            valid[i, : len(r)] = True
        inputs = torch.cat([x, self.base.llm.get_input_embeddings()(ids)], 1)
        attention = torch.cat([mask, valid], 1)
        out = self.text_model()(
            inputs_embeds=inputs,
            attention_mask=attention,
            position_ids=positions(attention),
            use_cache=False,
        ).last_hidden_state
        hidden = out[:, x.shape[1] :]
        logits = (
            self.base.llm.get_output_embeddings()(out[:, x.shape[1] - 1 : x.shape[1] + width - 1])
            if return_logits
            else None
        )
        return (logits, hidden, ids, valid)

    def prefixes(self, hidden, ids, semantic_lengths):
        tts = self.base.tts
        result = []
        for i, n in enumerate(semantic_lengths):
            h = tts.projector_semantic(hidden[i, :n].detach())
            if tts.config.normalize_projected_hidden:
                h = F.normalize(h, p=2, dim=-1)
            text = tts.emb_text(ids[i, :n]) + h
            special = tts.emb_text(
                torch.tensor(
                    [tts.config.text_eos_token_id, tts.audio_bos_token_id], device=ids.device
                )
            )
            result.append(torch.cat([text, special], 0))
        return result

    @staticmethod
    def pad(prefixes):
        width = max((len(p) for p in prefixes))
        x = prefixes[0].new_zeros((len(prefixes), width, prefixes[0].shape[-1]))
        mask = torch.zeros(x.shape[:2], dtype=torch.bool, device=x.device)
        for i, p in enumerate(prefixes):
            x[i, -len(p) :] = p
            mask[i, -len(p) :] = True
        return (x, mask)

    def replay_speech(self, prefixes, codes):
        (x, mask) = self.pad(prefixes)
        width = x.shape[1]
        n = max(map(len, codes))
        ids = torch.zeros((len(codes), n), dtype=torch.long, device=x.device)
        valid = torch.zeros_like(ids, dtype=torch.bool)
        for i, r in enumerate(codes):
            ids[i, : len(r)] = torch.tensor(r, device=x.device)
            valid[i, : len(r)] = True
        inp = torch.cat([x, self.base.tts.emb_code[0](ids[:, :-1])], 1)
        mask = torch.cat([mask, valid[:, :-1]], 1)
        h = self.base.tts.model(
            inputs_embeds=inp, attention_mask=mask, position_ids=positions(mask), use_cache=False
        ).last_hidden_state
        return (self.base.tts.head_code[0](h[:, width - 1 :]), ids, valid)

    @torch.no_grad()
    def rollout_text(self, x, mask, max_tokens=512):
        if self.fast_rollout is None:
            raise RuntimeError(
                "Accelerated rollout is required; start the configured vLLM services"
            )
        return self.fast_rollout.generate(
            "text", [x[i, mask[i]] for i in range(len(x))], max_tokens
        )

    @torch.no_grad()
    def rollout_speech(self, prefixes, max_tokens=2048):
        if self.fast_rollout is None:
            raise RuntimeError(
                "Accelerated rollout is required; start the configured vLLM services"
            )
        return self.fast_rollout.generate("speech", prefixes, max_tokens)

    def forward(self, batch, stage, teachers=None):
        from .objective import compute

        return compute(self, batch, stage, teachers)
