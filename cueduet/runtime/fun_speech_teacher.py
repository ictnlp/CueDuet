import hashlib
from pathlib import Path
import threading
import time
import torch
from transformers import AutoModelForCausalLM
from cueduet.runtime.cosy_tokenizer import official_text_tokenizer
from cueduet.runtime.speech_protocol_base import DEFAULT_PREFIX
from cueduet.runtime.speech_protocol import CONTRACT, pack, validate_request

MODEL = None


class Scorer:
    def __init__(self, *, max_speech_tokens=4096):
        assert 1 <= max_speech_tokens <= 8192
        self.max_speech_tokens = max_speech_tokens
        self.lock = threading.Lock()
        state = torch.load(MODEL / "llm.pt", map_location="cpu", weights_only=True)
        self.te = state["llm.model.model.embed_tokens.weight"].to("cuda", torch.bfloat16)
        self.se = state["speech_embedding.weight"].to("cuda", torch.bfloat16)
        del state
        self.tokenizer = official_text_tokenizer(MODEL / "CosyVoice-BlankEN")
        self.model = (
            AutoModelForCausalLM.from_pretrained(
                MODEL / "vllm-opd", dtype=torch.bfloat16, attn_implementation="flash_attention_2"
            )
            .to("cuda")
            .eval()
            .requires_grad_(False)
        )
        self.canonical = torch.tensor([*range(6561), 6562], device="cuda")
        fun = Path(__import__("os").environ["CUEDUET_STUDENT_CODEC"])
        sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
        self.codec_sha = sha(MODEL / "speech_tokenizer_v3.onnx")
        assert self.codec_sha == sha(fun), "Teacher/student speech tokenizer mismatch"

    def health(self):
        return dict(
            ready=True,
            distribution=CONTRACT,
            no_topk=True,
            backend="HF BF16 flash_attention_2",
            max_speech_tokens=self.max_speech_tokens,
            max_context_tokens=8192,
            speech_content_vocab_size=6561,
            speech_eos_token_id=6562,
            default_prefix=DEFAULT_PREFIX,
            model_dir=str(MODEL),
            native_text_tokenizer=self.tokenizer._cosyvoice3_contract,
            speech_tokenizer_sha256=self.codec_sha,
            fun_speech_tokenizer_sha256=self.codec_sha,
        )

    @torch.inference_mode()
    def score_rows(self, r, micro=1):
        validate_request(r, max_speech_tokens=self.max_speech_tokens)
        prepared = []
        for text, codes, style in zip(
            r["response_texts"], r["speech_token_ids"], r["style_instructions"], strict=True
        ):
            prefix = (
                r["style_prompt_template"].format(instruction=style)
                if r["use_style_instruction"]
                else DEFAULT_PREFIX
            )
            tokens = self.tokenizer.encode(prefix + text, add_special_tokens=False)
            p = torch.cat([self.se[6561:6562], self.te[tokens], self.se[6563:6564]])
            x = torch.cat([p, self.se[codes[:-1]]])
            if len(x) > 8192:
                raise ValueError("Teacher context exceeded")
            prepared.append((x, len(p), len(codes)))
        rows = []
        masses = []
        for start in range(0, len(prepared), micro):
            batch = prepared[start : start + micro]
            width = max((len(x) for (x, _, _) in batch))
            emb = self.te.new_zeros((len(batch), width, self.te.shape[-1]))
            mask = torch.zeros((len(batch), width), dtype=torch.long, device="cuda")
            for i, (x, _, _) in enumerate(batch):
                emb[i, : len(x)] = x
                mask[i, : len(x)] = 1
            logits = self.model(inputs_embeds=emb, attention_mask=mask, use_cache=False).logits
            for i, (_, prefix, n) in enumerate(batch):
                raw = logits[i, prefix - 1 : prefix - 1 + n].float()
                selected = raw.index_select(-1, self.canonical)
                masses.append((selected.logsumexp(-1) - raw.logsumexp(-1)).exp().cpu())
                rows.append(selected.log_softmax(-1).cpu().numpy())
        return (
            rows,
            dict(
                shared_mass_mean=float(torch.cat(masses).mean()),
                shared_mass_min=float(torch.cat(masses).min()),
            ),
        )

    def binary(self, r):
        with self.lock:
            before = time.perf_counter()
            (rows, meta) = self.score_rows(r)
            return pack(rows, r, score_seconds=time.perf_counter() - before, **meta)
