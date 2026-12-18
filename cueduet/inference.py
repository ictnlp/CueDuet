"""Backbone adapters; generation parameters are explicit at call sites."""

import json
import os
from pathlib import Path
import tempfile
import torch
from cueduet.prompts import FUN_S2S, FUN_S2T
from cueduet.speech_tokens import canonical_speech


class MiniInference:
    def close(self):
        if self.model.fast_rollout:
            self.model.fast_rollout.close()

    def __init__(self, cfg, checkpoint, mode):
        os.environ["MINICPM_VLLM_ROLLOUT"] = "1"
        os.environ["MINICPM_GRADIENT_CHECKPOINTING"] = "0"
        from .minicpm.model import DualModel, Collator
        from safetensors.torch import load_file

        self.model = DualModel(torch.device("cuda", 0))
        expected = {n for (n, p) in self.model.named_parameters() if p.requires_grad}
        weights = load_file(str(Path(checkpoint) / "trainable.safetensors"))
        if set(weights) != expected or not all((torch.isfinite(v).all() for v in weights.values())):
            raise ValueError("MiniCPM checkpoint mismatch")
        self.model.load_state_dict(weights, strict=False)
        self.model.eval()
        self.model.text_temperature = 0.0
        (self.collate, self.mode) = (Collator(self.model.processor), mode)

    @torch.inference_mode()
    def generate(self, rows):
        m = self.model
        (x, mask) = m.encode(self.collate(rows)["data"])
        response = m.rollout_text(x, mask, 512)
        lengths = [len(r) - int(r[-1] == m.text_eos) for r in response]
        codes = [None] * len(rows)
        if self.mode == "s2s":
            if not all(lengths):
                raise RuntimeError("Empty semantic response")
            (_, hidden, ids, _) = m.replay_text(x, mask, response, return_logits=False)
            codes = m.rollout_speech(m.prefixes(hidden, ids, lengths), 2048)
        return [
            {
                "response_text": m.tokenizer.decode(r[:n], skip_special_tokens=True),
                "text_tokens": r,
                "speech_tokens": c,
                "text_eos": r[-1] == m.text_eos,
                "speech_eos": c[-1] == 6561 if c else None,
                "reached_max_tokens": len(r) == 512 or bool(c and len(c) == 2048),
            }
            for (r, n, c) in zip(response, lengths, codes)
        ]


class FunTextInference:
    def close(self):
        self.engine.llm_engine.engine_core.shutdown(timeout=10.0)

    def __init__(self, cfg, checkpoint, mode):
        from vllm import LLM, SamplingParams
        from transformers import AutoProcessor
        from .config import file_hash
        from .compat import fun_compat

        fun_compat()

        model = cfg.get("s2t_export")
        if not model:
            raise ValueError("Fun S2T requires s2t_export; create it with export.py")
        meta = json.loads((Path(model) / "cueduet_export.json").read_text())
        expected = file_hash(Path(checkpoint) / "adapter_model.safetensors")
        if meta["checkpoint_sha256"] != expected:
            raise ValueError("S2T export belongs to another checkpoint")
        warmup = (
            file_hash(Path(cfg["warmup"]) / "adapter_model.safetensors")
            if cfg.get("warmup")
            else None
        )
        if meta.get("warmup_sha256") != warmup:
            raise ValueError("S2T export has a different warmup")
        proc = AutoProcessor.from_pretrained(model, trust_remote_code=True)
        self.prompt = proc.apply_chat_template(
            [
                {"role": "system", "content": FUN_S2T},
                {"role": "user", "content": "<|audio_bos|><|AUDIO|><|audio_eos|>"},
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        self.engine = LLM(
            model=model,
            dtype="bfloat16",
            tensor_parallel_size=1,
            gpu_memory_utilization=0.88,
            max_model_len=4096,
            max_num_seqs=64,
            max_num_batched_tokens=8192,
            enable_prefix_caching=False,
            seed=42,
            limit_mm_per_prompt={"audio": {"count": 1, "length": 16000 * 30}},
        )
        self.params = SamplingParams(
            temperature=0.0,
            top_p=1.0,
            top_k=-1,
            max_tokens=2048,
            repetition_penalty=1.0,
            stop_token_ids=[151645, 151643],
            seed=42,
        )

    def generate(self, rows):
        import librosa

        requests = []
        for r in rows:
            (wave, _) = librosa.load(r["audio"], sr=16000, mono=True)
            if len(wave) > 16000 * 30:
                raise ValueError("Audio exceeds configured capacity; refusing silent truncation")
            requests.append({"prompt": self.prompt, "multi_modal_data": {"audio": (wave, 16000)}})
        out = self.engine.generate(requests, self.params, use_tqdm=False)
        return [
            {
                "response_text": r.outputs[0].text,
                "text_tokens": list(r.outputs[0].token_ids),
                "speech_tokens": None,
                "reached_max_tokens": r.outputs[0].finish_reason == "length",
            }
            for r in out
        ]


class FunSpeechInference:
    def close(self):
        self.engine.llm_engine.engine_core.shutdown(timeout=10.0)
        self.temp.cleanup()

    def __init__(self, cfg, checkpoint, mode):
        from cueduet.runtime.fun_native_service import create_engine
        from cueduet.runtime.fun_native_weights import write_snapshot
        from safetensors.torch import load_file
        from transformers import AutoProcessor
        from cueduet.runtime.fun_audio import FunAudioBatchBuilder
        from .compat import fun_compat

        fun_compat()

        self.temp = tempfile.TemporaryDirectory(prefix="cueduet-infer-")
        self.root = Path(self.temp.name)
        state = load_file(str(Path(checkpoint) / "adapter_model.safetensors"))
        config = json.loads((Path(checkpoint) / "adapter_config.json").read_text())
        write_snapshot(state, config, self.root / "snapshot")
        self.engine = create_engine(cfg["base_model"], cfg.get("warmup"))
        self.processor = AutoProcessor.from_pretrained(cfg["base_model"], trust_remote_code=True)
        self.builder = FunAudioBatchBuilder(self.processor, system_prompt=FUN_S2S)
        self.initialized = False

    def generate(self, rows):
        proc = self.processor
        prompt = proc.apply_chat_template(
            [
                {"role": "system", "content": FUN_S2S},
                {"role": "user", "content": "<|audio_bos|><|AUDIO|><|audio_eos|>"},
            ],
            add_generation_prompt=True,
            tokenize=False,
        )
        inputs = proc(
            text=[prompt] * len(rows),
            audio=[self.builder.load_audio(r["audio"]) for r in rows],
            return_tensors="pt",
            padding=True,
            padding_side="left",
            return_token_type_ids=False,
        )
        inputs = {k: v for (k, v) in inputs.items() if torch.is_tensor(v)}
        (fixture, output) = (self.root / "input.pt", self.root / "output.pt")
        torch.save({"inputs": inputs}, fixture)
        if not self.initialized:
            self.engine.collective_rpc("init_fun", args=(str(fixture), 2048))
            self.engine.collective_rpc("sync_fun_policy", args=(str(self.root / "snapshot"), 0))
            self.initialized = True
        self.engine.collective_rpc(
            "eval_file", args=(str(fixture), str(output), 2048, 42 + rows[0]["source_index"])
        )
        value = torch.load(output, weights_only=True, map_location="cpu")
        width = inputs["input_ids"].shape[1]
        result = []
        for i in range(len(rows)):
            text = value["text"][i, width:].tolist()
            if 151645 in text:
                text = text[: text.index(151645) + 1]
            speech = canonical_speech(value["speech"][i].tolist(), "fun")
            semantic = [
                t for t in text if 0 <= t < 151669 and t not in proc.tokenizer.all_special_ids
            ]
            result.append(
                {
                    "response_text": proc.tokenizer.decode(semantic, skip_special_tokens=True),
                    "text_tokens": text,
                    "speech_tokens": speech,
                    "text_eos": 151645 in text,
                    "speech_eos": 6562 in speech,
                    "reached_max_tokens": len(text) >= 2048,
                }
            )
        fixture.unlink()
        output.unlink()
        return result
