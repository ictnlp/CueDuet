import json
from pathlib import Path
import time
import torch
from cueduet.runtime.fun_native_paged import NativePagedQwen


class FunWorker:
    def select_batch(self, batch):
        if not 1 <= batch <= 12:
            raise ValueError("Audited batch range is 1..12")
        from cueduet.runtime.fun_native_paged import LanguageProxy

        if batch not in self.fun_engines:
            self.fun_engines[batch] = NativePagedQwen(self, batch, 4096, True)
        self.fun_native = self.fun_engines[batch]
        self.fun_hybrid.language_model = LanguageProxy(self.fun_native)

    @torch.inference_mode()
    def rollout_file(
        self, fixture, output, version, maximum=512, sample=True, seed=42, probabilities=False
    ):
        from cueduet.runtime.fun_native_tape import record_native_tape, cpu_tape
        from cueduet.runtime.fun_token_boundary import observe_generation

        if not getattr(self, "fun_policy_ready", False) or version != self.fun_policy_version:
            raise RuntimeError("Rollout requested with unsynchronized/stale policy")
        data = torch.load(fixture, map_location="cpu", weights_only=True)
        inputs = {k: v.cuda() for (k, v) in data["inputs"].items()}
        model = self.fun_hybrid
        if int(data.get("min_new_tokens", 0)) != 0:
            raise ValueError("Only the training min_new_tokens=0 contract is audited")
        self.select_batch(inputs["input_ids"].shape[0])
        if (
            maximum > self.fun_maximum
            or inputs["input_ids"].shape[1] + maximum > self.fun_native.capacity
        ):
            raise ValueError("Request exceeds audited capacity")
        model.sp_gen_kwargs.update(
            text_greedy=False, only_crq_sampling=True, disable_speech=False, force_text_abos=True
        )
        kinds = data["token_kinds"].cuda()
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.cuda.synchronize()
        start = time.perf_counter()
        with record_native_tape(model, probabilities) as tape:
            with observe_generation(model, kinds, 6562, 151671) as counts:
                (text, speech) = model.generate(
                    **inputs,
                    max_new_tokens=maximum,
                    do_sample=sample,
                    temperature=1.0,
                    top_p=1.0,
                    top_k=0,
                    repetition_penalty=1.0,
                    eos_token_id=151645,
                    pad_token_id=151643,
                )
            tape["overwrite_counts"] = counts
        if len(tape["speech_decisions"]) != 5 * len(tape["lm_inputs"]):
            raise RuntimeError("Incomplete raw speech trajectory")
        torch.cuda.synchronize()
        generated = time.perf_counter() - start
        value = dict(
            policy_version=version,
            signature=list(self.fun_policy_signature),
            seed=seed,
            text=text.cpu(),
            speech=speech.cpu(),
            tape=cpu_tape(tape),
            state={k: v.cpu() for (k, v) in vars(model._batch_safe_generation_state).items()},
            generation_seconds=generated,
        )
        torch.save(value, output)
        steps = len(tape["lm_inputs"])
        del tape, inputs, kinds, text, speech, value
        from cueduet.runtime.fun_native_memory import release_idle_cache

        memory = release_idle_cache()
        return dict(
            policy_version=version,
            steps=steps,
            generation_seconds=generated,
            memory=memory,
            total_seconds=time.perf_counter() - start,
            output=output,
        )

    @torch.inference_mode()
    def sync_fun_policy(self, snapshot, version):
        from cueduet.runtime.fun_native_weights import digest, update_speech
        from vllm.lora.request import LoRARequest

        root = Path(snapshot)
        audit = json.loads((root / "audit.json").read_text())
        signature = (audit["language_sha256"], audit["speech_sha256"])
        if (
            digest(root / "language/adapter_model.safetensors") != signature[0]
            or digest(root / "speech.safetensors") != signature[1]
        ):
            raise ValueError("Dual adapter hash mismatch")
        if not hasattr(self, "fun_hybrid"):
            raise RuntimeError("Initialize hybrid before synchronization")
        previous = getattr(self, "fun_policy_version", -1)
        if version < previous:
            raise ValueError("Stale policy version")
        if version == previous:
            if signature != self.fun_policy_signature:
                raise ValueError("Policy changed without version increment")
            return dict(version=version, reused=True)
        torch.cuda.synchronize()
        start = time.perf_counter()
        self.fun_policy_ready = False
        old = getattr(self, "fun_lora_request", None)
        if old is not None:
            self.model_runner.remove_lora(old.lora_int_id)
        request = LoRARequest(f"fun-policy-{version}", version + 1, str(root / "language"))
        if not self.model_runner.add_lora(request):
            raise RuntimeError("Native language adapter load failed")
        first = not hasattr(self.fun_hybrid.audio_invert_tower, "_native_lora_names")
        count = update_speech(
            self.fun_hybrid.audio_invert_tower,
            root / "speech.safetensors",
            audit["r"],
            audit["alpha"],
        )
        if first:
            self.fun_hybrid.audio_invert_tower._native_crq_holders.clear()
            for engine in self.fun_engines.values():
                engine.graph = None
        self.fun_lora_request = request
        self.fun_policy_version = version
        self.fun_policy_signature = signature
        self.fun_policy_ready = True
        torch.cuda.synchronize()
        return dict(
            version=version,
            language_sha256=signature[0],
            speech_sha256=signature[1],
            speech_modules=count,
            seconds=time.perf_counter() - start,
        )

    @torch.inference_mode()
    def init_fun(self, fixture, maximum):
        from cueduet.runtime.fun_native_hybrid import load_hybrid

        data = torch.load(fixture, map_location="cpu", weights_only=True)
        if hasattr(self, "fun_hybrid"):
            raise RuntimeError("Already initialized")
        # Paged decoding uses only native.language_model. The hybrid below owns
        # the active acoustic encoders; don't keep two copies on a 40GB GPU.
        native = self.model_runner.get_model()

        def unused_audio(*args, **kwargs):
            raise RuntimeError("Duplicate native encoder must never execute")

        for name in ("continuous_audio_tower", "audio_tower"):
            module = getattr(native, name)
            module.to("cpu")
            module.register_forward_pre_hook(unused_audio)
        torch.cuda.empty_cache()
        (self.fun_hybrid, self.fun_native) = load_hybrid(
            self, self.vllm_config.model_config.model, data["inputs"]["input_ids"].shape[0], maximum
        )
        self.fun_maximum = maximum
        self.fun_engines = {self.fun_native.batch: self.fun_native}
        return dict(ready=True)

    @torch.inference_mode()
    def eval_file(self, fixture, output, maximum, seed):
        assert self.fun_policy_ready and self.fun_policy_version == 0
        inputs = {
            k: v.cuda()
            for (k, v) in torch.load(fixture, map_location="cpu", weights_only=True, mmap=True)[
                "inputs"
            ].items()
        }
        self.select_batch(inputs["input_ids"].shape[0])
        assert (
            maximum <= self.fun_maximum
            and inputs["input_ids"].shape[1] + maximum <= self.fun_native.capacity
        )
        model = self.fun_hybrid
        model.sp_gen_kwargs.update(
            text_greedy=True, only_crq_sampling=True, disable_speech=False, force_text_abos=True
        )
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.cuda.synchronize()
        start = time.perf_counter()
        (text, speech) = model.generate(
            **inputs,
            max_new_tokens=maximum,
            do_sample=True,
            temperature=1.0,
            top_p=1.0,
            top_k=0,
            repetition_penalty=1.0,
            eos_token_id=151645,
            pad_token_id=151643,
        )
        torch.cuda.synchronize()
        value = dict(
            text=text.cpu(),
            speech=speech.cpu(),
            seconds=time.perf_counter() - start,
            policy_version=self.fun_policy_version,
            signature=list(self.fun_policy_signature),
        )
        torch.save(value, output)
        return dict(seconds=value["seconds"])
