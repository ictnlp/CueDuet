import atexit, json, os, shutil, time, uuid
from pathlib import Path
import torch
import requests
from cueduet.runtime.fun_native_weights import write_snapshot


class NativeRolloutClient:
    def __init__(self, url, work_dir, expected_base=None, expected_warmup=None):
        self.url = url.rstrip("/")
        self.root = Path(work_dir).resolve()
        self.token = (self.root / "token").read_text().strip()
        self.session = requests.Session()
        self.session.trust_env = False
        deadline = time.monotonic() + 180
        while True:
            try:
                response = self.session.get(self.url + "/health", timeout=2)
                if response.status_code == 200:
                    health = response.json()
                    break
            except requests.RequestException:
                pass
            if time.monotonic() >= deadline:
                raise TimeoutError("Rollout worker readiness timeout")
            time.sleep(1)
        expected_base = expected_base or os.environ.get("FUN_NATIVE_EXPECTED_BASE")
        expected_warmup = expected_warmup or os.environ.get("FUN_NATIVE_EXPECTED_WARMUP")
        from cueduet.runtime.fun_native_weights import digest

        if expected_base and Path(health["base"]).resolve() != Path(expected_base).resolve():
            raise ValueError("Worker base model differs from training")
        if bool(health.get("warmup")) != bool(expected_warmup):
            raise ValueError("Worker and student disagree on warm-up initialization")
        if expected_warmup and (
            Path(health["warmup"]).resolve() != Path(expected_warmup).resolve()
            or health["warmup_sha256"]
            != digest(Path(expected_warmup) / "adapter_model.safetensors")
        ):
            raise ValueError("Worker static warmup differs from training")
        self.version = -1
        self.signature = None
        self.snapshot = None
        self.directory = self.root / ("client-" + uuid.uuid4().hex)
        self.directory.mkdir(mode=448)
        atexit.register(self.close)

    def sync_snapshot(self, policy):
        trainable = [name for (name, p) in policy.named_parameters() if p.requires_grad]
        if not trainable:
            raise ValueError("No trainable policy")
        from peft import get_peft_model_state_dict

        state = get_peft_model_state_dict(policy)
        if any(
            (
                not ("lora_" in n and ("language_model." in n or "audio_invert_tower." in n))
                for n in trainable
            )
        ):
            raise ValueError("Uncaptured trainable parameter outside two LoRA branches")
        next_version = self.version + 1
        cpu = {}
        for dtype in {v.dtype for v in state.values()}:
            items = [(k, v) for (k, v) in state.items() if v.dtype == dtype]
            flat = torch.cat([v.detach().reshape(-1) for (_, v) in items]).cpu()
            offset = 0
            for k, v in items:
                cpu[k] = flat[offset : offset + v.numel()].view(v.shape)
                offset += v.numel()
        snapshot = self.directory / f"snapshot-{next_version}"
        audit = write_snapshot(cpu, policy.peft_config["default"].to_dict(), snapshot)
        signature = (audit["language_sha256"], audit["speech_sha256"])
        if signature == self.signature:
            shutil.rmtree(snapshot)
            return
        previous = self.snapshot
        self.snapshot = snapshot
        self.version = next_version
        self.signature = signature
        if previous:
            shutil.rmtree(previous)

    def rollout(
        self, policy, inputs, token_kinds, maximum, minimum=0, sample=True, probabilities=False
    ):
        start = time.perf_counter()
        self.sync_snapshot(policy)
        request_id = uuid.uuid4().hex
        fixture = self.directory / (request_id + ".input.pt")
        output = self.directory / (request_id + ".output.pt")
        torch.save(
            dict(
                inputs={k: v.detach().cpu() for (k, v) in inputs.items()},
                token_kinds=token_kinds.cpu(),
                min_new_tokens=minimum,
            ),
            fixture,
        )
        request = dict(
            fixture=str(fixture),
            output=str(output),
            snapshot=str(self.snapshot),
            version=self.version,
            maximum=maximum,
            sample=sample,
            seed=int(torch.randint(0, 2**31 - 1, ()).item()),
            probabilities=probabilities,
        )
        from cueduet.runtime.fun_native_memory import release_idle_cache

        memory = release_idle_cache()
        try:
            response = self.session.post(
                self.url + "/rollout",
                json=request,
                headers={"Authorization": "Bearer " + self.token},
                timeout=1800,
            )
            if response.status_code != 200:
                raise RuntimeError(response.text)
            audit = response.json()
            value = torch.load(output, map_location="cpu", weights_only=True)
            expected = json.loads((self.snapshot / "audit.json").read_text())
            if value["policy_version"] != self.version or value["signature"] != [
                expected["language_sha256"],
                expected["speech_sha256"],
            ]:
                raise RuntimeError("Worker returned a stale/mismatched dual policy")
            audit["client_total_seconds"] = time.perf_counter() - start
            audit["training_idle_cache"] = memory
            if os.environ.get("FUN_NATIVE_AUDIT_LOG"):
                with Path(os.environ["FUN_NATIVE_AUDIT_LOG"]).open("a") as f:
                    f.write(json.dumps(dict(audit, wall_time=time.time())) + "\n")
            return (value, audit)
        finally:
            fixture.unlink(missing_ok=True)
            output.unlink(missing_ok=True)

    def close(self):
        self.session.close()
        shutil.rmtree(self.directory, ignore_errors=True)
