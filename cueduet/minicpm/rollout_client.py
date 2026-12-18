import json, shutil, time
from pathlib import Path
from tempfile import TemporaryDirectory
import requests
import torch
from peft import get_peft_model_state_dict
from safetensors.torch import save_file
from .common import os, OUT, EXPORTS, URLS, sha, dump


class RolloutClient:
    def __init__(self, model):
        self.model = model
        self.rank = int(os.environ.get("RANK", "0"))
        self.counter = 0
        self.seed = int(os.environ.get("MINICPM_TRAIN_SEED", "42"))
        rpc = OUT / "rpc"
        rpc.mkdir(parents=True, exist_ok=True)
        self._work = TemporaryDirectory(prefix=f"rank{self.rank}-", dir=rpc.resolve())
        self.root = Path(self._work.name)
        self.saved = {}
        self.session = requests.Session()
        self.session.trust_env = False
        self.last = {}

    def close(self):
        self.session.close()
        self._work.cleanup()

    def adapter(self, kind, version):
        if kind in self.saved and self.saved[kind][0] == version:
            return self.saved[kind][1:]
        source = self.model.base.tts.model if kind == "speech" else self.model.base.llm
        weights = get_peft_model_state_dict(source)
        if kind == "speech":
            weights = {
                k.replace("base_model.model.", "base_model.model.model.", 1): v
                for (k, v) in weights.items()
            }
        folder = self.root / f"{kind}-version{version}"
        folder.mkdir(exist_ok=False)
        save_file(
            {k: v.detach().cpu().contiguous() for (k, v) in weights.items()},
            str(folder / "adapter_model.safetensors"),
        )
        cfg = source.peft_config["default"].to_dict()
        cfg["base_model_name_or_path"] = str(EXPORTS[kind])
        cfg["task_type"] = "CAUSAL_LM"
        cfg["inference_mode"] = True
        (folder / "adapter_config.json").write_text(
            json.dumps(cfg, default=lambda x: sorted(x) if isinstance(x, set) else str(x))
        )
        digest = sha(folder / "adapter_model.safetensors")
        self.saved[kind] = (version, str(folder), digest)
        return (str(folder), digest)

    def generate(self, kind, prefixes, max_tokens, probe=False):
        version = self.model.rollout_version
        (folder, digest) = self.adapter(kind, version)
        self.counter += 1
        path = self.root / f"{kind}-prefix-{self.counter}.safetensors"
        save_file(
            {
                str(i): p.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
                for (i, p) in enumerate(prefixes)
            },
            str(path),
        )
        payload = dict(
            version=version,
            adapter_path=folder,
            adapter_sha256=digest,
            prefixes=str(path),
            max_tokens=max_tokens,
            seed=self.seed + self.rank * 100000 + version * 1000 + self.counter * 32,
            eos=self.model.text_eos,
            probe=probe,
            temperature=getattr(self.model, "text_temperature", 1.0),
            group_size=int(os.environ.get("WORLD_SIZE", "1"))
            if getattr(self.model, "bulk_collective", False)
            else 1,
            rank=self.rank,
        )
        if self.counter == 1 and "MINICPM_TRAIN_SEED" in os.environ:
            dump(
                OUT / f"rollout_seed_rank{self.rank}.json",
                dict(
                    base_seed=self.seed,
                    request_seed=payload["seed"],
                    rank=self.rank,
                    version=version,
                    counter=self.counter,
                    per_sequence_seed="request_seed + index",
                ),
            )
        start = time.time()
        try:
            r = self.session.post(URLS[kind] + "/generate", json=payload, timeout=(10, 900))
            r.raise_for_status()
            out = r.json()
            assert out["version"] == version and out["adapter_sha256"] == digest
            assert len(out["results"]) == len(prefixes)
            self.last[kind] = dict(
                seconds=time.time() - start,
                sync_seconds=out["sync_seconds"],
                generate_seconds=out["generate_seconds"],
                merged_batch=out.get("merged_batch", len(prefixes)),
                rendezvous_seconds=out.get("rendezvous_seconds", 0.0),
            )
            for old in self.root.glob(f"{kind}-version*"):
                if int(old.name.split("version")[-1]) < version - 1:
                    shutil.rmtree(old)
            return out if probe else [r["tokens"] for r in out["results"]]
        finally:
            path.unlink(missing_ok=True)
