"""Loopback teacher RPC with per-request files and no persistent tensor cache."""

import threading
import uuid
from pathlib import Path
import requests
from safetensors.torch import load_file


class TeacherClient:
    def __init__(self, cfg):
        self.urls = {k: cfg[f"{k}_teacher_url"].rstrip("/") for k in ("text", "speech")}
        self.root = Path(cfg["output"]).resolve() / "teacher_rpc"
        self.root.mkdir(exist_ok=True)
        self.local = threading.local()

    def score(self, kind, payload):
        if not hasattr(self.local, "session"):
            self.local.session = requests.Session()
            self.local.session.trust_env = False
        path = self.root / (uuid.uuid4().hex + ".safetensors")
        try:
            response = self.local.session.post(
                self.urls[kind] + "/score",
                json=dict(payload, output_path=str(path)),
                timeout=(10, 900),
            )
            response.raise_for_status()
            meta = response.json()
            if meta["path"] != str(path):
                raise RuntimeError("Teacher returned an unexpected file")
            bank = load_file(path)
            if kind == "speech":
                return [bank[str(i)] for i in range(meta["count"])]
            return [
                {
                    key: bank[f"{i}.{key}"]
                    for key in ("token_ids", "logprobs", "full_jsd", "topk_mass")
                }
                for i in range(meta["count"])
            ]
        finally:
            path.unlink(missing_ok=True)
