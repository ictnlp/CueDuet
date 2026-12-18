import os
import torch
from torch import nn
from transformers import AutoTokenizer
from cueduet.config import required_path
from cueduet.teacher_client import TeacherClient
from .model import DualModel, Collator
from .bulk import BulkPreparer


class Backend(nn.Module):
    def __init__(self, cfg, device):
        super().__init__()
        self.cfg = cfg
        self.online = cfg["method"] in ("opd", "cueduet")
        os.environ["MINICPM_VLLM_ROLLOUT"] = "1" if self.online else "0"
        self.core = DualModel(device)
        self.collate = Collator(self.core.processor)
        self.teachers = None
        self.bulk = None
        if self.online:
            self.teachers = {
                "tokenizer": AutoTokenizer.from_pretrained(required_path(cfg, "text_teacher")),
                "client": TeacherClient(cfg),
            }
            self.bulk = BulkPreparer(self.core, self.teachers)
        self.device = device

    def prepare(self, rows):
        size = self.cfg["replay_microbatch"]
        batches = [self.collate(rows[i : i + size]) for i in range(0, len(rows), size)]
        if self.bulk:
            self.bulk.prepare(batches)
        return [(b, len(b["rows"]) / len(rows)) for b in batches]

    def forward(self, batch):
        return self.core(batch, self.cfg["method"], self.teachers)

    def finish(self):
        self.core.rollout_version += 1

    def partitions(self):
        return {"text": self.core.text_params(), "speech": self.core.speech_params()}

    def save_model(self, path):
        from safetensors.torch import save_file

        save_file(
            {
                n: p.detach().cpu().contiguous()
                for (n, p) in self.core.named_parameters()
                if p.requires_grad
            },
            str(path / "trainable.safetensors"),
        )

    def load_model(self, path):
        from safetensors.torch import load_file

        weights = load_file(str(path / "trainable.safetensors"))
        expected = {n for (n, p) in self.core.named_parameters() if p.requires_grad}
        if set(weights) != expected or not all((torch.isfinite(v).all() for v in weights.values())):
            raise ValueError("Checkpoint tensor contract differs from the current model")
        self.core.load_state_dict(weights, strict=False)
