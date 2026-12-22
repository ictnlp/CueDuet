"""Fun: accelerated online rollout; native teacher-forced offline forward."""

from pathlib import Path
import torch
from torch import nn
from transformers import AutoProcessor, AutoTokenizer
from .config import required_path
from .prompts import FUN_S2S, teacher_prompts
from .offline import kd_loss
from cueduet.runtime.fun_online_model import load_s2s_cosy_policy, _move_nested
from cueduet.runtime.fun_online_data import FunS2SCosyLSOPDCollator
from cueduet.runtime.fun_offline_data import FunS2SBatchBuilder
from cueduet.runtime.fun_full_speech import FullSpeechModel
from cueduet.runtime.speech_client import FullSpeechClient
from cueduet.runtime.teacher_prefetch import FastTextClient
from cueduet.runtime.fun_text_client import calculate
from cueduet.runtime.fun_bulk import replay_inputs


class PairedTextClient(FastTextClient):
    calculate = calculate


class Collator(FunS2SCosyLSOPDCollator):
    def _positive_teacher_text(self, row):
        return teacher_prompts(self.teacher_tokenizer, row, tokenize=False)[0]


class Backend(nn.Module):
    def __init__(self, cfg, device):
        super().__init__()
        (self.cfg, self.device) = (cfg, device)
        self.online = cfg["method"] in ("opd", "cueduet")
        warmup = (
            str(required_path(cfg, "warmup"))
            if self.online and not cfg.get("start_from_base")
            else None
        )
        (self.policy, *_) = load_s2s_cosy_policy(
            str(required_path(cfg, "base_model")),
            dtype=torch.bfloat16,
            trainable=True,
            initial_adapter_path=warmup,
            gradient_checkpointing=True,
        )
        self.policy.to(device)
        self.processor = AutoProcessor.from_pretrained(cfg["base_model"], trust_remote_code=True)
        for module in self.policy.modules():
            if isinstance(module, nn.Dropout):
                module.p = 0
        self.core = None
        if self.online:
            tok = AutoTokenizer.from_pretrained(required_path(cfg, "text_teacher"), use_fast=False)
            text = PairedTextClient(
                base_url=cfg["text_teacher_url"],
                model="opd-fast-teacher",
                top_k=64,
                ordinary_vocab_size=151669,
                text_eos_token_id=151645,
            )
            speech = FullSpeechClient(base_url=cfg["speech_teacher_url"])
            text.healthcheck()
            speech.healthcheck()
            self.core = FullSpeechModel(
                policy=self.policy,
                teacher=nn.Identity(),
                student_tokenizer=self.processor.tokenizer,
                ordinary_vocab_size=151669,
                text_eos_token_id=151645,
                divergence="jsd",
                speech_divergence="jsd",
                max_new_tokens=512,
                rollout_temperature=1.0,
                rollout_top_k=0,
                rollout_top_p=1.0,
                rollout_repetition_penalty=1.0,
                anchor_weight=0.0,
                support_mass_weight=0.1,
                speech_support_mass_weight=0.1,
                sensitivity_alpha=0.0,
                sensitivity_r_max=5.0,
                sensitivity_eps=1e-06,
                alpha_warmup_ratio=0.0,
                token_weight_mode="naive" if cfg["method"] == "opd" else "ls",
                remote_teacher_client=text,
                remote_speech_teacher_client=speech,
            )
            self.collate = Collator(
                self.processor,
                tok,
                max_length=2048,
                max_new_tokens=512,
                system_prompt=FUN_S2S,
                include_anchor=False,
            )
        else:
            self.builder = FunS2SBatchBuilder(
                self.processor, max_length=4096, system_prompt=FUN_S2S
            )
            (self._labels, self._kd_rows) = ({}, None)
            base = self.policy.get_base_model()
            self.group_size = base.audio_invert_tower.group_size
            base.audio_invert_tower.register_forward_pre_hook(self._detach, with_kwargs=True)
            if cfg["method"] == "kd":
                for branch, module in (
                    ("text", base.language_model),
                    ("speech", base.audio_invert_tower),
                ):
                    module.register_forward_pre_hook(self._capture(branch), with_kwargs=True)
                    module.register_forward_hook(self._replace_loss(branch), with_kwargs=True)

    @staticmethod
    def _detach(module, args, kwargs):
        if args or not torch.is_tensor(kwargs.get("inputs_embeds")):
            raise RuntimeError("Unexpected speech conditioning interface")
        for key in ("inputs_embeds", "audio_embeds"):
            if torch.is_tensor(kwargs.get(key)):
                kwargs[key] = kwargs[key].detach()
        return (args, kwargs)

    def _capture(self, branch):

        def hook(module, args, kwargs):
            if kwargs.get("labels") is None:
                raise RuntimeError("Offline KD requires native labels")
            self._labels[branch] = kwargs["labels"]

        return hook

    def _replace_loss(self, branch):

        def hook(module, args, kwargs, output):
            labels = self._labels.pop(branch)
            losses = []
            (ordinary, eos, shift) = (
                (151669, 151645, 1) if branch == "text" else (6561, 6562, self.group_size)
            )
            for i, row in enumerate(self._kd_rows):
                lab = labels[i]
                ends = (lab == eos).nonzero().flatten()
                if not len(ends):
                    raise ValueError("Native offline trajectory has no EOS")
                positions = torch.arange(len(lab), device=lab.device)
                valid = (lab.ge(0) & lab.lt(ordinary) | lab.eq(eos)) & positions.le(ends[0])
                positions = valid.nonzero().flatten()
                if (positions < shift).any():
                    raise ValueError("Invalid causal alignment")
                logits = output.logits[i].index_select(0, positions - shift)
                losses.append(kd_loss(logits, row, branch, lab[positions], ordinary, eos))
            output.loss = torch.stack(losses).mean()
            return output

        return hook

    def prepare(self, rows):
        size = self.cfg["replay_microbatch"]
        if self.online:
            inputs = self.collate(rows)
            for key in ("sample_ids", "emotions"):
                inputs.pop(key, None)
            (rollout, seconds) = self.core.prepare_bulk(inputs["prompt_inputs"])
            return [
                (
                    (inputs, rollout, i, min(i + size, len(rows)), seconds),
                    min(size, len(rows) - i) / len(rows),
                )
                for i in range(0, len(rows), size)
            ]
        return [
            ((part := rows[i : i + size]), len(part) / len(rows)) for i in range(0, len(rows), size)
        ]

    def forward(self, batch):
        if self.online:
            (inputs, rollout, start, end, seconds) = batch
            self.core.queue_slice(
                rollout, start, end, seconds * (end - start) / len(inputs["sample_weights"])
            )
            out = self.core(**replay_inputs(inputs, start, end))
            (text, speech) = self.core.component_losses
            return (
                out.loss,
                {k: float(v.detach()) for (k, v) in out.metrics.items()},
                text,
                speech,
            )
        self._kd_rows = batch
        packed = self.builder.build(
            [dict(r, input_audio=r["audio"], response_tokens=r["speech_tokens"]) for r in batch]
        )
        out = self.policy(**_move_nested(packed, self.device, torch.bfloat16), use_cache=False)
        if out.text_loss is None or out.speech_loss is None:
            raise RuntimeError("Native model did not return both branch losses")
        (text, speech) = (out.text_loss, out.speech_loss)
        return (
            text + speech,
            {"text_loss": float(text.detach()), "speech_loss": float(speech.detach())},
            text,
            speech,
        )

    def finish(self):
        if self.core:
            self.core.clear_bulk()

    def partitions(self):
        return {
            branch: [
                p for (n, p) in self.policy.named_parameters() if p.requires_grad and marker in n
            ]
            for (branch, marker) in (("text", "language_model"), ("speech", "audio_invert_tower"))
        }

    def save_model(self, path):
        self.policy.save_pretrained(path, safe_serialization=True)

    def load_model(self, path):
        from peft import get_peft_model_state_dict, set_peft_model_state_dict
        from safetensors.torch import load_file

        weights = load_file(str(Path(path) / "adapter_model.safetensors"))
        expected = get_peft_model_state_dict(self.policy)
        if set(weights) != set(expected) or not all(
            (torch.isfinite(v).all() for v in weights.values())
        ):
            raise ValueError("Adapter tensor contract differs from the current model")
        set_peft_model_state_dict(self.policy, weights)
