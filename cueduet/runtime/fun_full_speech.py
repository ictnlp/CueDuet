import torch
from cueduet.runtime.fun_bulk import BulkS2SModel
from cueduet.runtime.speech_client import FullSpeechBank


class FullSpeechModel(BulkS2SModel):
    def _speech_teacher_target(self, bank, index, valid_cpu, student_logits):
        if not isinstance(bank, FullSpeechBank):
            raise TypeError("Expected full speech bank")
        if not torch.equal(torch.where(valid_cpu)[0], bank.positions[index]):
            raise RuntimeError("Full speech teacher alignment mismatch")
        target = bank.rows[index].to(device=student_logits.device, dtype=torch.float32)
        if target.shape != student_logits.shape or target.shape[-1] != 6562:
            raise RuntimeError("Shared speech vocabulary mismatch")
        return (target, torch.ones_like(target[:, 0]))

    def forward(self, *args, **kwargs):
        out = super().forward(*args, **kwargs)
        meta = self.remote_speech_teacher_client.last_metadata
        out.metrics["speech_opd/full_teacher_distribution"] = out.loss.new_tensor(1.0)
        out.metrics["speech_opd/full_target_mass_error"] = out.loss.new_tensor(
            meta["mass_max_error"]
        )
        out.metrics["speech_opd/full_target_vocab"] = out.loss.new_tensor(6562.0)
        out.metrics["speech_opd/teacher_shared_mass_before_normalization"] = out.loss.new_tensor(
            meta["shared_mass_mean"]
        )
        return out
