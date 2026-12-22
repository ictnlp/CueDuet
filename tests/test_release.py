"""CPU checks for the public manifests and both text vocabulary layouts."""

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from cueduet.data import load_rows
from cueduet.minicpm.model import Collator
from cueduet.minicpm.offline import compute
from cueduet.offline import kd_loss
from cueduet.prompts import teacher_prompts
from cueduet.runtime.fun_online_data import FunS2SCosyLSOPDCollator
from cueduet.runtime.offline_kd import sparse_fkl

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "stage,example,count",
    [
        ("inference", "inference", 2),
        ("warmup", "sft", 1),
        ("sft", "sft", 1),
        ("kd", "kd", 1),
        ("opd", "opd", 2),
        ("cueduet", "opd", 2),
    ],
)
def test_example_manifests(stage, example, count):
    rows = load_rows(ROOT / "examples" / f"{example}.jsonl", stage, check_files=False)
    assert len(rows) == count
    for row in rows:
        assert Path(row["audio"]).parent == ROOT / "examples/audio"


def test_duplicate_manifest_id(tmp_path):
    manifest = tmp_path / "input.jsonl"
    row = json.dumps({"sample_id": "same", "audio": "audio.wav"})
    manifest.write_text(f"{row}\n{row}\n")
    with pytest.raises(ValueError, match="duplicate sample_id"):
        load_rows(manifest, check_files=False)


@pytest.mark.parametrize("field", ["query", "emotion", "answer"])
def test_blank_training_fields(tmp_path, field):
    stage = "sft" if field == "answer" else "opd"
    row = json.loads((ROOT / "examples" / f"{stage}.jsonl").read_text().splitlines()[0])
    row[field] = " "
    manifest = tmp_path / "input.jsonl"
    manifest.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="input.jsonl:1:"):
        load_rows(manifest, stage, check_files=False)


def test_teacher_views_are_token_lists_with_matched_transcript():
    class Tokenizer:
        def apply_chat_template(self, conversation, *, tokenize, return_dict=True, **kwargs):
            text = conversation[1]["content"]
            if not tokenize:
                return text
            ids = list(text.encode())
            return {"input_ids": ids} if return_dict else ids

    for row in load_rows(ROOT / "examples/opd.jsonl", "cueduet", check_files=False):
        views = teacher_prompts(Tokenizer(), row)
        assert all(isinstance(ids, list) for ids in views)
        aware, agnostic = teacher_prompts(Tokenizer(), row, tokenize=False)
        assert views == [list(aware.encode()), list(agnostic.encode())]
        assert row["query"] in aware and row["query"] in agnostic
        assert row["emotion"] in aware and row["emotion"] not in agnostic


class AudioProcessor:
    def __init__(self):
        self.tokenizer = self

    def apply_chat_template(self, *args, **kwargs):
        return "<audio>./</audio><|tts_bos|>"

    def convert_tokens_to_ids(self, token):
        return {"<|tts_bos|>": 1, "<|tts_eos|>": 2, "<|im_end|>": 3}[token]

    def __call__(self, *, text, **kwargs):
        assert all(prompt == self.apply_chat_template() for prompt in text)
        ones = torch.ones(len(text), 1, dtype=torch.long)
        return {"input_ids": ones, "attention_mask": ones}


def test_fun_batch_from_opd_examples(monkeypatch):
    class Teacher:
        def apply_chat_template(self, messages, **kwargs):
            return messages[-1]["content"]

        def __call__(self, texts, **kwargs):
            ids = torch.arange(len(texts)).unsqueeze(1)
            return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}

    rows = load_rows(ROOT / "examples/opd.jsonl", "cueduet", check_files=False)
    collate = FunS2SCosyLSOPDCollator(AudioProcessor(), Teacher())
    monkeypatch.setattr(collate.audio_builder, "load_audio", lambda path: [0.0])
    batch = collate(rows)
    assert batch["sample_ids"] == [row["sample_id"] for row in rows]
    assert batch["prompt_inputs"]["input_ids"].shape[0] == len(rows)
    assert batch["teacher_prompt_ids"].shape == (len(rows), 2, 1)


def test_minicpm_rollout_needs_only_audio(monkeypatch):
    rows = load_rows(ROOT / "examples/opd.jsonl", "cueduet", check_files=False)
    collate = Collator(AudioProcessor())
    monkeypatch.setattr(collate.reader, "_load_audio", lambda path: [0.0])
    batch = collate(rows)
    assert batch["rows"] == rows
    assert batch["data"]["input_ids"].tolist() == [[1], [1]]


def test_minicpm_offline_targets():
    class Model:
        text_eos, imend = 2, 3

        @property
        def tokenizer(self):
            return self

        def encode(self, value, **kwargs):
            if value == "Hello":
                assert kwargs == {"add_special_tokens": False}
                return [4, 5]
            return None, None

        def replay_text(self, x, mask, response):
            assert response == [[4, 5, 2, 3]]
            return torch.zeros(1, 4, 6), None, torch.tensor(response), None

        def prefixes(self, hidden, ids, lengths):
            assert lengths == [2]

        def replay_speech(self, prefixes, codes):
            assert codes == [[12, 6561]]
            return torch.zeros(1, 2, 6562), torch.tensor(codes), None

    batch = {"data": {}, "rows": [{"answer": "Hello", "speech_tokens": [12]}]}
    loss, _, text, speech = compute(Model(), batch, "sft")
    assert torch.isfinite(loss) and loss == text + speech


@pytest.mark.parametrize("eos", [3, 8])
def test_kd_single_eos_matches_explicit_distribution(eos):
    # EOS can fall inside the shared range (Fun) or outside it (MiniCPM).
    logits = torch.linspace(-1, 1, 10).reshape(1, -1).requires_grad_()
    ids = torch.tensor([[0, eos]])
    q = torch.tensor([0.2, 0.25, 0.55])
    actual = sparse_fkl(logits, ids, q[:2].log().reshape(1, -1), 6, eos)
    support = sorted(set(range(6)) | {eos})
    probs = logits[0, support].softmax(0)
    p = torch.stack([probs[0], probs[support.index(eos)]])
    p = torch.cat([p, (1 - p.sum()).reshape(1)])
    expected = (q * (q.log() - p.log())).sum()
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual, logits)[0], torch.autograd.grad(expected, logits)[0]
    )


def test_kd_rejects_duplicate_eos(tmp_path):
    path = tmp_path / "cache.safetensors"
    save_file(
        {
            "text.trajectory": torch.tensor([5]),
            "text.token_ids": torch.tensor([list(range(64)) + [5]]),
            "text.logprobs": torch.full((1, 65), -5.0),
        },
        str(path),
    )
    row = {"teacher_cache": str(path), "sample_id": "duplicate"}
    with pytest.raises(ValueError, match="distinct token IDs"):
        kd_loss(torch.zeros(1, 70), row, "text", [5], 70, 5)
