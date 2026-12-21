import ast
import importlib.util
import json
import io
import sys
from types import SimpleNamespace
from pathlib import Path

import pytest
import torch

import decode
from cueduet.config import resolve
from cueduet.runtime.bounded_divergence import bounded_distribution
from cueduet.runtime.divergence import distribution_matching_loss
from cueduet.runtime.offline_kd import sparse_fkl, bucket_kl
from cueduet.runtime.teacher_jsd import full_jsd
from cueduet.runtime.fun_offline_data import FunS2SBatchBuilder
from cueduet.audio_io import use_soundfile_io
from cueduet.speech_tokens import canonical_speech

ROOT = Path(__file__).resolve().parents[1]


def test_internal_imports():
    files = [*ROOT.glob("*.py"), *(ROOT / "cueduet").rglob("*.py"), *(ROOT / "tests").rglob("*.py")]
    for file in files:
        package = ".".join(file.relative_to(ROOT).with_suffix("").parts[:-1])
        for node in ast.walk(ast.parse(file.read_text())):
            if not isinstance(node, ast.ImportFrom):
                continue
            name = node.module or ""
            if node.level:
                name = importlib.util.resolve_name("." * node.level + name, package)
            if name.startswith("cueduet"):
                path = ROOT.joinpath(*name.split("."))
                assert path.is_dir() or path.with_suffix(".py").is_file(), (file, name)
                if path.with_suffix(".py").is_file():
                    tree = ast.parse(path.with_suffix(".py").read_text())
                    defined = {
                        n.name
                        for n in tree.body
                        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                    }
                    for n in tree.body:
                        if isinstance(n, ast.Import):
                            defined.update(a.asname or a.name.split(".")[0] for a in n.names)
                        if isinstance(n, ast.ImportFrom):
                            defined.update(a.asname or a.name for a in n.names)
                        if isinstance(n, (ast.Assign, ast.AnnAssign)):
                            for t in n.targets if isinstance(n, ast.Assign) else [n.target]:
                                defined.update(k.id for k in ast.walk(t) if isinstance(k, ast.Name))
                    for alias in node.names:
                        assert alias.name in defined, (file, name, alias.name)


@pytest.mark.parametrize("mode", ["jsd", "forward_kl", "reverse_kl"])
def test_chunked_loss_and_gradient(mode):
    torch.manual_seed(42)
    x = torch.randn(273, 33, requires_grad=True)
    teacher = torch.randn_like(x)
    actual = bounded_distribution(x, teacher, mode=mode).loss
    expected = distribution_matching_loss(x, teacher, mode=mode).loss
    (ga,) = torch.autograd.grad(actual, x, retain_graph=True)
    (ge,) = torch.autograd.grad(expected, x)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(ga, ge)


def test_kd_tail_loss_and_gradient():
    torch.manual_seed(42)
    x = torch.randn(70, 20, requires_grad=True)
    ids = torch.tensor([[0, 2, 15]]).expand(70, -1)
    logp = torch.tensor([[0.1, 0.2, 0.05]]).log().expand(70, -1)
    actual = sparse_fkl(x, ids, logp, 12, 15)
    expected = bucket_kl(x, ids, logp, 12, 15).mean()
    torch.testing.assert_close(actual, expected)
    (ga,) = torch.autograd.grad(actual, x, retain_graph=True)
    (ge,) = torch.autograd.grad(expected, x)
    torch.testing.assert_close(ga, ge)
    assert torch.count_nonzero(ga[:, 16:]) == 0


def test_teacher_jsd():
    p = torch.randn(7, 103).log_softmax(-1)
    q = torch.randn(7, 103).log_softmax(-1)
    torch.testing.assert_close(full_jsd(p, q), full_jsd(q, p))
    assert torch.count_nonzero(full_jsd(p, p)) == 0


def test_fun_offline_complete_transcript(monkeypatch):
    class Tokenizer:
        def encode(self, text, **kwargs):
            return [11, 12, 13, 14]

        def convert_tokens_to_ids(self, text):
            return {"<|audio_bos|>": 151670, "<|audio_eos|>": 151672}[text]

    class Processor:
        tokenizer = Tokenizer()
        audio_group_size = 5
        audio_token_id = 151671
        audio_eos_token = "<|audio_eos|>"

        def apply_chat_template(self, *args, **kwargs):
            return "fixture"

        def __call__(self, **kwargs):
            sequence = [151670, 151671, 151672, 151645, 151670]
            sequence += [151671] * 12 + [151672, 151645]
            return {
                "input_ids": torch.tensor([sequence]),
                "speech_ids": torch.zeros(2, 60, dtype=torch.long),
            }

    builder = FunS2SBatchBuilder(Processor())
    monkeypatch.setattr(builder, "_input_audio", lambda path: "{}")
    result = builder.build(
        [
            {
                "input_audio": "not-read.wav",
                "answer": "I hear you.",
                "response_tokens": list(range(50)),
            }
        ]
    )
    assert result["text_attention_mask"].tolist() == [False, True]
    assert result["text_ids"][1, :4].tolist() == [11, 12, 13, 14]
    assert (result["labels"][0, :4] == -100).all()  # no user supervision
    assert result["labels"][0, -1].item() == 151645  # assistant stop


def test_decoder_pcm_roundtrip(monkeypatch):
    backend = SimpleNamespace()
    monkeypatch.setitem(sys.modules, "torchaudio", backend)
    use_soundfile_io()
    waveform = torch.tensor([[0.0, 0.25, -0.25, 0.5]])
    stream = io.BytesIO()
    backend.save(stream, waveform, 24000, format="wav")
    stream.seek(0)
    restored, sr = backend.load(stream)
    assert sr == 24000
    torch.testing.assert_close(restored, waveform, atol=1 / 32768, rtol=0)


def test_minicpm_decoder_uses_base_assets(tmp_path, monkeypatch):
    assets = tmp_path / "assets/token2wav"
    assets.mkdir(parents=True)
    with pytest.raises(FileNotFoundError, match="flow.pt"):
        decode.minicpm_decoder(tmp_path)
    for name in (
        "campplus.onnx",
        "speech_tokenizer_v2_25hz.onnx",
        "flow.yaml",
        "flow.pt",
        "hift.pt",
    ):
        (assets / name).touch()
    monkeypatch.setitem(sys.modules, "stepaudio2", None)
    with pytest.raises(ImportError, match="stepaudio2-minicpmo"):
        decode.minicpm_decoder(tmp_path)
    monkeypatch.setitem(
        sys.modules, "stepaudio2", SimpleNamespace(Token2wav=lambda path, **opts: (path, opts))
    )
    assert decode.minicpm_decoder(tmp_path) == (str(assets), {"float16": False, "n_timesteps": 10})


@pytest.mark.parametrize(
    "options",
    [
        ["--backbone", "minicpm"],
        ["--backbone", "minicpm", "--base-model", "mini", "--decoder-model", "fun"],
        ["--backbone", "fun"],
        ["--backbone", "fun", "--fun-root", "fun", "--base-model", "mini"],
    ],
)
def test_decode_rejects_wrong_paths_before_creating_output(tmp_path, monkeypatch, options):
    out = tmp_path / "output"
    monkeypatch.setattr(
        sys, "argv", ["decode.py", "--tokens", "missing.jsonl", "--output", str(out), *options]
    )
    with pytest.raises(SystemExit) as exc:
        decode.main()
    assert exc.value.code == 2
    assert not out.exists()


def test_decode_rejects_text_only_without_binding_output(tmp_path, monkeypatch, capsys):
    tokens = tmp_path / "text.jsonl"
    tokens.write_text(json.dumps({"sample_id": "q", "speech_tokens": None}))
    out = tmp_path / "output"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "decode.py",
            "--tokens",
            str(tokens),
            "--output",
            str(out),
            "--backbone",
            "minicpm",
            "--base-model",
            "mini",
        ],
    )
    with pytest.raises(SystemExit) as exc:
        decode.main()
    assert exc.value.code == 2
    assert "--mode s2s" in capsys.readouterr().err
    assert not (out / "identity.json").exists()


def test_speech_boundaries_preserve_content_and_eos():
    content = [0, 23, 6560]
    assert canonical_speech([6561] * 10 + content + [6562, 6563, 6563], "fun") == content + [6562]
    assert canonical_speech(content + [6562], "fun") == content + [6562]
    assert canonical_speech(content, "fun") == content  # truncated response keeps that fact
    assert canonical_speech(content + [6561], "minicpm") == content + [6561]
    for invalid in ([23, 6561, 24], [23, 6562, 24], [6561, 23], [23, 6563], [True]):
        with pytest.raises(ValueError):
            canonical_speech(invalid, "fun")


@pytest.mark.parametrize(
    "method,rows,steps",
    [
        ("warmup", 5475, 172),
        ("sft", 34722, 1447),
        ("kd", 34722, 1447),
        ("opd", 29247, 1219),
        ("cueduet", 29247, 1219),
    ],
)
def test_paper_presets(method, rows, steps):
    cfg = resolve(json.loads((ROOT / "configs/fun.json").read_text()), method)
    assert (cfg["expected_rows"], cfg["expected_steps"]) == (rows, steps)
