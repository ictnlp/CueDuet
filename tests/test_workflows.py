"""CPU coverage of the public inference, data preparation and training entry points."""

import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

import infer
from cueduet import data, inference, speech_tokens
from cueduet.config import read_config, resolve

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("batch", [False, True])
def test_speech_to_wav_and_resume(tmp_path, monkeypatch, batch):
    calls = []
    audio = tmp_path / "query.wav"
    sf.write(audio, np.zeros(1600), 16000)
    output = tmp_path / "result"
    (tmp_path / "trainable.safetensors").write_bytes(b"fixture")
    args = [
        "--config",
        str(ROOT / "configs/minicpm.json"),
        "--checkpoint",
        str(tmp_path),
        "--output",
        str(output),
    ]
    if batch:
        path = tmp_path / "input.jsonl"
        path.write_text(json.dumps(dict(sample_id="q", audio=audio.name)))
        args.extend(["--manifest", str(path)])
    else:
        args.extend(["--audio", str(audio)])

    class Model:
        def __init__(self, cfg, checkpoint, mode):
            assert mode == "s2s"

        def generate(self, rows):
            calls.append("generate")
            assert len(rows) == 1 and rows[0]["audio"] == str(audio)
            return [dict(response_text="Hello", speech_tokens=[3, 4, 6561])]

        def close(self):
            calls.append("close")

    def decoder(tokens, ref):
        calls.append("decode")
        assert tokens == [3, 4] and ref == str(audio)
        buf = io.BytesIO()
        sf.write(buf, np.zeros(2400), 24000, format="WAV")
        return buf.getvalue()

    monkeypatch.setattr(inference, "MiniInference", Model)
    monkeypatch.setattr(infer, "build_decoder", lambda a: decoder)
    monkeypatch.setattr(infer, "configure_runtime", lambda cfg: None)
    if batch:
        infer.main(args + ["--tokens-only"])
        assert calls == ["generate", "close"]
    infer.main(args)
    record = json.loads(((output / "audio-000" if batch else output) / "decoded.jsonl").read_text())
    wav = Path(record["output_audio"])
    assert sf.info(wav).samplerate == 24000 and record["tokens"] == 2
    if not batch:
        assert wav == output / "reply.wav"
    infer.main(args)
    assert calls == ["generate", "close", "decode"]
    wav.write_bytes(wav.read_bytes() + b"corrupted")
    with pytest.raises(ValueError, match="changed"):
        infer.main(args)


def test_training_order_is_a_permutation():
    ids = list(map(int, (ROOT / "cueduet/train_order.txt").read_text().split()))
    assert sorted(ids) == list(range(1, 34723))
    assert data.WARMUP_ROWS == 5475


@pytest.mark.parametrize("backbone", ["minicpm", "fun"])
def test_prepare_and_validate_both_stages(tmp_path, monkeypatch, backbone):
    root = tmp_path / "hf"
    root.mkdir()
    out = tmp_path / backbone
    (root / "q.wav").touch()
    (root / "r.wav").touch()
    records = [
        dict(
            sample_id=x,
            query_file_name="q.wav",
            response_file_name="r.wav",
            query_text="Can we talk?",
            response_text="Of course.",
            label_type="age",
            label="adult",
        )
        for x in ("a", "b")
    ]
    meta = root / "metadata.jsonl"
    meta.write_text("".join(json.dumps(x) + "\n" for x in records))
    # A two-row release with the training order reversed.
    (root / "train_order.txt").write_text("2 1\n")
    monkeypatch.setattr(data, "__file__", str(root / "data.py"))
    monkeypatch.setattr(data, "ORDERED_ID_SHA256", hashlib.sha256(b"b\na\n").hexdigest())
    monkeypatch.setattr(data, "WARMUP_ROWS", 1)
    monkeypatch.setattr(
        speech_tokens,
        "speech_encoder",
        lambda name, p: lambda path: [1, 2] if name == "fun" else [5, 6],
    )
    data.prepare(root, backbone, out, root / "test.onnx")
    (offline,) = data.load_rows(out / "warmup.jsonl", "warmup")
    (online,) = data.load_rows(out / "opd.jsonl", "cueduet")
    assert offline["sample_id"] == "b" and offline["answer"] == "Of course."
    assert offline["speech_tokens"] == ([1, 2] if backbone == "fun" else [5, 6])
    assert online["sample_id"] == "a" and online["emotion"] == "adult"
    assert online["query"] == "Can we talk?" and "speech_tokens" not in online
    assert offline["audio"] == online["audio"] == str(root / "q.wav")
    assert set(offline) == {"sample_id", "audio", "answer", "speech_tokens"}
    assert set(online) == {"sample_id", "audio", "query", "label_type", "emotion"}
    with pytest.raises(FileExistsError):
        data.prepare(root, backbone, out)
    meta.write_text("".join(json.dumps(x) + "\n" for x in reversed(records)))
    with pytest.raises(ValueError, match="Unexpected sample IDs"):
        data.prepare(root, backbone, tmp_path / "bad", opd_only=True)


@pytest.mark.parametrize("backbone", ["minicpm", "fun"])
def test_stage_configs(backbone):
    def cfg(stage):
        return read_config(ROOT / "examples" / backbone / (stage + ".json"))

    warm, online = resolve(cfg("warmup")), resolve(cfg("cueduet"))
    assert online["warmup"] == warm["output"] + "/final"
    assert online["output"] != warm["output"]
    assert warm["expected_rows"] == 5475 and online["expected_rows"] == 29247
    custom = dict(cfg("cueduet"), expected_rows=49, warmup="", start_from_base=True)
    assert resolve(custom)["expected_steps"] == 3
    with pytest.raises(ValueError, match="start_from_base"):
        resolve(dict(custom, warmup="old"))
    for invalid in [False, -4, 0, 3.4]:
        with pytest.raises(ValueError, match="expected_rows"):
            resolve(dict(custom, expected_rows=invalid))


def test_custom_audio_and_opd_only(tmp_path, monkeypatch):
    source = tmp_path / "inputs"
    source.mkdir()
    for name in ("q.wav", "a.wav"):
        (source / name).touch()
    base = dict(sample_id="example", audio="q.wav")
    online = dict(base, query="Hello", label_type="emotion", emotion="happy")
    (source / "opd.jsonl").write_text(json.dumps(online))
    data.prepare(source, "minicpm", tmp_path / "online", custom=True, opd_only=True)
    assert not (tmp_path / "online/warmup.jsonl").exists()
    off = dict(base, answer="Hi!", response_audio="a.wav")
    (source / "warmup.jsonl").write_text(json.dumps(off))

    def encode(path):
        assert path == source / "a.wav"
        return [23]

    monkeypatch.setattr(speech_tokens, "speech_encoder", lambda name, tokenizer: encode)
    data.prepare(source, "minicpm", tmp_path / "both", custom=True)
    row = data.load_rows(tmp_path / "both/warmup.jsonl", "warmup")[0]
    assert row["speech_tokens"] == [23] and row["audio"] == str(source / "q.wav")


@pytest.mark.parametrize("backbone", ["minicpm", "fun"])
def test_train_check_with_and_without_warmup(tmp_path, monkeypatch, capsys, backbone):
    import sys
    import train

    (tmp_path / "ask.wav").touch()
    row = dict(
        sample_id="q", audio="ask.wav", query="Good morning.", label_type="emotion", emotion="happy"
    )
    manifest = tmp_path / "opd.jsonl"
    manifest.write_text(json.dumps(row))
    config = tmp_path / "custom.json"
    values = dict(
        extends=str(ROOT / "examples" / backbone / "cueduet.json"),
        expected_rows=1,
        base_model=str(tmp_path),
        text_teacher=str(tmp_path),
        manifest=str(manifest),
        output=str(tmp_path / "run"),
        warmup="",
    )
    monkeypatch.setattr(sys, "argv", ["train.py", "--config", str(config), "--check"])
    config.write_text(json.dumps(values))
    with pytest.raises(ValueError, match="warmup"):
        train.main()
    config.write_text(json.dumps(dict(values, start_from_base=True)))
    train.main()
    assert json.loads(capsys.readouterr().out)["expected_steps"] == 1
    config.write_text(json.dumps(dict(values, warmup=str(tmp_path))))
    with pytest.raises(FileNotFoundError):
        train.main()
    for name in (
        ["trainable.safetensors"]
        if backbone == "minicpm"
        else ["adapter_config.json", "adapter_model.safetensors"]
    ):
        (tmp_path / name).touch()
    train.main()
    assert json.loads(capsys.readouterr().out)["warmup"] == str(tmp_path)
    assert not (tmp_path / "run").exists()
