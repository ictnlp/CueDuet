"""Generate spoken replies from a WAV or JSONL manifest, or decode saved speech tokens."""

import argparse
from contextlib import chdir, closing, contextmanager, nullcontext
import fcntl
import gc
import hashlib
import io
import json
from pathlib import Path
import sys

from cueduet.config import configure_runtime, file_hash, fingerprint, read_config
from cueduet.data import load_rows
from cueduet.speech_tokens import canonical_speech


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--audio", type=Path, help="Single recording. S2S writes OUTPUT/reply.wav")
    source.add_argument("--manifest", type=Path, help="Batch JSONL with sample_id and audio")
    source.add_argument("--tokens", type=Path, help="Decode an existing results-*.jsonl only")
    p.add_argument("--output", type=Path, required=True, help="Directory for this run")
    p.add_argument("--config", help="Student and service configuration")
    p.add_argument("--checkpoint", type=Path, help="Directory with the trained weights")
    p.add_argument("--mode", choices=["s2s", "s2t"], default="s2s")
    p.add_argument("--tokens-only", action="store_true", help="Skip waveform decoding for S2S")
    p.add_argument("--batch-size", type=int, default=12)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--backbone", choices=["fun", "minicpm"], help="For --tokens only")
    p.add_argument("--base-model", help="MiniCPM-o base directory for --tokens only")
    p.add_argument("--fun-root", help="Fun-Audio-Chat source with submodules for Fun WAVs")
    p.add_argument("--decoder-model", help="Fun-CosyVoice3 codec/flow directory")
    a = p.parse_args(argv)
    if not 0 <= a.shard < a.shards or a.batch_size < 1:
        p.error("Invalid shard or batch size")
    if not a.manifest and a.shards != 1:
        p.error("Sharding requires --manifest")
    if a.tokens:
        if a.config or a.checkpoint or not a.backbone or a.tokens_only or a.mode != "s2s":
            p.error("For --tokens, specify --backbone and decoder paths only")
    else:
        if not a.config or not a.checkpoint or a.backbone or a.base_model:
            p.error(
                "Use --config and --checkpoint for inference. --backbone and --base-model are for --tokens"
            )
        a.cfg = read_config(a.config)
        a.backbone = a.cfg["backbone"]
        if a.backbone == "minicpm":
            a.base_model = a.cfg["base_model"]
    if a.mode == "s2t" and (a.tokens_only or a.fun_root or a.decoder_model):
        p.error("Decoder options require --mode s2s")
    if a.backbone == "fun":
        if a.base_model or ((a.tokens or a.decoder_model) and not a.fun_root):
            p.error(
                "For Fun WAVs supply --fun-root and optionally --decoder-model. Omit --base-model."
            )
        if not a.fun_root:
            a.tokens_only = True
        elif a.decoder_model:
            a.decoder_model = str(Path(a.decoder_model).resolve())
    elif a.backbone != "minicpm" or not a.base_model or a.fun_root or a.decoder_model:
        p.error("MiniCPM-o requires a base model and no Fun decoder arguments")
    a.output = a.output.resolve()
    return a


@contextmanager
def locked_run(root, identity, shard=None):
    name = "decode" if shard is None else f"worker-{shard}"
    root.mkdir(parents=True, exist_ok=True)
    with (root / (name + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        meta = root / ("identity.json" if shard is None else f"identity-{shard}.json")
        if meta.exists() and json.loads(meta.read_text()) != identity:
            raise ValueError("Output belongs to different inputs or weights. Use a new directory.")
        yield meta


def read_jsonl(path):
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def check_ids(rows, expected):
    ids = {r["sample_id"] for r in rows}
    if len(ids) != len(rows) or not ids <= expected:
        raise ValueError("Duplicate or unexpected result IDs")
    return ids


def generate(a, rows, pending, target, digest):
    from cueduet.inference import FunSpeechInference, FunTextInference, MiniInference

    if a.backbone == "minicpm":
        engine = MiniInference
    elif a.mode == "s2t":
        engine = FunTextInference
    else:
        if a.batch_size > 12:
            raise ValueError("Fun S2S supports batches up to 12")
        engine = FunSpeechInference
    with (
        closing(engine(a.cfg, str(a.checkpoint), a.mode)) as model,
        target.open("a", buffering=1) as f,
    ):
        for start in range(0, len(pending), a.batch_size):
            chunk = pending[start : start + a.batch_size]
            for row, result in zip(chunk, model.generate(chunk), strict=True):
                if not result["response_text"].strip():
                    raise ValueError(f"Empty model response: {row['sample_id']}")
                f.write(
                    json.dumps(dict(row, **result, checkpoint_sha256=digest), ensure_ascii=False)
                    + "\n"
                )
            print(f"{len(rows) - len(pending) + start + len(chunk)}/{len(rows)}", flush=True)


def run_inference(a):
    configure_runtime(a.cfg)
    if a.audio:
        path = a.audio.resolve(strict=True)
        if not path.is_file():
            raise ValueError(f"Expected an audio file: {path}")
        rows = [dict(sample_id=path.stem, audio=str(path), source_index=0)]
        source = {"audio": str(path), "audio_sha256": file_hash(path)}
    else:
        rows = [dict(r, source_index=i) for i, r in enumerate(load_rows(a.manifest))][
            a.shard :: a.shards
        ]
        source = {"manifest_sha256": file_hash(a.manifest)}
    if not rows:
        raise ValueError("Empty shard. Use fewer shards.")
    if a.mode != "s2t" and any(r.get("benchmark", "").lower() == "voicebench" for r in rows):
        raise ValueError("VoiceBench requires --mode s2t")
    digest = file_hash(
        a.checkpoint
        / ("adapter_model.safetensors" if a.backbone == "fun" else "trainable.safetensors")
    )
    identity = dict(
        source,
        checkpoint_sha256=digest,
        config_hash=fingerprint(a.cfg),
        mode=a.mode,
        shard=a.shard,
        shards=a.shards,
        batch_size=a.batch_size,
    )
    target = a.output / f"results-{a.shard:03d}.jsonl"
    with locked_run(a.output, identity, a.shard) as meta:
        if not meta.exists():
            if target.exists():
                raise ValueError("Results have no run identity. Use a new output directory.")
            meta.write_text(json.dumps(identity, indent=2) + "\n")
        old = read_jsonl(target) if target.exists() else []
        expected = {r["sample_id"] for r in rows}
        done = check_ids(old, expected)
        if any(r["checkpoint_sha256"] != digest for r in old):
            raise ValueError("Mixed checkpoints in results")
        pending = [r for r in rows if r["sample_id"] not in done]
        if pending:
            generate(a, rows, pending, target, digest)
            if check_ids(read_jsonl(target), expected) != expected:
                raise RuntimeError("Incomplete ID coverage")
        (a.output / f"complete-{a.shard}.json").write_text(
            json.dumps(dict(identity, count=len(rows)))
        )
    return target


def minicpm_decoder(base_model):
    """Use the base model's waveform decoder only when converting tokens to WAV."""
    assets = Path(base_model).resolve() / "assets/token2wav"
    required = ("campplus.onnx", "speech_tokenizer_v2_25hz.onnx", "flow.yaml", "flow.pt", "hift.pt")
    missing = [name for name in required if not (assets / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing MiniCPM-o files under {assets}: {', '.join(missing)}")
    try:
        from stepaudio2 import Token2wav
    except ImportError as exc:
        if exc.name != "stepaudio2":
            raise
        raise ImportError(
            "MiniCPM-o WAV decoding requires stepaudio2-minicpmo. "
            "Install the minicpm extra as shown in the README and remove any "
            "conflicting stepaudio2 module from PYTHONPATH."
        ) from exc
    return Token2wav(str(assets), float16=False, n_timesteps=10)


def fun_decoder(model_path):
    """Load official flow/vocoder only; decoding needs no LLM or text frontend."""
    import torch
    import yaml
    from hyperpyyaml import load_hyperpyyaml
    from types import SimpleNamespace
    from cosyvoice.cli.model import CosyVoice3Model

    tree = yaml.compose((model_path / "cosyvoice3.yaml").read_text())
    names = {
        "flow",
        "hift",
        "sample_rate",
        "spk_embed_dim",
        "token_frame_rate",
        "token_mel_ratio",
        "chunk_size",
        "num_decoding_left_chunks",
    }
    tree.value = [(k, v) for k, v in tree.value if k.value in names]
    cfg = load_hyperpyyaml(yaml.serialize(tree))
    flow, hift = cfg["flow"], cfg["hift"]
    flow.load_state_dict(
        torch.load(model_path / "flow.pt", map_location="cpu", weights_only=True), strict=True
    )
    state = torch.load(model_path / "hift.pt", map_location="cpu", weights_only=True)
    hift.load_state_dict({k.replace("generator.", ""): v for k, v in state.items()}, strict=True)
    model = CosyVoice3Model(None, flow.cuda().eval(), hift.cuda().eval(), fp16=False)
    model.flow.decoder.estimator.static_chunk_size = 1500
    return SimpleNamespace(model=model, sample_rate=cfg["sample_rate"])


def segments(tokens, size=750):
    result = [tokens[i : i + size] for i in range(0, len(tokens), size)]
    if len(result) > 1 and len(result[-1]) < 50:
        tail = result[-2] + result[-1]
        middle = len(tail) // 2
        result[-2:] = [tail[:middle], tail[middle:]]
    return result


def build_decoder(a):
    from cueduet.audio_io import use_soundfile_io

    use_soundfile_io()
    import diffusers.utils.import_utils as di

    di._xformers_available = False
    if a.backbone == "minicpm":
        return minicpm_decoder(a.base_model)
    upstream = Path.cwd()
    model_path = (
        Path(a.decoder_model)
        if a.decoder_model
        else upstream / "pretrained_models/Fun-CosyVoice3-0.5B-2512"
    )
    if not (model_path / "cosyvoice3.yaml").is_file():
        raise FileNotFoundError("Provide local decoder assets with --decoder-model")
    sys.path.insert(0, str(upstream))
    try:
        from utils.cosyvoice_detokenizer import token2wav

        decoder = fun_decoder(model_path)
        decoder.token2wav = token2wav
        return decoder
    finally:
        sys.path.remove(str(upstream))


def synthesize(decoder, row, backbone):
    import numpy as np
    import soundfile as sf
    import torch

    codes = canonical_speech(row["speech_tokens"], backbone)
    eos = 6562 if backbone == "fun" else 6561
    if codes and codes[-1] == eos:
        codes = codes[:-1]
    if not codes:
        raise ValueError(f"Empty speech tokens for {row['sample_id']}")
    seed = 42 + int(row.get("source_index", 0))
    torch.manual_seed(seed)
    np.random.seed(seed)
    if backbone == "fun":
        chunks = [
            decoder.token2wav(decoder, s, embedding=None, token_hop_len=750, pre_lookahead_len=3)
            for s in segments(codes)
        ]
        wav = torch.cat(chunks, dim=1).float().cpu().reshape(-1).numpy()
        sr = decoder.sample_rate
    else:
        decoder.cache = None
        wav, sr = sf.read(io.BytesIO(decoder(codes, row["audio"])), dtype="float32")
        if sr != 24000:
            raise ValueError(f"Unexpected MiniCPM-o sample rate: {sr}")
    if not len(wav) or not np.isfinite(wav).all():
        raise ValueError("Invalid waveform")
    return wav, sr, len(codes)


def decode_audio(a, source, root):
    rows = read_jsonl(source)
    expected = {r["sample_id"] for r in rows}
    if not rows or len(rows) != len(expected):
        raise ValueError("Expected a nonempty set of unique sample IDs")
    if any(r.get("speech_tokens") is None for r in rows):
        raise ValueError("WAV decoding requires speech tokens from infer.py --mode s2s")
    identity = {
        "source_sha256": file_hash(source),
        "backbone": a.backbone,
        "decoder_base": str(Path(a.decoder_model or a.base_model or a.fun_root).resolve()),
    }
    target = root / "decoded.jsonl"
    workdir = chdir(Path(a.fun_root).resolve()) if a.fun_root else nullcontext()
    with locked_run(root, identity) as meta, workdir:
        import soundfile as sf
        import torch

        old = read_jsonl(target) if target.exists() else []
        if old and not meta.exists():
            raise ValueError("Decoded files have no run identity")
        done = check_ids(old, expected)
        for r in old:
            wav = r["output_audio"]
            if sf.info(wav).frames < 1 or file_hash(wav) != r["waveform_sha256"]:
                raise ValueError(f"Output audio changed: {wav}")
        pending = [r for r in rows if r["sample_id"] not in done]
        if pending:
            # Release model memory before loading the waveform decoder.
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            decoder = build_decoder(a)
            meta.write_text(json.dumps(identity, indent=2))
            with target.open("a", buffering=1) as stream, torch.inference_mode():
                for row in pending:
                    sid = row["sample_id"]
                    stem = "reply" if a.audio else hashlib.sha256(sid.encode()).hexdigest()[:24]
                    out = root / (stem + ".wav")
                    wav, sr, count = synthesize(decoder, row, a.backbone)
                    with out.open("xb") as f:
                        sf.write(f, wav, sr, format="WAV")
                    record = dict(
                        sample_id=sid,
                        checkpoint_sha256=row["checkpoint_sha256"],
                        output_audio=str(out),
                        waveform_sha256=file_hash(out),
                        sample_rate=sr,
                        seconds=len(wav) / sr,
                        tokens=count,
                    )
                    stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        (root / "complete.json").write_text(json.dumps(dict(identity, count=len(rows))))
    print(root / "reply.wav" if a.audio else target)


def main(argv=None):
    a = parse_args(argv)
    if a.tokens:
        decode_audio(a, a.tokens.resolve(), a.output)
        return
    source = run_inference(a)
    if a.mode == "s2s" and not a.tokens_only:
        root = a.output if a.audio else a.output / f"audio-{a.shard:03d}"
        decode_audio(a, source, root)
    else:
        print(source)


if __name__ == "__main__":
    main()
