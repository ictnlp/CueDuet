"""Decode existing speech tokens once, without regenerating any model response."""

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import sys

from cueduet.config import file_hash
from cueduet.speech_tokens import canonical_speech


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
    assert sum(result, []) == tokens
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backbone", choices=["fun", "minicpm"], required=True)
    p.add_argument("--tokens", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--fun-root", help="Fun-Audio-Chat source directory with submodules")
    p.add_argument("--decoder-model", help="Local Fun-CosyVoice3 codec/flow directory")
    p.add_argument("--base-model", help="MiniCPM-o base directory containing assets/token2wav")
    a = p.parse_args()
    if a.backbone == "fun":
        if not a.fun_root or a.base_model:
            p.error("For Fun, supply --fun-root and optionally --decoder-model. Omit --base-model.")
    elif not a.base_model or a.fun_root or a.decoder_model:
        p.error("MiniCPM-o decoding requires --base-model and no Fun decoder arguments")

    source = Path(a.tokens).resolve()
    root = Path(a.output).resolve()
    root.mkdir(parents=True, exist_ok=True)
    import fcntl

    lock = (root / "decode.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    identity = {
        "source_sha256": file_hash(source),
        "backbone": a.backbone,
        "decoder_base": str(Path(a.decoder_model or a.base_model or a.fun_root or ".").resolve()),
    }
    meta = root / "identity.json"
    if meta.exists() and json.loads(meta.read_text()) != identity:
        raise ValueError("Different source tokens/decoder; use a new output directory")
    rows = [json.loads(line) for line in source.read_text().splitlines() if line.strip()]
    assert len(rows) == len({r["sample_id"] for r in rows})
    target = root / "decoded.jsonl"
    old = [json.loads(line) for line in target.read_text().splitlines()] if target.exists() else []
    done = {r["sample_id"] for r in old}
    assert len(done) == len(old) and done <= {r["sample_id"] for r in rows}
    import numpy as np
    import soundfile as sf
    import torch

    for r in old:
        info = sf.info(r["output_audio"])
        assert info.frames > 0 and file_hash(r["output_audio"]) == r["waveform_sha256"]
    pending = [r for r in rows if r["sample_id"] not in done]
    if pending:
        if any(r.get("speech_tokens") is None for r in pending):
            p.error("WAV decoding requires speech tokens from infer.py --mode s2s")
        from cueduet.audio_io import use_soundfile_io

        use_soundfile_io()
        # Official flow decoders do not require the optional xformers extension.
        import diffusers.utils.import_utils as di

        di._xformers_available = False
        if a.backbone == "fun":
            upstream = Path(a.fun_root).resolve()
            model_path = (
                Path(a.decoder_model).resolve()
                if a.decoder_model
                else (upstream / "pretrained_models/Fun-CosyVoice3-0.5B-2512")
            )
            sys.path.insert(0, str(upstream))
            os.chdir(upstream)
            from utils.cosyvoice_detokenizer import token2wav

            if not (model_path / "cosyvoice3.yaml").is_file():
                raise FileNotFoundError("Provide local decoder assets with --decoder-model")
            decoder = fun_decoder(model_path)
        else:
            decoder = minicpm_decoder(a.base_model)
        # Bind this output to its inputs only after the decoder is ready.
        meta.write_text(json.dumps(identity, indent=2))
        with target.open("a", buffering=1) as stream, torch.inference_mode():
            for r in pending:
                codes = canonical_speech(r["speech_tokens"], a.backbone)
                eos = 6562 if a.backbone == "fun" else 6561
                if eos in codes:
                    assert codes[-1] == eos and eos not in codes[:-1]
                    codes = codes[:-1]
                if not codes or any(type(x) is not int or not 0 <= x < 6561 for x in codes):
                    raise ValueError(f"Invalid speech tokens for {r['sample_id']}")
                seed = 42 + int(r.get("source_index", 0))
                torch.manual_seed(seed)
                np.random.seed(seed)
                if a.backbone == "fun":
                    wav = (
                        torch.cat(
                            [
                                token2wav(
                                    decoder,
                                    s,
                                    embedding=None,
                                    token_hop_len=750,
                                    pre_lookahead_len=3,
                                )
                                for s in segments(codes)
                            ],
                            dim=1,
                        )
                        .float()
                        .cpu()
                        .reshape(-1)
                        .numpy()
                    )
                    sr = decoder.sample_rate
                else:
                    decoder.cache = None
                    wav, sr = sf.read(io.BytesIO(decoder(codes, r["audio"])), dtype="float32")
                    assert sr == 24000
                if not len(wav) or not np.isfinite(wav).all():
                    raise ValueError("Invalid waveform")
                filename = hashlib.sha256(r["sample_id"].encode()).hexdigest()[:24] + ".wav"
                out = root / filename
                if out.exists():
                    raise FileExistsError("Unrecorded waveform exists; inspect before resuming")
                sf.write(out, wav, sr)
                stream.write(
                    json.dumps(
                        {
                            "sample_id": r["sample_id"],
                            "checkpoint_sha256": r["checkpoint_sha256"],
                            "output_audio": str(out),
                            "waveform_sha256": file_hash(out),
                            "sample_rate": sr,
                            "seconds": len(wav) / sr,
                            "tokens": len(codes),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                done.add(r["sample_id"])
    assert len(done) == len(rows)
    (root / "complete.json").write_text(json.dumps(dict(identity, count=len(done))))


if __name__ == "__main__":
    main()
