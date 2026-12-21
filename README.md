# CueDuet: Distilling What to Say and How to Speak for Paralinguistic-Aware Spoken Dialogue

> [Yun Hong](https://hongyun2002.github.io/), [Yan Zhou](https://zhouyan19.github.io/zhouyan/), [Yang Feng*](https://people.ucas.edu.cn/~yangfeng)

Official training and inference code for our **ICLR 2027** paper.

<!-- Paper -->
<!-- Hugging Face Models -->
<!-- Hugging Face Dataset -->

CueDuet trains spoken dialogue models to adapt both their wording and vocal delivery to cues such as a speaker's emotion or age. During on-policy distillation, the student listens to the user's speech and generates a reply. Two teachers then score that same reply.

![CueDuet trains a student on its own replies using cue-weighted text distillation and style-aligned speech distillation.](assets/dual_stream_method.png)

- **What to say.** A text teacher predicts the next token from the same reply prefix with and without the speaker cue. The cue-aware prediction supplies the target. The Jensen–Shannon divergence between the two predictions determines the token's weight. Darker red in the figure marks words with higher average token weights.
- **How to speak.** A speech teacher trained on expressive text–speech pairs scores the student's speech tokens given the words the student chose. Each speech token receives equal weight.

At inference time, the student needs only the user's audio. It can generate a text or spoken reply without a transcript, cue labels, or teacher models.

## What's included

This repository supports **Fun-Audio-Chat-8B** and **MiniCPM-o-4.5**. It includes supervised warm-up, offline SFT and KD, standard on-policy distillation (OPD), CueDuet, accelerated inference, and waveform decoding. Model weights, teacher checkpoints, training data, and benchmark audio are distributed separately.

| Task | Start here |
| --- | --- |
| Check a JSONL manifest | [Data formats and examples](docs/data.md) |
| Train a student or run a baseline | [Training and teacher services](docs/training.md) |
| Generate text, speech tokens, or WAV files | [Inference and decoding](#inference-and-decoding) |
| Check losses, gradients, and data handling | [Tests](#tests) |

## Quick start

With Python 3.12, you can check the example manifests before installing any dependencies.

```bash
git clone https://github.com/ictnlp/CueDuet.git
cd CueDuet
python3.12 -m cueduet.data examples/opd.jsonl --stage cueduet --schema-only
```

This reports two unique examples. The files under [examples/](examples/) illustrate the schema with fictional rows. Their audio and teacher caches are placeholders. Omit `--schema-only` to check that referenced files exist.

## Installation

Use Linux, Python 3.12, an NVIDIA driver compatible with CUDA 13, the CUDA toolkit including `nvcc`, and FFmpeg. Run the following commands from the repository root. Use the same environment for training, services, inference, and decoding.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -c requirements.txt setuptools wheel packaging ninja
python -m pip install torch==2.11.0 torchaudio==2.11.0 torchvision==0.26.0 \
  --index-url https://download.pytorch.org/whl/cu130
python -m pip install -c requirements.txt --build-constraint requirements.txt -e '.[dev]'
python -m pip install --no-build-isolation -c requirements.txt flash-attn
python -m pip check
```

[requirements.txt](requirements.txt) constrains versions for the dependencies in [pyproject.toml](pyproject.toml). Keep the build constraint so that Whisper can import `pkg_resources` during installation.

For the relevant backbone, make the official source trees and their submodules available on `PYTHONPATH`. Replace the paths below with local checkouts. Fun uses `funaudiochat/` and its decoder utilities. Speech teachers use CosyVoice. MiniCPM waveform decoding imports `stepaudio2/`.

```bash
export PYTHONPATH="/path/to/Fun-Audio-Chat:/path/to/CosyVoice:/path/to/CosyVoice/third_party/Matcha-TTS:/path/to/StepAudio2${PYTHONPATH:+:$PYTHONPATH}"
cp configs/fun.json configs/local.json  # or use configs/minicpm.json
```

Edit `configs/local.json` to set `base_model` and the paths needed for your task. Use trusted local assets because the model loaders can execute custom model code. Run all commands from this directory. Paths inside a manifest resolve relative to the manifest.

## Inference and decoding

Use a checkpoint from a completed run and an input JSONL with a unique `sample_id` and an `audio` path per row. For example, save the following line in `data/eval.jsonl` and supply your own audio at `data/audio/question.wav`.

```json
{"sample_id":"question-01","audio":"audio/question.wav"}
```

**Fun-Audio-Chat** runs speech-to-speech (S2S) inference in process. For OPD or CueDuet set `warmup` to the matching warm-up adapter. Leave it empty for SFT, KD, or a standalone warm-up checkpoint.

**MiniCPM-o** uses the [export and rollout services](docs/training.md#minicpm-o). Start fresh services for the checkpoint, with the same configuration as inference. Use both services for S2S and only the text service for speech-to-text (S2T). Neither backbone needs a teacher at inference time.

```bash
python infer.py --config configs/local.json --checkpoint runs/cueduet/final \
  --manifest data/eval.jsonl --output runs/predictions --mode s2s --batch-size 1
```

Each shard writes a JSONL file with `response_text`, token IDs, and generation status. Rerun the same command to skip completed IDs. Use `--shard 0 --shards 2` and `--shard 1 --shards 2` on separate devices to split a manifest. Choose a new output directory when changing the input, checkpoint, or settings.

Decode an S2S shard with the matching decoder. Run the command for your backbone.

```bash
# Fun-Audio-Chat
python decode.py --backbone fun --tokens runs/predictions/results-000.jsonl \
  --output runs/audio-fun --fun-root /path/to/Fun-Audio-Chat \
  --decoder-model /path/to/Fun-CosyVoice3-0.5B-2512

# MiniCPM-o
python decode.py --backbone minicpm --tokens runs/predictions/results-000.jsonl \
  --output runs/audio-mini --base-model /path/to/MiniCPM-o-4_5
```

The decoder writes WAV files and a `decoded.jsonl` index. Use a separate output directory per shard.

For **S2T**, pass `--mode s2t` to `infer.py` and skip decoding. Fun first requires a merged export. Run the command below and set `s2t_export` to `models/fun-s2t` in your config.

```bash
python export.py --config configs/local.json --checkpoint runs/cueduet/final \
  --output models/fun-s2t
```

VoiceBench requires S2T. Keep VoiceBench rows out of S2S manifests. The inference scripts generate responses and do not run benchmark judges.

## Tests

The CPU suite runs without model weights. In a separate Python 3.12 environment, install `torch`, `numpy`, `scipy`, `soundfile`, `safetensors`, `pytest`, and `ruff`, or use the full environment above.

```bash
python -m pytest -q
ruff check .
```

With the GPU environment, a local base model, and a real audio file, you can also check a single update, gradient isolation, checkpoint round trips, and KD alignment using synthetic targets. Choose a new output directory.

```bash
python validate_gpu.py --config configs/local.json --audio /path/to/question.wav \
  --output runs/gpu-check
```

## License

CueDuet code is released under the [Apache License 2.0](LICENSE). Third-party models, datasets, and source trees have their own licenses.
