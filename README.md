# CueDuet: Distilling What to Say and How to Speak for Paralinguistic-Aware Spoken Dialogue

> [Yun Hong](https://hongyun2002.github.io/), [Yan Zhou](https://zhouyan19.github.io/zhouyan/), [Yang Feng*](https://people.ucas.edu.cn/~yangfeng)

Official training and inference code for our **ICLR 2027** paper.

<!-- Paper -->
[![Hugging Face Model: MiniCPM-o 4.5](https://img.shields.io/badge/Model-MiniCPM--o%204.5-FFD21E?logo=huggingface&logoColor=FFD21E)](https://huggingface.co/ICTNLP/CueDuet)
[![Hugging Face Dataset: 34,722 pairs](https://img.shields.io/badge/Dataset-34%2C722%20pairs-1677B8?logo=huggingface&logoColor=FFD21E)](https://huggingface.co/datasets/ICTNLP/CueDuet-Dataset)

CueDuet teaches spoken dialogue models to adapt their wording and tone to cues in the speaker’s voice.

![CueDuet combines cue-weighted text distillation with style-aligned speech distillation.](assets/dual_stream_method.png)

[Installation](#installation) · [Training](#training) · [Inference](#inference-and-decoding) · [Tests](#tests)

## Installation

Use Linux, Python 3.12, CUDA 13 (including `nvcc`), a compatible NVIDIA driver, and FFmpeg. The two decoders use different ONNX Runtime packages. Use a fresh environment for each backbone.

```bash
git clone https://github.com/ictnlp/CueDuet.git
cd CueDuet
BACKBONE=minicpm  # or fun
python3.12 -m venv ".venv-$BACKBONE"
source ".venv-$BACKBONE/bin/activate"
python -m pip install -U pip
python -m pip install -c requirements.txt setuptools wheel packaging ninja
python -m pip install torch==2.11.0 torchaudio==2.11.0 torchvision==0.26.0 \
  --index-url https://download.pytorch.org/whl/cu130
python -m pip install -c requirements.txt --build-constraint requirements.txt -e ".[dev,$BACKBONE]"
python -m pip install --no-build-isolation -c requirements.txt flash-attn
python -m pip check
```

Copy [fun.json](configs/fun.json) or [minicpm.json](configs/minicpm.json) to `configs/local.json`. Set `base_model` to a trusted local model directory. The loader can run custom model code.

**Fun-Audio-Chat only.** Clone [Fun-Audio-Chat](https://github.com/QwenAudio/Fun-Audio-Chat) with its submodules and add the checkout to `PYTHONPATH`.

```bash
export PYTHONPATH="/path/to/Fun-Audio-Chat${PYTHONPATH:+:$PYTHONPATH}"
```

## Training

Prepare [JSONL manifests](docs/data.md) for supervised warm-up and on-policy distillation. Follow the [training guide](docs/training.md) to run both stages or reproduce the SFT, KD, and standard OPD baselines.

## Inference and decoding

Both models take audio as input and run without teachers.

| Backbone | Setup |
| --- | --- |
| Fun-Audio-Chat-8B | For CueDuet or standard OPD, set `warmup` to the matching warm-up adapter. Otherwise leave it empty. |
| MiniCPM-o-4.5 | [Export the base model and start the rollout services](docs/training.md#minicpm-o). Text replies need only the text service. Spoken replies need both. Restart services when switching checkpoints. |

Save your audio as `data/audio/question.wav`. In `data/eval.jsonl`, give each recording a unique ID and a path relative to the manifest.

```json
{"sample_id":"question-01","audio":"audio/question.wav"}
```

### Spoken replies

Point `--checkpoint` to the directory containing the trained weights. Reruns skip completed IDs. Use a new output directory if inputs, weights, or settings change.

```bash
python infer.py --config configs/local.json --checkpoint runs/cueduet/final \
  --manifest data/eval.jsonl --output runs/predictions --mode s2s --batch-size 1
```

To turn the speech tokens in `results-000.jsonl` into WAV files, run the decoder for your backbone.

**MiniCPM-o** uses [`stepaudio2.Token2wav`](https://pypi.org/project/stepaudio2-minicpmo/0.1.1/) only for WAV decoding. The `minicpm` extra installs it. The decoder reads [`assets/token2wav`](https://huggingface.co/openbmb/MiniCPM-o-4_5/tree/main/assets/token2wav) from the base model and uses the input recording as the voice reference.

```bash
python decode.py --backbone minicpm --tokens runs/predictions/results-000.jsonl \
  --output runs/audio-mini --base-model /path/to/MiniCPM-o-4_5
```

**Fun-Audio-Chat** uses its CosyVoice submodule and [Fun-CosyVoice3 decoder weights](https://huggingface.co/FunAudioLLM/Fun-CosyVoice3-0.5B-2512).

```bash
python decode.py --backbone fun --tokens runs/predictions/results-000.jsonl \
  --output runs/audio-fun --fun-root /path/to/Fun-Audio-Chat \
  --decoder-model /path/to/Fun-CosyVoice3-0.5B-2512
```

### Text replies

For text output or VoiceBench, run `infer.py` with `--mode s2t` and skip decoding.

For Fun-Audio-Chat, first export the merged model and set `s2t_export` to `models/fun-s2t`.

```bash
python export.py --config configs/local.json --checkpoint runs/cueduet/final \
  --output models/fun-s2t
```

## Tests

```bash
# CPU tests and linting
python -m pytest -q
ruff check .
```

For a GPU check, provide a base model, a recording, and a new output directory.

```bash
python validate_gpu.py --config configs/local.json --audio data/audio/question.wav \
  --output runs/gpu-check
```

## License

[Apache 2.0](LICENSE). Third-party code, models, and datasets retain their own licenses.
