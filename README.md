# CueDuet: Distilling What to Say and How to Speak for Paralinguistic-Aware Spoken Dialogue

> [Yun Hong](https://hongyun2002.github.io/), [Yan Zhou](https://zhouyan19.github.io/zhouyan/), [Yang Feng*](https://people.ucas.edu.cn/~yangfeng)

Official training and inference code for our **ICLR 2027** paper.

[![arXiv](https://img.shields.io/badge/arXiv-2612.36528-b31b1b)](https://arxiv.org/abs/2612.36528)
[![CueDuet model on Hugging Face](https://img.shields.io/badge/Hugging_Face-CueDuet-yellow)](https://huggingface.co/ICTNLP/CueDuet)
[![Training Dataset on Hugging Face](https://img.shields.io/badge/Hugging_Face-Training_Dataset-blue)](https://huggingface.co/datasets/ICTNLP/CueDuet-Dataset)

![CueDuet combines cue-weighted text distillation with style-aligned speech distillation.](assets/dual_stream_method.png)

## 🛠️ Installation

Start with Linux, Python 3.12, CUDA 13 (including `nvcc`), and FFmpeg. Use a separate environment for each backbone.

```bash
git clone https://github.com/ictnlp/CueDuet.git
cd CueDuet
BACKBONE=minicpm  # use fun for Fun-Audio-Chat training
python3.12 -m venv ".venv-$BACKBONE"
source ".venv-$BACKBONE/bin/activate"
python -m pip install -U pip
python -m pip install -c requirements.txt setuptools wheel packaging ninja
python -m pip install -c requirements.txt torch torchaudio torchvision --index-url https://download.pytorch.org/whl/cu130
python -m pip install -c requirements.txt --build-constraint requirements.txt -e ".[$BACKBONE]"
python -m pip install -c requirements.txt --no-build-isolation flash-attn
```

Run the following commands from the repository root. For Fun training, continue with [Fun setup](docs/training.md#fun-setup).

## 🎙️ Speech-to-speech inference

### 1. Download the MiniCPM-o weights

Download [MiniCPM-o 4.5](https://huggingface.co/openbmb/MiniCPM-o-4_5) first, then the [CueDuet adapter](https://huggingface.co/ICTNLP/CueDuet). The adapter contains the text and speech LoRA weights and semantic projector. Export the base model once.

```bash
hf download openbmb/MiniCPM-o-4_5 --local-dir models/MiniCPM-o-4_5
hf download ICTNLP/CueDuet trainable.safetensors --local-dir models/CueDuet
python export.py --config configs/minicpm.json --output models/minicpm-export
```

### 2. Start the services

Run each command in a separate terminal with the same environment. This example uses GPUs 1 and 2 for the services and GPU 0 for inference.

```bash
CUDA_VISIBLE_DEVICES=1 python serve.py rollout --config configs/minicpm.json --kind text --port 8226
CUDA_VISIBLE_DEVICES=2 python serve.py rollout --config configs/minicpm.json --kind speech --port 8227
```

### 3. Ask a question

Save a recording as `question.wav`. When both services are ready, run inference directly from the audio.

```bash
CUDA_VISIBLE_DEVICES=0 python infer.py --config configs/minicpm.json \
  --checkpoint models/CueDuet --audio question.wav --output runs/demo
```

Listen to **`runs/demo/reply.wav`** (24 kHz). The reply text is in `runs/demo/results-000.jsonl`. Use a fresh output directory for another question or [process a batch](docs/data.md#batch-inference).

## 🚀 Training

Follow the [backbone setup](docs/training.md#backbone-setup) for **MiniCPM-o 4.5** or **Fun-Audio-Chat-8B**. Keep `BACKBONE` set to `minicpm` or `fun` throughout.

### 1. Prepare the data

Download the [34,722 dialogue pairs](https://huggingface.co/datasets/ICTNLP/CueDuet-Dataset). Preparation restores the paper’s training order and [extracts speech tokens](docs/data.md#speech-tokens) from reply audio. Add `--opd-only` to skip warm-up data.

```bash
hf download ICTNLP/CueDuet-Dataset --repo-type dataset --local-dir data/CueDuet
python -m cueduet.data data/CueDuet --prepare "$BACKBONE"
```

<details>
<summary><strong>Using your own data?</strong> JSONL format and preparation</summary>

Write one JSON object per line. Audio paths are relative to each file.

`data/custom/warmup.jsonl` · question audio, reply text and reply audio

```json
{"sample_id":"w1","audio":"ask.wav","answer":"We can work through it together.","response_audio":"reply.wav"}
```

`data/custom/opd.jsonl` · question audio, transcript and cue

```json
{"sample_id":"o1","audio":"question.wav","query":"I missed my train.","label_type":"emotion","emotion":"sad"}
```

Set the [row counts](docs/data.md#custom-data) in the stage configs. Run the preparation command on your own files.

```bash
python -m cueduet.data data/custom --prepare "$BACKBONE" --custom
```

</details>

### 2. Warm up the student (optional)

The paper uses 5,475 supervised examples. To skip this step, [reuse a checkpoint or start from the base model](docs/training.md#initialization).

```bash
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc_per_node=2 \
  train.py --config "examples/$BACKBONE/warmup.json"
```

### 3. Run on-policy distillation (OPD)

Start the [rollout and teacher services](docs/training.md#online-services) for your backbone. This step requires Qwen3-8B and a separately adapted CosyVoice teacher. Then train CueDuet on the 29,247 OPD examples.

```bash
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc_per_node=2 \
  train.py --config "examples/$BACKBONE/cueduet.json"
```

Find the trained weights in `runs/$BACKBONE/cueduet/final`. See the [training guide](docs/training.md) for teacher requirements, the standard OPD baseline, and checkpoint recovery.

## License

[Apache 2.0](LICENSE). Third-party code, models, and datasets retain their own licenses.

## Citation

```bibtex
@misc{hong2026cueduetdistillingsayspeak,
  title         = {{CueDuet}: Distilling What to Say and How to Speak for Paralinguistic-Aware Spoken Dialogue},
  author        = {Yun Hong and Yan Zhou and Yang Feng},
  year          = {2026},
  eprint        = {2612.36528},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  url           = {https://arxiv.org/abs/2612.36528}
}
```
