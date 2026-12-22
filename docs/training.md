# Training CueDuet

Follow [installation](../README.md) in a fresh environment for your backbone. Run the examples from the repository root. The examples use one host, two student GPUs and, for online training, four service GPUs. The loader executes custom model code, so use trusted checkpoints. Adjust the device IDs to your host.

## Backbone setup

### MiniCPM-o 4.5

```bash
BACKBONE=minicpm
hf download openbmb/MiniCPM-o-4_5 --local-dir models/MiniCPM-o-4_5
```

This base model includes the CosyVoice2 tokenizer. For OPD, export it once if you have not already done so for inference.

```bash
python export.py --config configs/minicpm.json --output models/minicpm-export
```

### Fun setup

Set `BACKBONE=fun` during installation. The [Fun-Audio-Chat](https://github.com/QwenAudio/Fun-Audio-Chat) source and public base weights are needed for training. The released CueDuet checkpoint is for MiniCPM-o only.

```bash
BACKBONE=fun
git clone --recursive https://github.com/QwenAudio/Fun-Audio-Chat.git models/Fun-Audio-Chat
export PYTHONPATH="$PWD/models/Fun-Audio-Chat${PYTHONPATH:+:$PYTHONPATH}"
hf download FunAudioLLM/Fun-Audio-Chat-8B --local-dir models/Fun-Audio-Chat-8B
hf download FunAudioLLM/Fun-CosyVoice3-0.5B-2512 speech_tokenizer_v3.onnx --local-dir models/Fun-CosyVoice3
```

Keep the source directory on `PYTHONPATH` for every Fun process.

## Initialization

Prepare the [training data](data.md) first. All stage configs inherit the backbone defaults in [configs](../configs). Paths in `extends` are relative to the child config. Model, manifest and output paths are relative to the working directory.

| Backbone | Warm-up config | Online config |
| --- | --- | --- |
| MiniCPM-o | [warmup.json](../examples/minicpm/warmup.json) | [cueduet.json](../examples/minicpm/cueduet.json) |
| Fun-Audio-Chat | [warmup.json](../examples/fun/warmup.json) | [cueduet.json](../examples/fun/cueduet.json) |

The paper starts CueDuet and standard OPD from the same supervised warm-up checkpoint. Warm-up needs no teachers or rollout services.

```bash
CFG="examples/$BACKBONE/warmup.json"
python train.py --config "$CFG" --check
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc_per_node=2 train.py --config "$CFG"
```

To reuse a checkpoint, set `warmup` in the online config to its directory. For a separate run starting directly from the base model, set `"warmup": ""` and `"start_from_base": true`. Use the same initialization settings for the student and all services. Keep the defaults to reproduce the paper.

## Online services

Both backbones use [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) and a **separately adapted speech teacher**. Supply the teacher files listed below. The Hub adapter contains only the student update. A speech tokenizer alone cannot score student replies.

```bash
hf download Qwen/Qwen3-8B --local-dir models/Qwen3-8B
git clone --recursive https://github.com/FunAudioLLM/CosyVoice.git models/CosyVoice
export PYTHONPATH="$PWD/models/CosyVoice:$PWD/models/CosyVoice/third_party/Matcha-TTS${PYTHONPATH:+:$PYTHONPATH}"
```

Start **only the four commands for your backbone**, each in a separate terminal with the same activated environment and source paths. Stop any inference services on the same ports first. Restart the services when changing checkpoints or resuming a run. Keep the loopback URLs and ports in sync with your config.

### MiniCPM-o

Place the adapted CosyVoice2 teacher (epoch 10) in `models/adapted-cv2/` with `llm.pt`, `CosyVoice-BlankEN/` and the matching `cosyvoice2.yaml`. Set any model paths in the YAML to your local paths.

```bash
CUDA_VISIBLE_DEVICES=2 python serve.py rollout --config examples/minicpm/cueduet.json --kind text --port 8226
CUDA_VISIBLE_DEVICES=3 python serve.py rollout --config examples/minicpm/cueduet.json --kind speech --port 8227
CUDA_VISIBLE_DEVICES=4 python serve.py text-teacher --config examples/minicpm/cueduet.json --port 8216
CUDA_VISIBLE_DEVICES=5 python serve.py speech-teacher --config examples/minicpm/cueduet.json \
  --port 8217 --model models/adapted-cv2 --cosy-config models/adapted-cv2/cosyvoice2.yaml
```

### Fun-Audio-Chat

Place the adapted CosyVoice3 teacher (epoch 3) in `models/adapted-cv3/` with `llm.pt`, `CosyVoice-BlankEN/`, `vllm-opd/` and `speech_tokenizer_v3.onnx`. The teacher checks that its tokenizer matches the student’s.

```bash
CUDA_VISIBLE_DEVICES=2 python serve.py text-teacher --config examples/fun/cueduet.json --port 8130
CUDA_VISIBLE_DEVICES=3 python serve.py speech-teacher --config examples/fun/cueduet.json \
  --port 8140 --model models/adapted-cv3 --student-codec models/Fun-CosyVoice3/speech_tokenizer_v3.onnx
CUDA_VISIBLE_DEVICES=4 python serve.py rollout --config examples/fun/cueduet.json --rank 0 --port 8196
CUDA_VISIBLE_DEVICES=5 python serve.py rollout --config examples/fun/cueduet.json --rank 1 --port 8197
```

Fun needs one rollout worker per student rank. Match `native_urls` and `native_work_dirs` to the workers. Each can process up to 12 samples per update.

## Train the student

Wait for the four services to be ready. Use the same online config in every process. The trainer creates `output`, so choose a new directory for each run. The `--check` flag validates the configuration and input files without loading the models.

```bash
CFG="examples/$BACKBONE/cueduet.json"
python train.py --config "$CFG" --check
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc_per_node=2 train.py --config "$CFG"
```

## Paper presets

| `--method` | Initialization | Training signal | Examples | Global batch | Updates |
| --- | --- | --- | ---: | ---: | ---: |
| `warmup` | Base | Supervised text and speech | 5,475 | 32 | 172 |
| `sft` | Base | Supervised text and speech | 34,722 | 24 | 1,447 |
| `kd` | Base | Offline teacher-to-student KL | 34,722 | 24 | 1,447 |
| `opd` | Warm-up | Online JSD with uniform text weights | 29,247 | 24 | 1,219 |
| `cueduet` | Warm-up | Online JSD with cue-sensitive text weights | 29,247 | 24 | 1,219 |

For the standard OPD baseline, change `method` to `opd` and choose a new `output` before starting the services. For `sft` and `kd`, use a supervised manifest for the full set, leave `warmup` empty and run without services. KD additionally needs [offline teacher caches](data.md#offline-kd-caches).

The presets run for one epoch at a learning rate of `5e-5` with AdamW, zero weight decay, a cosine schedule with 5% learning-rate warm-up, BF16, gradient clipping at 1, and seed 42. LoRA uses rank 16, alpha 32, and zero dropout. MiniCPM-o also trains the semantic projector. Text and speech losses update separate parameter sets.

The text teacher scores each student-generated prefix with and without the cue. CueDuet computes detached weights from the full-vocabulary JSD. For the online text loss, the teacher retains its top 64 probabilities and distributes the remaining mass according to the detached student distribution. Speech supervision covers all 6,561 codec IDs and the stop decision.

The number of student ranks must divide the global batch size. Reduce `replay_microbatch` to lower memory use.

## Checkpoints

Training retains the latest verified recovery point at `output/recovery`. If an interrupted run has a recovery point, add `--resume` to the training command and keep the configuration, inputs, and world size unchanged. Only resume from your own trusted training state.

After checking the final weights, training writes `complete.json` and removes the recovery point, including optimizer, scheduler, and RNG state. Use `output/final` for [inference](../README.md#1-download-the-minicpm-o-weights). Fun stores a PEFT adapter. MiniCPM stores the trainable tensors in `trainable.safetensors`.
