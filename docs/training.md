# Training CueDuet

Start with the [installation instructions](../README.md#installation) and a [manifest](data.md) for the selected stage. Run commands from the repository root.

## Choose a method

| `--method` | Initialization | Training signal | Examples | Global batch | Updates |
| --- | --- | --- | ---: | ---: | ---: |
| `warmup` | Base | Supervised text and speech | 5,475 | 32 | 172 |
| `sft` | Base | Supervised text and speech | 34,722 | 24 | 1,447 |
| `kd` | Base | Offline teacher-to-student KL | 34,722 | 24 | 1,447 |
| `opd` | Warm-up | Online JSD with uniform text weights | 29,247 | 24 | 1,219 |
| `cueduet` | Warm-up | Online JSD with cue-sensitive text weights | 29,247 | 24 | 1,219 |

The training entry point enforces the paper's split sizes, one epoch, and a learning rate of `5e-5`. Use the schema checker for smaller example manifests. Both online methods start independently from the same warm-up checkpoint.

The presets use AdamW, zero weight decay, a cosine schedule with 5% learning-rate warm-up, BF16, gradient clipping at 1, and seed 42. LoRA uses rank 16, alpha 32, and zero dropout. MiniCPM-o also trains the semantic projector. Text and speech losses update separate parameter sets.

The text teacher scores each student-generated prefix with and without the cue. CueDuet computes detached weights from the full-vocabulary JSD. For the online text loss, the teacher retains its top 64 probabilities and distributes the remaining mass according to the detached student distribution. Speech supervision covers all 6,561 codec IDs and the stop decision.

## Configure a run

Copy [fun.json](../configs/fun.json) or [minicpm.json](../configs/minicpm.json) to `configs/local.json`. This local file is ignored by Git. Set these fields before running training.

| Field | Value |
| --- | --- |
| `base_model` | Local base checkpoint directory for the selected backbone |
| `method` | One method from the table |
| `manifest` | Path to that method's JSONL file |
| `output` | A new directory for this run, for example `runs/warmup` |
| `warmup` | Empty for offline methods and warm-up. For online methods, use the matched `runs/warmup/final` |
| `text_teacher` | Local Qwen3-8B directory for online methods |

Use a single host with GPUs for the student processes and, for online training, the additional services. The number of student processes must divide the global batch. Adjust `replay_microbatch` to fit student memory.

## Warm-up and offline baselines

For CueDuet, start with the warm-up split, an empty `warmup` field, and `output` set to `runs/warmup`. The first command checks the manifest, row count, and required paths without loading a model.

```bash
python train.py --config configs/local.json --method warmup --check
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc_per_node=2 \
  train.py --config configs/local.json --method warmup
```

To train an offline baseline, select `sft` or `kd` in both commands, change the manifest and output directory, and leave `warmup` empty. KD requires [aligned teacher caches](data.md#offline-kd-caches). These stages run without teacher or rollout services.

## Online services

For online training, add [CosyVoice](https://github.com/FunAudioLLM/CosyVoice) and its Matcha-TTS submodule to the speech teacher's environment.

```bash
export PYTHONPATH="/path/to/CosyVoice:/path/to/CosyVoice/third_party/Matcha-TTS${PYTHONPATH:+:$PYTHONPATH}"
```

Switch the config to `cueduet` or `opd`. Set `manifest`, `warmup`, `text_teacher`, and a fresh `output`, such as `runs/cueduet`. Start **only the services for your backbone**. Each service runs in the foreground in a separate terminal with the same environment, working directory, and configuration.

The GPU numbers below illustrate one placement with student GPUs 0 and 1. Adjust them for available memory. Services bind to loopback and use local files for some transfers. Keep service ports and URLs in sync. Restart services before switching runs or resuming from an earlier policy.

### Fun-Audio-Chat

Use Qwen3-8B and the adapted CosyVoice3 speech teacher (epoch 3). Its directory must contain `llm.pt`, `CosyVoice-BlankEN/`, `vllm-opd/`, and `speech_tokenizer_v3.onnx`. The teacher verifies that its tokenizer matches the student's ONNX file.

```bash
CUDA_VISIBLE_DEVICES=2 python serve.py text-teacher --config configs/local.json --port 8130

CUDA_VISIBLE_DEVICES=3 python serve.py speech-teacher --config configs/local.json \
  --port 8140 --model /path/to/adapted-cv3 \
  --student-codec /path/to/Fun-CosyVoice3-0.5B-2512/speech_tokenizer_v3.onnx

CUDA_VISIBLE_DEVICES=4 python serve.py rollout --config configs/local.json --rank 0 --port 8196

CUDA_VISIBLE_DEVICES=5 python serve.py rollout --config configs/local.json --rank 1 --port 8197
```

Use one rollout worker per local student rank. Each worker requires a distinct entry in `native_urls` and `native_work_dirs`. Keep these work directories separate from the training output. Each worker handles at most 12 samples per update, so the online batch of 24 needs at least two ranks.

### MiniCPM-o

Export the base model once into a new directory. This step is shared by online training and inference.

```bash
python export.py --config configs/local.json --output models/minicpm-export
```

Set `text_export` to `models/minicpm-export/text` and `speech_export` to `models/minicpm-export/speech`. Set `output` to a run-specific directory shared by clients and services. For inference, use a separate working directory such as `runs/mini-infer` and keep it distinct from the training run. The `--output` option of `infer.py` sets the predictions directory.

Start the two shared rollout services. S2T inference needs only the text service.

```bash
CUDA_VISIBLE_DEVICES=2 python serve.py rollout --config configs/local.json --kind text --port 8226

CUDA_VISIBLE_DEVICES=3 python serve.py rollout --config configs/local.json --kind speech --port 8227
```

For **online training only**, also start Qwen3-8B and the adapted CosyVoice2 speech teacher (epoch 10). Its directory must contain `llm.pt` and `CosyVoice-BlankEN/`. Supply the matching YAML configuration.

```bash
CUDA_VISIBLE_DEVICES=4 python serve.py text-teacher --config configs/local.json --port 8216

CUDA_VISIBLE_DEVICES=5 python serve.py speech-teacher --config configs/local.json \
  --port 8217 --model /path/to/adapted-cv2 --cosy-config /path/to/cosyvoice2.yaml
```

## Train the online student

Wait until the services are ready. Each service provides a `/health` endpoint. Use a fresh output directory and the same config as the services.

```bash
python train.py --config configs/local.json --method cueduet --check
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc_per_node=2 \
  train.py --config configs/local.json --method cueduet
```

For standard OPD, use `opd` in the configuration and commands. Maintain the same warm-up checkpoint and use a new output path.

## Checkpoints

Training retains the latest verified recovery point at `output/recovery`. If an interrupted run has a recovery point, add `--resume` to the training command and keep the configuration, inputs, and world size unchanged. Only resume from your own trusted training state.

After checking the final weights, training writes `complete.json` and removes the recovery point, including optimizer, scheduler, and RNG state. Use `output/final` for [inference](../README.md#inference-and-decoding). Fun stores a PEFT adapter. MiniCPM stores the trainable tensors in `trainable.safetensors`.
