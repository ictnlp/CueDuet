# Data preparation

## CueDuet on Hugging Face

[ICTNLP/CueDuet-Dataset](https://huggingface.co/datasets/ICTNLP/CueDuet-Dataset) has one `train` split. Download it once, then choose the student you want to train.

```bash
hf download ICTNLP/CueDuet-Dataset --repo-type dataset --local-dir data/CueDuet
python -m cueduet.data data/CueDuet --prepare "$BACKBONE"
```

The [training order](../cueduet/train_order.txt) lists one-based row numbers in `metadata.jsonl`. The loader checks the ordered sample IDs before writing either manifest. Keep the downloaded index in its original order.

| Local manifest | Emotion | Age | Training target |
| --- | ---: | ---: | --- |
| `warmup.jsonl` | 4,000 | 1,475 | Reference text and speech |
| `opd.jsonl` | 20,000 | 9,247 | Student replies scored by the teachers |

The files go to `data/minicpm/` or `data/fun/`. Preparation references the original WAV files in place. Pass `--output` to choose a fresh directory. If you already have a warm-up checkpoint or are starting OPD from the base model, add `--opd-only` to skip reading reply audio.

### Speech tokens

The preparation command extracts speech targets from reference replies **once, before warm-up**. It resamples audio to 16 kHz, computes 128-bin Whisper log-Mel features, and runs the student's 25 Hz ONNX tokenizer on CPU. The resulting `speech_tokens` are content IDs from 0 to 6560. The trainer supplies the boundary tokens.

| Backbone | Default tokenizer |
| --- | --- |
| MiniCPM-o 4.5 | `models/MiniCPM-o-4_5/assets/token2wav/speech_tokenizer_v2_25hz.onnx` |
| Fun-Audio-Chat-8B | `models/Fun-CosyVoice3/speech_tokenizer_v3.onnx` |

Use `--tokenizer PATH` to override the file location. Each backbone needs its own warm-up tokens. See [backbone setup](training.md#backbone-setup) for downloads.

## Custom data

Create `data/custom/` with the following two JSONL files. Give each row a unique `sample_id` within its file. Relative paths start at the JSONL file’s directory. Absolute paths also work. An optional positive `sample_weight` defaults to 1.

**`warmup.jsonl`** pairs the input audio with a reference reply and its transcript.

```json
{"sample_id":"w1","audio":"audio/q1.wav","answer":"We can work through it together.","response_audio":"audio/a1.wav"}
```

**`opd.jsonl`** pairs the input audio with the user’s transcript and a cue. Teachers use the transcript and cue. The student hears only the audio.

```jsonl
{"sample_id":"o1","audio":"audio/q2.wav","query":"I missed my train.","label_type":"emotion","emotion":"sad"}
{"sample_id":"o2","audio":"audio/q3.wav","query":"How do I get home if I miss the bus?","label_type":"age","emotion":"child"}
```

The `emotion` key holds the cue in both cases. Use `child`, `adult` or `elderly` for age. The emotion labels in CueDuet are `angry`, `disgusted`, `fearful`, `happy`, `neutral`, `sad` and `surprised`.

```bash
python -m cueduet.data data/custom --prepare "$BACKBONE" --custom
```

For OPD alone, supply only `opd.jsonl` and append `--opd-only`. Set `expected_rows` to your actual line count in each corresponding stage config. The trainer checks this count and derives the number of updates. For example, a MiniCPM-o warm-up config for 320 custom training pairs can inherit the preset. Save it in `configs/local.json`.

```json
{
  "extends": "../examples/minicpm/warmup.json",
  "expected_rows": 320,
  "output": "runs/custom-warmup"
}
```

Use `python train.py --config configs/local.json --check` to validate it. Point the online config’s `warmup` at `runs/custom-warmup/final` and choose a new `output`.

## Batch inference

Use one JSON object per recording, with paths relative to the manifest. Save this example as `data/eval.jsonl`.

```json
{"sample_id":"q1","audio":"audio/q1.wav"}
```

With the [MiniCPM services](../README.md#2-start-the-services) running, replace `--audio` with `--manifest`.

```bash
CUDA_VISIBLE_DEVICES=0 python infer.py --config configs/minicpm.json \
  --checkpoint models/CueDuet --manifest data/eval.jsonl --output runs/batch
```

`results-000.jsonl` stores text and generated tokens. `audio-000/decoded.jsonl` maps sample IDs to WAVs. Rerunning the same command resumes completed work. Keep the input recordings unchanged and use a fresh directory if the checkpoint, audio, or manifest changes.

For previously saved tokens, decode without starting the generation services.

```bash
python infer.py --tokens runs/batch/results-000.jsonl --backbone minicpm \
  --base-model models/MiniCPM-o-4_5 --output runs/decoded
```

## Prepared training files

To use precomputed targets, point `manifest` directly at a file in the trainer's format. [Warm-up or SFT](../examples/sft.jsonl) needs `answer` and `speech_tokens`. [OPD](../examples/opd.jsonl) uses the same fields as the custom OPD input. The [KD example](../examples/kd.jsonl) adds `teacher_cache`.

```bash
python -m cueduet.data examples/sft.jsonl --stage warmup --schema-only
python -m cueduet.data examples/opd.jsonl --stage cueduet --schema-only
```

### Offline KD caches

Each `teacher_cache` points to a safetensors file aligned with the exact student history. Prepare it in advance. The training code checks trajectory alignment when computing the loss.

| Tensor | Shape | Contents |
| --- | --- | --- |
| `text.trajectory` | `[T]` | Response text IDs including EOS |
| `text.token_ids` | `[T, 65]` | 64 distinct non-EOS IDs followed by EOS |
| `text.logprobs` | `[T, 65]` | Original log probabilities under the full teacher distribution |
| `speech.trajectory` | `[S]` | Codec content IDs including EOS |
| `speech.logprobs` | `[S, 6562]` | Normalized log probabilities for all content IDs and one final EOS column |

The text loss puts the remaining probability mass in a residual bucket. Do not renormalize the 65 stored text probabilities. Both trajectories include the final stop decision.

| Backbone | Text EOS | Speech EOS |
| --- | --- | --- |
| Fun-Audio-Chat | `151645` | `6562` |
| MiniCPM-o | `<\|tts_eos\|>` | `6561` |

MiniCPM's extra `<|im_end|>` receives supervised cross-entropy during warm-up and SFT. Exclude it from the KD text trajectory.
