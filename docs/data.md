# Data formats

Use one JSON object per line with a unique, nonempty string `sample_id` and an `audio` path. Relative audio and cache paths start at the manifest's directory. Absolute paths also work.

| Stage | Additional fields | Example |
| --- | --- | --- |
| `inference` | Optional `benchmark` | [inference.jsonl](../examples/inference.jsonl) |
| `warmup`, `sft` | `answer`, `speech_tokens` | [sft.jsonl](../examples/sft.jsonl) |
| `kd` | `answer`, `speech_tokens`, `teacher_cache` | [kd.jsonl](../examples/kd.jsonl) |
| `opd`, `cueduet` | `query`, `label_type`, `emotion` | [opd.jsonl](../examples/opd.jsonl) |

Run these examples from the repository root without downloading any assets.

```bash
python -m cueduet.data examples/inference.jsonl --stage inference --schema-only
python -m cueduet.data examples/sft.jsonl --stage warmup --schema-only
python -m cueduet.data examples/sft.jsonl --stage sft --schema-only
python -m cueduet.data examples/kd.jsonl --stage kd --schema-only
python -m cueduet.data examples/opd.jsonl --stage opd --schema-only
python -m cueduet.data examples/opd.jsonl --stage cueduet --schema-only
```

The examples use fictional IDs, file names, and short token sequences. Replace them with aligned inputs for [training](training.md). Preserve the split and row order for reproduction.

## Online training

The teacher reads the transcript in `query`. Set `label_type` to `emotion` or `age`. The field `emotion` holds the cue in both cases. For age, use `child`, `adult`, or `elderly`.

```json
{"sample_id":"age-01","audio":"audio/age-01.wav","query":"How do I get home if I miss the bus?","label_type":"age","emotion":"child"}
```

The student generates its reply from audio. No reference answer or offline speech tokens are required for OPD or CueDuet.

## Supervised and offline targets

`answer` is the assistant's response text. `speech_tokens` contains the matching response's codec content IDs, integers from 0 through 6560, without a start, end, or padding token. Use CosyVoice3 for Fun and CosyVoice2 for MiniCPM. Token IDs from different codecs are not interchangeable.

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
