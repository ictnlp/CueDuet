"""ID- and checkpoint-guarded inference. No judge/API scoring is performed."""

import argparse
from contextlib import closing
import fcntl
import json
from pathlib import Path
from cueduet.config import read_config, configure_runtime, fingerprint, file_hash
from cueduet.data import load_rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--mode", choices=["s2s", "s2t"], required=True)
    p.add_argument("--batch-size", type=int, default=12)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    a = p.parse_args()
    if not 0 <= a.shard < a.shards or a.batch_size < 1:
        p.error("Invalid shard or batch size")
    cfg = read_config(a.config)
    configure_runtime(cfg)
    rows = [dict(r, source_index=i) for (i, r) in enumerate(load_rows(a.manifest))][
        a.shard :: a.shards
    ]
    if a.mode != "s2t" and any((r.get("benchmark", "").lower() == "voicebench" for r in rows)):
        p.error("VoiceBench uses S2T: Fun S2T system prompt; MiniCPM native default template")
    weights = Path(a.checkpoint) / (
        "adapter_model.safetensors" if cfg["backbone"] == "fun" else "trainable.safetensors"
    )
    digest = file_hash(weights)
    identity = {
        "checkpoint_sha256": digest,
        "manifest_sha256": file_hash(a.manifest),
        "config_hash": fingerprint(cfg),
        "mode": a.mode,
        "shard": a.shard,
        "shards": a.shards,
        "batch_size": a.batch_size,
    }
    output = Path(a.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    target = output / f"results-{a.shard:03d}.jsonl"
    with (output / f"worker-{a.shard}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        meta = output / f"identity-{a.shard}.json"
        if meta.exists():
            if json.loads(meta.read_text()) != identity:
                raise ValueError("Output belongs to a different model/input/configuration")
        else:
            meta.write_text(json.dumps(identity, indent=2) + "\n")
        old = [json.loads(s) for s in target.read_text().splitlines()] if target.exists() else []
        done = {r["sample_id"] for r in old}
        if len(done) != len(old) or not done <= {r["sample_id"] for r in rows}:
            raise ValueError("Duplicate or unexpected existing result IDs")
        if any((r["checkpoint_sha256"] != digest for r in old)):
            raise ValueError("Mixed checkpoints in results")
        pending = [r for r in rows if r["sample_id"] not in done]
        if pending:
            from cueduet.inference import MiniInference, FunTextInference, FunSpeechInference

            cls = (
                MiniInference
                if cfg["backbone"] == "minicpm"
                else FunTextInference
                if a.mode == "s2t"
                else FunSpeechInference
            )
            if cls == FunSpeechInference and a.batch_size > 12:
                p.error("Fun S2S accelerated worker supports batches up to 12")
            with (
                closing(cls(cfg, a.checkpoint, a.mode)) as engine,
                target.open("a", buffering=1) as f,
            ):
                for start in range(0, len(pending), a.batch_size):
                    chunk = pending[start : start + a.batch_size]
                    generated = engine.generate(chunk)
                    if len(generated) != len(chunk):
                        raise ValueError("Incomplete generation batch")
                    for row, result in zip(chunk, generated):
                        if not result["response_text"].strip():
                            raise ValueError(f"Empty model response: {row['sample_id']}")
                        f.write(
                            json.dumps(
                                dict(row, **result, checkpoint_sha256=digest), ensure_ascii=False
                            )
                            + "\n"
                        )
                        done.add(row["sample_id"])
                    print(f"{len(done)}/{len(rows)}", flush=True)
        if done != {r["sample_id"] for r in rows}:
            raise RuntimeError("Incomplete ID coverage")
        (output / f"complete-{a.shard}.json").write_text(
            json.dumps(dict(identity, count=len(done)))
        )


if __name__ == "__main__":
    main()
