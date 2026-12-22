"""Public JSONL contract shared by both backbones."""

import argparse
import hashlib
import json
import os
from tempfile import TemporaryDirectory
import math
from pathlib import Path


def load_rows(path, stage="inference", check_files=True):
    path = Path(path).resolve()
    with path.open(encoding="utf-8") as f:
        return _load_rows(f, path, stage, check_files)


def _load_rows(f, path, stage, check_files):
    rows, seen = [], set()
    for line_number, line in enumerate(f, 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            for key in ("sample_id", "audio"):
                if not isinstance(row.get(key), str) or not row[key].strip():
                    raise ValueError(f"missing {key}")
            if row["sample_id"] in seen:
                raise ValueError("duplicate sample_id")
            seen.add(row["sample_id"])
            for key in ("audio", "teacher_cache"):
                if row.get(key):
                    p = Path(row[key]).expanduser()
                    p = (path.parent / p).resolve() if not p.is_absolute() else p.resolve()
                    if check_files and (not p.is_file()):
                        raise FileNotFoundError(p)
                    row[key] = str(p)
            if stage in ("opd", "cueduet"):
                if (
                    not isinstance(row.get("query"), str)
                    or not row["query"].strip()
                    or row.get("label_type") not in ("emotion", "age")
                ):
                    raise ValueError("OPD requires query, label_type and emotion")
                if not isinstance(row.get("emotion"), str) or not row["emotion"].strip():
                    raise ValueError("missing emotion/cue")
                if row["label_type"] == "age" and row["emotion"] not in (
                    "child",
                    "adult",
                    "elderly",
                ):
                    raise ValueError("unknown age cue")
            if stage in ("warmup", "sft", "kd"):
                codes = row.get("speech_tokens")
                if (
                    not isinstance(row.get("answer"), str)
                    or not row["answer"].strip()
                    or not isinstance(codes, list)
                    or not codes
                ):
                    raise ValueError("offline rows require answer and speech_tokens")
                if any((type(x) is not int or not 0 <= x < 6561 for x in codes)):
                    raise ValueError("speech_tokens must contain content IDs 0..6560, without EOS")
                if stage == "kd" and (not row.get("teacher_cache")):
                    raise ValueError("KD requires aligned teacher_cache")
            weight = float(row.get("sample_weight", 1.0))
            if not math.isfinite(weight) or weight <= 0:
                raise ValueError("sample_weight must be positive and finite")
            row.update(sample_weight=weight, effective_weight=weight)
            rows.append(row)
        except Exception as exc:
            raise ValueError(f"{path}:{line_number}: {exc}") from exc
    if not rows:
        raise ValueError("empty manifest")
    return rows


# One-based positions in the public JSONL, ordered by the original training manifests.
WARMUP_ROWS = 5475
ORDERED_ID_SHA256 = "9846c54031b52df9c6b5abd858a99dd60a9b71e9fc08177fccee039e090013d9"


def training_offsets(stream):
    indices = [int(s) - 1 for s in Path(__file__).with_name("train_order.txt").read_text().split()]
    offsets, ids = [], []
    while line := stream.readline():
        offsets.append(stream.tell() - len(line))
        ids.append(json.loads(line)["sample_id"])
    if sorted(indices) != list(range(len(ids))):
        raise ValueError("Training order and metadata.jsonl have different rows")
    digest = hashlib.sha256()
    for i in indices:
        digest.update((ids[i] + "\n").encode())
    if digest.hexdigest() != ORDERED_ID_SHA256:
        raise ValueError("Unexpected sample IDs or order. Use the released metadata.jsonl.")
    return [offsets[i] for i in indices]


def release_rows(root, stages):
    """Map the public audio-folder schema to stage-specific training inputs."""
    with (root / "metadata.jsonl").open("rb") as stream:
        offsets = training_offsets(stream)
        for stage in stages:
            warmup = stage == "warmup"
            subset = offsets[:WARMUP_ROWS] if warmup else offsets[WARMUP_ROWS:]
            for offset in subset:
                stream.seek(offset)
                r = json.loads(stream.readline())
                row = dict(
                    sample_id=r["sample_id"],
                    audio=r["query_file_name"],
                    sample_weight=r["sample_weight"],
                )
                if warmup:
                    row.update(answer=r["response_text"], response_audio=r["response_file_name"])
                else:
                    row.update(
                        query=r["query_text"], label_type=r["label_type"], emotion=r["label"]
                    )
                yield stage, row


def custom_rows(root, stages):
    for stage in stages:
        with (root / f"{stage}.jsonl").open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    yield stage, json.loads(line)


def prepare(root, backbone, output, tokenizer=None, opd_only=False, custom=False):
    """Build local training manifests. Only warm-up reads reference speech."""
    from .speech_tokens import speech_encoder

    root = Path(root).resolve()
    output = Path(output).resolve()
    stages = ["opd"] if opd_only else ["warmup", "opd"]
    output.mkdir(parents=True, exist_ok=True)
    for stage in stages:
        if (output / f"{stage}.jsonl").exists():
            raise FileExistsError(f"{stage}.jsonl already exists. Choose another --output.")

    def audio_path(name):
        if not isinstance(name, str) or not name.strip():
            raise ValueError("An audio file path is required")
        path = (root / name).resolve()
        if not path.is_file() or (not custom and not path.is_relative_to(root)):
            raise FileNotFoundError(f"Missing or invalid dataset file: {name}")
        return path

    source = custom_rows if custom else release_rows
    # Check all paths before doing expensive reply encoding.
    prepared = {stage: [] for stage in stages}
    for stage, row in source(root, stages):
        row["audio"] = os.path.relpath(audio_path(row.get("audio")), output)
        if stage == "warmup":
            if not isinstance(row.get("answer"), str) or not row["answer"].strip():
                raise ValueError("Warm-up requires a nonempty answer")
            row["response_audio"] = audio_path(row.get("response_audio"))
        prepared[stage].append(row)

    with TemporaryDirectory(dir=output) as tmp:
        for stage, rows in prepared.items():
            encoder = speech_encoder(backbone, tokenizer) if stage == "warmup" else None
            with (Path(tmp) / f"{stage}.jsonl").open("w", encoding="utf-8") as dest:
                for n, row in enumerate(rows, 1):
                    if encoder is not None:
                        row["speech_tokens"] = encoder(row.pop("response_audio"))
                        if n % 100 == 0:
                            print(f"Encoded {n}/{len(rows)} replies", flush=True)
                    dest.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        for stage in stages:
            path = Path(tmp) / f"{stage}.jsonl"
            with path.open(encoding="utf-8") as f:
                _load_rows(f, output / path.name, stage, True)
        for stage in stages:
            dest = output / f"{stage}.jsonl"
            os.link(Path(tmp) / dest.name, dest)
            print(dest)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", help="JSONL file to check, or a source directory for --prepare")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--stage", choices=["inference", "warmup", "sft", "kd", "opd", "cueduet"])
    mode.add_argument(
        "--prepare", choices=["minicpm", "fun"], help="Create training manifests from audio"
    )
    p.add_argument("--schema-only", action="store_true")
    p.add_argument("--custom", action="store_true", help="Read your own warmup.jsonl and opd.jsonl")
    p.add_argument("--output", type=Path, help="Destination for --prepare (default: data/BACKBONE)")
    p.add_argument("--tokenizer", type=Path, help="Override the backbone's ONNX speech tokenizer")
    p.add_argument("--opd-only", action="store_true", help="Skip warm-up and speech tokenization")
    a = p.parse_args()
    if a.prepare:
        if a.schema_only or (a.tokenizer and a.opd_only):
            p.error("--schema-only requires validation. --tokenizer requires warm-up.")
        if not a.opd_only:
            import torch

            torch.set_num_threads(1)
        prepare(
            a.manifest,
            a.prepare,
            a.output or Path("data") / a.prepare,
            tokenizer=a.tokenizer,
            opd_only=a.opd_only,
            custom=a.custom,
        )
        return
    if a.output or a.tokenizer or a.opd_only or a.custom:
        p.error("Use --prepare to create manifests")
    stage = a.stage or "inference"
    rows = load_rows(a.manifest, stage, not a.schema_only)
    print(json.dumps({"rows": len(rows), "unique_ids": len(rows), "stage": stage}))


if __name__ == "__main__":
    main()
