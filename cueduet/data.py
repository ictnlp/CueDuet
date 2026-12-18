"""Public JSONL contract shared by both backbones."""

import argparse
import json
import math
from pathlib import Path


def load_rows(path, stage="inference", check_files=True):
    path = Path(path).resolve()
    (rows, seen) = ([], set())
    for line_number, line in enumerate(path.read_text().splitlines(), 1):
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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("manifest")
    p.add_argument(
        "--stage",
        choices=["inference", "warmup", "sft", "kd", "opd", "cueduet"],
        default="inference",
    )
    p.add_argument("--schema-only", action="store_true")
    a = p.parse_args()
    rows = load_rows(a.manifest, a.stage, not a.schema_only)
    print(json.dumps({"rows": len(rows), "unique_ids": len(rows), "stage": a.stage}))


if __name__ == "__main__":
    main()
