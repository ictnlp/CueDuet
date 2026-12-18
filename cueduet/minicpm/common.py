import json
import os
from pathlib import Path
from cueduet.config import file_hash as sha  # noqa: F401 - shared client/server export

BASE = Path(os.environ.get("CUEDUET_BASE_MODEL", "models/MiniCPM-o-4.5"))
OUT = Path(os.environ.get("CUEDUET_RUN_DIR", "runs/minicpm"))
EXPORTS = {
    k: Path(os.environ.get(f"CUEDUET_{k.upper()}_EXPORT", str(OUT / f"{k}_export")))
    for k in ("text", "speech")
}
URLS = {
    k: os.environ.get(f"CUEDUET_{k.upper()}_ROLLOUT_URL", f"http://127.0.0.1:{p}")
    for (k, p) in (("text", 8226), ("speech", 8227))
}


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
