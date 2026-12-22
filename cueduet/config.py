"""Small, explicit configuration; no machine-specific defaults."""

import copy
import hashlib
import json
import os
from pathlib import Path


def read_config(path):
    path = Path(path).resolve()
    cfg = json.loads(path.read_text())
    if "extends" in cfg:
        base = read_config(path.parent / cfg.pop("extends"))
        base.update(cfg)
        cfg = base
    return cfg


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve(cfg, method=None):
    cfg = copy.deepcopy(cfg)
    if method:
        cfg["method"] = method
    method = cfg["method"]
    if method not in ("warmup", "sft", "kd", "opd", "cueduet"):
        raise ValueError(f"Unknown method: {method}")
    if cfg["backbone"] not in ("fun", "minicpm"):
        raise ValueError("backbone must be fun or minicpm")
    cfg["global_batch"] = 32 if method == "warmup" else 24
    paper_rows = {
        "warmup": 5475,
        "sft": 34722,
        "kd": 34722,
        "opd": 29247,
        "cueduet": 29247,
    }[method]
    count = cfg.get("expected_rows", paper_rows)
    if type(count) is not int or count < 1:
        raise ValueError("expected_rows must be a positive integer")
    cfg["expected_rows"] = count
    if type(cfg.get("start_from_base", False)) is not bool:
        raise ValueError("start_from_base must be a boolean")
    if cfg.get("start_from_base") and (cfg.get("warmup") or method not in ("opd", "cueduet")):
        raise ValueError("start_from_base requires an online method and an empty warmup path")
    cfg["expected_steps"] = (cfg["expected_rows"] + cfg["global_batch"] - 1) // cfg["global_batch"]
    if cfg.get("epochs", 1) != 1 or cfg.get("lr", 5e-05) != 5e-05:
        raise ValueError("The paper preset fixes one epoch and lr=5e-5")
    return cfg


def configure_runtime(cfg):
    """Called before importing a model backend or worker."""
    os.environ["FLASH_ATTENTION_DETERMINISTIC"] = "1"
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    mapping = {
        "base_model": "CUEDUET_BASE_MODEL",
        "output": "CUEDUET_RUN_DIR",
        "text_export": "CUEDUET_TEXT_EXPORT",
        "speech_export": "CUEDUET_SPEECH_EXPORT",
        "text_rollout_url": "CUEDUET_TEXT_ROLLOUT_URL",
        "speech_rollout_url": "CUEDUET_SPEECH_ROLLOUT_URL",
    }
    for key, env in mapping.items():
        if cfg.get(key):
            os.environ[env] = str(cfg[key])
    os.environ["MINICPM_TRAIN_SEED"] = str(cfg.get("seed", 42))
    os.environ["MINICPM_DUAL_TEXT_WEIGHT"] = (
        "uniform" if cfg["method"] == "opd" else "pure_r_uncapped"
    )
    os.environ["MINICPM_DUAL_SPEECH_DIVERGENCE"] = "jsd"
    if cfg.get("native_urls"):
        os.environ["FUN_NATIVE_URLS"] = ",".join(cfg["native_urls"])
        os.environ["FUN_NATIVE_WORK_DIRS"] = ",".join(cfg["native_work_dirs"])
    if cfg.get("base_model"):
        os.environ["FUN_NATIVE_EXPECTED_BASE"] = str(Path(cfg["base_model"]).resolve())
    if cfg.get("warmup"):
        os.environ["FUN_NATIVE_EXPECTED_WARMUP"] = str(Path(cfg["warmup"]).resolve())
    else:
        os.environ.pop("FUN_NATIVE_EXPECTED_WARMUP", None)


def required_path(cfg, key):
    if not cfg.get(key):
        raise ValueError(f"Fill {key!r} in your configuration")
    path = Path(cfg[key]).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(path)
    return path
