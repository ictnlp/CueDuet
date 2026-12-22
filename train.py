"""One direct DDP entry point; no campaign launcher or subprocess queue."""

import argparse
import contextlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import time
from cueduet.config import configure_runtime, fingerprint, read_config, required_path, resolve
from cueduet.data import load_rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--method", choices=["warmup", "sft", "kd", "opd", "cueduet"])
    p.add_argument("--resume", action="store_true")
    p.add_argument(
        "--check", action="store_true", help="Validate configuration/data without loading a model"
    )
    a = p.parse_args()
    cfg = resolve(read_config(a.config), a.method)
    rows = load_rows(required_path(cfg, "manifest"), cfg["method"])
    if len(rows) != cfg["expected_rows"]:
        raise ValueError(
            f"Training configuration requires {cfg['expected_rows']} rows, got {len(rows)}"
        )
    if not cfg.get("output"):
        raise ValueError("Set output to a new, task-owned directory")
    required_path(cfg, "base_model")
    if cfg["method"] in ("opd", "cueduet"):
        if not cfg.get("start_from_base"):
            warmup = required_path(cfg, "warmup")
            names = (
                ["trainable.safetensors"]
                if cfg["backbone"] == "minicpm"
                else ["adapter_config.json", "adapter_model.safetensors"]
            )
            for name in names:
                if not (warmup / name).is_file():
                    raise FileNotFoundError(warmup / name)
        required_path(cfg, "text_teacher")
    elif cfg.get("warmup"):
        raise ValueError("Offline/warmup methods must start from the original base; clear warmup")
    if a.check:
        print(json.dumps(cfg, indent=2))
        return
    configure_runtime(cfg)
    import numpy as np
    import torch
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP
    from torch.utils.data import DataLoader, DistributedSampler
    from transformers import get_cosine_schedule_with_warmup

    (rank, world, local) = (
        int(os.environ.get(k, d))
        for (k, d) in (("RANK", "0"), ("WORLD_SIZE", "1"), ("LOCAL_RANK", "0"))
    )
    if cfg["global_batch"] % world:
        raise ValueError("World size must divide the global batch")
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    if world > 1:
        dist.init_process_group("nccl")
    barrier = dist.barrier if world > 1 else lambda: None
    output = Path(cfg["output"]).resolve()
    if rank == 0:
        if a.resume:
            old = json.loads((output / "config.json").read_text())
            if fingerprint(old) != fingerprint(cfg):
                raise ValueError("Resume configuration differs")
            if (output / "complete.json").exists():
                raise ValueError("Already complete; refusing duplicate training")
        else:
            output.mkdir(parents=True, exist_ok=False)
            (output / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    barrier()
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    torch.cuda.manual_seed_all(cfg["seed"])
    if cfg["backbone"] == "fun":
        from cueduet.fun import Backend
    else:
        from cueduet.minicpm.backend import Backend
    core = Backend(cfg, device)
    if cfg["backbone"] == "minicpm" and cfg.get("warmup"):
        core.load_model(required_path(cfg, "warmup"))
    optimizer = torch.optim.AdamW(
        [p for p in core.parameters() if p.requires_grad], lr=cfg["lr"], weight_decay=0
    )
    sampler = DistributedSampler(rows, world, rank, shuffle=True, seed=cfg["seed"], drop_last=False)
    loader = DataLoader(
        rows,
        batch_size=cfg["global_batch"] // world,
        sampler=sampler,
        collate_fn=list,
        num_workers=0,
        generator=torch.Generator().manual_seed(cfg["seed"]),
    )
    if len(loader) != cfg["expected_steps"]:
        raise ValueError("Unexpected optimizer step count")
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, math.ceil(0.05 * len(loader)), len(loader)
    )
    start = 0
    if a.resume:
        recovery = output / "recovery"
        core.load_model(recovery)
        state = torch.load(
            recovery / f"state-rank{rank}.pt", map_location="cpu", weights_only=False
        )
        if state["world"] != world:
            raise ValueError("Exact continuation requires the same world size")
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        random.setstate(state["python_rng"])
        np.random.set_state(state["numpy_rng"])
        torch.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        start = state["step"]
        if hasattr(core, "core") and hasattr(core.core, "rollout_version"):
            core.core.rollout_version += start
            if core.core.fast_rollout is not None:
                core.core.fast_rollout.counter = state["rollout_counter"]
    model = DDP(core, device_ids=[local], find_unused_parameters=False) if world > 1 else core
    core.train()

    def save(step, final=False):
        dest = output / ("final.pending" if final else "recovery.pending")
        if rank == 0:
            dest.mkdir(exist_ok=False)
            core.save_model(dest)
            (dest / "step.json").write_text(
                json.dumps({"step": step, "config_hash": fingerprint(cfg)})
            )
        barrier()
        if not final:
            torch.save(
                {
                    "step": step,
                    "world": world,
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "python_rng": random.getstate(),
                    "numpy_rng": np.random.get_state(),
                    "torch_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state(),
                    "rollout_counter": getattr(
                        getattr(getattr(core, "core", None), "fast_rollout", None), "counter", 0
                    ),
                },
                dest / f"state-rank{rank}.pt",
            )
        barrier()
        if rank == 0:
            from safetensors.torch import load_file

            files = list(dest.glob("*.safetensors"))
            if not files or not all(
                (torch.isfinite(t).all() for f in files for t in load_file(f).values())
            ):
                raise ValueError("Saved weights failed validation; previous recovery is retained")
            target = output / ("final" if final else "recovery")
            if target.exists():
                target.rename(output / "recovery.previous")
            dest.rename(target)
            previous = output / "recovery.previous"
            if previous.exists():
                shutil.rmtree(previous)
            if final:
                (output / "complete.json").write_text(
                    json.dumps({"steps": step, "weights_verified": True})
                )
                if (output / "recovery").exists():
                    shutil.rmtree(output / "recovery")
        barrier()

    try:
        for index, rows in enumerate(loader):
            if index < start:
                continue
            tick = time.monotonic()
            optimizer.zero_grad(set_to_none=True)
            batches = core.prepare(rows)
            (loss_value, stats) = (0.0, {})
            for i, (batch, fraction) in enumerate(batches):
                sync = (
                    model.no_sync()
                    if world > 1 and i < len(batches) - 1
                    else contextlib.nullcontext()
                )
                with sync, torch.autocast("cuda", dtype=torch.bfloat16):
                    (loss, metrics, text, speech) = model(batch)
                    if not torch.isfinite(loss):
                        raise FloatingPointError("Non-finite loss")
                    if world == 1 and index == start and i == 0:
                        parts = core.partitions()
                        for own, other, term in (
                            ("text", "speech", text),
                            ("speech", "text", speech),
                        ):
                            gs = torch.autograd.grad(
                                term,
                                parts[own] + parts[other],
                                allow_unused=True,
                                retain_graph=True,
                            )
                            (own_g, cross) = (gs[: len(parts[own])], gs[len(parts[own]) :])
                            if not any((g is not None and torch.count_nonzero(g) for g in own_g)):
                                raise RuntimeError(f"{own} branch has no gradient")
                            if any((g is not None and torch.count_nonzero(g) for g in cross)):
                                raise RuntimeError(f"{own} loss crosses into {other}")
                    (loss * fraction).backward()
                    loss_value += float(loss.detach()) * fraction
                    for k, v in metrics.items():
                        stats[k] = stats.get(k, 0.0) + float(v) * fraction
            norm = torch.nn.utils.clip_grad_norm_(core.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            core.finish()
            if rank == 0:
                row = dict(
                    step=index + 1,
                    loss=loss_value,
                    grad_norm=float(norm),
                    lr=scheduler.get_last_lr()[0],
                    seconds=time.monotonic() - tick,
                    **{k: v for (k, v) in stats.items() if k != "loss"},
                )
                with (output / "metrics.jsonl").open("a") as f:
                    f.write(json.dumps(row, allow_nan=False) + "\n")
                print(
                    json.dumps({k: row[k] for k in ("step", "loss", "grad_norm", "seconds")}),
                    flush=True,
                )
            if (index + 1) % cfg.get("save_every", 250) == 0:
                save(index + 1)
        save(len(loader), final=True)
    except BaseException:
        import traceback

        with (output / f"failure-rank{rank}-{time.time_ns()}.log").open("x") as f:
            traceback.print_exc(file=f)
        raise
    finally:
        if cfg["backbone"] == "minicpm" and core.core.fast_rollout is not None:
            core.core.fast_rollout.close()
        if world > 1 and (not __import__("sys").exc_info()[0]):
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
