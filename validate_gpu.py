"""Bounded GPU acceptance; synthetic labels test plumbing, never benchmark quality."""

import argparse
import json
from pathlib import Path
import tempfile
import time
import traceback

from cueduet.config import configure_runtime, read_config


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--audio", required=True)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    root = Path(a.output).resolve()
    root.mkdir(parents=True, exist_ok=False)
    cfg = read_config(a.config)
    cfg.update(method="sft", warmup="", output=str(root), replay_microbatch=1)
    configure_runtime(cfg)
    import torch
    from safetensors.torch import save_file

    torch.set_num_threads(4)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    device = torch.device("cuda", 0)
    if cfg["backbone"] == "fun":
        from cueduet.fun import Backend
    else:
        from cueduet.minicpm.backend import Backend
    checks = {
        "backbone": cfg["backbone"],
        "fixture": "real input audio, synthetic short labels; no quality claim",
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(),
        "checks": {},
    }
    begin = time.monotonic()

    def record(name, result):
        checks["checks"][name] = result
        (root / "progress.json").write_text(json.dumps(checks, indent=2))
        print(json.dumps({name: result}), flush=True)

    try:
        core = Backend(cfg, device).train()
        trainable = [p for p in core.parameters() if p.requires_grad]
        record(
            "load",
            {
                "passed": True,
                "trainable_parameters": sum(p.numel() for p in trainable),
                "peak_gib": torch.cuda.max_memory_allocated() / 2**30,
            },
        )
        row = {
            "sample_id": "acceptance-only",
            "audio": str(Path(a.audio).resolve()),
            "answer": "I hear you.",
            "speech_tokens": list(range(100, 150)),
            "transcript": "I am worried.",
            "emotion": "sad",
            "weight": 1.0,
        }
        opt = torch.optim.AdamW(trainable, lr=5e-5, weight_decay=0)

        def forward(stage="sft"):
            core.cfg["method"] = stage
            batch = core.prepare([row])[0][0]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                return core(batch)

        loss, metrics, text, speech = forward()
        parts = core.partitions()
        isolation = {}
        for own, other, term in [("text", "speech", text), ("speech", "text", speech)]:
            gs = torch.autograd.grad(
                term, parts[own] + parts[other], allow_unused=True, retain_graph=True
            )
            own_nonzero = sum(
                g is not None and bool(torch.count_nonzero(g)) for g in gs[: len(parts[own])]
            )
            cross_nonzero = sum(
                g is not None and bool(torch.count_nonzero(g)) for g in gs[len(parts[own]) :]
            )
            assert own_nonzero > 0 and cross_nonzero == 0, (own, own_nonzero, cross_nonzero)
            isolation[own] = {"own_nonzero": own_nonzero, "cross_nonzero": cross_nonzero}
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
        opt.step()
        opt.zero_grad(set_to_none=True)
        record(
            "sft_forward_backward_update",
            {
                "passed": True,
                "loss": float(loss.detach()),
                "grad_norm": float(norm),
                "isolation": isolation,
            },
        )
        del loss, text, speech, gs
        # On-disk weights, optimizer/RNG round-trip without retaining recovery artifacts.
        with tempfile.TemporaryDirectory(dir=root, prefix="roundtrip-") as directory:
            ckpt = Path(directory)
            core.save_model(ckpt)
            weights = {
                n: v.detach().cpu().clone() for n, v in core.named_parameters() if v.requires_grad
            }
            rng = torch.cuda.get_rng_state()
            cpu_rng = torch.get_rng_state()
            state_file = ckpt / "optimizer.pt"
            torch.save(opt.state_dict(), state_file)

            def update():
                loss, _, _, _ = forward()
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
                opt.step()
                opt.zero_grad(set_to_none=True)
                return float(loss.detach()), float(norm)

            uninterrupted = update()
            expected = {
                n: v.detach().cpu().clone() for n, v in core.named_parameters() if v.requires_grad
            }
            core.load_model(ckpt)
            assert {id(p) for p in trainable} == {
                id(p) for p in core.parameters() if p.requires_grad
            }, "Reload changed parameter identity/trainability"
            assert all(
                torch.equal(v.detach().cpu(), weights[n])
                for n, v in core.named_parameters()
                if v.requires_grad
            )
            opt.load_state_dict(torch.load(state_file, weights_only=True))
            torch.cuda.set_rng_state(rng)
            torch.set_rng_state(cpu_rng)
            resumed = update()
            difference = max(
                float((v.detach().cpu().float() - expected[n].float()).abs().max())
                for n, v in core.named_parameters()
                if v.requires_grad
            )
            worst = sorted(
                [
                    (
                        float((v.detach().cpu().float() - expected[n].float()).abs().max()),
                        n,
                        str(v.dtype),
                    )
                    for n, v in core.named_parameters()
                    if v.requires_grad
                ],
                reverse=True,
            )[:3]
            record(
                "weight_optimizer_rng_roundtrip",
                {
                    "passed": difference == 0 and uninterrupted == resumed,
                    "max_weight_difference": difference,
                    "loss_difference": abs(uninterrupted[0] - resumed[0]),
                    "gradient_norms": [uninterrupted[1], resumed[1]],
                    "worst_parameters": worst,
                },
            )
        # Synthetic normalized teacher targets test cache alignment and FKL, not teacher quality.
        with tempfile.TemporaryDirectory(dir=root, prefix="kd-") as directory:
            path = Path(directory) / "targets.safetensors"
            if cfg["backbone"] == "minicpm":
                tok = core.core.tokenizer
                text_eos = core.core.text_eos
                trajectory = tok.encode(row["answer"], add_special_tokens=False) + [text_eos]
                speech_trajectory = row["speech_tokens"] + [6561]
            else:
                trajectory = None
                captured = {}
                base = core.policy.get_base_model()

                def capture(branch):
                    def hook(module, args, kwargs):
                        labels = kwargs["labels"][0]
                        eos = 151645 if branch == "text" else 6562
                        ordinary = 151669 if branch == "text" else 6561
                        pos = torch.arange(len(labels), device=labels.device)
                        end = (labels == eos).nonzero().flatten()[0]
                        mask = ((labels >= 0) & (labels < ordinary) | (labels == eos)) & (
                            pos <= end
                        )
                        captured[branch] = labels[mask].cpu()

                    return hook

                handles = [
                    m.register_forward_pre_hook(capture(b), with_kwargs=True)
                    for b, m in [("text", base.language_model), ("speech", base.audio_invert_tower)]
                ]
                with torch.no_grad():
                    forward()
                for h in handles:
                    h.remove()
                trajectory = captured["text"].tolist()
                speech_trajectory = captured["speech"].tolist()
                text_eos = 151645
                assert trajectory == core.processor.tokenizer.encode(
                    row["answer"], add_special_tokens=False
                ) + [text_eos], "Native text labels must cover the complete answer and EOS"
                assert speech_trajectory == row["speech_tokens"] + [6562]
                for branch, module in [
                    ("text", base.language_model),
                    ("speech", base.audio_invert_tower),
                ]:
                    module.register_forward_pre_hook(core._capture(branch), with_kwargs=True)
                    module.register_forward_hook(core._replace_loss(branch), with_kwargs=True)
            n = len(trajectory)
            ids = torch.tensor(list(range(64)) + [text_eos]).expand(n, -1).clone()
            save_file(
                {
                    "text.trajectory": torch.tensor(trajectory),
                    "text.token_ids": ids,
                    "text.logprobs": torch.full((n, 65), 1 / 151644).log(),
                    "speech.trajectory": torch.tensor(speech_trajectory),
                    "speech.logprobs": torch.full((len(speech_trajectory), 6562), 1 / 6562).log(),
                },
                str(path),
            )
            row["teacher_cache"] = str(path)
            loss, _, text, speech = forward("kd")
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
            assert torch.isfinite(loss)
            record(
                "kd_forward_backward",
                {
                    "passed": True,
                    "loss": float(loss.detach()),
                    "grad_norm": float(norm),
                    "text_positions": n,
                    "speech_positions": len(speech_trajectory),
                },
            )
            opt.zero_grad(set_to_none=True)
        checks.update(
            passed=all(c["passed"] for c in checks["checks"].values()),
            scope="single-GPU SFT/KD branches, gradient isolation, exact short resume; online and inference require separate checks",
            seconds=time.monotonic() - begin,
        )
        (root / "complete.json").write_text(json.dumps(checks, indent=2))
    except BaseException:
        (root / f"failure-{time.time_ns()}.txt").write_text(traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
