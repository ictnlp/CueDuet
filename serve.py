"""Explicit foreground services. Choose devices with CUDA_VISIBLE_DEVICES."""

import argparse
import os
from pathlib import Path
import sys
import threading
from cueduet.config import read_config, resolve, configure_runtime


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("service", choices=["rollout", "text-teacher", "speech-teacher"])
    p.add_argument("--config", required=True)
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--kind", choices=["text", "speech"])
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--model")
    p.add_argument("--student-codec")
    p.add_argument("--cosy-config")
    a = p.parse_args()
    cfg = resolve(read_config(a.config))
    configure_runtime(cfg)
    if a.service == "rollout":
        if cfg["backbone"] == "fun":
            from cueduet.runtime.fun_native_service import main as run

            sys.argv = [
                sys.argv[0],
                "--base",
                cfg["base_model"],
                "--work-dir",
                cfg["native_work_dirs"][a.rank],
                "--port",
                str(a.port),
            ]
            if cfg.get("warmup"):
                sys.argv += ["--warmup", cfg["warmup"]]
        else:
            if not a.kind:
                p.error("MiniCPM rollout requires --kind")
            from cueduet.minicpm.rollout_server import main as run

            sys.argv = [sys.argv[0], a.kind, "--port", str(a.port)]
        run()
        return
    import torch
    from fastapi import FastAPI, Response
    from safetensors.torch import save_file
    import uvicorn

    (app, lock) = (FastAPI(), threading.Lock())
    torch.set_num_threads(4)
    model_path = a.model or (cfg.get("text_teacher") if a.service == "text-teacher" else None)
    if not model_path:
        p.error("Specify the teacher model directory")
    if a.service == "text-teacher":
        from transformers import AutoModelForCausalLM

        model = (
            AutoModelForCausalLM.from_pretrained(
                model_path, torch_dtype=torch.bfloat16, attn_implementation="flash_attention_2"
            )
            .cuda()
            .eval()
            .requires_grad_(False)
        )
        if cfg["backbone"] == "fun":
            from cueduet.runtime.fun_text_teacher import score
            from cueduet.runtime.text_protocol import pack

            @app.get("/v1/models")
            def models():
                return {"data": [{"id": "opd-fast-teacher"}]}

            @app.post("/score")
            def request(payload: dict):
                if (
                    payload["ordinary_vocab_size"] != 151669
                    or payload["text_eos_token_id"] != 151645
                ):
                    raise ValueError("Unexpected teacher vocabulary contract")
                with lock:
                    result = score(model, payload["entries"], "cuda")
                    return Response(pack(*result), media_type="application/octet-stream")
        else:
            from cueduet.runtime.mini_text_teacher import score

            @app.post("/score")
            def request(payload: dict):
                with lock:
                    result = score(model, payload["sequences"])
                    return save_bank(
                        payload,
                        {
                            f"{i}.{k}": v.clone().contiguous()
                            for (i, r) in enumerate(result)
                            for (k, v) in r.items()
                        },
                        len(result),
                    )
    elif cfg["backbone"] == "fun":
        if not a.student_codec:
            p.error("Fun speech teacher requires --student-codec for codec identity verification")
        import cueduet.runtime.fun_speech_teacher as teacher

        teacher.MODEL = Path(model_path).resolve()
        os.environ["CUEDUET_STUDENT_CODEC"] = str(Path(a.student_codec).resolve())
        scorer = teacher.Scorer(max_speech_tokens=8192)

        @app.post("/score_binary")
        def request(payload: dict):
            return Response(scorer.binary(payload), media_type="application/octet-stream")
    else:
        if not a.cosy_config:
            p.error("MiniCPM speech teacher requires the adapted CosyVoice2 YAML via --cosy-config")
        from hyperpyyaml import load_hyperpyyaml
        from cosyvoice.tokenizer.tokenizer import get_qwen_tokenizer

        with Path(a.cosy_config).open() as f:
            cv = load_hyperpyyaml(f)
        model = cv["llm"]
        model.load_state_dict(
            torch.load(Path(model_path) / "llm.pt", map_location="cpu", weights_only=True)
        )
        model = model.float().cuda().eval().requires_grad_(False)
        model.llm.model.config._attn_implementation = "sdpa"
        model.llm.model.model.config._attn_implementation = "sdpa"
        tok = get_qwen_tokenizer(
            str(Path(model_path) / "CosyVoice-BlankEN"),
            skip_special_tokens=True,
            version="cosyvoice2",
        )

        @app.post("/score")
        def request(payload: dict):
            result = {}
            with lock, torch.inference_mode():
                for i, row in enumerate(payload["sequences"]):
                    codes = row["codes"]
                    if (
                        not codes
                        or 6561 in codes[:-1]
                        or (not all((0 <= c <= 6561 for c in codes)))
                    ):
                        raise ValueError("Invalid codec trajectory")
                    text = torch.tensor([tok.encode(row["text"])], device="cuda")
                    prefix = torch.cat(
                        [
                            model.llm_embedding.weight[model.sos].view(1, 1, -1),
                            model.llm.model.model.embed_tokens(text),
                            model.llm_embedding.weight[model.task_id].view(1, 1, -1),
                        ],
                        1,
                    )
                    speech = torch.tensor([codes[:-1]], device="cuda", dtype=torch.long)
                    x = torch.cat([prefix, model.speech_embedding(speech)], 1)
                    hidden = model.llm(x, torch.tensor([x.shape[1]], device="cuda"))[0][
                        :, prefix.shape[1] - 1 :
                    ]
                    logits = model.llm_decoder(hidden).float()[0]
                    if logits.shape != (len(codes), 6564):
                        raise ValueError("CV2 teacher shape mismatch")
                    folded = torch.cat(
                        [logits[:, :6561], logits[:, 6561:].logsumexp(-1, keepdim=True)], -1
                    )
                    result[str(i)] = folded.log_softmax(-1).cpu().contiguous()
            return save_bank(payload, result, len(result))

    def save_bank(payload, tensors, count):
        path = Path(payload["output_path"]).resolve()
        root = Path(cfg["output"]).resolve() / "teacher_rpc"
        if path.parent != root or path.exists():
            raise ValueError(
                "Teacher output must be a new file in this run's private RPC directory"
            )
        save_file(tensors, path)
        return {"path": str(path), "count": count}

    @app.get("/health")
    def health():
        if a.service == "speech-teacher" and cfg["backbone"] == "fun":
            return scorer.health()
        return {
            "ready": True,
            "teacher": str(model_path),
            "student_independent": True,
            "jsd_source": "full_original_teacher_vocabulary",
        }

    uvicorn.run(app, host="127.0.0.1", port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
