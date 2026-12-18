"""Same-policy cross-rank rendezvous; one vLLM invocation for the entire step.

Different policy versions can NEVER share a batch. A missing rank fails closed.
Engine access stays serialized for safe LoRA replacement, but requests are not.
"""

import argparse, json, time, threading, queue, traceback
from concurrent.futures import Future
from safetensors.torch import load_file
from .common import os, Path, OUT, EXPORTS, sha


def main():
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    from fastapi import FastAPI
    import uvicorn

    p = argparse.ArgumentParser()
    p.add_argument("kind", choices=["text", "speech"])
    p.add_argument("--port", type=int)
    a = p.parse_args()
    speech = a.kind == "speech"
    port = a.port or (8227 if speech else 8226)
    kw = {}
    if speech:
        kw["logits_processors"] = [__package__ + ".native_sampler:NativeSpeechProcessor"]
    engine = LLM(
        model=str(EXPORTS[a.kind]),
        skip_tokenizer_init=True,
        dtype="bfloat16",
        enable_prompt_embeds=True,
        tensor_parallel_size=1,
        gpu_memory_utilization=float(
            os.environ.get("CUEDUET_ROLLOUT_MEMORY_FRACTION", "0.18" if speech else "0.55")
        ),
        enable_prefix_caching=False,
        enable_lora=True,
        max_lora_rank=16,
        max_loras=1,
        max_cpu_loras=1,
        max_num_seqs=24,
        max_model_len=4096,
        max_num_batched_tokens=8192,
        max_logprobs=-1,
        async_scheduling=os.environ.get("MINICPM_ASYNC_SCHEDULING") == "1",
        compilation_config={"cudagraph_capture_sizes": [1, 2, 4, 8, 16, 24]},
        disable_log_stats=True,
        seed=int(os.environ.get("MINICPM_TRAIN_SEED", "42")),
        **kw,
    )
    state = dict(version=-1, hash=None, adapter=None)
    app = FastAPI()
    jobs = queue.Queue()

    def contained(path):
        p = Path(path).resolve()
        assert p.is_relative_to(OUT.resolve()), "Outside run directory"
        return p

    def execute(group):
        start = time.time()
        request = group[0][0]
        version = int(request["version"])
        expected = int(request.get("group_size", 1))
        assert len(group) == expected
        assert len({r.get("rank", 0) for (r, f, t) in group}) == expected, "Duplicate rank"
        assert all(
            (
                (r["version"], r["adapter_sha256"], r.get("group_size", 1), bool(r.get("probe")))
                == (version, request["adapter_sha256"], expected, bool(request.get("probe")))
                for (r, f, t) in group
            )
        ), "Mixed policies"
        digest = request["adapter_sha256"]
        folder = contained(request["adapter_path"])
        assert version >= state["version"], "Stale policy version"
        if version == state["version"]:
            assert digest == state["hash"], "Changed policy without version increment"
        else:
            for r, f, t in group:
                assert sha(contained(r["adapter_path"]) / "adapter_model.safetensors") == digest
            if state["adapter"] is not None:
                engine.llm_engine.remove_lora(state["adapter"].lora_int_id)
            adapter = LoRARequest(f"{a.kind}-{version}", version + 1, str(folder))
            assert engine.llm_engine.add_lora(adapter)
            assert version + 1 in engine.llm_engine.list_loras()
            state.update(version=version, hash=digest, adapter=adapter)
        synced = time.time()
        prompts = []
        params = []
        sizes = []
        for r, f, t in group:
            data = load_file(str(contained(r["prefixes"])))
            sizes.append(len(data))
            probe = bool(r.get("probe"))
            for i in range(len(data)):
                prompts.append(dict(prompt_embeds=data[str(i)]))
                options = dict(
                    temperature=0.0 if probe else float(r.get("temperature", 1.0)),
                    top_p=1.0,
                    top_k=-1,
                    detokenize=False,
                    max_tokens=1 if probe else r["max_tokens"],
                    seed=r["seeds"][i] if "seeds" in r else r["seed"] + i,
                    stop_token_ids=[6561] if speech else [r["eos"]],
                    ignore_eos=probe,
                    logprobs=(-1 if speech else 64) if probe else None,
                )
                if speech:
                    options["extra_args"] = dict(native_speech=not probe)
                else:
                    options["allowed_token_ids"] = list(range(151643)) + [r["eos"]]
                params.append(SamplingParams(**options))
        outputs = engine.generate(prompts, params, lora_request=state["adapter"], use_tqdm=False)
        ended = time.time()
        offset = 0
        for (r, f, t), size in zip(group, sizes):
            result = []
            probe = bool(r.get("probe"))
            eos = 6561 if speech else r["eos"]
            for output in outputs[offset : offset + size]:
                o = output.outputs[0]
                tokens = list(o.token_ids)
                if not probe:
                    assert tokens and eos not in tokens[:-1]
                    assert tokens[-1] == eos or len(tokens) == r["max_tokens"], (
                        o.finish_reason,
                        len(tokens),
                    )
                    if speech:
                        assert tokens[-1] != eos or len(tokens) >= 51
                row = dict(tokens=tokens, finish_reason=o.finish_reason)
                if probe:
                    row["logprobs"] = {str(k): v.logprob for (k, v) in o.logprobs[0].items()}
                result.append(row)
            offset += size
            f.set_result(
                dict(
                    version=version,
                    adapter_sha256=digest,
                    results=result,
                    merged_batch=len(prompts),
                    rendezvous_seconds=start - t,
                    sync_seconds=synced - start,
                    generate_seconds=ended - synced,
                )
            )
        print(
            json.dumps(
                dict(
                    kind=a.kind,
                    version=version,
                    batch=len(prompts),
                    rank_batches=sizes,
                    probe=probe,
                    tokens=[len(o.outputs[0].token_ids) for o in outputs],
                    seconds=ended - start,
                    sync_seconds=synced - start,
                    generate_seconds=ended - synced,
                )
            ),
            flush=True,
        )

    def worker():
        while True:
            first = jobs.get()
            group = [first]
            try:
                for _ in range(int(first[0].get("group_size", 1)) - 1):
                    group.append(jobs.get(timeout=120))
                execute(group)
            except BaseException as exc:
                traceback.print_exc()
                for r, f, t in group:
                    if not f.done():
                        f.set_exception(exc)

    threading.Thread(target=worker, daemon=True).start()

    @app.get("/health")
    def health():
        return dict(ready=True, kind=a.kind, version=state["version"], max_batch=24)

    @app.post("/generate")
    def generate(request: dict):
        future = Future()
        jobs.put((request, future, time.time()))
        return future.result(timeout=900)

    try:
        uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")
    finally:
        engine.llm_engine.engine_core.shutdown(timeout=5.0)


if __name__ == "__main__":
    main()
