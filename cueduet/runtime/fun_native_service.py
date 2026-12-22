import argparse, json, os, secrets, threading, traceback, signal
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


def create_engine(base, warmup=None, lora=True):
    if warmup:
        os.environ["FUN_S2S_STATIC_WARMUP"] = str(Path(warmup).resolve())
    else:
        os.environ.pop("FUN_S2S_STATIC_WARMUP", None)
    from vllm import LLM
    from cueduet.runtime.fun_native_registry import register

    register()
    return LLM(
        model=base,
        trust_remote_code=True,
        dtype="bfloat16",
        tensor_parallel_size=1,
        skip_tokenizer_init=True,
        max_model_len=4096,
        max_num_seqs=12,
        max_num_batched_tokens=32768,
        enforce_eager=True,
        enable_prefix_caching=False,
        enable_chunked_prefill=False,
        limit_mm_per_prompt={"audio": 0},
        gpu_memory_utilization=0.55,
        kv_cache_memory_bytes=8 * 1024**3,
        attention_config={"backend": "FLASH_ATTN"},
        hf_overrides={"architectures": ["FunS2SRollout"]},
        enable_lora=lora,
        max_lora_rank=32,
        max_loras=1,
        max_cpu_loras=1,
        worker_extension_cls="cueduet.runtime.fun_native_worker.FunWorker",
        compilation_config={"mode": 0},
        disable_log_stats=True,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", required=True)
    p.add_argument("--warmup")
    p.add_argument("--work-dir", required=True)
    p.add_argument("--port", type=int, default=8196)
    p.add_argument("--maximum", type=int, default=512)
    a = p.parse_args()
    root = Path(a.work_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    root.chmod(448)
    import fcntl

    lockfile = (root / "service.lock").open("a")
    fcntl.flock(lockfile, fcntl.LOCK_EX | fcntl.LOCK_NB)
    secret = secrets.token_hex(32)
    tokenfile = root / "token"
    tokenfile.write_text(secret)
    tokenfile.chmod(384)
    engine = create_engine(a.base, a.warmup)
    lock = threading.Lock()
    initialized = False
    from cueduet.runtime.fun_native_weights import digest

    health = dict(
        ready=True,
        base=str(Path(a.base).resolve()),
        maximum=a.maximum,
        warmup=str(Path(a.warmup).resolve()) if a.warmup else None,
        warmup_sha256=digest(Path(a.warmup) / "adapter_model.safetensors") if a.warmup else None,
    )

    def resolve(value):
        path = Path(value).resolve()
        if not path.is_relative_to(root):
            raise ValueError("IPC path outside private directory")
        return str(path)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, status, value):
            data = json.dumps(value).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            self.reply(200, health)

        def do_POST(self):
            nonlocal initialized
            if self.headers.get("Authorization") != "Bearer " + secret:
                return self.reply(403, {"error": "unauthorized"})
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length < 32768:
                    raise ValueError("Invalid request length")
                request = json.loads(self.rfile.read(length))
                if self.path != "/rollout":
                    raise ValueError("Unknown endpoint")
                fixture = resolve(request["fixture"])
                output = resolve(request["output"])
                snapshot = resolve(request["snapshot"])
                version = int(request["version"])
                if Path(output).exists():
                    raise FileExistsError(output)
                with lock:
                    if not initialized:
                        engine.collective_rpc("init_fun", args=(fixture, a.maximum))
                        initialized = True
                    sync = engine.collective_rpc("sync_fun_policy", args=(snapshot, version))[0]
                    result = engine.collective_rpc(
                        "rollout_file",
                        args=(
                            fixture,
                            output,
                            version,
                            int(request["maximum"]),
                            bool(request.get("sample", True)),
                            int(request["seed"]),
                            bool(request.get("probabilities", False)),
                        ),
                    )[0]
                self.reply(200, dict(result, sync=sync))
            except Exception as e:
                traceback.print_exc()
                self.reply(500, dict(error=str(e), type=type(e).__name__))

    server = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt("SIGTERM")))
    print(json.dumps(dict(event="ready", port=a.port, work_dir=str(root))), flush=True)
    try:
        server.serve_forever()
    finally:
        server.server_close()
        engine.llm_engine.engine_core.shutdown(timeout=10.0)
