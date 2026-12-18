import hashlib, json
from pathlib import Path
import torch
from safetensors.torch import load_file, save_file
from functools import lru_cache


@lru_cache(maxsize=1)
def warmup_bank(path):
    root = Path(path)
    cfg = json.loads((root / "adapter_config.json").read_text())
    if (
        cfg.get("modules_to_save")
        or cfg.get("use_dora")
        or cfg.get("rank_pattern")
        or cfg.get("alpha_pattern")
        or cfg.get("use_rslora")
    ):
        raise ValueError("Unsupported warmup merge")
    state = load_file(root / "adapter_model.safetensors")
    state = {k.removeprefix("base_model.model."): v for (k, v) in state.items()}
    return (state, cfg["lora_alpha"] / cfg["r"])


def warmup_tensor(name, tensor, path):
    if not path:
        return tensor
    (bank, scale) = warmup_bank(path)
    root = name.removesuffix(".weight")
    ak = root + ".lora_A.weight"
    bk = root + ".lora_B.weight"
    if ak not in bank:
        return tensor
    if bk not in bank:
        raise ValueError("Incomplete warmup LoRA")
    return (tensor.float() + scale * (bank[bk].float() @ bank[ak].float())).to(tensor.dtype)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_snapshot(state, cfg, output, source="live_trainable_policy", source_sha256=None):
    output = Path(output)
    if (
        cfg.get("bias", "none") != "none"
        or cfg.get("modules_to_save")
        or cfg.get("use_dora")
        or cfg.get("use_rslora")
        or cfg.get("rank_pattern")
        or cfg.get("alpha_pattern")
        or (cfg.get("lora_dropout", 0) != 0)
    ):
        raise ValueError("Unsupported adapter contract; refuse incomplete synchronization")
    language = {}
    speech = {}
    targets = set()
    zero_encoder_adapters = []
    for key, value in state.items():
        k = key.removeprefix("base_model.model.")
        if not k.endswith((".lora_A.weight", ".lora_B.weight")):
            raise ValueError(("Non-LoRA trainable", key))
        if not torch.isfinite(value).all():
            raise ValueError("Nonfinite adapter")
        if k.startswith("language_model."):
            if ".embed_tokens." in k or ".lm_head." in k:
                raise ValueError("Trainable embeddings/head are outside the audited contract")
            language["base_model.model." + k] = value
            targets.add(k.split(".lora_")[0])
        elif k.startswith("audio_invert_tower."):
            speech[k.removeprefix("audio_invert_tower.")] = value
        elif k.startswith(("audio_tower.", "continuous_audio_tower.")):
            # Some legacy offline exports contain initialized, never-trained
            # encoder adapters. Omit only mathematically exact zero updates.
            prefix = key.rsplit(".lora_", 1)[0]
            akey, bkey = prefix + ".lora_A.weight", prefix + ".lora_B.weight"
            if akey not in state or bkey not in state or torch.count_nonzero(state[bkey]):
                raise ValueError(("Nonzero encoder adapter violates frozen-encoder contract", key))
            zero_encoder_adapters.append(key)
        else:
            raise ValueError(("Unexpected branch", key))
    if not language or not speech:
        raise ValueError("Expected both language and speech adapters")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(output)
    (output / "language").mkdir(parents=True)
    langcfg = dict(cfg, target_modules=sorted(targets), auto_mapping=None)
    (output / "language/adapter_config.json").write_text(json.dumps(langcfg, indent=2))
    save_file(language, str(output / "language/adapter_model.safetensors"))
    save_file(speech, str(output / "speech.safetensors"))
    audit = dict(
        source=source,
        source_sha256=source_sha256,
        r=cfg["r"],
        alpha=cfg["lora_alpha"],
        language_tensors=len(language),
        speech_tensors=len(speech),
        language_sha256=digest(output / "language/adapter_model.safetensors"),
        speech_sha256=digest(output / "speech.safetensors"),
        omitted_exact_zero_encoder_tensors=zero_encoder_adapters,
    )
    (output / "audit.json").write_text(json.dumps(audit, indent=2))
    return audit


class LiveLoRALinear(torch.nn.Module):
    def __init__(self, base, rank, scale):
        super().__init__()
        self.base = base
        self.scale = scale
        self.register_buffer("a", base.weight.new_zeros((rank, base.in_features)))
        self.register_buffer("b", base.weight.new_zeros((base.out_features, rank)))

    @property
    def weight(self):
        return self.base.weight

    @property
    def bias(self):
        return self.base.bias

    def forward(self, x):
        return (
            self.base(x)
            + torch.nn.functional.linear(torch.nn.functional.linear(x, self.a), self.b) * self.scale
        )


@torch.no_grad()
def update_speech(decoder, path, rank, alpha):
    state = load_file(path)
    names = {k.rsplit(".lora_", 1)[0] for k in state}
    installed = getattr(decoder, "_native_lora_names", None)
    if installed is not None and names != installed:
        raise ValueError("Adapter target set changed")
    for name in sorted(names):
        module = decoder.get_submodule(name)
        a = state[name + ".lora_A.weight"]
        b = state[name + ".lora_B.weight"]
        if not isinstance(module, LiveLoRALinear):
            if installed is not None:
                raise RuntimeError("LoRA module disappeared")
            if not isinstance(module, torch.nn.Linear):
                raise TypeError(name)
            module = LiveLoRALinear(module, rank, alpha / rank)
            (parent, leaf) = name.rsplit(".", 1) if "." in name else ("", name)
            setattr(decoder.get_submodule(parent), leaf, module)
        if module.a.shape != a.shape or module.b.shape != b.shape or module.scale != alpha / rank:
            raise ValueError("LoRA dimensions/scaling changed")
        module.a.copy_(a)
        module.b.copy_(b)
    decoder._native_lora_names = names
    for pair in getattr(decoder, "_native_packed_projections", []):
        for projection in pair:
            projection.refresh()
    return len(names)
