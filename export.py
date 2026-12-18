"""Model-format exports only; no inference or experimental result copying."""

import argparse
import json
from pathlib import Path
from cueduet.config import read_config, required_path, file_hash


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--checkpoint", help="Fun: final adapter; MiniCPM exports the base only")
    a = p.parse_args()
    cfg = read_config(a.config)
    base = required_path(cfg, "base_model")
    dest = Path(a.output).resolve()
    dest.mkdir(parents=True, exist_ok=False)
    import torch
    from transformers import AutoConfig, AutoProcessor
    from safetensors.torch import save_file

    if cfg["backbone"] == "fun":
        from peft import PeftModel
        from cueduet.runtime.fun_loading import load_base_model

        (model, _) = load_base_model(str(base), dtype=torch.bfloat16, attn_implementation="eager")
        if not a.checkpoint:
            p.error("Fun S2T export requires --checkpoint")
        for adapter in (cfg.get("warmup"), a.checkpoint):
            if adapter:
                model = PeftModel.from_pretrained(model, adapter).merge_and_unload(safe_merge=True)
        model.save_pretrained(dest, safe_serialization=True, max_shard_size="5GB")
        AutoProcessor.from_pretrained(base, trust_remote_code=True).save_pretrained(dest)
        for name in ("speech_tokenizer", "chat_template.jinja"):
            if (base / name).exists() and (not (dest / name).exists()):
                (dest / name).symlink_to(base / name, target_is_directory=(base / name).is_dir())
        (dest / "cueduet_export.json").write_text(
            json.dumps(
                {
                    "checkpoint_sha256": file_hash(
                        Path(a.checkpoint) / "adapter_model.safetensors"
                    ),
                    "warmup_sha256": file_hash(Path(cfg["warmup"]) / "adapter_model.safetensors")
                    if cfg.get("warmup")
                    else None,
                }
            )
        )
    else:
        config = AutoConfig.from_pretrained(base, trust_remote_code=True)
        config.init_vision = False
        config.init_audio = True
        config.init_tts = True
        from cueduet.compat import minicpm_class

        model = minicpm_class(base, config).from_pretrained(
            base, config=config, trust_remote_code=True, dtype=torch.bfloat16, device_map="cpu"
        )
        model.llm.save_pretrained(dest / "text", safe_serialization=True, max_shard_size="5GB")
        tts = model.tts
        target = dest / "speech"
        target.mkdir()
        conf = tts.model.config.to_dict()
        conf.update(
            architectures=["LlamaForCausalLM"],
            vocab_size=tts.num_audio_tokens,
            eos_token_id=tts.num_audio_tokens - 1,
            bos_token_id=None,
            pad_token_id=None,
            torch_dtype="bfloat16",
            tie_word_embeddings=False,
        )
        (target / "config.json").write_text(json.dumps(conf, indent=2))
        state = {
            "model." + k: v.detach().cpu().contiguous()
            for (k, v) in tts.model.state_dict().items()
            if k != "embed_tokens.weight"
        }
        state["model.embed_tokens.weight"] = tts.emb_code[0].weight.detach().cpu().contiguous()
        state["lm_head.weight"] = tts.head_code[0].weight.detach().cpu().contiguous()
        save_file(state, target / "model.safetensors")


if __name__ == "__main__":
    main()
