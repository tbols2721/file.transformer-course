"""CPU-only evidence for the chapter's component boundaries and worked arithmetic."""
import argparse
import importlib.metadata as metadata
import json
import math
import os
import platform
import struct
from pathlib import Path

import torch
from transformers import AutoConfig, AutoTokenizer, GenerationConfig, pipeline
from huggingface_hub import HfApi, hf_hub_download
from trainer_sft import GPT2, REVISION, CompletionCollator, encode_row, load_model
from build_sft_dataset import ROOT, build_sft


def main():
    from transformers import set_seed
    set_seed(0)
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["hub", "mask", "config", "lora", "objectives", "versions", "offline"])
    p.add_argument("--toy", type=Path, default=ROOT / "work/chapters/ch46/toy.safetensors",
                   help="offline mode: where to write the toy safetensors file")
    args = p.parse_args()
    mode = args.mode
    if mode == "hub":
        cached = hf_hub_download("gpt2", "config.json", revision=REVISION, local_files_only=True)
        path = Path(cached)
        print("host", platform.node(), "architecture", platform.machine())
        print("snapshot", path.parent.name, "symlink", path.is_symlink())
        print("blob", path.resolve().name, "config bytes", path.stat().st_size)
        print("HF_TOKEN present", bool(os.environ.get("HF_TOKEN")))
        try:
            info = HfApi(token=False).model_info("openai-community/gpt2", revision=REVISION)
            print("API id", info.id, "revision", info.sha, "gated", info.gated)
        except Exception as error:
            print("API unavailable", type(error).__name__)
    elif mode == "mask":
        _, tok = load_model(tiny=True)
        row = dict(prompt="sort 4 1 3", completion="1 3 4")
        encoded = encode_row(row, tok)
        print("tokens", tok.convert_ids_to_tokens(encoded["input_ids"]))
        print("labels", encoded["labels"])
        batch = CompletionCollator(tok)([encoded, encode_row(build_sft(1)[0], tok)])
        print("batch shape", list(batch["input_ids"].shape), "supervised", (batch["labels"] != -100).sum().item())
        print("eos supervised", encoded["labels"][-1] == tok.eos_token_id)
        values = torch.tensor([.5, .25])  # (2,) target probabilities
        print("masked CE", (-values.log()).mean().item(), "denominator", values.numel())
    elif mode == "config":
        cfg = AutoConfig.from_pretrained(str(GPT2), local_files_only=True)
        print("config class", type(cfg).__name__, "layers", cfg.n_layer, "width", cfg.n_embd, "vocab", cfg.vocab_size)
        model, tok = load_model(tiny=True)
        print("from_config params", sum(p.numel() for p in model.parameters()), "dtype", str(model.dtype),
              "attention", model.config._attn_implementation)
        gc = GenerationConfig(do_sample=True, temperature=.7, top_k=10, top_p=.9, max_new_tokens=8)
        print("generation", {k: getattr(gc, k) for k in ["do_sample", "temperature", "top_k", "top_p", "max_new_tokens"]})
        logits = torch.tensor([2., 1., 0.])  # (V=3,)
        print("softmax T=1", logits.softmax(0).tolist(), "T=.5", (logits / .5).softmax(0).tolist())
        print("effective batch", 4 * 2 * 1, "DDP batch", 4 * 2 * 2)
        model.eval()
        generator = pipeline("text-generation", model=model, tokenizer=tok, device="cpu")
        print("pipeline", generator("sort 4 1 3", max_new_tokens=2, do_sample=False,
                                     pad_token_id=tok.pad_token_id)[0]["generated_text"])
    elif mode == "lora":
        from peft import LoraConfig, get_peft_model
        model, _ = load_model(tiny=True)
        base = sum(p.numel() for p in model.parameters())
        model = get_peft_model(model, LoraConfig(r=4, lora_alpha=8, target_modules=["c_attn"],
                              fan_in_fan_out=True, task_type="CAUSAL_LM"))
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print("tiny base", base, "LoRA trainable", trainable, "formula", 2 * 4 * (32 + 96))
        print("GPT2 per projection", 4 * (768 + 2304), "all layers", 12 * 4 * (768 + 2304))
        print("scale alpha/r", 8 / 4)
        x = torch.tensor([[1., 2.]])  # (1, d_in=2)
        w = torch.eye(2)  # (d_out=2, d_in=2)
        a = torch.tensor([[1., -1.]])  # (r=1, d_in=2)
        b = torch.tensor([[.1], [.2]])  # (d_out=2, r=1)
        print("LoRA toy", (x @ w.T + 2 * (x @ a.T) @ b.T).tolist())
    elif mode == "objectives":
        pw, rw, pl, rl, beta = -2., -2.5, -5., -4., .1
        margin = beta * ((pw - rw) - (pl - rl))
        print("DPO margin", margin, "loss", math.log1p(math.exp(-margin)))
        reward = torch.tensor([1., 1., 1., 0., 0., 0., 0., 0.])  # (G=8,)
        adv = (reward - reward.mean()) / (reward.std() + 1e-6)
        print("GRPO mean", reward.mean().item(), "std", reward.std().item(), "advantages", adv.tolist())
        equal = torch.zeros(4)  # (G=4,)
        print("all-zero advantages", ((equal - equal.mean()) / (equal.std() + 1e-6)).tolist())
    elif mode == "versions":
        print("Python", platform.python_version())
        for name in ["torch", "transformers", "datasets", "huggingface_hub", "accelerate", "peft", "trl", "tokenizers", "safetensors", "pytest"]:
            print(name, metadata.version(name))
        print("CUDA_VISIBLE_DEVICES", os.environ.get("CUDA_VISIBLE_DEVICES", "unset"))
    elif mode == "offline":
        cfg = AutoConfig.from_pretrained(str(GPT2), local_files_only=True)
        tok = AutoTokenizer.from_pretrained(str(GPT2), local_files_only=True)
        print("offline model type", cfg.model_type, "tokenizer size", len(tok), "revision", REVISION)
        from safetensors.torch import save_file
        target = args.toy  # the chapter's next command reads work/chapters/ch46/toy.safetensors
        target.parent.mkdir(parents=True, exist_ok=True)
        save_file({"weight": torch.arange(6, dtype=torch.float32).reshape(2, 3)}, str(target))  # (2,3)
        print("toy bytes", target.stat().st_size, "payload bytes", 6 * 4)


if __name__ == "__main__":
    main()
