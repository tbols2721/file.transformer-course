"""Completion-masked Trainer SFT; CPU tiny smoke or cached pretrained GPT-2."""
import argparse
import json
import os
import time
from pathlib import Path

import torch
from datasets import Dataset
from transformers import (AutoModelForCausalLM, AutoTokenizer, GPT2Config, GenerationConfig,
                          Trainer, TrainingArguments, set_seed)
from build_sft_dataset import ROOT, build_sft
from train_tokenizer_hf import TEMPLATE, train

REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
GPT2 = Path.home() / ".cache/huggingface/hub/models--gpt2/snapshots" / REVISION


def load_model(tiny=False, source=None):
    if source:
        tok = AutoTokenizer.from_pretrained(source, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(source, local_files_only=True, dtype=torch.float32,
                                                   attn_implementation="sdpa")
    elif tiny:
        ds = build_sft()
        tok = train([r["prompt"] + r["completion"] for r in ds])
        cfg = GPT2Config(vocab_size=len(tok), n_layer=2, n_head=2, n_embd=32, n_positions=128,
                         bos_token_id=tok.eos_token_id, eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
        cfg._attn_implementation = "sdpa"
        model = AutoModelForCausalLM.from_config(cfg)
    else:
        tok = AutoTokenizer.from_pretrained(str(GPT2), local_files_only=True)
        tok.add_special_tokens({"additional_special_tokens": ["<|user|>", "<|assistant|>"]})
        tok.pad_token = tok.eos_token
        tok.chat_template = TEMPLATE
        model = AutoModelForCausalLM.from_pretrained(str(GPT2), local_files_only=True,
                                                   dtype=torch.float32, attn_implementation="sdpa")
        model.resize_token_embeddings(len(tok), mean_resizing=False)
    tok.padding_side = "right"
    model.config.pad_token_id = tok.pad_token_id
    model.config.use_cache = False
    return model, tok


def rendered(row, tok):
    user = [{"role": "user", "content": row["prompt"]}]
    prompt = tok.apply_chat_template(user, tokenize=False, add_generation_prompt=True)
    full = tok.apply_chat_template(user + [{"role": "assistant", "content": row["completion"]}],
                                   tokenize=False, add_generation_prompt=False)
    if not full.startswith(prompt):
        raise ValueError("Training template does not extend generation prompt")
    return prompt, full[len(prompt):]


def encode_row(row, tok):
    prompt, completion = rendered(row, tok)
    prefix = tok.encode(prompt, add_special_tokens=False)
    ids = tok.encode(prompt + completion, add_special_tokens=False)
    if ids[:len(prefix)] != prefix:
        raise ValueError("Tokenization crossed the prompt/completion boundary")
    if len(ids) > 128:
        raise ValueError("Example exceeds this lab's context budget")
    labels = [-100] * len(prefix) + ids[len(prefix):]
    if not any(label != -100 for label in labels[1:]):
        raise ValueError("No supervised completion tokens")
    return dict(input_ids=ids, attention_mask=[1] * len(ids), labels=labels)


class CompletionCollator:
    def __init__(self, tok):
        self.pad = tok.pad_token_id

    def __call__(self, rows):
        width = max(len(row["input_ids"]) for row in rows)
        ids, masks, labels = [], [], []
        for row in rows:
            extra = width - len(row["input_ids"])
            ids.append(row["input_ids"] + [self.pad] * extra)
            masks.append(row["attention_mask"] + [0] * extra)
            labels.append(row["labels"] + [-100] * extra)
        return {"input_ids": torch.tensor(ids), "attention_mask": torch.tensor(masks),
                "labels": torch.tensor(labels)}  # each (B, T)


@torch.no_grad()
def accuracy(model, tok, n=32):
    model.eval()
    ds = build_sft(n, seed=99)
    tok.padding_side = "left"
    correct, first = 0, None
    for start in range(0, len(ds), 8):
        rows = [ds[i] for i in range(start, min(start + 8, len(ds)))]
        prompts = [rendered(row, tok)[0] for row in rows]
        batch = tok(prompts, padding=True, return_tensors="pt", add_special_tokens=False)
        batch = {key: value.to(model.device) for key, value in batch.items()}  # (B, T)
        out = model.generate(**batch, generation_config=GenerationConfig(
            do_sample=False, max_new_tokens=16, eos_token_id=tok.eos_token_id,
            pad_token_id=tok.pad_token_id, use_cache=True))  # (B, T + new_tokens)
        answers = tok.batch_decode(out[:, batch["input_ids"].shape[1]:], skip_special_tokens=True)
        correct += sum(answer == row["completion"] for answer, row in zip(answers, rows))
        if first is None:
            first = dict(prompt=rows[0]["prompt"], expected=rows[0]["completion"], generated=answers[0])
    tok.padding_side = "right"
    return dict(correct=correct, total=n, accuracy=correct / n, first=first)


def arguments(output, steps, device):
    return TrainingArguments(output_dir=output, max_steps=steps, per_device_train_batch_size=4,
        per_device_eval_batch_size=4, gradient_accumulation_steps=2, learning_rate=5e-4,
        lr_scheduler_type="cosine", warmup_steps=2, weight_decay=.01, max_grad_norm=1.,
        bf16=device == "cuda", use_cpu=device == "cpu", optim="adamw_torch",
        eval_strategy="no", save_strategy="no", logging_steps=max(1, steps // 2),
        report_to="none", disable_tqdm=True, seed=0, data_seed=0, dataloader_pin_memory=False,
        prediction_loss_only=True)


def run(args, lora=False):
    set_seed(0)
    model, tok = load_model(args.tiny, args.source)
    base_params = sum(p.numel() for p in model.parameters())
    if lora:
        from peft import LoraConfig, get_peft_model
        model = get_peft_model(model, LoraConfig(r=4, lora_alpha=8, lora_dropout=0.,
                              target_modules=["c_attn"], fan_in_fan_out=True, task_type="CAUSAL_LM"))
    train_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    ds = build_sft()
    train_ds = Dataset.from_list([encode_row(row, tok) for row in ds])
    eval_ds = Dataset.from_list([encode_row(row, tok) for row in build_sft(32, seed=99)])
    trainer = Trainer(model=model, args=arguments(args.output, args.steps, args.device),
        train_dataset=train_ds, eval_dataset=eval_ds, data_collator=CompletionCollator(tok),
        processing_class=tok)
    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    before = trainer.evaluate()["eval_loss"]
    start = time.perf_counter()
    result = trainer.train()
    if args.device == "cuda":
        torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    after = trainer.evaluate()["eval_loss"]
    score = accuracy(model, tok)
    metrics = dict(mode="peft" if lora else "trainer", steps=args.steps, base_params=base_params,
        trainable=train_params, trainable_percent=100 * train_params / sum(p.numel() for p in model.parameters()),
        before_loss=before, after_loss=after, training_loss=result.training_loss, seconds=seconds,
        peak_allocated_bytes=torch.cuda.max_memory_allocated() if args.device == "cuda" else None,
        world_size=trainer.accelerator.num_processes, process_index=trainer.accelerator.process_index,
        distributed_type=str(trainer.accelerator.distributed_type), **score)
    if trainer.is_world_process_zero():
        trainer.save_model(args.output)
        tok.save_pretrained(args.output)
        if lora:
            # Compare actual logits before/after merge, with dropout disabled.
            model = trainer.accelerator.unwrap_model(model, keep_fp32_wrapper=False)
            model.eval()
            batch = CompletionCollator(tok)([encode_row(ds[0], tok)])
            batch = {k: v.to(model.device) for k, v in batch.items() if k != "labels"}  # (1, T)
            with torch.no_grad():
                previous = model(**batch).logits.float()  # (1, T, V)
                model = model.merge_and_unload()
                merged = model(**batch).logits.float()  # (1, T, V)
            metrics["merge_max_abs"] = (previous - merged).abs().max().item()
            if metrics["merge_max_abs"] > 1e-3:
                raise RuntimeError("Merge failed the float32 logit-equivalence check")
            model.save_pretrained(str(Path(args.output) / "merged"))
            tok.save_pretrained(str(Path(args.output) / "merged"))
        Path(args.output, "metrics.json").write_text(json.dumps(metrics, indent=2))
        print("RESULT", json.dumps(metrics, sort_keys=True))
    print("RANK", trainer.accelerator.process_index, "WORLD", trainer.accelerator.num_processes,
          "TYPE", trainer.accelerator.distributed_type)


def parser():
    p = argparse.ArgumentParser()
    p.add_argument("--tiny", action="store_true")
    p.add_argument("--source")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--steps", type=int, default=2)
    p.add_argument("--output", default=str(ROOT / "work/chapters/ch46/trainer-cpu"))
    return p


if __name__ == "__main__":
    run(parser().parse_args())
