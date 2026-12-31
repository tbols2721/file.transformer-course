"""Run each real TRL trainer, with completion-only SFT and Ch24 preferences/checker."""
import argparse
import json
import time
from pathlib import Path

import torch
from datasets import Dataset, load_from_disk
from transformers import set_seed
from trl import DPOConfig, DPOTrainer, GRPOConfig, GRPOTrainer, SFTConfig, SFTTrainer
from build_sft_dataset import build_sft, preferences_dir
from trainer_sft import accuracy, load_model, rendered


def exact_reward(completions, answer, **kwargs):
    """Check the complete generated string, not sortedness or a regex substring."""
    texts = [c if isinstance(c, str) else c[-1]["content"] for c in completions]
    return [float(text == target) for text, target in zip(texts, answer)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["sft", "dpo", "grpo"])
    p.add_argument("--source")
    p.add_argument("--tiny", action="store_true")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--steps", type=int, default=2)
    p.add_argument("--packing", action="store_true")
    p.add_argument("--output", required=True)
    args = p.parse_args()
    set_seed(0)
    model, tok = load_model(args.tiny, args.source)
    common = dict(output_dir=args.output, max_steps=args.steps, per_device_train_batch_size=4,
        gradient_accumulation_steps=2, learning_rate=5e-4 if args.mode == "sft" else 5e-6,
        bf16=args.device == "cuda", use_cpu=args.device == "cpu", optim="adamw_torch",
        report_to="none", disable_tqdm=True, logging_steps=1, save_strategy="no", seed=0,
        dataloader_pin_memory=False, gradient_checkpointing=False)
    if args.mode == "sft":
        ds = Dataset.from_list([dict(zip(["prompt", "completion"], rendered(row, tok))) for row in build_sft()])
        cfg = SFTConfig(**common, max_length=128, completion_only_loss=True, packing=args.packing,
                        padding_free=False, packing_strategy="wrapped", warmup_steps=2,
                        lr_scheduler_type="cosine", weight_decay=.01)
        trainer = SFTTrainer(model=model, args=cfg, train_dataset=ds, processing_class=tok)
        row = trainer.train_dataset[0]
        print("SFT completion_mask", row.get("completion_mask"), "packing", args.packing)
        batch = trainer.data_collator([row])
        print("SFT prepared keys", sorted(row), "label shape", list(batch["labels"].shape),
              "supervised targets", (batch["labels"] != -100).sum().item())  # labels (1,T)
    elif args.mode == "dpo":
        source = preferences_dir()      # work/chapters/ch46/preferences if you built it, else runs/46/preferences
        print("DPO preferences from", source)
        pref = load_from_disk(str(source))
        rows = []
        for row in pref:
            if row["split"] != "train":
                continue
            prompt, _ = rendered(dict(prompt=row["prompt"], completion=""), tok)
            rows.append(dict(prompt=prompt, chosen=row["chosen"] + tok.eos_token,
                             rejected=row["rejected"] + tok.eos_token))
        cfg = DPOConfig(**common, max_length=128, beta=.2, loss_type="sigmoid")
        trainer = DPOTrainer(model=model, args=cfg, train_dataset=Dataset.from_list(rows), processing_class=tok)
        print("DPO actual Chapter24 training pairs", len(rows), "beta", cfg.beta)
    else:
        common.update(per_device_train_batch_size=8, gradient_accumulation_steps=1)
        ds = Dataset.from_list([dict(prompt=rendered(row, tok)[0], answer=row["completion"])
                                for row in build_sft(32)])
        tok.padding_side = "left"
        cfg = GRPOConfig(**common, num_generations=4, max_completion_length=16, beta=.2,
                         temperature=1., use_vllm=False, mask_truncated_completions=False,
                         loss_type="grpo", scale_rewards="group")
        trainer = GRPOTrainer(model=model, args=cfg, train_dataset=ds,
                              reward_funcs=exact_reward, processing_class=tok)
        print("GRPO generations", cfg.num_generations, "checker exact-string", "vllm", cfg.use_vllm)
    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    result = trainer.train()
    if args.device == "cuda":
        torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    metrics = dict(mode=args.mode, steps=args.steps, seconds=seconds, training_loss=result.training_loss,
                   peak_allocated_bytes=torch.cuda.max_memory_allocated() if args.device == "cuda" else None,
                   **accuracy(trainer.model, tok))
    trainer.save_model(args.output)
    tok.save_pretrained(args.output)
    Path(args.output, "metrics.json").write_text(json.dumps(metrics, indent=2))
    Path(args.output, "history.json").write_text(json.dumps(trainer.state.log_history, indent=2))
    print("RESULT", json.dumps(metrics, sort_keys=True))


if __name__ == "__main__":
    main()
