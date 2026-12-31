"""Offline TRL smoke run: locally initialized GPT-2, no model download."""
import json
import time
import importlib.metadata as metadata
from pathlib import Path
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast
from datasets import Dataset
from trl import GRPOConfig, GRPOTrainer

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "AUTHORING.md").is_file())


def reward(completions, **kwargs):
    return [float(text.split().count("a")) for text in completions]


def main():
    torch.manual_seed(0)
    torch.set_num_threads(4)
    start = time.monotonic()
    vocab = {s:i for i,s in enumerate(["<pad>","<eos>","<unk>","start","a","b","c"])}
    backend = Tokenizer(WordLevel(vocab,unk_token="<unk>"))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend,pad_token="<pad>",eos_token="<eos>",unk_token="<unk>")
    tokenizer.padding_side = "left"
    model = GPT2LMHeadModel(GPT2Config(vocab_size=len(vocab),n_positions=32,n_embd=32,
                                     n_layer=1,n_head=2,pad_token_id=0,eos_token_id=1,bos_token_id=3,
                                     resid_pdrop=0.,embd_pdrop=0.,attn_pdrop=0.))
    # This TRL version reloads the reference from config._name_or_path.
    local_model = ROOT/"runs/43/trl_initial_model"
    model.save_pretrained(local_model)
    tokenizer.save_pretrained(local_model)
    model.config._name_or_path = str(local_model)
    config = GRPOConfig(output_dir=str(ROOT/"runs/43/trl"),max_steps=30,
                        per_device_train_batch_size=8,num_generations=4,max_completion_length=6,
                        learning_rate=1e-3,beta=0.1,bf16=False,fp16=False,
                        gradient_checkpointing=False,optim="adamw_torch",report_to="none",
                        save_strategy="no",logging_steps=10,disable_tqdm=True,seed=0,
                        loss_type="grpo",generation_kwargs={"min_new_tokens":6},
                        dataloader_pin_memory=False)
    print(f"trl={metadata.version('trl')} model_parameters={sum(p.numel() for p in model.parameters())} cuda={torch.cuda.is_available()}")
    trainer = GRPOTrainer(model=model,reward_funcs=reward,args=config,
                          train_dataset=Dataset.from_dict({"prompt":["start"]*128}),processing_class=tokenizer)
    result = trainer.train()
    (ROOT/"runs/43/trl_metrics.json").write_text(json.dumps(trainer.state.log_history,indent=2))
    print(f"TRL_steps={trainer.state.global_step} device={trainer.accelerator.device} elapsed_seconds={time.monotonic()-start:.3f}")


if __name__ == "__main__": main()
