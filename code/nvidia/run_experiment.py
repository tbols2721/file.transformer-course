"""One lab-GPT implementation, driven by IPython, python -m, or a shell."""
import contextlib
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import random
import sys
import time

import torch
import torch.nn.functional as F

from .experiment import ExperimentConfig, MetricsLogger, ROOT, log_env, make_run_dir, set_seed
# train_gpt uses the historical top-level import 'my_gpt'; reuse that exact class.
sys.path.insert(0, str(ROOT / "code/lab_gpt"))
from my_gpt import GPT, GPTConfig
from train_gpt import SAMPLER_RECIPE, CharTokenizer, get_batch, load_text, lr_at, make_optimizer, split_data


def train(cfg):
    cfg.validate()
    if cfg.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; do not silently change the experiment")
    run = make_run_dir(cfg)
    set_seed(cfg.seed, cuda=cfg.device == "cuda")
    if not cfg.resume:
        log_env(run, cuda=cfg.device == "cuda")
    logger = MetricsLogger(run)
    text = load_text(cfg.data)
    digest = hashlib.sha256(Path(cfg.data).read_bytes()).hexdigest()
    tok = CharTokenizer(sorted(set(text)))
    tr, va = split_data(tok.encode(text))                       # (N_train,), (N_val,)
    model_cfg = GPTConfig(vocab_size=tok.vocab_size, d_model=cfg.d_model, n_layers=cfg.layers,
                          n_heads=cfg.heads, n_kv_heads=cfg.kv_heads, d_ff=cfg.d_ff,
                          max_seq_len=cfg.block)
    raw = GPT(model_cfg).to(cfg.device)
    opt = make_optimizer(raw, cfg.lr, 0.1)
    g = torch.Generator().manual_seed(cfg.seed)
    start, best, elapsed_base = 0, float("inf"), 0.0
    if cfg.resume:
        ck = torch.load(cfg.resume, map_location="cpu", weights_only=False)
        if ck.get("sampler_recipe") != SAMPLER_RECIPE:
            raise ValueError("Resume sampler recipe differs or is absent; use the historical code for continuation, or start a new run")
        if ck["data_sha256"] != digest:
            raise ValueError("data changed since checkpoint")
        raw.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        g.set_state(ck["batch_rng"])
        torch.set_rng_state(ck["torch_rng"])
        random.setstate(ck["python_rng"])
        if cfg.device == "cuda":
            torch.cuda.set_rng_state_all(ck["cuda_rng"])
        start, best, elapsed_base = ck["step"], ck["best_val"], ck["seconds"]
        records = [json.loads(s) for s in (run / "metrics.jsonl").read_text().splitlines()]
        if records and max(r["step"] for r in records) > start:
            raise ValueError("metrics extend beyond checkpoint; preserve and reconcile before resume")
    model = torch.compile(raw) if cfg.compile else raw
    ctx = torch.autocast(cfg.device, dtype=torch.bfloat16) if cfg.bf16 else contextlib.nullcontext()
    tokens = cfg.batch * cfg.block * cfg.accum
    print(f"run={cfg.name} device={cfg.device} params={raw.num_params()} tokens/step={tokens} start={start}", flush=True)
    if cfg.device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    end = min(cfg.steps, cfg.stop_after or cfg.steps)
    for step in range(start, end):
        lr = lr_at(step, cfg.lr, cfg.lr / 10, cfg.warmup, cfg.steps)
        for group in opt.param_groups:
            group["lr"] = lr
        opt.zero_grad(set_to_none=True)
        loss_sum = 0.0
        for _ in range(cfg.accum):
            x, y = get_batch(tr, cfg.block, cfg.batch, generator=g) # (B,T), (B,T)
            x, y = x.to(cfg.device), y.to(cfg.device)               # (B,T), (B,T)
            with ctx:
                logits = model(x)                                 # (B,T,V)
                loss = F.cross_entropy(logits.float().flatten(0, 1), y.flatten())
            (loss / cfg.accum).backward()
            loss_sum += float(loss.detach()) / cfg.accum
        torch.nn.utils.clip_grad_norm_(raw.parameters(), 1.0)
        opt.step()
        if (step + 1) % cfg.eval_every == 0 or step + 1 == end:
            raw.eval()
            vg = torch.Generator().manual_seed(1234)
            vals = []
            with torch.no_grad(), ctx:
                for _ in range(cfg.eval_batches):
                    x, y = get_batch(va, cfg.block, cfg.batch, generator=vg) # (B,T), (B,T)
                    z = raw(x.to(cfg.device))                               # (B,T,V)
                    vals.append(float(F.cross_entropy(z.float().flatten(0, 1), y.to(cfg.device).flatten())))
            raw.train()
            if cfg.device == "cuda":
                torch.cuda.synchronize()
            seconds = elapsed_base + time.perf_counter() - t0
            val = sum(vals) / len(vals)
            improved = val < best
            best = min(best, val)
            ck = {"model": raw.state_dict(), "optimizer": opt.state_dict(), "step": step + 1,
                  "best_val": best, "batch_rng": g.get_state(), "torch_rng": torch.get_rng_state(),
                  "python_rng": random.getstate(), "cuda_rng": torch.cuda.get_rng_state_all() if cfg.device == "cuda" else [],
                  "sampler_recipe": SAMPLER_RECIPE, "data_sha256": digest, "config": asdict(cfg), "chars": tok.chars, "seconds": seconds}
            tmp = run / "ckpt/last.tmp"
            torch.save(ck, tmp)
            tmp.replace(run / "ckpt/last.pt")
            if improved:
                torch.save(ck, run / "ckpt/best.pt")
            logger.log(step=step + 1, train_loss=loss_sum, val_loss=val, lr=lr,
                       seconds=seconds, tokens_per_second=(step + 1) * tokens / seconds)
    if end == cfg.steps:
        (run / "done.json").write_text(json.dumps({"step": end, "best_val": best}) + "\n")
    return run


if __name__ == "__main__":
    train(ExperimentConfig.from_cli())
