"""Chapter 36 run contract. Standard library only until a torch helper is called."""
import argparse
import os
from dataclasses import asdict, dataclass, fields
import hashlib
import json
import math
from pathlib import Path
import random
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]


@dataclass
class ExperimentConfig:
    name: str = "baseline"
    seed: int = 0
    steps: int = 300
    lr: float = 0.001
    batch: int = 8
    block: int = 64
    accum: int = 1
    d_model: int = 64
    layers: int = 2
    heads: int = 4
    kv_heads: int = 2
    d_ff: int = 176
    warmup: int = 30
    eval_every: int = 50
    eval_batches: int = 4
    device: str = "cpu"
    bf16: bool = False
    compile: bool = False
    resume: str = ""
    stop_after: int = 0
    data: str = str(ROOT / "paper/attention_is_all_you_need.txt")

    def validate(self):
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", self.name) or self.name in (".", ".."):
            raise ValueError("name must be a simple directory name")
        for key in ("steps", "batch", "block", "accum", "d_model", "layers", "heads",
                    "kv_heads", "d_ff", "eval_every", "eval_batches"):
            if getattr(self, key) <= 0:
                raise ValueError(f"{key} must be positive")
        if not math.isfinite(self.lr) or self.lr <= 0:
            raise ValueError("lr must be finite and positive")
        if self.warmup < 0 or self.stop_after < 0:
            raise ValueError("warmup and stop_after must be nonnegative")
        if self.d_model % self.heads or self.heads % self.kv_heads or (self.d_model // self.heads) % 2:
            raise ValueError("incompatible head dimensions (RoPE needs an even head width)")
        if self.device not in ("cpu", "cuda"):
            raise ValueError("device must be cpu or cuda")
        return self

    def to_json(self, path):
        Path(path).write_text(json.dumps(asdict(self), indent=2) + "\n")

    @classmethod
    def from_json(cls, path):
        return cls(**json.loads(Path(path).read_text())).validate()

    @classmethod
    def from_cli(cls, argv=None):
        pre = argparse.ArgumentParser(add_help=False)
        pre.add_argument("--config")
        known, _ = pre.parse_known_args(argv)
        base = cls.from_json(known.config) if known.config else cls()
        ap = argparse.ArgumentParser(parents=[pre])
        def boolean(s):
            if s.lower() not in ("true", "false"):
                raise argparse.ArgumentTypeError("use true or false")
            return s.lower() == "true"
        for f in fields(cls):
            ap.add_argument("--" + f.name.replace("_", "-"), type=boolean if f.type is bool else f.type,
                            default=getattr(base, f.name))
        values = vars(ap.parse_args(argv))
        values.pop("config")
        return cls(**values).validate()


def run_root():
    """Folder that holds one sub-folder per run.

    EXPERIMENT_ROOT chooses it (relative paths start at the repository root), for example
    EXPERIMENT_ROOT=work/chapters/ch36 for your own runs. Unset, it is runs/36, where the
    chapter's recorded runs live and where sweep.py and plot_experiments.py still look.
    """
    chosen = os.environ.get("EXPERIMENT_ROOT")
    return ROOT / chosen if chosen else ROOT / "runs/36"


def make_run_dir(config, root=None):
    config.validate()
    run = Path(root or run_root()) / config.name
    if config.resume:
        saved = ExperimentConfig.from_json(run / "config.json")
        a, b = asdict(saved), asdict(config)
        for key in ("resume", "stop_after"):
            a.pop(key); b.pop(key)
        if a != b:
            raise ValueError("resume config differs from original experiment")
        if Path(config.resume).resolve() != (run / "ckpt/last.pt").resolve():
            raise ValueError("resume must use this run's ckpt/last.pt")
    else:
        run.mkdir(parents=True, exist_ok=False)
        (run / "ckpt").mkdir()
        config.to_json(run / "config.json")
        (run / "log.txt").touch()
        (run / "metrics.jsonl").touch()
    return run


def set_seed(seed, cuda=False):
    import torch
    random.seed(seed)
    torch.manual_seed(seed)
    if cuda:
        torch.cuda.manual_seed_all(seed)


class MetricsLogger:
    def __init__(self, run):
        self.run = Path(run)

    def log(self, **record):
        line = json.dumps(record, sort_keys=True, allow_nan=False)
        with (self.run / "metrics.jsonl").open("a") as f:
            f.write(line + "\n")
        with (self.run / "log.txt").open("a") as f:
            f.write(line + "\n")
        print(line, flush=True)


def log_env(run, cuda=False):
    import platform
    import torch
    def capture(args):
        try:
            p = subprocess.run(args, cwd=ROOT, capture_output=True, text=True, timeout=30)
            return (p.stdout if p.returncode == 0 else "unavailable: " + p.stderr).strip()
        except (OSError, subprocess.TimeoutExpired) as e:
            return "unavailable: " + str(e)
    freeze = capture([sys.executable, "-m", "pip", "freeze"])
    if freeze.startswith("unavailable"):
        freeze = "\n".join(sorted(f"{d.metadata['Name']}=={d.version}" for d in
                                   __import__('importlib.metadata', fromlist=['distributions']).distributions()))
    env = {"host": platform.node(), "python": sys.version, "torch": torch.__version__,
           "cuda_runtime": torch.version.cuda, "git_head": capture(["git", "rev-parse", "HEAD"]),
           "git_status": capture(["git", "status", "--short"]),
           "pip_freeze_sha256": hashlib.sha256(freeze.encode()).hexdigest(), "packages": freeze,
           "data_contract": "config.json + data SHA256 in checkpoint"}
    if cuda:
        env["gpu"] = torch.cuda.get_device_name(0)
        env["driver"] = capture(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"])
    Path(run, "env.txt").write_text(json.dumps(env, indent=2) + "\n")
