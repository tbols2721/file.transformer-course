"""Small evidence/CLI helpers shared only by the RT5 chapter experiments."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "code"))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "work/scratch/rt5/mpl"))
sys.dont_write_bytecode = True


def parser(ch):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--smoke", action="store_true", help="small CPU check; never selects CUDA")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--out", type=Path, default=ROOT / f"work/chapters/ch{ch}/mine")
    return p


def begin(args):
    # Each invocation is a new evidence directory; never overwrite a learner's result.
    if args.out.resolve().is_relative_to((ROOT / "runs").resolve()):
        raise ValueError("--out must not be under runs/ (author evidence)")
    args.out.mkdir(parents=True, exist_ok=False)
    if args.smoke:
        args.device = "cpu"
    import torch
    torch.set_num_threads(4)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")


def finish(args, result, transcript, sources):
    import torch
    source_paths = [ROOT / p for p in sources] + [Path(sys.argv[0]).resolve(), Path(__file__)]
    result["environment"] = dict(host=platform.node(), arch=platform.machine(),
        python=platform.python_version(), torch=torch.__version__, device=args.device,
        time_utc=datetime.now(timezone.utc).isoformat(), argv=sys.argv,
        gpu=torch.cuda.get_device_name(0) if args.device == "cuda" else None)
    result["source_sha256"] = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                               for p in source_paths if p.is_file() and p.is_relative_to(ROOT)}
    (args.out / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    (args.out / "raw.txt").write_text(transcript + "\n")
    print(transcript)
    return result
