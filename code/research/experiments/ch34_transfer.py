"""Execute the chapter's sync script with real local rsync and a fixture transport.

Only the rsync remote endpoint is replaced. No SSH, Brev API or cloud resource is used.
"""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from rt5_common import parser, begin, finish, ROOT


def main(argv=None):
    args = parser(34).parse_args(argv)
    begin(args)
    if args.device != "cpu":
        raise ValueError("This transfer experiment is CPU-only")
    src, remote, bins = [args.out / n for n in ("fixture", "remote", "bin")]
    for d in (src, remote, bins):
        d.mkdir()
    script = src / "code/nvidia/brev_sync.sh"
    script.parent.mkdir(parents=True)
    shutil.copyfile(ROOT / "code/nvidia/brev_sync.sh", script)
    fixtures = {"code/train.py": "print('fixture')\n", "paper/attention_is_all_you_need.txt": "fixture data\n",
                "code/wmt14/data/wmt14/train.pt": "fixture tensors\n", ".venv/bin/python": "wrong architecture\n",
                "runs/last.pt": "fixture checkpoint\n"}
    for name, value in fixtures.items():
        path = src / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(value)
    # Run the *real* rsync filter engine, translating only the destination alias.
    rsync = shutil.which("rsync")
    if not rsync:
        raise RuntimeError("rsync required")
    shim = bins / "rsync"
    shim.write_text(f"#!{sys.executable}\nimport os,sys\n"
                    "a=[x.removeprefix('fixture:') for x in sys.argv[1:]]\n"
                    f"os.execv({rsync!r}, [{rsync!r}]+a)\n")
    shim.chmod(0o755)
    env = dict(os.environ, PATH=str(bins.resolve()) + os.pathsep + os.environ["PATH"],
               BREV_DIR=str(remote.resolve()))
    rows, transcripts = [], []
    for mode, extra in (("push", []), ("push--data", ["--data"])):
        cmd = ["bash", str(script.resolve()), "push", "fixture", *extra]
        done = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=20, check=True)
        transcripts.append(done.stdout + done.stderr)
        rows.append(dict(arm=mode, code=(remote / "code/train.py").is_file(),
            text=(remote / "paper/attention_is_all_you_need.txt").is_file(),
            train_pt=(remote / "code/wmt14/data/wmt14/train.pt").is_file(),
            venv=(remote / ".venv").exists(), runs=(remote / "runs").exists()))
    assert rows[0] == dict(arm="push", code=True, text=True, train_pt=False, venv=False, runs=False)
    assert rows[1] == dict(arm="push--data", code=True, text=True, train_pt=True, venv=False, runs=False)
    assert (remote / "code/wmt14/data/wmt14/train.pt").read_bytes() == (src / "code/wmt14/data/wmt14/train.pt").read_bytes()
    (args.out / "rsync.txt").write_text("\n".join(transcripts))
    lines = ["local fixture transport; real brev_sync.sh and rsync; no cloud calls",
             "arm code paper_text train.pt .venv runs"]
    for row in rows:
        lines.append(row["arm"] + " " + " ".join(str(int(row[k])) for k in ("code", "text", "train_pt", "venv", "runs")))
    lines.append("explicit_data_bytes_match=True")
    return finish(args, dict(rows=rows, data_equal=True), "\n".join(lines), ["code/nvidia/brev_sync.sh"])


if __name__ == "__main__":
    main()
