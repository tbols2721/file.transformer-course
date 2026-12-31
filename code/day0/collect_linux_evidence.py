"""Reproduce the primer's small CPU examples in runs/day0 only.

Does not execute the real GPU survey, SSH logins, or remote transfers.
The full-tree benchmark is separately opt-in through benchmark_paths.sh.
"""
import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "work/day0"

EXAMPLES = {
    "model": "type cd",
    "01": 'printf "user=%s host=%s bash=%s\\n" "$USER" "$(hostname)" "$BASH_VERSION"',
    "02": "pwd\nls -d code tutorial runs",
    "03": "cd runs/day0\npwd\ncd ../..\npwd",
    "04": "mkdir -p runs/day0/linux-primer\nprintf 'hello Spark\\nstep=1\\nstep=2\\n' > runs/day0/linux-primer/note.txt\ncat runs/day0/linux-primer/note.txt",
    "05": "head -n 1 runs/day0/linux-primer/note.txt\ntail -n 1 runs/day0/linux-primer/note.txt\nless --version | head -n 1",
    "06": "cp -- runs/day0/linux-primer/note.txt runs/day0/linux-primer/copy.txt\nmv -- runs/day0/linux-primer/copy.txt runs/day0/linux-primer/moved.txt\ncmp runs/day0/linux-primer/note.txt runs/day0/linux-primer/moved.txt && printf 'copy matches\\n'",
    "07": "printf 'temporary\\n' > runs/day0/linux-primer/delete-me.txt\nrm -- runs/day0/linux-primer/delete-me.txt\nfor name in a b c d; do printf x > \"runs/day0/linux-primer/delete-$name.txt\"; done\nprintf 'y\\n' | rm -I -- runs/day0/linux-primer/delete-{a,b,c,d}.txt\nprintf 'owned temporary files removed\\n'",
    "08": "nano --version | head -n 1",
    "09": "grep -n 'step=' runs/day0/linux-primer/note.txt\nfind runs/day0/linux-primer -name 'note.txt' -type f",
    "10": "grep 'step=' runs/day0/linux-primer/note.txt | wc -l",
    "11": "printf 'first\\n' > runs/day0/linux-primer/output.txt\nprintf 'second\\n' >> runs/day0/linux-primer/output.txt\ncat runs/day0/linux-primer/output.txt",
    "12": "bash -c 'printf \"result\\n\"; printf \"diagnostic\\n\" >&2' > runs/day0/linux-primer/both.txt 2>&1\ncat runs/day0/linux-primer/both.txt",
    "13": "unset DAY0_NAME\nDAY0_NAME=Spark\nbash -c 'printf \"before=[%s]\\n\" \"${DAY0_NAME-}\"'\nexport DAY0_NAME\nbash -c 'printf \"after=[%s]\\n\" \"$DAY0_NAME\"'",
    "14": "mkdir -p 'runs/day0/linux-primer/two words'\nDAY0_DIR='runs/day0/linux-primer/two words'\nprintf 'literal: $DAY0_DIR\\n'\nprintf 'expanded: %s\\n' \"$DAY0_DIR\"\nls -d -- \"$DAY0_DIR\"",
    "15": "printf '#!/usr/bin/env bash\\nprintf \"I can run\\\\n\"\\n' > runs/day0/linux-primer/executable.sh\nchmod +x runs/day0/linux-primer/executable.sh\n./runs/day0/linux-primer/executable.sh",
    "16": "sleep 60 &\nDAY0_PID=$!\nps -o comm= -p \"$DAY0_PID\"\nkill -TERM \"$DAY0_PID\"\nwait \"$DAY0_PID\"\nDAY0_STATUS=$?\nprintf 'wait status=%s\\n' \"$DAY0_STATUS\"",
    "17": "top -b -n 1 | head -n 5",
    "18": 'DAY0_SOCKET="$PWD/runs/day0/tmux-evidence.sock"\nif [ -e "$DAY0_SOCKET" ]; then printf "socket already exists; inspect it first\\n" >&2; exit 1; fi\ntrap \'tmux -S "$DAY0_SOCKET" kill-session -t day0-linux 2>/dev/null || true; rm -f -- "$DAY0_SOCKET"\' EXIT\ntmux -f /dev/null -S "$DAY0_SOCKET" new-session -d -s day0-linux \'sleep 90\'\ntmux -S "$DAY0_SOCKET" list-sessions -F \'#{session_name}: attached=#{session_attached}\'\ntmux -S "$DAY0_SOCKET" list-panes -t day0-linux -F \'command=#{pane_current_command}\'\ntmux -S "$DAY0_SOCKET" kill-session -t day0-linux\nprintf "day0-linux ended\\n"',
    "19": "ssh -G spark 2>/dev/null | awk '/^(hostname|user) /'\nrsync --version | head -n 1",
    "20": "man -f ls\nls --help | head -n 2",
    "pipeline": "set +o pipefail\nfalse | wc -l\nprintf 'without pipefail=%s\\n' \"$?\"\nset -o pipefail\nfalse | wc -l\nprintf 'with pipefail=%s\\n' \"$?\"",
    "audit": "bash prereq/linux/labs/01_bash/record_audit.sh prereq/linux/labs/01_bash/sample.tsv",
    "inventory": "mkdir -p runs/day0/inventory/tree runs/day0/inventory/work\nprintf abc > 'runs/day0/inventory/tree/two words'\nprintf x > \"runs/day0/inventory/tree/\"$'line\\nbreak'\nenv -i PATH=/usr/bin:/bin LC_ALL=C HOME=\"$HOME\" /bin/bash --noprofile --norc prereq/linux/labs/02_inventory/inventory.sh --work-dir \"$PWD/runs/day0/inventory/work\" -- \"$PWD/runs/day0/inventory/tree\" > runs/day0/inventory/report.nul || exit\nwhile IFS= read -r -d '' path && IFS= read -r -d '' size && IFS= read -r -d '' device && IFS= read -r -d '' inode; do printf 'path=%q size=%s\\n' \"$path\" \"$size\"; done < runs/day0/inventory/report.nul",
}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="4", LC_ALL="C")
    records = []
    for name, command in EXAMPLES.items():
        result = subprocess.run(
            ["/bin/bash", "--noprofile", "--norc", "-c", command],
            cwd=ROOT, env=env, text=True, capture_output=True, timeout=20,
        )
        records.append(dict(name=name, command=command, stdout=result.stdout,
                            stderr=result.stderr, status=result.returncode))
    (OUT / "linux_evidence.json").write_text(json.dumps(records, indent=2) + "\n")
    failed = [r["name"] for r in records if r["status"]]
    print(f"Recorded {len(records)} examples; nonzero examples: {failed}")
    return bool(failed)


if __name__ == "__main__":
    raise SystemExit(main())
