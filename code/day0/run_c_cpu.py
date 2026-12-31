"""Reproduce the C primer's CPU transcripts without installs or GPU access."""
from pathlib import Path
import shlex
import subprocess

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = "work/day0/c"  # the reader's folder; runs/day0/c holds the author's records


def main(out=DEFAULT_OUT):
    """Build and run every example under ``out`` (a path relative to the repository root)."""
    out = Path(out).as_posix()
    (ROOT / out).mkdir(parents=True, exist_ok=True)
    # The Makefile's own default is the same folder; override it only for another folder.
    make_out = [] if out == DEFAULT_OUT else [f"OUT={out}"]
    transcript = []

    def run(argv, allowed=(0,)):
        result = subprocess.run(argv, cwd=ROOT, text=True, capture_output=True, timeout=30)
        block = "$ " + shlex.join(argv) + "\n" + result.stdout + result.stderr
        block += f"[exit {result.returncode}]\n"
        print(block, end="")
        transcript.append(block)
        if result.returncode not in allowed:
            raise RuntimeError(block)

    for name in ("hello", "sizes", "pointers", "memory", "basics", "debug"):
        run(["gcc", "-std=c11", "-O0" if name == "debug" else "-O2", "-g",
             "-Wall", "-Wextra", f"code/day0/{name}.c", "-o", f"{out}/{name}"])
        run([f"{out}/{name}"])
    run(["file", f"{out}/hello"])
    run([f"{out}/memory", "--leak"])
    run(["make", "-B", "-f", "code/day0/Makefile", *make_out])
    run([f"{out}/add"])
    run(["make", "-f", "code/day0/Makefile", *make_out, "show"])
    run(["gcc", "-E", "-P", "code/day0/add.c"])
    run(["gcc", "-std=c11", "-O0", "-g", "-fsanitize=undefined",
         "-fno-sanitize-recover=all", "code/day0/out_of_bounds.c", "-o", f"{out}/oob"])
    run([f"{out}/oob"], allowed=(1,))
    run(["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "code/day0/cpp_reading.cpp",
         "-o", f"{out}/cpp_reading"])
    run([f"{out}/cpp_reading"])
    (ROOT / out / "cpu_transcript.txt").write_text("\n".join(transcript))


if __name__ == "__main__":
    import sys
    main(*sys.argv[1:2])
