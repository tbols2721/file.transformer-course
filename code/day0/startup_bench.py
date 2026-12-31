"""Cached-image startup vs existing venv, identical no-op Python payload."""
import json
import pathlib
import statistics
import subprocess
import sys
import time


def measure(command):
    start = time.perf_counter()
    subprocess.run(command, check=True, stdout=subprocess.DEVNULL, timeout=20)
    return (time.perf_counter() - start) * 1000


def output_path(argv=None, root=None):
    """Where the timings go: the reader's folder unless a path is given as the first argument."""
    root = root or pathlib.Path(__file__).resolve().parents[2]
    argv = sys.argv[1:] if argv is None else argv
    return pathlib.Path(argv[0]) if argv else root / 'work/day0/startup.json'


def main():
    output = output_path()
    # Refuse collisions instead of adopting another session's container.
    name = 'day0-startup'
    if subprocess.check_output(['docker', 'ps', '-aq', '--filter', 'name=^/' + name + '$']).strip():
        raise SystemExit('day0-startup already exists; inspect it before continuing')
    root = pathlib.Path(__file__).resolve().parents[2]
    output.parent.mkdir(parents=True, exist_ok=True)
    venv = [str(root / '.venv/bin/python'), '-c', 'pass']
    container = ['docker', 'run', '--rm', '--pull=never', '--name', name, 'python:3.12-slim', 'python', '-c', 'pass']
    data = {}
    try:
        # One untimed warm-up per path; excludes first pull from this experiment.
        measure(venv)
        measure(container)
        for label, command in [('venv', venv), ('container', container)]:
            samples = [measure(command) for _ in range(5)]
            data[label] = dict(samples_ms=samples, median_ms=statistics.median(samples))
            print(f'{label}: median_ms={statistics.median(samples):.2f} samples=' + ','.join(f'{v:.2f}' for v in samples))
        print(f'container_over_venv={data["container"]["median_ms"]/data["venv"]["median_ms"]:.2f}x')
        output.write_text(json.dumps(data, indent=2) + '\n')
    finally:
        # On timeout the CLI may leave a daemon-side container; only our exact name.
        subprocess.run(['docker', 'rm', '-f', name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


if __name__ == '__main__':
    main()
