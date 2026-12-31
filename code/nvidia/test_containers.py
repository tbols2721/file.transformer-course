"""
test_containers.py -- checks for the Chapter 30 container files that need no
Docker daemon and no GPU: the run script's syntax and dry-run output, the
Dockerfiles' pinned base images, devcontainer.json, and docker-compose.yml.

Run:
    python -m pytest code/nvidia/test_containers.py -q
"""

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
RUN_SH = HERE / "run_container.sh"
NGC_TAG = "26.09-py3"


def sh(*args, **env):
    full_env = dict(os.environ, **{k: str(v) for k, v in env.items()})
    return subprocess.run(list(args), capture_output=True, text=True, env=full_env)


def test_run_script_syntax():
    r = sh("bash", "-n", str(RUN_SH))
    assert r.returncode == 0, r.stderr


def test_dry_run_default_command():
    r = sh("bash", str(RUN_SH), "--dry-run", REPO="/repo", HF_CACHE="/hfc")
    assert r.returncode == 0, r.stderr
    out = r.stdout.strip()
    assert out.startswith("docker run --rm")
    for flag in ("--gpus all", "--ipc=host", "-v /repo:/workspace", "-w /workspace",
                 "-v /hfc:/hf_cache", "-e HF_HOME=/hf_cache",
                 "-p 127.0.0.1:8888:8888", f"nvcr.io/nvidia/pytorch:{NGC_TAG} bash"):
        assert flag in out, f"missing {flag!r} in: {out}"


def test_dry_run_user_jupyter_and_shm():
    r = sh("bash", str(RUN_SH), "--dry-run", "--user", "--jupyter", "--port", "9999",
           REPO="/repo", SHM="16g")
    assert r.returncode == 0, r.stderr
    out = r.stdout
    assert "--shm-size 16g" in out and "--ipc=host" not in out
    assert f"--user {os.getuid()}:{os.getgid()}" in out and "-e HOME=/tmp" in out
    assert "-p 127.0.0.1:9999:8888" in out
    assert "jupyter lab --ip 0.0.0.0 --port 8888" in out


def test_dry_run_passes_command_after_double_dash():
    r = sh("bash", str(RUN_SH), "--dry-run", "--no-gpu", "--",
           "python", "-m", "pytest", "code/test_transformer.py", "-q", REPO="/repo")
    assert r.returncode == 0, r.stderr
    assert "--gpus" not in r.stdout
    assert r.stdout.strip().endswith("python -m pytest code/test_transformer.py -q")


def test_unknown_option_fails():
    r = sh("bash", str(RUN_SH), "--bogus")
    assert r.returncode == 2


def test_dockerfiles_pin_their_base_images():
    ngc = (HERE / "Dockerfile").read_text()
    assert re.search(rf"^ARG NGC_TAG={re.escape(NGC_TAG)}$", ngc, re.M)
    assert "FROM nvcr.io/nvidia/pytorch:${NGC_TAG}" in ngc
    # the ARG must be re-declared after FROM to be usable in LABEL/RUN
    assert ngc.index("ARG NGC_TAG\n") > ngc.index("FROM nvcr.io")
    cpu = (HERE / "Dockerfile.cpu").read_text()
    assert "FROM python:3.12-slim" in cpu
    assert "download.pytorch.org/whl/cpu" in cpu


def test_run_script_and_dockerfile_agree_on_tag():
    assert f"nvcr.io/nvidia/pytorch:{NGC_TAG}" in RUN_SH.read_text()
    assert f'"NGC_TAG": "{NGC_TAG}"' in (HERE / "devcontainer.json").read_text()
    assert f"NGC_TAG:-{NGC_TAG}" in (HERE / "docker-compose.yml").read_text()


def test_devcontainer_json_is_valid_and_mounts_workspace():
    d = json.loads((HERE / "devcontainer.json").read_text())
    assert d["workspaceFolder"] == "/workspace"
    assert d["build"]["dockerfile"] == "Dockerfile" and d["build"]["context"] == "../.."
    assert "--gpus" in d["runArgs"] and "--ipc=host" in d["runArgs"]
    assert d["containerEnv"]["HF_HOME"] == "/hf_cache"
    assert 8888 in d["forwardPorts"]


@pytest.mark.skipif(shutil.which("docker") is None, reason="docker CLI not installed")
def test_compose_file_resolves():
    r = sh("docker", "compose", "-f", str(HERE / "docker-compose.yml"), "config", "--services")
    if r.returncode != 0:
        pytest.skip(f"docker compose unavailable: {r.stderr.strip()[:80]}")
    assert set(r.stdout.split()) == {"tutorial", "jupyter"}
