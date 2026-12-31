"""Chapter 33/36 scripts keep the reader's outputs out of tracked figures and author runs (CPU only)."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "code/nvidia"))

from nvidia import experiment  # noqa: E402


def _stamp(path):
    stat = path.stat()
    return stat.st_mtime_ns, stat.st_size


def test_plot_multigpu_default_figure_is_the_readers(tmp_path, capsys):
    pytest.importorskip("matplotlib")
    import plot_multigpu
    assert plot_multigpu.parse_args([]).figure == "work/chapters/ch36/36_ddp_scaling.png"
    tracked = ROOT / "tutorial/figures/36_ddp_scaling.png"
    before = _stamp(tracked)
    target = tmp_path / "sub/scaling.png"
    plot_multigpu.main(["--figure", str(target)])
    assert target.stat().st_size > 10_000
    assert _stamp(tracked) == before
    assert capsys.readouterr().out.rstrip().endswith(str(target))
    chapter = (ROOT / "tutorial/36_experiments_one_gpu_to_many.md").read_text()
    assert "`work/chapters/ch36/36_ddp_scaling.png`" in chapter and "has no output flag" not in chapter


def test_bench_decode_plot_writes_the_named_figure(tmp_path):
    pytest.importorskip("matplotlib")
    import bench_decode
    args = bench_decode.build_parser().parse_args(["--plot", "x.json"])
    assert args.figure == bench_decode.DEFAULT_FIGURE == "work/chapters/ch33/nv_decode_batch.png"
    tracked = ROOT / "tutorial/figures/nv_decode_batch.png"
    before = _stamp(tracked)
    target = tmp_path / "decode.png"
    bench_decode.main(["--plot", str(ROOT / "runs/33/bench_decode.json"), "--figure", str(target)])
    assert target.stat().st_size > 5_000
    assert _stamp(tracked) == before
    chapter = (ROOT / "tutorial/33_nvidia_ai_frameworks.md").read_text()
    assert "--plot work/chapters/ch33/bench_decode.json" in chapter
    assert "# -> work/chapters/ch33/nv_decode_batch.png" in chapter


def test_experiment_root_option(tmp_path, monkeypatch):
    monkeypatch.delenv("EXPERIMENT_ROOT", raising=False)
    assert experiment.run_root() == ROOT / "runs/36"
    monkeypatch.setenv("EXPERIMENT_ROOT", "work/chapters/ch36")
    assert experiment.run_root() == ROOT / "work/chapters/ch36"
    monkeypatch.setenv("EXPERIMENT_ROOT", str(tmp_path / "mine"))
    run = experiment.make_run_dir(experiment.ExperimentConfig(name="unit"))
    assert run == tmp_path / "mine/unit"
    assert json.loads((run / "config.json").read_text())["name"] == "unit"
    assert not (ROOT / "runs/36/unit").exists()


def test_ipython_cells_save_the_figure_beside_the_run():
    source = (ROOT / "code/nvidia/ipython_experiment.py").read_text()
    assert "runs/36" not in source
    assert "run.parent / 'ipython_loss.png'" in source


# --- Chapters 27, 27b, 28b, 31, 36: reader defaults under work/, the author names runs/ on purpose ---
import os
import shutil
import subprocess

NV = ROOT / "code/nvidia"


def _copy_script(tmp_root, relative):
    """A copy under a temporary repository root, so a script that finds its root from its own path writes there."""
    target = tmp_root / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT / relative, target)
    return target


def _clean_env(**extra):
    env = {k: v for k, v in os.environ.items() if k not in ("RUNS_DIR", "EXPERIMENT_ROOT", "SPARK_DOTFILES_BACKUP")}
    env.update(extra)
    return env


def test_sweep_lr_default_is_the_readers_chapter_folder(tmp_path):
    """sweep_lr.sh with a stand-in trainer: the sweep lands in work/chapters/ch27 unless RUNS_DIR names a folder."""
    repo = tmp_path / "file.transformer"                       # the script uses $HOME/file.transformer
    _copy_script(repo, "code/nvidia/sweep_lr.sh")
    (repo / ".venv/bin").mkdir(parents=True)
    (repo / ".venv/bin/activate").write_text("")
    stand_ins = tmp_path / "bin"
    stand_ins.mkdir()
    (stand_ins / "python").write_text(
        '#!/usr/bin/env bash\nwhile (($#)); do [[ $1 == --out ]] && mkdir -p "$2"; shift; done\n'
        'echo "best val loss 1.234 (perplexity 3.4) at step 2"\n')
    (stand_ins / "python").chmod(0o755)
    env = _clean_env(HOME=str(tmp_path), PATH=f"{stand_ins}:{os.environ['PATH']}")
    cmd = ["bash", str(repo / "code/nvidia/sweep_lr.sh"), "2", "1e-3"]
    subprocess.run(cmd, env=env, check=True, capture_output=True, text=True, timeout=30)
    summaries = list(repo.glob("work/chapters/ch27/sweep-*/summary.txt"))
    assert len(summaries) == 1 and "lr=1e-3  best val loss 1.234" in summaries[0].read_text()
    assert not (repo / "runs").exists()
    subprocess.run(cmd, env={**env, "RUNS_DIR": "runs/ch27"}, check=True, capture_output=True, timeout=30)
    assert len(list(repo.glob("runs/ch27/sweep-*/summary.txt"))) == 1          # the author's explicit choice
    chapter = (ROOT / "tutorial/27_linux_and_ssh.md").read_text()
    assert "Sweeps land in your lesson folder, `work/chapters/ch27/sweep-<stamp>/`, by default." in chapter


@pytest.mark.skipif(any(not shutil.which(c) for c in ("rsync", "zstd", "tar")), reason="transfer tools unavailable")
def test_local_transfer_default_is_the_readers_chapter_folder(tmp_path):
    """Run the lab script in an empty directory: its tree and copies go under work/chapters/ch27b."""
    result = subprocess.run([sys.executable, str(NV / "lab/local_transfer.py")], cwd=tmp_path, env=_clean_env(),
                            capture_output=True, text=True, timeout=120)
    assert "20k files tar zstd pipeline" in result.stdout
    assert result.returncode != 0 and "train.pt" in result.stderr      # Chapter 23's data is absent here, as the lesson says
    mine = tmp_path / "work/chapters/ch27b"
    assert len(list((mine / "small-files").iterdir())) == 20_000
    assert (mine / "tar-copy/00000.txt").exists()
    assert not (tmp_path / "runs").exists()
    chapter = (ROOT / "tutorial/27b_networking_for_ml.md").read_text()
    assert "\nOMP_NUM_THREADS=4 .venv/bin/python code/nvidia/lab/local_transfer.py\n" in chapter
    assert "RUNS_DIR=work/chapters/ch27b" not in chapter               # the override is no longer needed anywhere


def test_compose_mount_default_is_the_readers_chapter_folder():
    compose = (NV / "compose/compose.yaml").read_text()
    mount = "  - ${RUNS_DIR:-../../work/chapters/ch27b}/compose:/runs\n"
    assert mount in compose and "../../runs/27b" not in compose
    chapter = (ROOT / "tutorial/27b_networking_for_ml.md").read_text()
    assert mount in chapter                                            # the lesson's excerpt is the file's line
    if not shutil.which("docker") or subprocess.run(["docker", "compose", "version"], capture_output=True).returncode:
        return                                                         # the resolved path needs the Compose plugin
    result = subprocess.run(
        ["docker", "compose", "--project-directory", str(NV), "-f", str(NV / "compose/compose.yaml"),
         "--env-file", str(NV / "compose/.env.example"), "config", "--format", "json"],
        env=_clean_env(), check=True, capture_output=True, text=True)
    for service in json.loads(result.stdout)["services"].values():
        runs = next(v for v in service["volumes"] if v["target"] == "/runs")
        assert Path(runs["source"]).resolve() == ROOT / "work/chapters/ch27b/compose"


def test_download_tools_default_is_the_readers_chapter_folder(tmp_path):
    """No network: a dead proxy makes each download fail at once; the report still shows where the script writes."""
    env = _clean_env(https_proxy="http://127.0.0.1:9", HTTPS_PROXY="http://127.0.0.1:9", no_proxy="", NO_PROXY="")
    script = str(NV / "lab/download_tools.py")
    out = subprocess.run([sys.executable, script], cwd=tmp_path, env=env, check=True, capture_output=True,
                         text=True, timeout=60).stdout
    assert out.count("unavailable") == 3
    mine = tmp_path / "work/chapters/ch28b"
    assert (mine / "downloads.txt").read_text() == out and (mine / "downloads").is_dir()
    assert not (tmp_path / "runs").exists()
    subprocess.run([sys.executable, script], cwd=tmp_path, env={**env, "RUNS_DIR": "runs/28b"}, check=True,
                   capture_output=True, timeout=60)
    assert (tmp_path / "runs/28b/downloads.txt").exists()              # the author's explicit choice


def test_first_hour_default_is_the_readers_chapter_folder(tmp_path):
    """Dry run in a stand-in repository: every path the script would write is under work/chapters/ch28b."""
    script = _copy_script(tmp_path, "code/nvidia/spark_first_hour.sh")
    python = tmp_path / ".venv/bin/python"
    python.parent.mkdir(parents=True)
    python.write_text("#!/usr/bin/env bash\nexit 0\n")                 # 'import ipykernel' succeeds
    python.chmod(0o755)
    out = subprocess.run(["bash", str(script), "--dry-run"], env=_clean_env(), check=True, capture_output=True,
                         text=True, timeout=30).stdout
    assert f"--prefix {tmp_path}/work/chapters/ch28b/kernel-prefix " in out and "runs/28b" not in out
    assert not (tmp_path / "work").exists() and not (tmp_path / "runs").exists()      # a dry run writes nothing
    out = subprocess.run(["bash", str(script), "--dry-run"], env=_clean_env(RUNS_DIR="runs/28b"), check=True,
                         capture_output=True, text=True, timeout=30).stdout
    assert f"--prefix {tmp_path}/runs/28b/kernel-prefix " in out


def test_dotfile_backups_default_is_the_readers_chapter_folder(tmp_path):
    repo = tmp_path / "repo"
    shutil.copytree(NV / "dotfiles", repo / "code/nvidia/dotfiles")
    home = tmp_path / "home"
    home.mkdir()
    (home / ".bashrc").write_text("# mine\n")
    out = subprocess.run(["bash", str(repo / "code/nvidia/dotfiles/install_dotfiles.sh")],
                         env=_clean_env(HOME=str(home)), check=True, capture_output=True, text=True, timeout=30).stdout
    backup = Path(next(line.split("BACKUP ", 1)[1] for line in out.splitlines() if line.startswith("BACKUP ")))
    assert backup.is_relative_to(repo / "work/chapters/ch28b/dotfile-backups") and backup.read_text() == "# mine\n"
    assert not (repo / "runs").exists()
    chapter = (ROOT / "tutorial/28b_spark_workstation_setup.md").read_text()
    assert "Backups go under `work/chapters/ch28b/dotfile-backups/` by default" in chapter


def test_chapter_28b_static_files_name_the_readers_folder():
    service = (NV / "jupyter.service").read_text()
    settings = [line for line in service.splitlines() if line.startswith("Environment=JUPYTER_")]
    assert len(settings) == 4 and all("%h/file.transformer/work/chapters/ch28b/" in line for line in settings)
    block = (NV / "dotfiles/bashrc_block.sh").read_text()
    assert '"${SPARK_PROJECT:-$HOME/file.transformer}"/work/chapters/ch28b/completion/*.bash' in block
    assert "runs/28b" not in block
    # The state folders service_demo.py creates must be the ones the unit names.
    demo = (NV / "lab/service_demo.py").read_text()
    assert "state=root/'work/chapters/ch28b'" in demo and "(state/name).mkdir(" in demo
    chapter = (ROOT / "tutorial/28b_spark_workstation_setup.md").read_text()
    assert "sources `work/chapters/ch28b/completion/*.bash` automatically" in chapter
    assert "no `RUNS_DIR` switch" not in chapter and "has no `RUNS_DIR` switch" not in chapter


@pytest.mark.parametrize("name, written", [("gpu_checks.py", "gpu-load.csv"), ("service_demo.py", "service.txt")])
def test_chapter_28b_gpu_demos_have_a_runs_dir_switch(name, written, tmp_path, monkeypatch):
    """Both demos need the Spark (CUDA, systemd), so evaluate their one output-folder line instead of running them."""
    import ast
    source = (NV / "lab" / name).read_text()
    strings = [n.value for n in ast.walk(ast.parse(source)) if isinstance(n, ast.Constant) and isinstance(n.value, str)]
    assert not [s for s in strings if "runs/28b" in s], "an output still points at the author's folder"
    assert f"(runs/'{written}')" in source
    line = next(line for line in source.splitlines() if line.startswith("runs="))
    scope = {"os": os, "Path": Path, "root": tmp_path}
    monkeypatch.delenv("RUNS_DIR", raising=False)
    exec(line, scope)
    assert scope["runs"] == tmp_path / "work/chapters/ch28b"
    monkeypatch.setenv("RUNS_DIR", "runs/28b")
    exec(line, scope)
    assert scope["runs"] == Path("runs/28b")


def test_cuda_basics_figure_goes_beside_the_measurements(tmp_path, capsys):
    pytest.importorskip("matplotlib")
    import cuda_basics
    assert cuda_basics.DEFAULT_OUT == ROOT / "work/chapters/ch31"
    assert "default: work/chapters/ch31" in cuda_basics.__doc__ and "default: runs/ch31" not in cuda_basics.__doc__
    tracked = ROOT / "tutorial/figures/ch31_roofline.png"
    before = _stamp(tracked)
    shutil.copy2(ROOT / "runs/ch31/roofline.json", tmp_path / "roofline.json")
    cuda_basics.main(["--section", "figure", "--out", str(tmp_path)])
    assert (tmp_path / "ch31_roofline.png").stat().st_size > 10_000
    named = tmp_path / "named.png"
    cuda_basics.main(["--section", "figure", "--out", str(tmp_path), "--figure", str(named)])
    assert named.stat().st_size > 10_000
    assert _stamp(tracked) == before
    assert f"wrote {named}" in capsys.readouterr().out


def test_setup_spark_usage_names_the_readers_folder():
    usage = (NV / "setup_spark.sh").read_text().split("set -euo pipefail")[0]
    assert "--freeze work/chapters/ch29/requirements-spark.txt" in usage and "runs/" not in usage


def test_sweep_and_plot_use_the_experiment_run_root(tmp_path, monkeypatch, capsys):
    """sweep.py and plot_experiments.py take their run area from experiment.run_root(), so all three agree."""
    pytest.importorskip("matplotlib")
    pytest.importorskip("pandas")
    from nvidia import plot_experiments, sweep
    assert sweep.run_root is experiment.run_root and plot_experiments.run_root is experiment.run_root
    assert "runs/36" not in (NV / "sweep.py").read_text() + (NV / "plot_experiments.py").read_text()
    assert plot_experiments.build_parser().parse_args([]).figure == "work/chapters/ch36/36_lr_sweep.png"
    assert plot_experiments.build_parser().parse_args([]).tb_dir == "work/chapters/ch36/tb"
    author = sorted(str(p) for p in (ROOT / "runs/36").rglob("*"))
    tracked = ROOT / "tutorial/figures/36_lr_sweep.png"
    before = _stamp(tracked)

    # A reader's sweep: two CPU children, everything under EXPERIMENT_ROOT.
    mine = tmp_path / "mine"
    monkeypatch.setenv("EXPERIMENT_ROOT", str(mine))
    sweep.main(["--device", "cpu", "--steps", "2", "--lrs", "0.001", "0.003"])
    summary = json.loads((mine / "sweep_summary.json").read_text())
    assert [row["name"] for row in summary] == ["sweep-lr0.001-s0", "sweep-lr0.003-s0"]
    assert (mine / "sweep-lr0.003-s0/done.json").exists()
    sweep.main(["--device", "cpu", "--steps", "2", "--lrs", "0.001", "0.003"])
    assert capsys.readouterr().out.count("skip complete") == 2
    figure = tmp_path / "figs/sweep.png"
    plot_experiments.main(["--figure", str(figure)])
    assert figure.stat().st_size > 10_000
    assert capsys.readouterr().out.strip() == f"plotted 2 observations -> {figure}"

    # The author's recorded sweep, read only: 12 observations, no file in runs/36 or tutorial/figures touched.
    monkeypatch.setenv("EXPERIMENT_ROOT", "runs/36")
    plot_experiments.main(["--figure", str(tmp_path / "author.png")])
    assert capsys.readouterr().out.startswith("plotted 12 observations")
    monkeypatch.setenv("EXPERIMENT_ROOT", str(tmp_path / "empty"))
    with pytest.raises(SystemExit, match="no sweep-lr"):
        plot_experiments.main(["--figure", str(tmp_path / "none.png")])
    assert not (tmp_path / "none.png").exists()
    assert sorted(str(p) for p in (ROOT / "runs/36").rglob("*")) == author
    assert _stamp(tracked) == before


def test_plot_experiments_tensorboard_files_go_to_the_named_folder(tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    pytest.importorskip("pandas")
    pytest.importorskip("tensorboard")
    from nvidia import plot_experiments
    author = sorted(str(p) for p in (ROOT / "runs/36").rglob("*"))
    monkeypatch.setenv("EXPERIMENT_ROOT", "runs/36")
    plot_experiments.main(["--tensorboard", "--figure", str(tmp_path / "f.png"), "--tb-dir", str(tmp_path / "tb")])
    assert sorted(p.name for p in (tmp_path / "tb").iterdir()) == [
        "sweep-lr0.0003-s0", "sweep-lr0.001-s0", "sweep-lr0.003-s0"]
    assert list((tmp_path / "tb/sweep-lr0.001-s0").glob("events.out.tfevents.*"))
    assert sorted(str(p) for p in (ROOT / "runs/36").rglob("*")) == author


def test_bench_experiment_reports_the_real_compile_cache(monkeypatch):
    import bench_experiment
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", "/somewhere/work/chapters/ch36/inductor")
    assert bench_experiment.cache_note() == "compile cache: /somewhere/work/chapters/ch36/inductor"
    monkeypatch.delenv("TORCHINDUCTOR_CACHE_DIR")
    assert "torch default folder" in bench_experiment.cache_note()
    assert "runs/36" not in (NV / "bench_experiment.py").read_text().replace("named runs/36 whatever", "")


def test_evidence_math_prints_the_seed_lines_on_a_clone(tmp_path):
    """done.json is on the Spark only; the tracked metrics.jsonl give the same three losses."""
    out = subprocess.run([sys.executable, str(NV / "evidence_math.py")], check=True, capture_output=True,
                         text=True, timeout=60).stdout
    if not any((ROOT / f"runs/36/seed-{s}/done.json").exists() for s in (0, 1, 2)):
        assert "seed validation losses: 2.7297, 2.7294, 2.7122\nmean=2.7238 sample_std=0.0100\n" in out
    import evidence_math
    assert evidence_math.seed_losses(tmp_path) is None                 # no record: no invented numbers
    for seed, losses in enumerate(([3.0, 2.5, 2.75], [3.0, 2.0], [1.5])):
        run = tmp_path / f"seed-{seed}"
        run.mkdir()
        (run / "metrics.jsonl").write_text("".join(json.dumps({"step": i, "val_loss": v}) + "\n" for i, v in enumerate(losses)))
    assert evidence_math.seed_losses(tmp_path) == [2.5, 2.0, 1.5]
    (tmp_path / "seed-2/done.json").write_text(json.dumps({"step": 1, "best_val": 1.25}))
    assert evidence_math.seed_losses(tmp_path) == [2.5, 2.0, 1.25]     # the run's own record wins
