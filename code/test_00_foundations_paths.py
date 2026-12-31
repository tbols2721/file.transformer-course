"""00_foundations.py prints the path it really wrote, including under --out."""
import importlib.util
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
_spec = importlib.util.spec_from_file_location("foundations_paths", HERE / "00_foundations.py")
f = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(f)


def test_default_paths_print_as_the_chapter_quotes_them():
    assert f.shown(f.FIG_DIR / "00_moons.png") == "tutorial/figures/00_moons.png"
    assert f.shown(f.RESEARCH_DIR / "datasize.csv") == "work/chapters/ch00/datasize.csv"
    chapter = (ROOT / "tutorial/00_foundations_ai_ml_deep_learning.md").read_text()
    for name in ("00_moons.png", "00_overfit.png"):
        assert f"saved {f.shown(f.FIG_DIR / name)}\n" in chapter


def test_out_redirects_the_figure_and_the_printed_path(tmp_path):
    tracked = ROOT / "tutorial/figures/00_overfit.png"
    before = (tracked.stat().st_mtime_ns, tracked.stat().st_size)
    out = subprocess.run([sys.executable, str(HERE / "00_foundations.py"), "--section", "overfit", "--out", str(tmp_path)],
                         capture_output=True, text=True, timeout=120,
                         env={"OMP_NUM_THREADS": "2", "PATH": "/usr/bin:/bin", "MPLCONFIGDIR": str(tmp_path / "mpl")})
    assert out.returncode == 0, out.stderr[-2000:]
    assert f"saved {tmp_path}/00_overfit.png" in out.stdout
    assert "tutorial/figures" not in out.stdout
    assert (tmp_path / "00_overfit.png").stat().st_size > 5_000
    assert (tracked.stat().st_mtime_ns, tracked.stat().st_size) == before
