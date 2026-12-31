"""Chapter 46 scripts write under the reader's folder; needs datasets/tokenizers but not peft or trl."""
import ast
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
HF = ROOT / "code/hf"


def tree_state(folder):
    return {str(p): (p.stat().st_mtime_ns, p.stat().st_size) for p in sorted(folder.rglob("*")) if p.is_file()}


def test_no_script_names_the_author_folder_as_an_output():
    for name in ("build_sft_dataset.py", "train_tokenizer_hf.py", "compare_ch24.py"):
        source = (HF / name).read_text()
        strings = [n.value for n in ast.walk(ast.parse(source)) if isinstance(n, ast.Constant) and isinstance(n.value, str)]
        # ch24_cache() and preferences_dir() may READ the author's copies as a fallback (the test below
        # proves a build leaves both unchanged); nothing else may point into runs/46.
        read_only = ("runs/46/ch24", "runs/46/preferences")
        assert [s for s in strings if s.startswith("runs/46") and s not in read_only] == [], name
        assert "output_dir" in source, name


def test_output_dir_default_and_override(tmp_path):
    pytest.importorskip("datasets")
    import build_sft_dataset as build
    assert build.output_dir([]) == ROOT / "work/chapters/ch46"
    assert build.output_dir(["--out", str(tmp_path)]) == tmp_path


def test_dataset_build_writes_only_under_out(tmp_path, capsys):
    pytest.importorskip("datasets")
    import build_sft_dataset as build
    before = {name: tree_state(ROOT / "runs/46" / name) for name in ("sft", "preferences", "datasets-cache")}
    jsonl = (ROOT / "runs/46/sft.jsonl").stat().st_mtime_ns
    build.main(["--out", str(tmp_path / "mine")])
    assert (tmp_path / "mine/sft/dataset_info.json").exists()
    assert (tmp_path / "mine/sft.jsonl").read_bytes() == (ROOT / "runs/46/sft.jsonl").read_bytes()
    assert "Arrow mappings 1" in capsys.readouterr().out
    assert before == {name: tree_state(ROOT / "runs/46" / name) for name in before}
    assert (ROOT / "runs/46/sft.jsonl").stat().st_mtime_ns == jsonl


def test_tokenizer_saved_under_out(tmp_path, capsys):
    pytest.importorskip("tokenizers")
    pytest.importorskip("transformers")
    import train_tokenizer_hf
    train_tokenizer_hf.main(["--out", str(tmp_path / "mine")])
    assert json.loads((tmp_path / "mine/tokenizer/tokenizer_config.json").read_text())
    assert "pad/end ids 0 3" in capsys.readouterr().out
    chapter = (ROOT / "tutorial/46_huggingface_ecosystem.md").read_text()
    assert "`work/chapters/ch46/tokenizer/`" in chapter


def test_dpo_preferences_prefer_the_readers_build(tmp_path):
    pytest.importorskip("datasets")
    import build_sft_dataset as build
    # A clone with no reader build falls back to the tracked author copy.
    assert build.preferences_dir(tmp_path) == tmp_path / "runs/46/preferences"
    assert (ROOT / "runs/46/preferences/dataset_info.json").exists()
    assert build.preferences_dir().name == "preferences"
    mine = tmp_path / "work/chapters/ch46/preferences"
    mine.mkdir(parents=True)
    assert build.preferences_dir(tmp_path) == tmp_path / "runs/46/preferences"    # an empty folder is not a dataset
    (mine / "dataset_info.json").write_text("{}")
    assert build.preferences_dir(tmp_path) == mine
    # The TRL script (trl is not installed everywhere, so read it) asks the helper, never the fixed path.
    source = (HF / "trl_sft_dpo_grpo.py").read_text()
    assert "load_from_disk(str(source))" in source and "source = preferences_dir()" in source
    assert "runs/46/preferences\"" not in source
    chapter = (ROOT / "tutorial/46_huggingface_ecosystem.md").read_text()
    assert "reads your `work/chapters/ch46/preferences`" in chapter
