"""
test_first_taste.py -- Tests for code/01_first_taste.py (Chapter 1).

The GPT-2 tests need the cached "gpt2" weights (downloaded by Chapter 11 or by
the first run of `01_first_taste.py generate`).

Run:
    python -m pytest code/test_first_taste.py -q
"""

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent


def load_module(name, filename):
    spec = importlib.util.spec_from_file_location(name, HERE / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ft = load_module("first_taste", "01_first_taste.py")


def test_toy_attention_rows_sum_to_one_and_links_are_as_designed():
    w = ft.run_attention()                                              # (4, 4)
    assert np.allclose(w.sum(1), 1.0)
    links = [ft.TOY_TOKENS[j] for j in w.argmax(1)]
    assert links == ["cat", "sat", "cat", "sat"]
    assert np.allclose(w[2].round(2), [0.07, 0.84, 0.05, 0.05])         # the row quoted in Chapter 1.3


def test_repeated_ngram_fraction():
    assert ft.repeated_ngram_fraction([1, 2, 3, 4, 5, 6]) == 0.0
    assert ft.repeated_ngram_fraction([1, 2, 3, 4, 1, 2, 3, 4]) == pytest.approx(1 / 5)
    assert ft.repeated_ngram_fraction([7] * 10) == pytest.approx(6 / 7)  # 7 windows, all equal
    assert ft.repeated_ngram_fraction([1, 2]) == 0.0


def test_train_smoke_runs():
    ft.run_train(smoke=True)


def _gpt2_cached():
    """Probe the same offline subprocess environment used by the CLI smoke test."""
    env = dict(os.environ, OMP_NUM_THREADS="4", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    probe = subprocess.run(
        [sys.executable, "-c", "from transformers import AutoTokenizer, AutoModelForCausalLM; "
         "AutoTokenizer.from_pretrained('gpt2', local_files_only=True); "
         "AutoModelForCausalLM.from_pretrained('gpt2', local_files_only=True)"],
        env=env, capture_output=True, text=True, timeout=60)
    return probe.returncode == 0


needs_gpt2 = pytest.mark.skipif(not _gpt2_cached(), reason="gpt2 not in the Hugging Face cache")


@needs_gpt2
def test_greedy_is_deterministic_and_sampling_depends_on_seed():
    tok, model = ft.load_gpt2()
    ids = tok.encode("The meaning of life is")
    g1 = ft.gpt2_generate(model, ids, 6, temperature=0)
    g2 = ft.gpt2_generate(model, ids, 6, temperature=0, seed=123)
    assert g1 == g2                                                     # greedy ignores the seed
    s0 = ft.gpt2_generate(model, ids, 6, temperature=1.0, seed=0)
    assert s0 == ft.gpt2_generate(model, ids, 6, temperature=1.0, seed=0)
    assert s0 != ft.gpt2_generate(model, ids, 6, temperature=1.0, seed=1)




def test_cli_smoke_all_and_repetition():
    if not _gpt2_cached():
        pytest.skip("gpt2 is not in the local HF cache (run `01_first_taste.py generate` once online)")
    env = dict(os.environ, OMP_NUM_THREADS="4", HF_HUB_OFFLINE="1")
    for args in (["all", "--smoke"], ["repetition", "--smoke"]):
        r = subprocess.run([sys.executable, str(HERE / "01_first_taste.py"), *args],
                           capture_output=True, text=True, env=env, timeout=300)
        assert r.returncode == 0, r.stderr[-2000:]
