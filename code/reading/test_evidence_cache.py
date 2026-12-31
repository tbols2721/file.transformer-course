"""evidence.py finds the GPT-2 snapshot through the Hugging Face cache settings, not a fixed home path."""
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def evidence():
    spec = importlib.util.spec_from_file_location('reading_evidence_cache', ROOT / 'code/reading/evidence.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_cache_resolution_order(evidence, tmp_path, monkeypatch):
    for name in ('HF_HUB_CACHE', 'HF_HOME', 'XDG_CACHE_HOME'):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv('HOME', str(tmp_path / 'home'))
    assert evidence.hf_hub_cache() == tmp_path / 'home/.cache/huggingface/hub'
    monkeypatch.setenv('XDG_CACHE_HOME', str(tmp_path / 'xdg'))
    assert evidence.hf_hub_cache() == tmp_path / 'xdg/huggingface/hub'
    monkeypatch.setenv('HF_HOME', str(tmp_path / 'hf'))
    assert evidence.hf_hub_cache() == tmp_path / 'hf/hub'
    monkeypatch.setenv('HF_HUB_CACHE', str(tmp_path / 'hub'))
    assert evidence.hf_hub_cache() == tmp_path / 'hub'


def test_gpt2_revision_read_from_hf_home(evidence, tmp_path, monkeypatch):
    monkeypatch.delenv('HF_HUB_CACHE', raising=False)
    monkeypatch.setenv('HF_HOME', str(tmp_path))
    with pytest.raises(FileNotFoundError, match='no cached GPT-2'):
        evidence.gpt2_revision()
    (tmp_path / 'hub/models--gpt2/snapshots/607a30d7').mkdir(parents=True)
    assert evidence.gpt2_revision() == '607a30d7'
    assert '/home/learner' not in (ROOT / 'code/reading/evidence.py').read_text()
