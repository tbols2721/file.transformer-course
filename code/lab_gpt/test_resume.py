"""Regression: actual CLI continuation preserves updates, batches and Adam moments."""
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_gpt import CharTokenizer, load_checkpoint, make_optimizer


def test_cli_resume_matches_uninterrupted(tmp_path):
    trainer = Path(__file__).with_name('train_gpt.py')
    common = [sys.executable, str(trainer), '--device', 'cpu', '--no-bf16',
              '--steps', '20', '--block', '8', '--batch', '2', '--d-model', '16',
              '--layers', '1', '--heads', '2', '--kv-heads', '1', '--d-ff', '32',
              '--warmup', '2', '--eval-every', '10', '--eval-batches', '1']
    def run(out, extra=()):
        subprocess.run(common + ['--out', str(out), *extra], check=True,
                       capture_output=True, text=True, env={**os.environ, 'OMP_NUM_THREADS': '4'})
    full, split = tmp_path / 'full', tmp_path / 'split'
    run(full)
    run(split, ['--stop-after', '10'])
    run(split, ['--resume', str(split / 'last.pt')])
    a = torch.load(full / 'last.pt'); b = torch.load(split / 'last.pt')
    def equal(x, y):
        if isinstance(x, torch.Tensor):
            assert torch.equal(x, y)
        elif isinstance(x, dict):
            assert x.keys() == y.keys()
            for key in x: equal(x[key], y[key])
        elif isinstance(x, (list, tuple)):
            assert len(x) == len(y)
            for xx, yy in zip(x, y): equal(xx, yy)
        else: assert x == y
    equal(a, b)
    model, _, ck = load_checkpoint(split / 'last.pt')
    opt = make_optimizer(model, 1e-3, .1); opt.load_state_dict(ck['optimizer'])
    assert {id(p) for p in model.parameters()} == {id(p) for g in opt.param_groups for p in g['params']}
    # Inference remains supported; continuation cannot silently change the sampler.
    for recipe in (None, "shifted-windows-v1"):
        old = dict(b)
        old['training_state'] = dict(b['training_state'])
        if recipe is None:
            old['training_state'].pop('sampler_recipe')
        else:
            old['training_state']['sampler_recipe'] = recipe
        legacy = tmp_path / 'old.pt'
        torch.save(old, legacy)
        load_checkpoint(legacy)
        rejected = subprocess.run(common + ['--out', str(split), '--resume', str(legacy)],
                                  capture_output=True, text=True)
        assert rejected.returncode != 0 and 'sampler recipe' in rejected.stderr
    bad = subprocess.run(common + ['--out', str(split), '--resume', str(split / 'last.pt'), '--lr', '.2'], capture_output=True, text=True)
    assert bad.returncode != 0 and 'differs from checkpoint' in bad.stderr


def test_unknown_characters_fail_explicitly():
    with pytest.raises(KeyError):
        CharTokenizer('abc').encode('abcd')
