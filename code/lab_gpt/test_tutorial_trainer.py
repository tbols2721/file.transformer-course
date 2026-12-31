"""Protect executable Chapter 19 reconstruction and checkpoint interoperability."""
import ast
import os
from pathlib import Path
import re
import subprocess
import sys

import pytest
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def lesson_source():
    text = (ROOT / 'tutorial/19_build_a_modern_gpt.md').read_text()
    blocks = re.findall(r'\*\*➕ Add to `train_gpt\.py`:\*\*\s*```python\n(.*?)\n```', text, re.S)
    assert len(blocks) == 6, 'every Step 8/9 trainer block must be reconstructed'
    return '\n\n'.join(blocks) + '\n'


def test_lesson_trainer_ast_matches_production():
    # Compare the complete assembled program: comments/formatting may differ,
    # but constant values, guard order and every executable statement must agree.
    lesson = ast.dump(ast.parse(lesson_source()), include_attributes=False)
    production = ast.dump(ast.parse((HERE / 'train_gpt.py').read_text()), include_attributes=False)
    assert lesson == production


@pytest.mark.parametrize('producer_is_lesson', [True, False])
def test_lesson_and_production_checkpoint_interoperability(tmp_path, producer_is_lesson):
    lesson = tmp_path / 'lesson-train.py'
    lesson.write_text(lesson_source())
    production = HERE / 'train_gpt.py'
    producer, consumer = (lesson, production) if producer_is_lesson else (production, lesson)
    data = ROOT / 'paper/attention_is_all_you_need.txt'
    common = ['--data', str(data), '--device', 'cpu', '--no-bf16', '--steps', '4',
              '--block', '8', '--batch', '2', '--d-model', '16', '--layers', '1',
              '--heads', '2', '--kv-heads', '1', '--d-ff', '32', '--warmup', '2',
              '--eval-every', '2', '--eval-batches', '1']
    env = {**os.environ, 'OMP_NUM_THREADS': '4', 'PYTHONDONTWRITEBYTECODE': '1',
           'PYTHONPATH': str(HERE), 'CUDA_VISIBLE_DEVICES': ''}

    def run(script, out, extra=()):
        return subprocess.run([sys.executable, str(script), *common, '--out', str(out), *extra],
                              capture_output=True, text=True, env=env, timeout=30)

    full, split = tmp_path / 'full', tmp_path / 'split'
    result = run(production, full)
    assert result.returncode == 0, result.stderr
    result = run(producer, split, ['--stop-after', '2'])
    assert result.returncode == 0, result.stderr
    early = torch.load(split / 'last.pt', weights_only=True)
    assert early['training_state']['sampler_recipe'] == 'shifted-windows-v2-inclusive-last'
    result = run(consumer, split, ['--resume', str(split / 'last.pt')])
    assert result.returncode == 0, result.stderr

    def equal(a, b):
        if isinstance(a, torch.Tensor):
            assert torch.equal(a, b)
        elif isinstance(a, dict):
            assert a.keys() == b.keys()
            for key in a:
                equal(a[key], b[key])
        elif isinstance(a, (tuple, list)):
            assert len(a) == len(b)
            for x, y in zip(a, b):
                equal(x, y)
        else:
            assert a == b

    equal(torch.load(full / 'last.pt', weights_only=True),
          torch.load(split / 'last.pt', weights_only=True))
    # Exercise both executable entry points against all historical metadata shapes.
    for kind in ('no-state', 'no-recipe', 'old-recipe'):
        old = dict(early)
        old['training_state'] = dict(early['training_state'])
        if kind == 'no-state':
            old.pop('training_state')
        elif kind == 'no-recipe':
            old['training_state'].pop('sampler_recipe')
        else:
            old['training_state']['sampler_recipe'] = 'shifted-windows-v1'
        legacy = tmp_path / f'{kind}.pt'
        torch.save(old, legacy)
        rejected_out = tmp_path / f'rejected-{kind}'
        result = run(consumer, rejected_out, ['--resume', str(legacy)])
        assert result.returncode != 0 and 'sampler recipe differs or is absent' in result.stderr
        assert not rejected_out.exists()


def test_ch22_sharded_sampler_ast_matches_production():
    text = (ROOT / 'tutorial/22_scaling_and_systems.md').read_text()
    blocks = re.findall(r'```python\n(.*?)\n```', text, re.S)
    matches = [block for block in blocks if 'def get_sharded_batch(' in block]
    assert len(matches) == 1
    lesson = ast.parse(matches[0]).body
    production = ast.parse((ROOT / 'code/train_gpu.py').read_text()).body
    actual = next(node for node in production if isinstance(node, ast.FunctionDef)
                  and node.name == 'get_sharded_batch')
    assert len(lesson) == 1 and isinstance(lesson[0], ast.FunctionDef)
    assert ast.dump(lesson[0], include_attributes=False) == ast.dump(actual, include_attributes=False)
