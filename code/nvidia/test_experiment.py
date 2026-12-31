import json
from pathlib import Path
import random
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nvidia.experiment import ExperimentConfig, MetricsLogger, make_run_dir, set_seed
from nvidia.run_experiment import train


def test_json_and_overrides(tmp_path):
    p = tmp_path / "c.json"
    ExperimentConfig(lr=0.002, bf16=True).to_json(p)
    c = ExperimentConfig.from_cli(["--config", str(p), "--lr", "0.003", "--bf16", "false"])
    assert c.lr == 0.003 and not c.bf16 and c.steps == 300
    with pytest.raises(TypeError):
        p.write_text('{"unknown":1}')
        ExperimentConfig.from_json(p)


@pytest.mark.parametrize("change", [{"name":"../escape"}, {"batch":0}, {"lr":float('nan')}, {"heads":3}])
def test_invalid_config(change):
    with pytest.raises(ValueError):
        ExperimentConfig(**change).validate()


def test_run_collision_and_resume_validation(tmp_path):
    c = ExperimentConfig()
    run = make_run_dir(c, tmp_path)
    assert all((run / p).exists() for p in ["config.json", "ckpt", "metrics.jsonl", "log.txt"])
    with pytest.raises(FileExistsError):
        make_run_dir(c, tmp_path)
    c.resume = str(run / "ckpt/last.pt")
    assert make_run_dir(c, tmp_path) == run
    c.lr *= 2
    with pytest.raises(ValueError):
        make_run_dir(c, tmp_path)


def test_append_and_nonfinite(tmp_path):
    logger = MetricsLogger(tmp_path)
    logger.log(step=1, loss=2.0)
    logger.log(step=2, loss=1.0)
    assert [json.loads(s)["step"] for s in (tmp_path / "metrics.jsonl").read_text().splitlines()] == [1, 2]
    with pytest.raises(ValueError):
        logger.log(loss=float('inf'))


def test_seed():
    set_seed(7); a = random.random(), torch.rand(3)
    set_seed(7); b = random.random(), torch.rand(3)
    assert a[0] == b[0] and torch.equal(a[1], b[1])


def test_exact_resume_cpu(tmp_path, monkeypatch):
    import nvidia.run_experiment as runner
    original = runner.make_run_dir
    monkeypatch.setattr(runner, 'make_run_dir', lambda c: original(c, tmp_path))
    args = dict(steps=4, eval_every=2, eval_batches=1, batch=2, block=8,
                d_model=16, layers=1, heads=2, kv_heads=1, d_ff=32)
    full = train(ExperimentConfig(name='full', **args))
    split = train(ExperimentConfig(name='split', stop_after=2, **args))
    train(ExperimentConfig(name='split', resume=str(split / 'ckpt/last.pt'), **args))
    a = torch.load(full / 'ckpt/last.pt', weights_only=False)
    b = torch.load(split / 'ckpt/last.pt', weights_only=False)
    assert a['step'] == b['step'] == 4
    for k in a['model']:
        assert torch.equal(a['model'][k], b['model'][k]), k
    assert torch.equal(a['batch_rng'], b['batch_rng'])
    for recipe in (None, "shifted-windows-v1"):
        old = dict(b)
        if recipe is None:
            old.pop('sampler_recipe')
        else:
            old['sampler_recipe'] = recipe
        legacy = split / 'ckpt/last.pt'
        torch.save(old, legacy)
        with pytest.raises(ValueError, match='sampler recipe'):
            train(ExperimentConfig(name='split', resume=str(legacy), **args))



def test_canonical_ddp_and_accumulation_use_same_windows():
    from nvidia.multigpu_train import canonical_batch
    data = torch.arange(1000)
    for update in (0, 3):
        shards = [canonical_batch(data, 16, 4, update, 7, r, 2, 1)[0] for r in (0, 1)]
        micros = [canonical_batch(data, 16, 4, update * 2 + m, 7, 0, 1, 2)[0] for m in (0, 1)]
        assert torch.equal(torch.cat(shards), torch.cat(micros))
