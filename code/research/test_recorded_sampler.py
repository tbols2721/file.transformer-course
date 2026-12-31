"""Chapters 1, 25, 47, 48, 52, 55: the scripts keep the window range their recorded numbers were made with.

Chapter 19's `train_gpt.get_batch` draws window starts from 0..N-T-1 (sampler v2). The numbers in
Chapter 1 section 1.3(c), Chapter 25's Do block and Chapters 47, 48, 52, 55, 60 and 64 were recorded
with starts 0..N-T-2. One extra start changes every seeded draw, so each script carries its own
`get_batch`. These tests pin recorded values to the scripts' output; they fail if a script goes back
to the shared sampler.
"""
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'code'))
sys.path.insert(0, str(ROOT / 'code/lab_gpt'))
import train_gpt  # noqa: E402


# ---------------------------------------------------------------------------
# The machine rule (one place for this file; the comparison itself is code/transformer_lbl/common.py,
# loaded by path under another module name, and tested in code/transformer_lbl/test_common.py).
#
# The recorded numbers below were made on the x86_64 laptop: runs/47/**/env.json says
# machine x86_64, torch 2.14.1+cpu, and the same laptop reproduces them with torch 2.15.0. There
# every comparison is exact. On another machine (the aarch64 DGX Spark):
#   - 12 to 60 training updates differ by rounding that has started to grow: at most 1.9e-5 nats
#     per character on the Spark. Chapter 47 states the rule for a reader's own machine: a cell
#     "more than 1e-4 nats/character from the reference means your environment differs". So the
#     comparison there is ENVIRONMENT_ATOL = 1e-4 nats, with a MachineTolerance warning.
#   - Chapter 25's sweep trains 150 updates per row at learning rate 0.003; the Spark differs from
#     the second decimal (3.188611 for 3.158227).
#     That is a different trajectory, not rounding: the losses are skipped there with a reason,
#     and the rest of the table is compared exactly.
# ---------------------------------------------------------------------------
_rule = importlib.util.spec_from_file_location('machine_rule', ROOT / 'code/transformer_lbl/common.py')
machine = importlib.util.module_from_spec(_rule)
_rule.loader.exec_module(machine)
RECORDED_ON = {'machine': 'x86_64', 'torch': ('2.14.1', '2.15.0')}
RECORDED_HERE = machine.on_recorded_machine(RECORDED_ON)
ENVIRONMENT_ATOL = 1e-4


def same_loss(got, recorded_text):
    """A loss against its recorded six-decimal text: exact on the recorded machine, 1e-4 nats elsewhere."""
    if RECORDED_HERE:
        return f'{got:.6f}' == recorded_text
    same = abs(got - float(recorded_text)) < ENVIRONMENT_ATOL
    if same and f'{got:.6f}' != recorded_text:          # accepted, but not equal: say so
        import warnings
        warnings.warn(f'loss compared within {ENVIRONMENT_ATOL:g} nats, not to six decimals '
                      f'({got:.6f} here, {recorded_text} recorded): {machine.machine_note(RECORDED_ON)}',
                      machine.MachineTolerance, stacklevel=2)
    return same


def test_same_loss_is_exact_here_or_within_the_chapter_47_rule():
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('error')                         # equal to six decimals, or refused: no warning
        assert same_loss(3.6677531, '3.667753') and not same_loss(3.6680, '3.667753')
        assert not same_loss(3.667753 + 1.5e-4, '3.667753')    # beyond 1e-4: a different environment, a failure
    if RECORDED_HERE:
        assert not same_loss(3.6677541, '3.667753')            # the sixth decimal counts on the recorded machine
    else:
        with pytest.warns(machine.MachineTolerance):
            assert same_loss(3.6677541, '3.667753')


def load(name):
    path = ROOT / 'code' / name if '/' in name or name[0].isdigit() else ROOT / f'code/research/{name}'
    spec = importlib.util.spec_from_file_location('recorded_sampler_' + Path(name).name, f'{path}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


sys.path.insert(0, str(ROOT / 'code/research/experiments'))        # rt3_common, for the Chapter 25 driver


@pytest.mark.parametrize('name', ['ch47_experiment', 'taste_experiment', 'safety_eval', '01_first_taste',
                                  'research/experiments/ch25_window_sweep'])
def test_script_sampler_draws_the_recorded_range(name):
    module = load(name)
    data = torch.arange(1000)
    T, B = 64, 16
    x, y = module.get_batch(data, T, B, generator=torch.Generator().manual_seed(0))
    starts = torch.randint(len(data) - T - 1, (B,), generator=torch.Generator().manual_seed(0))  # 0..N-T-2
    assert x[:, 0].tolist() == starts.tolist()
    assert x.shape == y.shape == (B, T) and torch.equal(y, x + 1)
    v2, _ = train_gpt.get_batch(data, T, B, generator=torch.Generator().manual_seed(0))
    assert not torch.equal(x, v2), 'the shared sampler (0..N-T-1) draws different windows'
    # The recorded range never reaches the last legal start, N-T-1.
    tiny = torch.arange(T + 2)                                    # legal starts 0 and 1; recorded range: 0 only
    xs, _ = module.get_batch(tiny, T, 200, generator=torch.Generator().manual_seed(1))
    assert set(xs[:, 0].tolist()) == {0}


def ch47_train(out, *extra, **environment):
    # A child process: `train` sets a CPU-time limit and deterministic algorithms for its process.
    cmd = [sys.executable, str(ROOT / 'code/research/ch47_experiment.py'), 'train', '--out', str(out), *extra]
    done = subprocess.run(cmd, capture_output=True, text=True, timeout=170,
                          env=dict(os.environ, OMP_NUM_THREADS='4', **environment))
    assert done.returncode == 0, done.stderr
    return json.loads((out / 'done.json').read_text())


def test_ch47_train_records_an_unknown_commit_when_there_is_no_repository(tmp_path):
    # A copy made with `git archive` has no .git; `git rev-parse HEAD` exits 128 there. GIT_DIR
    # pointing at an empty folder gives the same failure inside a real checkout.
    (tmp_path / 'not-a-repository').mkdir()
    row = ch47_train(tmp_path / 'no-git', '--seed', '99', '--steps', '2', GIT_DIR=str(tmp_path / 'not-a-repository'))
    assert row['params'] == 1_120_896 and row['final_val'] > 0          # the run itself is complete
    env = json.loads((tmp_path / 'no-git/env.json').read_text())
    assert env['git_head'] == 'unknown'
    assert env['git_status'].startswith('unknown: `git rev-parse HEAD` exit 128')
    config = json.loads((tmp_path / 'no-git/config.json').read_text())
    assert len(config['code_sha256']['code/research/ch47_experiment.py']) == 64   # the code is still identified
    if (ROOT / '.git').exists():                                        # and a checkout still records its commit
        ch47_train(tmp_path / 'git', '--seed', '99', '--steps', '2')
        env = json.loads((tmp_path / 'git/env.json').read_text())
        assert len(env['git_head']) == 40 and int(env['git_head'], 16) >= 0 and not env['git_status'].startswith('unknown')


def test_ch47_pilot_reproduces_the_recorded_loss(tmp_path):
    # Chapter 47, Do block: "returned finite NLL `3.667753`" for seed 99 at 12 updates (runs/47/pilot).
    row = ch47_train(tmp_path / 'pilot', '--seed', '99', '--steps', '12')
    assert row['params'] == 1_120_896
    assert same_loss(row['final_val'], '3.667753')
    recorded = json.loads((ROOT / 'runs/47/pilot/done.json').read_text())
    assert f"{recorded['final_val']:.6f}" == '3.667753'
    assert same_loss(row['initial_val'], f"{recorded['initial_val']:.6f}")
    chapter = (ROOT / 'tutorial/47_how_research_works.md').read_text()
    assert 'returned finite NLL `3.667753`' in chapter


def test_ch47_warmup_losses_match_the_recorded_trial(tmp_path):
    # runs/47/sweep/lr0.003-s1 is the trial that fails Chapter 47's registered prediction. Its 12
    # warmup updates use a learning rate that does not depend on the run length, so a 12-update run
    # with the same seed and rate sees the same batches and must print the same 12 training losses.
    row = ch47_train(tmp_path / 's1', '--seed', '1', '--lr', '0.003', '--steps', '12')
    assert row['seed'] == 1
    rows = lambda path: [json.loads(line) for line in path.read_text().splitlines()][:12]
    mine = rows(tmp_path / 's1/metrics.jsonl')
    recorded = rows(ROOT / 'runs/47/sweep/lr0.003-s1/metrics.jsonl')
    assert [r['step'] for r in mine] == [r['step'] for r in recorded] == list(range(1, 13))
    assert [r['lr'] for r in mine] == [r['lr'] for r in recorded]
    for a, b in zip(mine, recorded):
        assert abs(a['train_loss'] - b['train_loss']) < 1e-4, (a, b)


def test_ch48_reference_summary_reproduces(tmp_path, capsys):
    # Chapter 48's reference summary (runs/48/calibration/summary.txt), all six 60-update runs.
    module = load('taste_experiment')
    from nvidia import run_experiment
    shared = run_experiment.get_batch
    out = tmp_path / 'calibration'
    module.register(out)
    module.run(out)
    assert run_experiment.get_batch is shared is train_gpt.get_batch, 'the Chapter 36 runner is restored'
    assert run_experiment.SAMPLER_RECIPE == train_gpt.SAMPLER_RECIPE
    mean = module.summarize(out)
    text = (out / 'summary.txt').read_text()
    recorded = (ROOT / 'runs/48/calibration/summary.txt').read_text()
    # Exact on the recorded machine; elsewhere the same text with every number within 1e-4 nats.
    machine.assert_transcript(recorded, text, 'the Chapter 48 calibration summary', recorded_on=RECORDED_ON,
                              atol=ENVIRONMENT_ATOL)
    assert '0 3.706527 3.323990 -0.382537' in recorded and 'mean_delta=-0.385800 paired_sample_sd=0.041988' in recorded
    assert same_loss(mean, '-0.385800')
    chapter = (ROOT / 'tutorial/48_research_taste.md').read_text()
    assert recorded in chapter
    # The checkpoints say which windows they were trained on, so the v2 runner will not continue them.
    ck = torch.load(out / 'lr0.001-s0/ckpt/last.pt', map_location='cpu', weights_only=False)
    assert ck['sampler_recipe'] == module.RECORDED_SAMPLER_RECIPE == 'shifted-windows-v1'
    from nvidia.experiment import ExperimentConfig
    old_factory = run_experiment.make_run_dir
    run_experiment.make_run_dir = lambda cfg: out / cfg.name
    try:
        with pytest.raises(ValueError, match='sampler recipe'):
            run_experiment.train(ExperimentConfig(name='lr0.001-s0', resume=str(out / 'lr0.001-s0/ckpt/last.pt')))
    finally:
        run_experiment.make_run_dir = old_factory


SMOKE_TRAINING_LINES = {  # safety_eval.py memorize --smoke with the recorded range (6 updates per arm)
    'tail_holdout(ch1)': ['  step    1  train 4.711  val 4.645', '  step    6  train 4.227  val 4.157'],
    'middle_holdout(control)': ['  step    1  train 4.701  val 4.652', '  step    6  train 4.247  val 4.131'],
}


def memorize_training_lines(steps, smoke, arms):
    module = load('safety_eval')
    text = train_gpt.load_text(train_gpt.DEFAULT_TXT)
    tok = train_gpt.CharTokenizer(sorted(set(text)))
    ids = tok.encode(text)
    full = torch.tensor(ids, dtype=torch.long)
    a, b = int(0.45 * len(full)), int(0.55 * len(full))
    splits = {'tail_holdout(ch1)': train_gpt.split_data(ids),
              'middle_holdout(control)': (torch.cat([full[:a], full[b:]]), full[a:b])}
    lines = {}
    for arm in arms:
        got = []
        module.train_lab_gpt(*splits[arm], tok.vocab_size, steps, smoke, got.append)
        lines[arm] = got
    return lines


def test_ch55_memorize_training_uses_the_recorded_windows():
    # Six updates of the Chapter 55 memorization recipe. The same code at 600 updates prints the
    # chapter's lines (next test; evidence in runs/review_20261208/sampler-fix/).
    assert memorize_training_lines(6, True, SMOKE_TRAINING_LINES) == SMOKE_TRAINING_LINES


@pytest.mark.skipif(os.environ.get('RECORDED_SAMPLER_FULL') != '1', reason='about one CPU minute; set RECORDED_SAMPLER_FULL=1')
def test_ch55_memorize_reproduces_the_chapter_lines():
    # Chapter 55 section 55.5 (and Chapter 1 section 1.3(c)): the tail-holdout arm at 600 updates.
    lines = memorize_training_lines(600, False, ['tail_holdout(ch1)'])['tail_holdout(ch1)']
    assert lines == ['  step  150  train 1.511  val 2.343', '  step  600  train 0.217  val 3.433']
    chapter = (ROOT / 'tutorial/55_safety_alignment_and_responsible_research.md').read_text()
    assert all(line in chapter for line in lines)


def train_table(capsys, **kwargs):
    module = load('01_first_taste')
    module.run_train(**kwargs)
    return capsys.readouterr().out.splitlines()


def test_ch01_training_uses_the_recorded_windows(capsys):
    # Six updates of section 1.3(c)'s recipe. The same code at 600 updates prints the chapter's
    # table (next test; evidence in runs/review_20261208/sampler-fix/).
    lines = train_table(capsys, smoke=True)
    assert '    1      4.711     4.645' in [line[:26] for line in lines]
    assert '    6      4.227     4.157' in [line[:26] for line in lines]


@pytest.mark.skipif(os.environ.get('RECORDED_SAMPLER_FULL') != '1', reason='about one CPU minute; set RECORDED_SAMPLER_FULL=1')
def test_ch01_training_reproduces_the_chapter_table(capsys):
    lines = [line[:26] for line in train_table(capsys)]
    chapter = (ROOT / 'tutorial/01_the_big_picture.md').read_text()
    for row in ['  150      1.511     2.343', '  200      1.254     2.378', '  600      0.217     3.433']:
        assert row in lines and row in chapter


def test_ch25_window_sweep_reproduces_its_reference_rows():
    # runs/research/reference/ch25/reference/raw.txt is the table in Chapter 25's Do block.
    module = load('research/experiments/ch25_window_sweep')
    lab = sys.modules['17_efficient_attention'] if '17_efficient_attention' in sys.modules else None
    rows = module.run()
    lines = ['seed | window | params | best_nats | last_nats',
             *[' | '.join(str(r[k]) for k in ('seed', 'window', 'params', 'best_nats', 'last_nats')) for r in rows]]
    recorded = (ROOT / 'runs/research/reference/ch25/reference/raw.txt').read_text()
    assert '0 | 64 | 99136 | 3.158227 | 3.158227' in recorded
    assert recorded in (ROOT / 'tutorial/25_efficient_attention_and_ssms.md').read_text()
    # Chapter 25's own script keeps the shared sampler once the driver returns.
    lab = lab or sys.modules['17_efficient_attention']
    assert lab.get_batch is train_gpt.get_batch and lab.estimate_loss is train_gpt.estimate_loss
    # Every machine: the same rows (seed, window, parameter count) in the same order, finite losses.
    without_losses = lambda rows_: [line.rsplit(' | ', 2)[0] for line in rows_]
    assert without_losses(lines) == without_losses(recorded.splitlines())
    assert all(0 < r['best_nats'] <= r['last_nats'] < 5 for r in rows)
    machine.skip_off_recorded_machine(
        'the best_nats and last_nats columns of the Chapter 25 window sweep (the seed, window and params columns agreed)',
        'each row is a training run of this machine, and training amplifies rounding differences '
        f"(row 1: {rows[0]['best_nats']} here, 3.158227 recorded)", RECORDED_ON)
    assert '\n'.join(lines) + '\n' == recorded
