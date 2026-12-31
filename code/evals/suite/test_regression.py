import json
from pathlib import Path
import pytest
import torch
from .build_goldens import snapshot
from .support import ROOT, sha

GOLDENS=Path(__file__).with_name('goldens')


@pytest.mark.regression
@pytest.mark.parametrize('seed',[0,1,2])
def test_trained_greedy_and_logits(seed):
    manifest=json.loads((GOLDENS/'manifest.json').read_text())
    expected=manifest['gpt'][seed]
    path=GOLDENS/expected['checkpoint']
    assert sha(path)==expected['sha256'], 'checkpoint changed without reviewed manifest'
    actual=snapshot(path)
    assert actual['tokens']==expected['tokens']
    torch.testing.assert_close(torch.tensor(actual['logits']),torch.tensor(expected['logits']),
        atol=manifest['logit_atol'],rtol=manifest['logit_rtol'])


@pytest.mark.regression
@pytest.mark.training
def test_real_gpt_cli_resume(tmp_path):
    # Reuse the existing regression at its production CLI boundary, preserving its full oracle.
    from lab_gpt.test_resume import test_cli_resume_matches_uninterrupted
    test_cli_resume_matches_uninterrupted(tmp_path)


@pytest.mark.regression
def test_default_training_path_is_in_this_checkout():
    from lab_gpt.train_gpt import DEFAULT_TXT
    assert DEFAULT_TXT==ROOT/'paper/attention_is_all_you_need.txt'
    assert DEFAULT_TXT.is_file()


@pytest.mark.regression
def test_measurement_replay_actually_loads_trained_weights():
    # History: the first replay helper skipped load_state_dict and differed by ~10 logits.
    # Exact (bitwise) replay is a fair demand only on the machine that extracted the goldens;
    # another CPU (x86 vs aarch64, other kernels) legitimately differs by a few float32 ulps.
    from .measure import replay, on_generating_machine
    manifest=json.loads((GOLDENS/'manifest.json').read_text())
    exact=on_generating_machine(manifest)
    for row in replay('cpu'):
        assert row['tokens_equal'], row
        if exact: assert row['max_abs']==0, row
        else: assert row['within_tolerance'], row


@pytest.mark.regression
def test_replay_measurements_are_current_and_inside_policy():
    # The tolerance must cover every machine we have actually measured, and the
    # measurements must refer to the checkpoints that are in the repository now.
    from .measure import MEASUREMENTS, CUDA_ATOL
    manifest=json.loads((GOLDENS/'manifest.json').read_text())
    record=json.loads(MEASUREMENTS.read_text())
    assert record['checkpoints']==[r['sha256'] for r in manifest['gpt']], 'goldens rebuilt: re-measure every machine'
    assert record['generating_machine']['host']==manifest['host']
    assert record['generating_machine']['torch']==manifest['torch']
    rows=record['measurements']
    assert len({(r['host'],r['device']) for r in rows})>=2, 'need at least two measured surfaces'
    for row in rows:
        assert row['tokens_equal'] and len(row['max_abs'])==len(manifest['gpt'])
        if row['device']=='cuda':
            assert max(row['max_abs'])<CUDA_ATOL
        elif row['host']==manifest['host'] and row['torch']==manifest['torch']:
            assert max(row['max_abs'])==0
        else:  # the absolute term alone covers it; rtol adds more room for large logits
            assert max(row['max_abs'])<=manifest['logit_atol']


@pytest.mark.regression
@pytest.mark.gpu
def test_cuda_replay_matches_reviewed_cpu_golden():
    from .measure import replay, CUDA_ATOL
    for row in replay('cuda'):
        assert row['tokens_equal'] and row['max_abs']<CUDA_ATOL
