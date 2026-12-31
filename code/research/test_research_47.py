"""CPU-only checks of the Chapter 47 evidence pipeline and teaching artifacts."""
import importlib.util
import json
import math
from pathlib import Path
import subprocess
import sys

import pytest

from runs_artefacts import require_ignored_files, require_runs

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).parent
spec=importlib.util.spec_from_file_location('ch47',HERE/'ch47_experiment.py')
mod=importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


@pytest.mark.parametrize('name',['ch47_experiment.py','ch47_followup.py','ch47_numbers.py'])
def test_cli_help_without_training(name):
    result=subprocess.run([sys.executable,str(HERE/name),'--help'],capture_output=True,text=True,timeout=20)
    assert result.returncode==0,result.stderr
    assert 'usage:' in result.stdout


def test_paired_effect_direction_and_sample_sd():
    result=mod.paired_summary([3.,4.],[2.,4.5])
    assert result['differences']==[1.,-.5]
    assert result['mean']==.25
    assert result['sample_sd']==pytest.approx(math.sqrt(1.125))
    with pytest.raises(ValueError): mod.paired_summary([1.],[1.])
    with pytest.raises(ValueError): mod.paired_summary([1.,2.],[1.])


def test_templates_have_decision_fields():
    required={
      'paper_reading_template.md':['Claim','Evidence','Gap','change my mind'],
      'research_log_template.md':['Date','Question','Prediction','Setup','Result','Interpretation','Surprise','Next','critique'],
      'review_template.md':['Summary','Strengths','concerns','Confidence'],
      'ch47_experiment_template.md':['Trivial','Strong-known','ablated','stopping'],
      'ch47_hygiene.md':['Before spending','While running','Before claiming','Before sharing']}
    for name,fields in required.items():
        content=(HERE/name).read_text()
        for field in fields: assert field.lower() in content.lower(),(name,field)
        assert content.count('```')%2==0


def test_primary_contract_and_pairing():
    require_runs('runs/47')
    rows=json.loads((ROOT/'runs/47/sweep/summary.json').read_text())
    assert {(r['lr'],r['seed']) for r in rows}=={(lr,s) for lr in [.0003,.001,.003] for s in [0,1]}
    assert all(r['steps']==120 and r['params']==1120896 and r['tokens']==122880 for r in rows)
    for seed in [0,1]:
        rr=[r for r in rows if r['seed']==seed]
        assert len({r['initial_val'] for r in rr})==1
        configs=[json.loads((ROOT/f"runs/47/sweep/lr{r['lr']:g}-s{seed}/config.json").read_text()) for r in rr]
        assert len({r['data_sha256'] for r in configs})==1
        assert all(c['eval_starts']==configs[0]['eval_starts'] for c in configs)
        assert all(c['device']=='cpu' and c['dtype']=='float32' for c in configs)
    a=[next(r['final_val'] for r in rows if r['seed']==s and r['lr']==.001) for s in [0,1]]
    b=[next(r['final_val'] for r in rows if r['seed']==s and r['lr']==.003) for s in [0,1]]
    saved=json.loads((ROOT/'runs/47/sweep/effect.json').read_text())
    assert mod.paired_summary(a,b)==saved
    assert saved['differences'][0]>=.05 and saved['differences'][1]<.05


def test_saved_checkpoint_reproduces_validation():
    import torch
    import torch.nn.functional as F
    from my_gpt import GPT,GPTConfig
    from train_gpt import CharTokenizer,load_text,split_data
    torch.set_num_threads(4)
    require_runs('runs/47')
    require_ignored_files('runs/47/sweep/lr0.001-s0/last.pt',
                          how='*.pt is gitignored and exists only in the checkout that ran the sweep; '
                              'make your own with `code/research/ch47_experiment.py sweep --out work/chapters/ch47/mine/sweep`')
    run=ROOT/'runs/47/sweep/lr0.001-s0'
    # Trusted local checkpoint produced by this chapter, never an external pickle.
    ck=torch.load(run/'last.pt',map_location='cpu',weights_only=False)
    config=ck['config']
    model=GPT(GPTConfig(**config['model'])).eval()
    model.load_state_dict(ck['model'])
    tok=CharTokenizer(config['vocabulary'])
    _,va=split_data(tok.encode(load_text(ROOT/'paper/attention_is_all_you_need.txt')))
    values=[]
    with torch.no_grad():
        starts=config['eval_starts']
        for off in range(0,len(starts),16):
            chosen=starts[off:off+16]
            x=torch.stack([va[i:i+64] for i in chosen])  # (B,T)
            y=torch.stack([va[i+1:i+65] for i in chosen])  # (B,T)
            z=model(x)  # (B,T,V)
            loss=F.cross_entropy(z.flatten(0,1),y.flatten(),reduction='none').reshape(y.shape)  # (B,T)
            values.extend(loss.mean(-1).tolist())
    assert values==pytest.approx(json.loads((run/'window_losses.json').read_text()),abs=1e-6)
    assert sum(values)/len(values)==pytest.approx(json.loads((run/'done.json').read_text())['final_val'],abs=1e-6)


def test_writeup_lengths_and_thread_status():
    chapter=(ROOT/'tutorial/47_how_research_works.md').read_text()
    require_runs('runs/47')
    note=(ROOT/'runs/47/result_note.md').read_text().split('\n\n',1)[1]
    abstract=(ROOT/'runs/47/abstract_150.md').read_text()
    assert len(note.split())==300
    assert len(abstract.split())==150
    assert note.strip() in chapter and abstract.strip() in chapter
    assert 'NOT POSTED' in (ROOT/'runs/47/thread_draft.md').read_text()


def test_training_time_budget_and_replication_separation():
    require_runs('runs/47')
    pilot=json.loads((ROOT/'runs/47/pilot/done.json').read_text())
    primary=json.loads((ROOT/'runs/47/sweep/summary.json').read_text())
    fresh=json.loads((ROOT/'runs/47/replication/summary.json').read_text())
    assert {r['seed'] for r in fresh}=={2,3}
    assert len(fresh)==4
    assert all(math.isfinite(r['final_val']) for r in [pilot]+primary+fresh)
    assert sum(r['cpu_seconds'] for r in [pilot]+primary+fresh)<1800
    assert all(r['seconds']<180 for r in [pilot]+primary+fresh)


def test_numbers_example_runs():
    result=subprocess.run([sys.executable,str(HERE/'ch47_numbers.py')],capture_output=True,text=True,check=True)
    assert 'pooled=83.0%' in result.stdout and 'pooled=43.0%' in result.stdout
    assert 'A=55.0% B=62.5%' in result.stdout


def test_original_source_consistency_and_current_replay():
    require_runs('runs/47')
    root=ROOT/'runs/47'
    configs=[json.loads((root/'pilot/config.json').read_text())]
    configs += [json.loads(p.read_text()) for folder in ['sweep','replication'] for p in (root/folder).glob('lr*/config.json')]
    assert len(configs)==11
    assert all(c['code_sha256']==configs[0]['code_sha256'] for c in configs)
    old=root/'sweep/lr0.001-s0'
    replay=root/'replay_audit'
    for name in ['metrics.jsonl','raw.json','window_losses.json']:
        assert (old/name).read_bytes()==(replay/name).read_bytes()
