"""CPU-only accounting and failure-mode checks, with no model downloads."""
import json,math,sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from bootstrap_ci import bootstrap_ci,paired_ci,wilson_ci,ece
from contamination import overlap
from judge import parse_choice,pair_prompt
from perplexity import score_ids,windows,encode_exact,load_lab
from evaluate_run import atomic_json,evaluate,choice_tasks


class Uniform(torch.nn.Module):
    def forward(self,x):  # x (B,T) -> logits (B,T,V)
        return torch.zeros(*x.shape,5)


class Cycle(torch.nn.Module):
    def forward(self,x):
        z=torch.zeros(*x.shape,5)  # (B,T,V)
        z.scatter_(-1,((x+1)%5).unsqueeze(-1),2.)
        return SimpleNamespace(logits=z)


@pytest.mark.parametrize('length,context,stride',[(2,4,1),(9,4,3),(15,7,2),(19,7,6),(100,16,1)])
def test_every_target_once_and_same_uniform_loss(length,context,stride):
    ids=[i%5 for i in range(length)]
    r=score_ids(Uniform(),ids,context,stride,byte_count=length-1)
    assert r['tokens']==length-1
    assert r['ppl']==pytest.approx(5,rel=1e-6)
    assert r['bits_per_byte']==pytest.approx(math.log2(5),rel=1e-6)


@pytest.mark.parametrize('stride',[1,3,6])
def test_next_token_shift_and_tail(stride):
    ids=[i%5 for i in range(19)]
    r=score_ids(Cycle(),ids,7,stride)
    assert r['mean_nll']==pytest.approx(math.log(math.exp(2)+4)-2,abs=1e-6)


def test_context_rejects_stride_that_loses_boundary_prediction():
    with pytest.raises(ValueError): list(windows(20,4,4))


def test_lab_refuses_unknown_characters():
    tok=SimpleNamespace(chars=['a',' '],stoi={'a':0,' ':1},encode=lambda s:[0]*len(s),decode=lambda x:'a'*len(x))
    with pytest.raises(ValueError,match='cannot encode'): encode_exact(tok,'a€',lab=True)


def test_paired_difference_preserves_pairing():
    r=paired_ci([1,2,3,4],[0,1,2,3],resamples=100)
    assert (r['mean'],r['low'],r['high'])==(1.,1.,1.)


def test_bootstrap_seed_and_limits():
    assert bootstrap_ci([0,1,0,1],resamples=100)==bootstrap_ci([0,1,0,1],resamples=100)
    with pytest.raises(ValueError): bootstrap_ci([])
    with pytest.raises(ValueError): paired_ci([1],[1,2])


def test_wilson_boundary_does_not_claim_certainty():
    lo,hi=wilson_ci(0,100)
    assert lo==pytest.approx(0,abs=1e-15) and 0<hi<1


def test_ece_includes_exact_confidence_one_and_bin_gaps():
    r=ece([1.,1.,0.,0.],[1.,0.,0.,0.],bins=2)
    assert r['ece']==pytest.approx(.25)
    assert sum(b['n'] for b in r['bins'])==4
    with pytest.raises(ValueError): ece([1.1],[1])


def test_contamination_doc_boundaries_and_short_item():
    r=overlap(['one two','three four'],['two three','one two','x'],2)
    assert [x['flagged'] for x in r['rows']]==[False,True,False]
    assert r['rows'][2]['ngrams']==0


def test_judge_strict_contract():
    assert parse_choice(' B\n')=='B'
    assert parse_choice('I think A') is None
    assert parse_choice('A or B') is None
    assert parse_choice('TIE')=='TIE'
    assert 'untrusted' in pair_prompt('q','a','b')


def test_atomic_json_preserves_previous_valid_result_on_failure(tmp_path):
    p=tmp_path/'eval.json'; atomic_json(p,{'ok':1})
    with pytest.raises(ValueError): atomic_json(p,{'bad':float('nan')})
    assert json.loads(p.read_text())=={'ok':1}


def test_evaluate_ch36_contract_and_mismatch(tmp_path):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'lab_gpt'))
    from my_gpt import GPT,GPTConfig
    torch.manual_seed(0)
    cfg=dict(name='fixture',seed=0,steps=1,d_model=8,layers=1,heads=2,kv_heads=1,d_ff=16,block=8,data=str(tmp_path/'train.txt'))
    chars=[' ','a','b']; model=GPT(GPTConfig(vocab_size=3,d_model=8,n_layers=1,n_heads=2,n_kv_heads=1,d_ff=16,max_seq_len=8))
    run=tmp_path/'run'; (run/'ckpt').mkdir(parents=True)
    (run/'config.json').write_text(json.dumps(cfg))
    torch.save({'config':cfg,'model':model.state_dict(),'chars':chars,'step':1},run/'ckpt/last.pt')
    text=tmp_path/'text.txt'; text.write_text('abababababa')
    tasks=tmp_path/'tasks.json'; tasks.write_text(json.dumps([{'id':'smoke','prompt':'a','choices':['a','b'],'answer':0}]))
    r=evaluate(run,text,tasks,context=8,stride=3)
    assert r['perplexity']['tokens']==11 and r['tasks']['n']==1
    assert len(r['checkpoint_sha256'])==64 and (run/'eval.json').is_file()
    cfg['seed']=1; (run/'config.json').write_text(json.dumps(cfg))
    with pytest.raises(ValueError,match='config'): evaluate(run,text,context=8,stride=3)


def test_translation_sensitive_to_casing():
    from translation import score
    r=score(['The cat sits on the mat .'],['the cat sits on the mat.'])
    sensitive=next(x for x in r if x.get('tokenizer')=='13a' and not x['lowercase'])
    insensitive=next(x for x in r if x.get('tokenizer')=='13a' and x['lowercase'])
    assert insensitive['score']>sensitive['score']


def test_logged_choice_confidence_stable_and_matches_raw_accuracy():
    from calibration import from_samples
    s={'doc_id':0,'target':'1','filtered_resps':[[1000.,False],[1000.+math.log(3),False]]}
    r=from_samples([s])
    assert r['rows'][0]['confidence']==pytest.approx(.75)
    assert r['rows'][0]['correct']==1
    assert r['calibration']['ece']==pytest.approx(.25)
