"""Exercise the real training entry points, with tiny self-contained CPU corpora."""
import json
from pathlib import Path
import pytest
import torch
from .build_goldens import command
from .support import ROOT
from wmt14.prepare_data import train_spm, encode_split

pytestmark=pytest.mark.training


@pytest.mark.regression
@pytest.mark.parametrize('seed',[0,1,2])
def test_gpt_cli_loss_after_sixty_steps(tmp_path,seed):
    corpus=tmp_path/'periodic.txt'; corpus.write_text(('abcdefghijklmnop '*100)+'\n')
    out=tmp_path/'gpt'
    command(['code/lab_gpt/train_gpt.py','--data',corpus,'--device','cpu','--no-bf16',
        '--seed',seed,'--steps',60,'--block',16,'--batch',4,'--d-model',32,'--layers',2,
        '--heads',4,'--kv-heads',2,'--d-ff',64,'--warmup',5,'--lr',.015,'--min-lr',.002,
        '--eval-every',60,'--eval-batches',2,'--out',out],tmp_path/'gpt.log')
    ck=torch.load(out/'last.pt',weights_only=True)
    assert ck['step']==60 and .001<ck['best_val']<.01
    assert ck['training_state']['data_sha256']


def test_translation_cli_and_checkpoint(tmp_path):
    sentences=['a red car','a blue car','a red bus','a blue bus']
    corpus=tmp_path/'corpus.txt'; corpus.write_text('\n'.join(sentences*8))
    sp=train_spm([corpus],tmp_path/'spm',32)
    obj,_=encode_split(sp,sentences,sentences)
    for split in ('train','valid'):
        torch.save(obj,tmp_path/f'{split}.pt')
        (tmp_path/f'{split}.de').write_text('\n'.join(sentences)+'\n')
    out=tmp_path/'translation'
    command(['code/wmt14/train_translation.py','--data',tmp_path,'--out',out,'--device','cpu',
        '--steps',8,'--warmup',4,'--factor',.2,'--d_model',16,'--n_layers',1,'--n_heads',2,
        '--d_ff',32,'--dropout',0,'--max_tokens',128,'--eval_every',8,'--ckpt_every',8,
        '--bleu_sentences',4,'--keep',1],tmp_path/'translation.log')
    ck=torch.load(out/'last.pt',weights_only=True)
    avg=torch.load(out/'averaged.pt',weights_only=True)
    assert ck['step']==avg['step']==8
    assert ck['loop_state']['batch_index']>0
    assert all(torch.isfinite(x).all() for x in ck['model'].values())
    for k in ck['model']: torch.testing.assert_close(ck['model'][k],avg['model'][k],atol=0,rtol=0)
    assert 0<ck['log'][-1]['val_nll']<6
