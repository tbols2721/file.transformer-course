import json
import tempfile
import numpy as np
import pytest
import torch
from hypothesis import given, strategies as st
from .support import ROOT
from evals.tests_examples.support import shards, bpe
from data.loader import ShardLoader
from lab_gpt.train_gpt import CharTokenizer
from wmt14.prepare_data import collate, bucket_batches, encode_split, load_spm
from evals.tests_examples.test_data import validate_splits


@pytest.mark.data
@pytest.mark.parametrize('bad', [ [{'id':'x','text':1}], [{'id':'z','text':' SAME '}],
    [{'id':'b','text':'new'},{'id':'c','text':'new'}] ])
def test_schema_duplicates_and_leakage_rejected(bad):
    with pytest.raises(ValueError): validate_splits([{'id':'a','text':'same'}],bad)


@pytest.mark.data
@pytest.mark.property
@given(st.integers(1,8),st.integers(1,8))
def test_every_legal_shard_window(block,extra):
    with tempfile.TemporaryDirectory() as temp:
        loader=shards(temp,(block+extra,block+extra+1),block=block,batch=2*extra+1)
        class Enumerate:
            def integers(self,low,high,size):
                assert (low,high,size)==(0,2*extra+1,2*extra+1)
                return np.arange(high)
        loader.rng=Enumerate()
        x,y=loader.batch_numpy()  # (windows,block)
        assert x[:,0].tolist()==list(range(extra))+list(range(100,101+extra))
        np.testing.assert_array_equal(y,x+1)
        assert np.all(x//100==y//100)


@pytest.mark.data
@pytest.mark.property
@given(st.text(alphabet='abc \n\t',max_size=32))
def test_tokenizer_round_trips(text):
    tok=bpe(); assert tok.decode(tok.encode(text))==text
    char=CharTokenizer('abc \n\t'); assert char.decode(char.encode(text))==text


@pytest.mark.data
def test_corrupt_shard_manifest_rejected(tmp_path):
    loader=shards(tmp_path)
    obj=json.loads(loader.index.read_text()); obj['files'][0]['bytes']+=2
    loader.index.write_text(json.dumps(obj))
    with pytest.raises(ValueError,match='invalid shard length'): ShardLoader(loader.index)


@pytest.mark.data
def test_translation_shift_padding_and_batch_coverage():
    src,tgt=[[4,5],[6]],[[7],[8,9]]
    source,before,after=collate(src,tgt,[0,1])  # (B,S), (B,T), (B,T)
    assert source.tolist()==[[4,5],[6,0]]
    assert before.tolist()==[[1,7,0],[1,8,9]]
    assert after.tolist()==[[7,2,0],[8,9,2]]
    assert before.dtype==torch.long
    batches=bucket_batches(src,tgt,max_tokens=6,rng=np.random.default_rng(0))
    assert sorted(i for batch in batches for i in batch)==[0,1]


@pytest.mark.data
@pytest.mark.spark
def test_local_wmt_schema_and_tokenizer():
    root=ROOT/'code/wmt14/data/wmt14'
    absent=[name for name in ('spm.model','valid.pt','test.pt') if not (root/name).is_file()]
    if absent:  # code/wmt14/data/ is gitignored: a fresh copy of the tree has the code but not the prepared data
        pytest.skip(f"prepared WMT14 data absent ({', '.join(absent)} not in code/wmt14/data/wmt14, which is gitignored); "
                    'restore online with `.venv/bin/python code/wmt14/prepare_data.py --dataset wmt14 '
                    '--vocab_size 37000 --spm_sentences 2000000` (code/wmt14/README.md)')
    sp=load_spm(root/'spm.model')
    for split in ('valid','test'):
        obj=torch.load(root/f'{split}.pt',weights_only=True)
        assert set(obj)=={'src','tgt'} and len(obj['src'])==len(obj['tgt'])>0
        for side in obj.values():
            assert all(isinstance(seq,list) and seq and all(type(i) is int and 0<=i<sp.vocab_size() for i in seq) for seq in side)
    text='A small test.'
    assert sp.decode(sp.encode(text))==text
    encoded,dropped=encode_split(sp,[text,' '.join([text]*100)],[text,text],max_len=20)
    assert len(encoded['src'])==1 and dropped==1


@pytest.mark.data
@pytest.mark.unit
def test_gpt_sampler_includes_last_legal_start(monkeypatch):
    from lab_gpt.train_gpt import get_batch
    def last_start(high,size,generator=None):
        assert high==2, 'N=6, block=4 requires starts 0 and 1 (exclusive high=2)'
        return torch.ones(size,dtype=torch.long)
    monkeypatch.setattr(torch,'randint',last_start)
    x,y=get_batch(torch.arange(6),4,1)  # (B=1,T=4)
    assert x.tolist()==[[1,2,3,4]] and y.tolist()==[[2,3,4,5]]
