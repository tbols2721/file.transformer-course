import json
import numpy as np
import pytest
from .support import shards, bpe
from data.loader import ShardLoader
from lab_gpt.train_gpt import CharTokenizer

def validate_splits(train, test):
    seen = set()
    for split in (train, test):
        for row in split:
            if set(row) != {'id', 'text'} or not all(isinstance(x, str) for x in row.values()):
                raise ValueError('schema')
            # Content, not row IDs, defines exact duplicates in this fixture.
            key = ' '.join(row['text'].casefold().split())
            if key in seen:
                raise ValueError('duplicate or leakage')
            seen.add(key)

def test_split_schema_and_leakage():
    train = [{'id': 'a', 'text': 'Red fox'}]
    validate_splits(train, [{'id': 'b', 'text': 'Blue bird'}])
    for bad in ([{'id': 'b', 'text': ' red FOX '}], [{'id': 'b', 'text': 1}], train):
        with pytest.raises(ValueError): validate_splits(train, bad)
    with pytest.raises(ValueError): validate_splits(train + train, [])

def test_loader_schema_shift_determinism_and_boundaries(tmp_path):
    a, b = shards(tmp_path), shards(tmp_path, seed=0)
    for _ in range(5):
        x, y = a.batch_numpy()  # (B,T), (B,T)
        xx, yy = b.batch_numpy()
        assert x.shape == (8, 3) and x.dtype == np.int64
        np.testing.assert_array_equal(y, x + 1)
        np.testing.assert_array_equal(x, xx)
        np.testing.assert_array_equal(y, yy)
        assert np.all((x // 100) == (y // 100))
    assert a.cumulative.tolist() == [6, 10]
    assert [x.tolist() for x, _ in a.sequential()] == [[0,1,2], [3,4,5], [100,101,102], [103,104,105]]
    data = json.loads(a.index.read_text())
    data['dtype'] = '<f4'
    a.index.write_text(json.dumps(data))
    with pytest.raises(ValueError, match='dtype'): ShardLoader(a.index)

@pytest.mark.parametrize('length,block', [(3,3), (2,4)])
def test_loader_rejects_no_targets(tmp_path, length, block):
    with pytest.raises(ValueError, match='no legal windows'): shards(tmp_path, (length,), block)

def test_tokenizer_roundtrip_and_special_tokens():
    tok = bpe()
    text = 'abc cab\n\t'
    ids = tok.encode(text, add_special=True)
    assert ids[0] == tok.bos_id and ids[-1] == tok.eos_id
    assert len({tok.pad_id, tok.bos_id, tok.eos_id, tok.unk_id}) == 4
    assert tok.decode(ids) == text
    assert tok.unk_id in tok.encode('z')
    char = CharTokenizer('abc ')
    assert char.decode(char.encode('cab a')) == 'cab a'
    with pytest.raises(KeyError): char.encode('z')

def test_translation_collation_special_tokens_and_padding():
    import torch
    from wmt14.prepare_data import collate, bucket_batches
    src, tgt = [[4,5],[6]], [[7],[8,9]]
    source, before, after = collate(src,tgt,[0,1])  # (B,S), (B,T), (B,T)
    assert source.tolist() == [[4,5],[6,0]]
    assert before.tolist() == [[1,7,0],[1,8,9]]
    assert after.tolist() == [[7,2,0],[8,9,2]]
    assert source.dtype == before.dtype == after.dtype == torch.long
    batches = bucket_batches(src,tgt,max_tokens=6,rng=np.random.default_rng(0))
    assert sorted(i for batch in batches for i in batch) == [0,1]

def test_loader_rejects_corrupt_byte_count(tmp_path):
    loader = shards(tmp_path)
    data = json.loads(loader.index.read_text())
    data['files'][0]['bytes'] += 2
    loader.index.write_text(json.dumps(data))
    with pytest.raises(ValueError,match='invalid shard length'):
        ShardLoader(loader.index,block=3)
