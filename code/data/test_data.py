"""CPU correctness tests: boundaries, privacy policy, MinHash, storage and shifts."""
import json, sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).parent))
from clean import clean_text,digest,language_ok
from dedup_minhash import MinHashLSH,jaccard,shingles
from inspect_corpus import documents
from loader import ShardLoader

def test_articles_not_rows():
    rows=[{'text':s} for s in [' = First article = \n','paragraph a\n',' = = Subheading = = \n','paragraph b\n',' = Second article = \n','paragraph c\n']]
    docs=list(documents(rows)); assert len(docs)==2
    assert 'paragraph b' in docs[0]['text'] and 'paragraph c' not in docs[0]['text']
def test_nfkc_and_pii():
    text,n=clean_text('Ａ long sentence contains a contact alice@example.org and phone 212-555-1234.')
    assert text.startswith('A long') and n==2 and 'alice@' not in text and '[PHONE]' in text
def test_boilerplate_and_short_lines():
    text,_=clean_text('tiny\nPrivacy policy including many words that should be removed.\nThis useful sentence should survive because it is long enough.')
    assert text.startswith('This useful')
def test_gutenberg_markers():
    text,_=clean_text('header\n*** START OF THE PROJECT GUTENBERG EBOOK TEST ***\nThis sentence is long enough to survive the line cleaning.\n*** END OF THE PROJECT GUTENBERG EBOOK TEST ***\ntrailer')
    assert text=='This sentence is long enough to survive the line cleaning.'
def test_language_limitations():
    assert language_ok('This is English') and language_ok('Bonjour tout le monde')
    assert not language_ok('中文文字')
def test_minhash_and_candidates():
    m=MinHashLSH(); text='one two three four five six seven eight nine ten'
    assert m.duplicate(text,'a') is None and m.duplicate(text,'b')=='a'
    assert m.duplicate('one two','c') is None and m.duplicate('three four','d') is None
    assert jaccard({'a','b'},{'b','c'})==pytest.approx(1/3)
def test_deterministic_hash():
    assert MinHashLSH().signature(shingles('one two three four five six'))==MinHashLSH().signature(shingles('one two three four five six'))
    assert digest('a')!=digest('b')
def fixture_index(tmp_path):
    files=[]
    for name,ids in [('a.bin',range(12)),('b.bin',range(100,110))]:
        np.array(list(ids),dtype='<u2').tofile(tmp_path/name); files.append(dict(name=name,bytes=(tmp_path/name).stat().st_size))
    path=tmp_path/'train.index.json'; path.write_text(json.dumps(dict(dtype='<u2',files=files))); return path
def test_loader_shift_dtype_no_cross_shard(tmp_path):
    loader=ShardLoader(fixture_index(tmp_path),block=4,batch=100)
    x,y=loader.batch_numpy(); assert x.dtype==np.int64 and np.array_equal(x[:,1:],y[:,:-1])
    assert np.all(np.diff(x,axis=1)==1) and np.all(y[:,-1]-x[:,-1]==1)
    assert np.shares_memory(loader.maps[0],loader.maps[0][1:3])
def test_random_replay_and_sequential(tmp_path):
    path=fixture_index(tmp_path); a,b=ShardLoader(path,4,2,0),ShardLoader(path,4,2,0)
    assert np.array_equal(a.batch_numpy()[0],b.batch_numpy()[0])
    assert len(list(a.sequential()))==4
    with pytest.raises(ValueError): ShardLoader(path,100,2)
def test_corruption_fails(tmp_path):
    path=fixture_index(tmp_path); (tmp_path/'a.bin').write_bytes(b'bad')
    with pytest.raises(ValueError): ShardLoader(path)

def test_spawn_tokenization_index_eos(tmp_path):
    import sentencepiece as spm
    from tokenize_shards import write_shards
    source=tmp_path/'text.txt'; source.write_text(('the model learns from text and data\n'*20))
    prefix=tmp_path/'toy'
    spm.SentencePieceTrainer.train(input=str(source),model_prefix=str(prefix),vocab_size=40,
        model_type='bpe',pad_id=0,bos_id=1,eos_id=2,unk_id=3,minloglevel=2,num_threads=1)
    docs=[dict(id='a',text='the model learns'),dict(id='b',text='from text and data')]
    index=write_shards(iter(docs),tmp_path/'shards','train',tmp_path/'toy.model',workers=1,shard_tokens=8)
    assert [d['id'] for d in index['documents']]==['a','b']
    assert len(index['files'])==2
    for d in index['documents']:
        arr=np.fromfile(tmp_path/'shards'/d['shard'],dtype='<u2')
        assert arr[-1]==2 and len(arr)==d['length']

def test_lsh_collision_needs_exact_confirmation():
    m=MinHashLSH()
    m.signature=lambda values: tuple([1]*m.size)  # force band collision, not text similarity
    assert m.duplicate('one two three four five six seven eight','a') is None
    assert m.duplicate('red blue green black white brown purple yellow','b') is None
    assert m.comparisons==1


def test_scripts_write_reader_folder_and_match_chapter_snippets():
    """Chapter 39 commands name work/chapters/ch39; the scripts must read and write the same folder."""
    here=Path(__file__).parent
    for script in here.glob('*.py'):
        if script.name.startswith('test_'): continue
        assert 'runs/' not in script.read_text(), f'{script.name} must not read or write author evidence under runs/'
    chapter=(here.parents[1]/'tutorial/39_data_engineering.md').read_text()
    snippets=(here/'snippets.py').read_text()
    for line in ["sp = spm.SentencePieceProcessor(model_file='work/chapters/ch39/bpe.model')",
                 "data = np.memmap('work/chapters/ch39/shards/train_000.bin', dtype='<u2', mode='r')"]:
        assert line in chapter and line in snippets
