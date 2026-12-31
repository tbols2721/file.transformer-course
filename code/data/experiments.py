"""Small reproducible arithmetic/representation experiments for the chapter."""
import argparse, hashlib, json, math, unicodedata
from pathlib import Path
import numpy as np

def main():
    p=argparse.ArgumentParser(); p.add_argument('mode',choices=['clean','sources','mix','packing','storage','audit']); a=p.parse_args()
    root=Path('work/chapters/ch39')
    if a.mode=='clean':
        from clean import clean_text,language_ok
        s='Ａlice writes about the oﬃce and shares alice@example.org and 212-555-1234.'
        print('NFKC',repr(unicodedata.normalize('NFKC',s))); print('clean',clean_text(s))
        print('heuristic admits French',language_ok('Bonjour tout le monde'))
    elif a.mode=='sources':
        records=list((root/'raw_validation.jsonl').open())
        d=next(json.loads(line) for line in records if json.loads(line)['title']); print('source',d['source'],'split',d['split'],'id',d['id'],'title',d['title'])
        print('same text hash equal',hashlib.sha256(d['text'].encode()).hexdigest()==hashlib.sha256(d['text'].encode()).hexdigest())
    elif a.mode=='mix':
        sizes=np.array([80,20]); probs=np.array([.5,.5]); total=1000
        print('source tokens',sizes.tolist(),'mixture probabilities',probs.tolist())
        print('sampled tokens',(probs*total).astype(int).tolist(),'equivalent epochs',(probs*total/sizes).tolist())
        print('paper sampled epochs',4000*4096/35686)
        print('ppl at loss 2',math.exp(2))
        print('mean loss',[1.,3.],'ppl exp(mean)',math.exp(np.mean([1.,3.])),'mean ppl',np.mean(np.exp([1.,3.])))
    elif a.mode=='packing':
        docs=[[10,11,2],[20,21,22,2]]; stream=sum(docs,[])
        print('stream',stream,'x',stream[:-1],'y',stream[1:])
        ids=np.array([0,0,0,1,1,1,1]); positions=np.arange(len(ids))
        mask=(positions[:,None]>=positions[None,:]) & (ids[:,None]==ids[None,:])
        print('boundary mask row at next document',mask[3].astype(int).tolist())
        print('padded slots',2*7,'useful tokens',sum(map(len,docs)),'packed slots',7)
    elif a.mode=='storage':
        for split in ['train','validation','test']:
            m=json.loads((root/f'shards/{split}.index.json').read_text()); stats=json.loads((root/'clean_stats.json').read_text())[split]
            textbytes=sum(len(json.loads(s)['text'].encode()) for s in (root/f'clean_{split}.jsonl').open())
            print(split,'UTF8_bytes',textbytes,'binary_bytes',m['tokens']*2,'UTF8/binary',round(textbytes/(m['tokens']*2),4),'tokens',m['tokens'])
        print('uint16 max',int(np.iinfo(np.uint16).max),'uint16 bytes',np.dtype('<u2').itemsize,'int64 bytes',np.dtype('int64').itemsize)
    else:
        for split in ['train','validation','test']:
            m=json.loads((root/f'shards/{split}.index.json').read_text()); docs=m['documents']
            assert sum(d['length'] for d in docs)==m['tokens']
            for f in m['files']:
                path=root/'shards'/f['name']; assert hashlib.sha256(path.read_bytes()).hexdigest()==f['sha256']
            for d in docs:
                mapp=np.memmap(root/'shards'/d['shard'],dtype='<u2',mode='r')
                assert mapp[d['offset']+d['length']-1]==m['eos_id']
            print(split,'document offsets, token sums, EOS, shard SHA256 OK')
        h={s:{json.loads(line)['sha256'] for line in (root/f'clean_{s}.jsonl').open()} for s in ['train','validation','test']}
        print('train/exact-heldout-overlap',len(h['train']&(h['validation']|h['test'])))
if __name__=='__main__': main()
