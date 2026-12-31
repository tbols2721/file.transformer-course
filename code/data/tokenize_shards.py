"""Spawn CPU tokenizer workers; stream ordered documents to little-endian shards."""
import argparse, hashlib, json, multiprocessing as mp, time
from pathlib import Path
import numpy as np
import sentencepiece as spm
from clean import read_jsonl
SP=None

def init(model):
    global SP
    SP=spm.SentencePieceProcessor(model_file=model)
    if SP.vocab_size()>65536: raise ValueError('uint16 vocabulary overflow')
def encode(d):
    return d['id'], SP.encode(d['text'])+[SP.eos_id()]

def write_shards(documents,out,split,model,workers=4,shard_tokens=2000000):
    if shard_tokens<1: raise ValueError('positive shard size required')
    out=Path(out); out.mkdir(exist_ok=True)
    start=time.perf_counter(); files=[]; index=[]; total=0; local=0; handle=None
    context=mp.get_context('spawn')
    with context.Pool(workers,initializer=init,initargs=(str(model),)) as pool:
        for doc_id,ids in pool.imap(encode,documents,chunksize=16):
            if handle is None or (local and local+len(ids)>shard_tokens):
                if handle: handle.close()
                name=f'{split}_{len(files):03d}.bin'; files.append(name)
                handle=(out/name).open('wb'); local=0
            arr=np.asarray(ids,dtype='<u2'); handle.write(arr.tobytes())
            index.append(dict(id=doc_id,shard=files[-1],offset=local,length=len(ids)))
            total+=len(ids); local+=len(ids)
    if handle: handle.close()
    manifest=dict(version=1,dtype='<u2',eos_id=2,split=split,tokens=total,documents=index,
        tokenizer_sha256=hashlib.sha256(Path(model).read_bytes()).hexdigest(),
        files=[dict(name=n,bytes=(out/n).stat().st_size,sha256=hashlib.sha256((out/n).read_bytes()).hexdigest()) for n in files])
    (out/f'{split}.index.json').write_text(json.dumps(manifest))
    print(split,'documents',len(index),'tokens',total,'bytes',total*2,'shards',len(files),'seconds',round(time.perf_counter()-start,3),flush=True)
    return manifest

def main():
    p=argparse.ArgumentParser(); p.add_argument('--workers',type=int,default=4); a=p.parse_args()
    root=Path('work/chapters/ch39')
    for split in ['train','validation','test']:
        m=write_shards(read_jsonl(root/f'clean_{split}.jsonl'),root/'shards',split,root/'bpe.model',a.workers)
        stats=json.loads((root/'clean_stats.json').read_text())[split]
        print(split,'characters/token',round(stats['after_chars']/m['tokens'],4))
if __name__=='__main__': main()
