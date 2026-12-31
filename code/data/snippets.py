"""Execute the exact short Python examples shown in the chapter."""
import argparse

def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['tokenizer','window']);a=p.parse_args()
    if a.mode=='tokenizer':
        import sentencepiece as spm
        sp = spm.SentencePieceProcessor(model_file='work/chapters/ch39/bpe.model')
        text = 'A 🐙 swims.'
        ids = sp.encode(text)
        print('pieces', sp.encode(text, out_type=str))
        print('round trip', sp.decode(ids) == text)
        print('whitespace changed', sp.decode(sp.encode('A  swims.')) != 'A  swims.')
    else:
        import numpy as np
        data = np.memmap('work/chapters/ch39/shards/train_000.bin', dtype='<u2', mode='r')
        window = data[:9]
        x, y = window[:-1], window[1:]
        print('x', x.tolist(), 'y', y.tolist())
        print('shift', np.array_equal(x[1:], y[:-1]), 'mapped view', np.shares_memory(data, x))
        print('model index dtype', x.astype(np.int64).dtype)
if __name__=='__main__': main()
