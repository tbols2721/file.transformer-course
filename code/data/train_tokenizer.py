"""Train BPE on training articles only; bounded deterministic training sample."""
import argparse, hashlib, json, time
from pathlib import Path
import sentencepiece as spm
from clean import read_jsonl

def main():
    p=argparse.ArgumentParser(); p.add_argument('--vocab',type=int,default=16000); p.add_argument('--lines',type=int,default=100000); a=p.parse_args()
    root=Path('work/chapters/ch39'); start=time.perf_counter(); count=0
    with (root/'tokenizer_train.txt').open('w') as f:
        for d in read_jsonl(root/'clean_train.jsonl'):
            for line in d['text'].splitlines():
                if len(line.encode())<=16000:
                    f.write(line+'\n'); count+=1
                if count>=a.lines: break
            if count>=a.lines: break
    spm.SentencePieceTrainer.train(input=str(root/'tokenizer_train.txt'),model_prefix=str(root/'bpe'),
        vocab_size=a.vocab,model_type='bpe',character_coverage=1.0,byte_fallback=True,
        normalization_rule_name='identity',num_threads=4,shuffle_input_sentence=False,
        input_sentence_size=0,max_sentence_length=16000,pad_id=0,bos_id=1,eos_id=2,unk_id=3,
        minloglevel=2)
    sp=spm.SentencePieceProcessor(model_file=str(root/'bpe.model'))
    print('vocab',sp.vocab_size(),'training_lines',count,'seconds',round(time.perf_counter()-start,3))
    print('model SHA256',hashlib.sha256((root/'bpe.model').read_bytes()).hexdigest())
    s='The Transformer learns from text.'; print('text',s); print('pieces',sp.encode(s,out_type=str)); print('ids',sp.encode(s)); print('decoded',sp.decode(sp.encode(s)))
    print('special IDs',sp.pad_id(),sp.bos_id(),sp.eos_id(),sp.unk_id())
if __name__=='__main__': main()
