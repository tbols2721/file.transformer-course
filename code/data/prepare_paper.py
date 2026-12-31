"""Chapter 19 contiguous split encoded with the WikiText-trained tokenizer."""
from pathlib import Path
from tokenize_shards import write_shards

def main():
    root=Path('work/chapters/ch39'); text=' '.join(Path('paper/attention_is_all_you_need.txt').read_text().split())
    split=int(.9*len(text))
    for name,part in [('train',text[:split]),('validation',text[split:])]:
        write_shards(iter([dict(id='paper:'+name,text=part)]),root/'paper_shards',name,root/'bpe.model',workers=1)
if __name__=='__main__': main()
