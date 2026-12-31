"""Download, preserve article boundaries, and inspect raw source rows (CPU)."""
import argparse, hashlib, importlib.metadata, json, os, platform, re
from pathlib import Path
from urllib.request import urlopen

def documents(rows):
    parts, title = [], ''
    for row in rows:
        text = row['text']
        if re.match(r'^\s*= [^=].*[^=] =\s*$', text):
            if parts:
                yield {'title': title, 'text': ''.join(parts)}
            parts, title = [], text.strip()
        parts.append(text)
    if any(p.strip() for p in parts):
        yield {'title': title, 'text': ''.join(parts)}

def main():
    p = argparse.ArgumentParser(); p.add_argument('--download', action='store_true'); p.add_argument('--lid-download', action='store_true'); a = p.parse_args()
    root = Path('work/chapters/ch39'); root.mkdir(parents=True,exist_ok=True)
    if a.lid_download:
        url='https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.ftz'
        data=urlopen(url,timeout=60).read(); (root/'lid.176.ftz').write_bytes(data)
        import fasttext
        model=fasttext.load_model(str(root/'lid.176.ftz'))
        print('lid bytes',len(data),'SHA256',hashlib.sha256(data).hexdigest())
        print('language predictions',model.predict(['This is a long English sentence about training language models.','Bonjour tout le monde et bienvenue dans notre maison.']))
    elif a.download:
        from datasets import load_dataset
        import pandas as pd
        from huggingface_hub import HfApi
        revision = HfApi().dataset_info('Salesforce/wikitext').sha
        print('source Salesforce/wikitext revision', revision, flush=True)
        ds = load_dataset('Salesforce/wikitext', 'wikitext-103-raw-v1', revision=revision, cache_dir=str(root/'hf_cache/datasets'))
        for split, rows in ds.items():
            series = pd.Series(rows['text'])
            lengths = series.str.len()
            docs = list(documents(rows))
            with (root/f'raw_{split}.jsonl').open('w') as f:
                for i, d in enumerate(docs):
                    d.update(id=f'{split}:{i}', source='Salesforce/wikitext', split=split)
                    f.write(json.dumps(d, ensure_ascii=False)+'\n')
            print(json.dumps(dict(split=split, rows=len(series), articles=len(docs), chars=int(lengths.sum()),
                empty=int((lengths==0).sum()), duplicate_rows=int(series.duplicated().sum()),
                length_quantiles=lengths.quantile([.5,.9,.99]).to_dict(), fingerprint=rows._fingerprint), sort_keys=True))
        url = 'https://www.gutenberg.org/ebooks/1342.txt.utf-8'
        data = urlopen(url, timeout=60).read(); (root/'gutenberg_1342.txt').write_bytes(data)
        print('Gutenberg', len(data), 'bytes SHA256', hashlib.sha256(data).hexdigest())
        print('Gutenberg markers', [s for s in data.decode('utf-8').splitlines() if '*** START' in s or '*** END' in s])
    else:
        print('host', platform.node(), 'arch', platform.machine(), 'python', platform.python_version())
        print('packages', json.dumps({n:importlib.metadata.version(n) for n in ['torch','datasets','sentencepiece','pandas','numpy','pytest']},sort_keys=True))
        paper = ' '.join(Path('paper/attention_is_all_you_need.txt').read_text().split())
        print('paper chars', len(paper), 'vocab', len(set(paper)), 'train chars', int(.9*len(paper)))
        for n in [1000000,10000000,100000000]: print('parameters',n,'budget_tokens',20*n)
        print('HF_HOME', os.environ.get('HF_HOME','unset'))
if __name__ == '__main__': main()
