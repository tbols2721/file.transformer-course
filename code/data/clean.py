"""Explicit, auditable cleaning policy; validation/test never become training text."""
import argparse, hashlib, json, re, time, unicodedata
from collections import Counter
from pathlib import Path
from dedup_minhash import MinHashLSH
EMAIL = re.compile(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b')
PHONE = re.compile(r'(?<!\w)(?:\+?1[ .-]?)?\(?\d{3}\)?[ .-]\d{3}[ .-]\d{4}(?!\w)')
BOILER = re.compile(r'cookie policy|all rights reserved|privacy policy',re.I)

def language_ok(text):
    """ASCII-letter share heuristic, NOT a learned English language classifier."""
    letters=[c for c in text if c.isalpha()]
    return bool(letters) and sum(c.isascii() for c in letters)/len(letters)>=.8

def clean_text(text):
    text=unicodedata.normalize('NFKC',text)
    text=re.sub(r'(?s)^.*?\*\*\* START OF .*?\*\*\*','',text)
    text=re.split(r'\*\*\* END OF ',text)[0]
    lines=[]
    for line in text.splitlines():
        line=' '.join(line.split())
        if len(line)<40 or BOILER.search(line) or re.match(r'^=+ .* =+$',line): continue
        lines.append(line)
    text='\n'.join(lines)
    text,n_email=EMAIL.subn('[EMAIL]',text); text,n_phone=PHONE.subn('[PHONE]',text)
    return text, n_email+n_phone

def read_jsonl(path):
    with Path(path).open() as f:
        for line in f: yield json.loads(line)

def digest(text): return hashlib.sha256(text.encode()).hexdigest()

def main():
    p=argparse.ArgumentParser(); p.add_argument('--near',action='store_true'); p.add_argument('--lid',default=None); a=p.parse_args()
    root=Path('work/chapters/ch39'); report={}; heldout=set()
    model=None
    if a.lid:
        import fasttext
        model=fasttext.load_model(a.lid)
    print('language_filter', 'fasttext English >=0.8' if model else 'ASCII heuristic >=0.8', flush=True)
    for split in ['validation','test','train']:
        start=time.perf_counter(); counts=Counter(); seen=set(); near=MinHashLSH()
        with (root/f'clean_{split}.jsonl').open('w') as out:
            for d in read_jsonl(root/f'raw_{split}.jsonl'):
                counts['before_documents']+=1; counts['before_chars']+=len(d['text'])
                text,pii=clean_text(d['text']); counts['pii_replacements']+=pii
                if not text: counts['empty_removed']+=1; continue
                if model:
                    labels,probs=model.predict([' '.join(text.split())])
                    keep=labels[0][0]=='__label__en' and probs[0][0]>=.8
                else: keep=language_ok(text)
                if not keep: counts['language_removed']+=1; continue
                h=digest(text)
                if h in seen: counts['exact_removed']+=1; continue
                if split=='train' and h in heldout: counts['heldout_exact_removed']+=1; continue
                seen.add(h)
                if a.near and near.duplicate(text,d['id']) is not None: counts['near_removed']+=1; continue
                d.update(text=text,sha256=h); out.write(json.dumps(d,ensure_ascii=False)+'\n')
                counts['after_documents']+=1; counts['after_chars']+=len(text)
        if split!='train': heldout.update(seen)
        counts['near_candidates_checked']=near.comparisons
        report[split]=dict(counts,seconds=round(time.perf_counter()-start,3))
        print(split,json.dumps(report[split],sort_keys=True),flush=True)
    text,pii=clean_text((root/'gutenberg_1342.txt').read_text())
    (root/'gutenberg_clean.txt').write_text(text)
    print('Gutenberg cleaned chars',len(text),'PII replacements',pii)
    (root/'clean_stats.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__': main()
