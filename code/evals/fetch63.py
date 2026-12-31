"""Archive public documentation only; never fetch model weights."""
import argparse
import concurrent.futures
import hashlib
import json
from pathlib import Path
import urllib.request
ROOT=Path(__file__).resolve().parents[2]
# Default: your own archive. The author's archive is runs/63/sources (never overwritten);
# --out runs/63/<new name> writes beside it.
OUT=ROOT/'work/chapters/ch63/sources'
URLS={
'llama32':'https://raw.githubusercontent.com/meta-llama/llama-models/main/models/llama3_2/MODEL_CARD.md',
'neurips':'https://neurips.cc/public/guides/PaperChecklist',
'mlrc':'https://reproml.org/iclr_2019/',
'lm_eval':'https://raw.githubusercontent.com/EleutherAI/lm-evaluation-harness/main/README.md',
'helm':'https://crfm.stanford.edu/2022/11/17/helm.html',
'inspect':'https://inspect.aisi.org.uk/',
'openai_evals':'https://raw.githubusercontent.com/openai/evals/main/README.md',
'bigbench':'https://raw.githubusercontent.com/google/BIG-bench/main/README.md',
'human_eval':'https://raw.githubusercontent.com/openai/human-eval/master/README.md',
'mtbench':'https://raw.githubusercontent.com/lm-sys/FastChat/main/fastchat/llm_judge/README.md',
'swebench':'https://www.swebench.com/',
'ragas':'https://docs.ragas.io/en/stable/',
'promptfoo':'https://www.promptfoo.dev/docs/intro/',
'hypothesis':'https://hypothesis.readthedocs.io/en/latest/',
'arena':'https://arxiv.org/abs/2403.04132',
'rephrase':'https://arxiv.org/abs/2311.04850',
'guessing':'https://arxiv.org/abs/2311.09783',
'attention':'https://arxiv.org/abs/1706.03762',
'chinchilla':'https://arxiv.org/abs/2203.15556'}
def fetch(item):
    name,url=item
    try:
        req=urllib.request.Request(url,headers={'User-Agent':'Chapter63-reproducibility-audit'})
        with urllib.request.urlopen(req,timeout=30) as r: body=r.read()
        path=OUT/(name+'.txt'); path.write_bytes(body)
        return dict(name=name,url=url,bytes=len(body),sha256=hashlib.sha256(body).hexdigest(),status='fetched')
    except Exception as e: return dict(name=name,url=url,status='failed',error=str(e))
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--out',type=Path,default=OUT)
    OUT=ap.parse_args().out.resolve()
    if OUT.is_relative_to(ROOT/'runs') or OUT==(ROOT/'runs/63/sources'):
        ap.error('refusing to overwrite author evidence; choose another --out')
    OUT.mkdir(parents=True,exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool: rows=list(pool.map(fetch,URLS.items()))
    (OUT/'manifest.json').write_text(json.dumps(rows,indent=2)+'\n')
    for r in rows: print(r['name'],r['status'],r.get('bytes',r.get('error')))
