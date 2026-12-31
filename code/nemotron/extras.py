"""Follow-up to investigate retrieval/citation failures and isolate decode telemetry."""
import importlib,json,os,sys,time
from pathlib import Path
from nemotron_client import Client
ROOT=Path(__file__).resolve().parents[2]
out=Path(os.environ['REPORT_DIR']); c=Client()
sys.path.insert(0,str(ROOT/'code'));os.environ['MPLCONFIGDIR']=str(out.parent/'matplotlib')
m=importlib.import_module('19_moe_rag_agents')
chunks=[];sources=[]
for f in sorted((ROOT/'runs/57/rag/text').glob('*.txt')):
 for chunk in m.chunk_words(f.read_text(errors='replace')):chunks.append(chunk);sources.append(f.stem)
retriever=m.Retriever(chunks,sources);rows=[]
for question,query in [
 ('Why divide attention logits by the square root of the key dimension?', 'scaled dot-product attention variance dot products sqrt dk'),
 ('How does Mamba avoid a per-token attention key-value cache?', 'Mamba selective state space constant memory recurrent inference')]:
 hits=retriever.sparse(query,k=5)
 evidence=[{'source':sources[i],'score':score,'text':chunks[i]} for i,score in hits]
 prompt=('Answer from the excerpts only. Cite the exact source filename in square brackets for every factual sentence. '
         'If evidence is missing, explicitly abstain.\nEXCERPTS:\n'+json.dumps(evidence)+'\nQUESTION: '+question)
 r=c.chat([{'role':'user','content':prompt}],max_tokens=512)
 rows.append({'question':question,'retrieval_query':query,'evidence':evidence,'response':r})
(out/'rag-refined.json').write_text(json.dumps(rows,indent=2)+'\n')
# One long generation: record both monotonic interval and wall timestamps for telemetry.
start=time.time()
r=c.stream([{'role':'user','content':'Explain memory bandwidth and arithmetic intensity to a systems engineer. Write at least 800 words with worked conceptual examples.'}],max_tokens=512)
end=time.time()
(out/'decode-window.json').write_text(json.dumps({'start_epoch':start,'end_epoch':end,'first_content_epoch':start+r['ttft_s'],'response':r},indent=2)+'\n')
print('EXTRAS_COMPLETED',flush=True)
