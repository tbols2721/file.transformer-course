"""Actual Chapter 33 server, localhost CPU, automatic lifecycle cleanup.

Writes <out>/endpoint/ and <out>/endpoint_cache/ (default work/chapters/ch58);
--out runs/58 reproduces the reference location. Needs the cached Qwen2.5 weights:
if they are missing it prints the download instruction instead of a traceback.
"""
import argparse
import sys
import threading
from harness import ROOT,EndpointRunner,load_task,run,io_args,parse_io,cached_snapshot
sys.path.insert(0,str(ROOT/'code/nvidia'))

def main():
    a=parse_io(io_args(argparse.ArgumentParser(description=__doc__)))
    name='Qwen/Qwen2.5-0.5B-Instruct'; snapshot=cached_snapshot(name)   # exits with the download hint if absent
    import torch
    from serve_hf_model import load_model,Engine,serve
    tok,model=load_model(str(snapshot),'cpu',torch.float32)
    httpd=serve(Engine(tok,model,'cpu'),name,'127.0.0.1',0)
    thread=threading.Thread(target=httpd.serve_forever,daemon=True); thread.start()
    try:
        runner=EndpointRunner(f'http://127.0.0.1:{httpd.server_port}',name,'ch33-local-cpu-greedy-2026-10-06')
        task,items=load_task(ROOT/'code/evals/tasks/registry.json','arithmetic',2)
        run(task,items,runner,{'temperature':0,'top_p':1,'seed':58,'max_new_tokens':48},a.out/'endpoint',a.out/'endpoint_cache',1)
    finally: httpd.shutdown(); httpd.server_close(); thread.join()
if __name__=='__main__': main()
