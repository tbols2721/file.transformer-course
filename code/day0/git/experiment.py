#!/usr/bin/env python3
"""Measure three independent purges, each cloned from the same 60 MB fixture."""
import argparse
import json
import os
from pathlib import Path
import statistics
import tempfile
import time
from drills import run

def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--out',type=Path,required=True); ap.add_argument('--prediction',required=True); a=ap.parse_args()
    out=a.out.resolve(); out.mkdir(parents=True,exist_ok=True)
    log=out/'prediction.txt'
    if log.exists(): raise SystemExit('Choose a fresh output directory; preserve the earlier prediction.')
    log.write_text(a.prediction+'\n')  # before generating data or measuring
    with tempfile.TemporaryDirectory(prefix='day0-git-size-') as temp:
        root=Path(temp); source=root/'source'; source.mkdir()
        def g(p,*args): return run(p,'git',*args).stdout.strip()
        g(source,'init','-q','-b','main')
        (source/'weights.bin').write_bytes(os.urandom(60_000_000))
        (source/'notes').write_text('baseline\n'); g(source,'add','.'); g(source,'commit','-qm','weights')
        blob=g(source,'rev-parse','HEAD:weights.bin')
        for i in range(5):
            (source/'notes').write_text(f'update {i}\n'); g(source,'add','notes'); g(source,'commit','-qm',f'update {i}')
        g(source,'gc','--prune=now'); before=g(source,'count-objects','-vH')
        bundle=root/'backup.bundle'; g(source,'bundle','create',str(bundle),'--all')
        records=[]
        for i in range(3):
            repo=root/f'trial{i+1}'; run(root,'git','clone','-q',str(bundle),str(repo))
            assert g(repo,'rev-parse','HEAD')==g(source,'rev-parse','HEAD')
            g(repo,'filter-branch','--index-filter','git rm --cached --ignore-unmatch weights.bin','--','--all')
            for ref in g(repo,'for-each-ref','--format=%(refname)','refs/original').splitlines(): g(repo,'update-ref','-d',ref)
            g(repo,'reflog','expire','--expire=now','--all')
            start=time.perf_counter(); g(repo,'gc','--prune=now','--aggressive'); seconds=time.perf_counter()-start
            after=g(repo,'count-objects','-vH'); g(repo,'fsck','--full')
            packed=sum(p.stat().st_size for p in (repo/'.git/objects/pack').glob('*.pack'))
            assert blob not in g(repo,'rev-list','--objects','--all')
            assert run(repo,'git','cat-file','-e',blob,ok=False).returncode!=0
            assert packed<60_000_000
            records.append(dict(trial=i+1,gc_seconds=seconds,pack_bytes=packed,count_objects=after))
        result=dict(blob_bytes=60_000_000,blob=blob,before=before,trials=records,
                    gc_mean=statistics.mean(r['gc_seconds'] for r in records),gc_sd=statistics.stdev(r['gc_seconds'] for r in records))
        (out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
        print('Prediction recorded before measurement:',a.prediction)
        print('Before:\n'+before)
        for r in records: print(f"Trial {r['trial']}: gc={r['gc_seconds']:.6f} seconds pack={r['pack_bytes']} bytes\n{r['count_objects']}")
        print(f"GC mean={result['gc_mean']:.6f} seconds; sample SD={result['gc_sd']:.6f} seconds")
        print('PASS: bundle clone matched HEAD; blob absent; fsck passed; all packs below 60000000 bytes')
if __name__=='__main__': main()
