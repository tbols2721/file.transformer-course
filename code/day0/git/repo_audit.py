#!/usr/bin/env python3
"""Read-only reachable-object and working-file audit (bytes, not pack attribution)."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import subprocess

MIB=1024**2

def git(repo,*args,input=None):
    return subprocess.run(['git','-C',str(repo),*args], input=input, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE,check=True).stdout

def audit(repo,limit=20):
    repo=Path(repo).resolve()
    # -z makes paths safe for tabs/newlines. Object listing paths are only labels;
    # use --no-object-names and discover introduction paths with raw -z diffs.
    ids=git(repo,'rev-list','--objects','--all','--no-object-names')
    rows=git(repo,'cat-file','--batch-check=%(objectname) %(objecttype) %(objectsize)',input=ids).decode().splitlines()
    blobs=[]
    for row in rows:
        oid,kind,size=row.split()
        if kind=='blob': blobs.append({'oid':oid,'bytes':int(size)})
    blobs.sort(key=lambda b:(-b['bytes'],b['oid']))
    selected={b['oid']:b for b in blobs[:limit]}
    # Introduction = earliest topological commit that adds these bytes relative
    # to a parent. Re-added identical content may have multiple introductions.
    for commit in git(repo,'rev-list','--reverse','--topo-order','--all').decode().splitlines():
        raw=git(repo,'diff-tree','--root','-m','--no-commit-id','--raw','-r','-z',commit).split(b'\0')
        for i in range(0,len(raw)-1,2):
            fields=raw[i].decode().split()
            if len(fields)<5: continue
            oid=fields[3]
            if oid in selected and 'commit' not in selected[oid]:
                selected[oid].update(commit=commit,path=raw[i+1].decode(errors='backslashreplace'))
        if all('commit' in b for b in selected.values()): break
    totals=defaultdict(lambda:dict(tracked=0,ignored=0,untracked=0,missing_tracked=0))
    for kind,opts in [('tracked',('--cached',)),('ignored',('--others','--ignored','--exclude-standard')),('untracked',('--others','--exclude-standard'))]:
        for raw in git(repo,'ls-files','-z',*opts).split(b'\0'):
            if not raw: continue
            name=raw.decode(errors='surrogateescape'); path=repo/name
            directory=name.split('/')[0] if '/' in name else '(root)'
            # Symlinks counted by link text length; never follow outside repo.
            if path.is_symlink(): size=path.lstat().st_size
            elif path.is_file(): size=path.stat().st_size
            else:
                if kind=='tracked': totals[directory]['missing_tracked']+=1
                continue
            totals[directory][kind]+=size
    return dict(repository=str(repo),reachable_blobs=len(blobs),largest=blobs[:limit],
                limits={'warning_bytes':50*MIB,'blocked_bytes':100*MIB},
                over_warning=[b for b in blobs if b['bytes']>50*MIB],
                over_limit=[b for b in blobs if b['bytes']>100*MIB],directories=dict(sorted(totals.items())))

def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('repo',nargs='?',default='.'); ap.add_argument('--json',action='store_true'); a=ap.parse_args()
    data=audit(a.repo)
    if a.json: print(json.dumps(data,indent=2,ensure_ascii=True)); return
    print('Reachable blobs:',data['reachable_blobs']); print('Largest blobs: bytes | object | introduction commit | path')
    for b in data['largest']: print(f"{b['bytes']} | {b['oid'][:12]} | {b.get('commit','unknown')[:12]} | {b.get('path','unknown')!r}")
    print('Directory | tracked bytes | ignored bytes | untracked bytes | missing tracked')
    for name,v in data['directories'].items(): print(name,*(v[k] for k in ['tracked','ignored','untracked','missing_tracked']),sep=' | ')
    print(f"Above 50 MiB: {len(data['over_warning'])}; above 100 MiB: {len(data['over_limit'])}")
    for b in data['over_warning']: print('LIMIT',b['bytes'],b['oid'])
    print('Scope: objects reachable from --all; disk totals exclude .git; ignored files are not historical objects.')
if __name__=='__main__': main()
