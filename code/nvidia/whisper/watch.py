#!/usr/bin/env python3
"""Optional playlist discovery plus local shelf work. Dry-run is strictly offline.

Set WHISPER_WATCH_PLAYLIST to a permitted playlist URL to enable discovery when
not using --dry-run. Newly discovered IDs are logged for review; this script does
not invent course folders or change source attribution. --transcribe-local runs
known folders only, using already supplied audio and the per-lecture GPU lock.
The discovery state goes to work/day0/whisper/watcher-state.json unless WHISPER_OUT
names another folder.
"""
import argparse
import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'code/nvidia'))
from whisper_transcribe import atomic_write, extract_url
from whisper_paths import out_dir


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--playlist',default=os.environ.get('WHISPER_WATCH_PLAYLIST'))
    p.add_argument('--folders',type=Path,default=ROOT/'courses/karpathy')
    p.add_argument('--dry-run',action='store_true')
    p.add_argument('--transcribe-local',action='store_true')
    a=p.parse_args()
    stamp=datetime.datetime.now(datetime.timezone.utc).isoformat()
    print(f'{stamp} watcher tick; dry_run={a.dry_run}',flush=True)
    known={extract_url(p.read_text())[1] for p in a.folders.glob('[0-9][0-9]_*/README.md')}
    if a.playlist and not a.dry_run:
        cmd=[sys.executable,'-m','yt_dlp','--ignore-config','--flat-playlist','--dump-single-json',
             '--skip-download','--sleep-requests','3','--retries','1','--retry-sleep','http:120',a.playlist]
        r=subprocess.run(cmd,text=True,capture_output=True,timeout=600)
        if r.returncode:
            # One bounded discovery request; stop this tick on any failure.
            print(f'discovery failed: {r.stderr[-1000:]}',file=sys.stderr)
            return 1
        data=json.loads(r.stdout)
        ids=sorted({x['id'] for x in data.get('entries',[]) if x and x.get('id')})
        state={'time':stamp,'playlist':a.playlist,'ids':ids,'new_to_shelf':sorted(set(ids)-known)}
        out_dir().mkdir(parents=True,exist_ok=True)
        atomic_write(out_dir()/'watcher-state.json',json.dumps(state,indent=2)+'\n')
        print(f'discovered={len(ids)} new_to_shelf={len(state["new_to_shelf"])}',flush=True)
        for vid in state['new_to_shelf']: print(f'REVIEW_NEW_VIDEO {vid}',flush=True)
    elif a.playlist:
        print('playlist discovery planned; no network in dry-run',flush=True)
    cmd=[sys.executable,str(ROOT/'code/nvidia/whisper_transcribe.py'),'--folders',str(a.folders),'--local-only']
    if a.dry_run or not a.transcribe_local: cmd.append('--dry-run')
    return subprocess.call(cmd)


if __name__=='__main__': raise SystemExit(main())
