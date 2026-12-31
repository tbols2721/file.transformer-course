"""Thirty isolated Git scenarios. No network, package installs, or parent repo writes."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile

NAMES = ['objects and index', 'detached HEAD get back', 'wrong branch committed',
 'ignore negation', 'stop tracking', 'bundle restore', 'purge history',
 'recover deleted branch', 'reflog undo reset', 'stash untracked',
 'stash conflict retains entry', 'parallel worktree', 'bisect breaking commit',
 'cherry-pick evidence', 'revert merge', 'three-way merge-file',
 'conflict abort', 'rebase recovery', 'annotated results tag', 'describe dirty tree',
 'SSH signed commit', 'lost-found recovery', 'local fork proposal',
 'lease rejects stale push', 'remote tracking is local', 'rename history',
 'restore index separately', 'binary content identity', 'archive from tag',
 'PR from a fork preflight']
ENV = dict(os.environ, GIT_CONFIG_GLOBAL='/dev/null', GIT_CONFIG_NOSYSTEM='1',
           GIT_AUTHOR_NAME='Day0', GIT_AUTHOR_EMAIL='day0@example.invalid',
           GIT_COMMITTER_NAME='Day0', GIT_COMMITTER_EMAIL='day0@example.invalid',
           GIT_AUTHOR_DATE='2026-10-07T12:00:00+00:00',
           GIT_COMMITTER_DATE='2026-10-07T12:00:00+00:00',
           FILTER_BRANCH_SQUELCH_WARNING='1', GIT_TERMINAL_PROMPT='0')
# Do not inherit repository-routing variables from a calling shell.
for key in ['GIT_DIR','GIT_WORK_TREE','GIT_INDEX_FILE','GIT_COMMON_DIR','GIT_OBJECT_DIRECTORY','GIT_ALTERNATE_OBJECT_DIRECTORIES']:
    ENV.pop(key, None)

def run(cwd, *args, ok=True):
    p = subprocess.run(args, cwd=cwd, env=ENV, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    trace=os.environ.get('DAY0_TRACE')
    if trace:
        with open(trace,'a') as f: f.write(json.dumps(dict(cwd=str(cwd),argv=args,exit=p.returncode,output=p.stdout))+'\n')
    if ok and p.returncode:
        raise RuntimeError(f'{args}: {p.stdout}')
    return p

def scenario(n, root):
    p = root / 'repo'; p.mkdir()
    def g(*a, ok=True): return run(p, 'git', *a, ok=ok).stdout.strip()
    def write(name, text): (p/name).write_text(text)
    def commit(message='evidence: fixture [work/day0/]'):
        g('add', '.'); g('commit', '-qm', message); return g('rev-parse','HEAD')
    g('init','-q','-b','main'); write('data','base\n'); base=commit('base')
    if n == 1:
        assert g('cat-file','-t',base)=='commit'
        assert g('cat-file','-t','HEAD^{tree}')=='tree'
        assert g('cat-file','-t','HEAD:data')=='blob'
        write('data','staged\n'); g('add','data'); write('data','working\n')
        assert g('show',':data')=='staged' and g('show','HEAD:data')=='base'
    elif n == 2:
        g('switch','--detach',base); write('saved','yes'); tip=commit()
        g('switch','-c','rescue'); assert g('rev-parse','rescue')==tip
        g('switch','main'); assert g('rev-parse','HEAD')==base
    elif n == 3:
        write('experiment','keep'); tip=commit(); g('branch','experiment',tip)
        g('reset','--hard',base); assert g('show','experiment:experiment')=='keep'
        assert g('rev-parse','main')==base
    elif n == 4:
        write('.gitignore','*.pt\n!tiny.pt\n'); write('large.pt','x'); write('tiny.pt','y')
        assert '*.pt' in g('check-ignore','-v','large.pt')
        assert run(p,'git','check-ignore','tiny.pt',ok=False).returncode==1
    elif n == 5:
        write('.gitignore','data\n'); g('rm','--cached','data'); commit()
        assert (p/'data').exists() and g('ls-files','data')==''
        assert g('show',f'{base}:data')=='base'
    elif n == 6:
        bundle=root/'backup.bundle'; g('bundle','create',str(bundle),'--all')
        run(root,'git','clone','-q',str(bundle),'restored')
        assert run(root/'restored','git','rev-parse','HEAD').stdout.strip()==base
    elif n == 7:
        write('weights.bin','unwanted'); commit(); write('keep','yes'); commit()
        oldblob=g('rev-parse','HEAD:weights.bin')
        g('filter-branch','--index-filter','git rm --cached --ignore-unmatch weights.bin','--','--all')
        for ref in g('for-each-ref','--format=%(refname)','refs/original').splitlines(): g('update-ref','-d',ref)
        g('reflog','expire','--expire=now','--all'); g('gc','--prune=now')
        assert oldblob not in g('rev-list','--objects','--all')
        assert run(p,'git','cat-file','-e',oldblob,ok=False).returncode!=0
        g('fsck','--full'); assert (p/'keep').read_text()=='yes'
    elif n == 8:
        g('switch','-c','lost'); write('discovery','42'); tip=commit(); g('switch','main'); g('branch','-D','lost')
        assert tip in g('reflog','--format=%H'); g('branch','recovered',tip)
        assert g('show','recovered:discovery')=='42'
    elif n == 9:
        write('data','result\n'); tip=commit(); g('reset','--hard',base)
        assert tip in g('reflog','--format=%H'); g('reset','--hard',tip)
        assert (p/'data').read_text()=='result\n'
    elif n == 10:
        write('note','untracked'); g('stash','push','-u','-m','notebook')
        assert not (p/'note').exists(); g('stash','pop'); assert (p/'note').read_text()=='untracked'
    elif n == 11:
        write('data','stash\n'); g('stash','push'); write('data','branch\n'); commit()
        assert run(p,'git','stash','pop',ok=False).returncode!=0
        assert g('stash','list') and g('ls-files','-u')
    elif n == 12:
        other=root/'run'; g('worktree','add','-b','run',str(other))
        (other/'data').write_text('training\n'); assert (p/'data').read_text()=='base\n'
        assert str(other) in g('worktree','list')
    elif n == 13:
        write('test.sh','#!/bin/sh\n! grep -q broken data\n'); commit('test fixture')
        good=g('rev-parse','HEAD'); bad=''
        for i in range(6):
            write('data', ('broken' if i>=2 else 'good')+f' {i}\n'); tip=commit(f'step {i}')
            if i==2: bad=tip
        g('bisect','start','HEAD',good); output=g('bisect','run','sh','test.sh')
        assert bad in output; assert g('rev-parse','refs/bisect/bad')==bad
        g('bisect','reset')
    elif n == 14:
        g('switch','-c','fix'); write('fix','correct'); tip=commit(); g('switch','main')
        write('other','independent'); commit(); g('cherry-pick',tip)
        assert (p/'fix').read_text()=='correct' and g('rev-parse','HEAD')!=tip
    elif n == 15:
        g('switch','-c','feature'); write('feature','x'); commit(); g('switch','main')
        g('merge','--no-ff','feature','-m','merge'); merge=g('rev-parse','HEAD')
        g('revert','-m','1','--no-edit',merge)
        assert g('rev-parse','HEAD^{tree}')==g('rev-parse',f'{base}^{{tree}}')
        assert merge in g('rev-list','HEAD')
    elif n == 16:
        write('base','one\ntwo\nthree\nfour\nfive\n'); write('ours','ONE\ntwo\nthree\nfour\nfive\n')
        write('theirs','one\ntwo\nthree\nfour\nFIVE\n'); g('merge-file','ours','base','theirs')
        assert (p/'ours').read_text()=='ONE\ntwo\nthree\nfour\nFIVE\n'
    elif n in (17,18):
        g('switch','-c','topic'); write('data','topic\n'); tip=commit(); g('switch','main')
        write('data','main\n'); commit(); g('switch','topic')
        command='merge' if n==17 else 'rebase'
        assert run(p,'git',command,'main',ok=False).returncode!=0
        g(command,'--abort'); assert g('rev-parse','HEAD')==tip
    elif n == 19:
        g('tag','-a','results-v1','-m','CPU fixture evidence work/day0/')
        assert g('cat-file','-t','results-v1')=='tag' and g('rev-parse','results-v1^{}')==base
    elif n == 20:
        g('tag','-a','results-v1','-m','evidence'); write('data','dirty\n')
        assert g('describe','--always','--dirty')=='results-v1-dirty'
    elif n == 21:
        key=root/'signing'; run(root,'ssh-keygen','-q','-t','ed25519','-N','','-f',str(key))
        allowed=root/'allowed'; allowed.write_text('day0@example.invalid '+key.with_suffix('.pub').read_text())
        g('config','gpg.format','ssh'); g('config','user.signingkey',str(key))
        g('config','gpg.ssh.allowedSignersFile',str(allowed)); g('commit','--allow-empty','-S','-m','signed')
        assert 'Good "git" signature' in g('verify-commit','HEAD')
    elif n == 22:
        write('lost','research'); tip=commit(); g('reset','--hard',base); g('reflog','expire','--expire=now','--all')
        assert tip in g('fsck','--lost-found'); g('branch','rescue',tip)
        assert g('show','rescue:lost')=='research'
    elif n in (23,24,25,30):
        remote=root/'remote.git'; run(root,'git','clone','-q','--bare',str(p),str(remote))
        g('remote','add','scratch',str(remote)); g('fetch','scratch')
        if n==25:
            old=g('rev-parse','scratch/main'); write('data','new'); commit(); g('push','scratch','main')
            assert g('rev-parse','scratch/main')!=old
        elif n==24:
            other=root/'other'; run(root,'git','clone','-q',str(remote),str(other))
            (other/'new').write_text('other'); run(other,'git','add','.'); run(other,'git','commit','-qm','other')
            run(other,'git','push','origin','main'); write('ours','ours'); commit()
            theirs=run(other,'git','rev-parse','HEAD').stdout.strip()
            rejected=run(p,'git','push','--force-with-lease','scratch','main',ok=False)
            assert rejected.returncode!=0 and 'stale info' in rejected.stdout
            # The other clone's commit must still be the remote tip.
            assert run(remote,'git','rev-parse','refs/heads/main').stdout.strip()==theirs
        else:
            g('switch','-c','proposal'); write('proposal','review me'); tip=commit(); g('push','scratch','proposal')
            heads=dict(reversed(line.split('\t')) for line in g('ls-remote','--heads','scratch').splitlines())
            assert heads['refs/heads/proposal']==tip
            if n==30:
                # Base check: the remote base branch is the fork point, and the
                # proposal adds exactly one commit on top of it.
                assert heads['refs/heads/main']==base
                assert g('merge-base','scratch/main','proposal')==base
                assert g('rev-list','--count','scratch/main..proposal')=='1'
                print('Hosted PR: help-only; local fork branch and base checked.')
    elif n == 26:
        g('mv','data','renamed'); commit('rename'); assert 'base' in g('log','--follow','--format=%s','--','renamed')
    elif n == 27:
        write('data','staged'); g('add','data'); g('restore','--staged','data')
        assert g('diff','--cached')=='' and (p/'data').read_text()=='staged'
    elif n == 28:
        (p/'a.bin').write_bytes(bytes(range(256))); (p/'b.bin').write_bytes(bytes(range(256))); commit()
        assert g('rev-parse','HEAD:a.bin')==g('rev-parse','HEAD:b.bin')
    elif n == 29:
        g('tag','-a','results-v1','-m','result'); g('archive','--format=tar','-o',str(root/'results.tar'),'results-v1')
        import tarfile
        with tarfile.open(root/'results.tar') as t: assert t.extractfile('data').read()==b'base\n'
    print(f'PASS {n:02d} {NAMES[n-1]}')

def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('scenario',nargs='?',default='all'); ap.add_argument('--list',action='store_true'); ap.add_argument('--keep',action='store_true')
    a=ap.parse_args()
    if a.list:
        for i,name in enumerate(NAMES,1): print(f'{i:02d} {name}')
        return
    nums=range(1,31) if a.scenario=='all' else [int(a.scenario)]
    if any(n not in range(1,31) for n in nums): ap.error('scenario must be 1..30 or all')
    for n in nums:
        if a.keep:
            root=Path(tempfile.mkdtemp(prefix=f'day0-git-{n:02d}-')); print(f'Scratch: {root}'); scenario(n,root)
        else:
            with tempfile.TemporaryDirectory(prefix='day0-git-') as folder: scenario(n,Path(folder))
if __name__=='__main__': main()
