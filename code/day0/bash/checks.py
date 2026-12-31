"""Independent stdout/stderr/status oracles for the fifty five-minute drills."""
from pathlib import Path
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
BASE = Path(__file__).resolve().parent
REPO = BASE.parents[2]

def verify(number, candidate):
    candidate = Path(candidate).resolve()
    if not candidate.is_file():
        raise AssertionError(f'write your answer first: {candidate}')
    # Readers' fixtures go under work/day0/bash/tmp; tests set BASH_COURSE_OUT to a temp dir.
    scratch = Path(os.environ.get('BASH_COURSE_OUT', REPO/'work/day0/bash'))/'tmp'
    env = {'PATH': '/usr/bin:/bin', 'HOME': str(scratch),
           'REPO': str(REPO), 'LC_ALL': 'C', 'OMP_NUM_THREADS': '4'}
    scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch) as td:
        d = Path(td)
        odd = d/'checkpoint * best.pt'; odd.write_text('loss=2.5\nloss=1.5\n')
        plain = d/'plain'; plain.write_text('a\nb\nlast')
        (d/'a.json').write_text('{}'); (d/'b.json').write_text('{}')
        (d/'line\nbreak').write_text('x')
        left=d/'left'; right=d/'right'
        left.write_text('z\na\na\nc\n'); right.write_text('c\nz\nb\n')
        cases=[]
        def case(args=(), data='', out='', rc=0, err=''):
            cases.append((list(map(str,args)),data,out,rc,err))
        if number==1: case(out=REPO.name+'\n')
        elif number==2:
            case(['a b','','*'],out='a b\n\n*\n'); case(['--','red\tblue'],out='--\nred\tblue\n')
        elif number==3: case(['a b','','*'],out='3\n'); case(out='0\n')
        elif number==4: case(['x','a b'],out='a b\n'); case([''],out='\n')
        elif number==5:
            case(out='runs/36\n'); case([''],out='runs/36\n'); case(['a b'],out='a b\n')
        elif number==6: case(['best.pt','last.pt.pt','a b.pt','log'],out='best\nlast.pt\na b\nlog\n')
        elif number==7: case([odd],out=odd.read_text())
        elif number==8: case(['/runs/a b/best.pt'],out='best.pt\n')
        elif number==9: case(['lr-Abc'],out='LR-ABC\n')
        elif number==10: case(['abcdefg'],out='cde\n')
        elif number==11: case(['ch27/train/run'],out='ch27-train-run\n')
        elif number==12: case(['a b*'],out='4\n'); case([''],out='0\n')
        elif number==13: case(['a b','','*'],out='a b\n\n*\n--cpu\n')
        elif number==14: case(['first','last one'],out='last one\n')
        elif number==15: case(data='z\na\na\nb\n',out='a\nb\nz\n')
        elif number==16:
            case(data='a\n\nlast',out='3\n'); case(data='',out='0\n')
        elif number==17: case(data=' a \\b\n\nlast',out='< a \\b>\n<>\n<last>\n')
        elif number==18:
            for v in ['08','000000','999999']: case([v],out=str(int(v))+'\n')
            for v in ['1+2','-1','1000000','x[$(false)]']: case([v],rc=64)
        elif number==19: case([plain],out='yes\n'); case([d],out='no\n'); case([d/'absent'],out='no\n')
        elif number==20:
            for v,expected in [('metrics.jsonl','metrics'),('run.log','text'),('x.pt','other')]: case([v],out=expected+'\n')
        elif number==21: case(['run-003'],out='003\n'); case(['xrun-3'],rc=64)
        elif number==22: case(['0','1','2','9','12'],out='0\n2\n12\n')
        elif number==23:
            case(['-n','a b'],out='a b\n'); case(['-n'],rc=64); case(['-x'],rc=64)
        elif number==24: case(['x','y','a b','*'],out='a b\n*\n'); case(['x','y'],out='')
        elif number==25: case(out='inner\nouter\n')
        elif number==26: case(rc=7)
        elif number==27: case(out='data\n',err='note\n')
        elif number==28: case(out='7 3 0\n')
        elif number==29: case(out='parent\n')
        elif number==30: case(out='changed\n')
        elif number==31: case(rc=7)
        elif number==32: case(rc=7,err='cleanup\n')
        elif number==33: case(data='a\n\nb\n',out='3\n'); case(data='',out='0\n')
        elif number==34: case(['spark:22:ready'],out='spark\n22\nready\n')
        elif number==35: case([plain],out='3\n')
        elif number in (36,37,38):
            for world in [1,2,4]:
                data=(REPO/f'runs/multigpu/ddp-{world}.txt').read_text()
                rows=[line.split() for line in data.splitlines() if line.startswith('step ')]
                if number==36: out=''.join(row[1]+'\n' for row in rows)
                elif number==37:
                    losses=[float(row[3]) for row in rows]
                    out=f'{sum(losses)/len(losses):.4f} {max(losses):.4f}\n'
                else: out=rows[-1][rows[-1].index('tok/s')-1]+'\n'
                case(data=data,out=out)
        elif number==39:
            data=(REPO/'runs/36/sweep-lr0.001-s0/metrics.jsonl').read_text()
            case(data=data,out=str(min(json.loads(line)['val_loss'] for line in data.splitlines()))+'\n')
        elif number in (40,41):
            p=REPO/'runs/28b_session_commands.md'
            blocks=re.findall(r'^```bash\n(.*?)^```\s*$',p.read_text(),re.M|re.S)
            case([p],out=str(len(blocks) if number==40 else sum('|' in b for b in blocks))+'\n')
        elif number==42:
            case([d],out='a.json\nb.json\n'); empty=d/'empty'; empty.mkdir(); case([empty],out='')
        elif number==43: case([d],out=str(sum(p.is_file() for p in d.iterdir()))+'\n')
        elif number==44: case([left,right],out='c\nz\n')
        elif number==45: case([plain],out=hashlib.sha256(plain.read_bytes()).hexdigest()+'\n')
        elif number==46: case(data=odd.read_text(),out=odd.read_text().replace('loss=','val='))
        elif number==47: case(data='ssh host\npython train\nssh other\n\n',out='python 1\nssh 2\n')
        elif number==48: case(['20261006','7'],out='run-20261006-seed7\n'); case(['bad','7'],rc=64)
        elif number==49:
            args=['a b','','*','$(printf injected)','semi;colon']
            case(args,out=json.dumps(args)+'\n')
        elif number==50: case(out='pool failures=0\n')
        else: raise AssertionError(number)
        for args,data,out,rc,err in cases:
            result=subprocess.run(['/bin/bash','--noprofile','--norc',str(candidate),*args],
                    input=data,text=True,capture_output=True,cwd=d,env=env,timeout=10)
            assert (result.returncode,result.stdout,result.stderr)==(rc,out,err), (
                number,args, 'expected', (rc,out,err), 'observed',
                (result.returncode,result.stdout,result.stderr))
        return len(cases)

if __name__=='__main__':
    n=int(sys.argv[1]); count=verify(n,sys.argv[2]); print(f'drill {n:02}: PASS ({count} cases)')
