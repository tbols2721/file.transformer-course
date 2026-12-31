"""Explicit scoring contracts. Execution helper accepts trusted fixtures only."""
import json
import math
import re
import subprocess
import sys
import tempfile
import unicodedata
from pathlib import Path


def normalize(text):
    text=unicodedata.normalize('NFKC',text).casefold()
    return ' '.join(re.sub(r'[^\w\s%+-]', ' ', text).split())


def exact(text, item):
    return float(text in item['references'])


def normalized(text,item):
    return float(normalize(text) in [normalize(x) for x in item['references']])


def extract_integer(text):
    # An explicit FINAL line wins; repeated or malformed markers fail closed.
    if re.search(r'FINAL\s*:',text,re.I):
        matches=re.findall(r'^\s*FINAL\s*:\s*([+-]?\d[\d,]*)\s*$',text,re.I|re.M)
        if len(matches)!=1 or len(re.findall(r'FINAL\s*:',text,re.I))!=1: return None
        candidate=matches[0]
    else:
        candidate=text.strip()
    if not re.fullmatch(r'[+-]?(?:\d+|\d{1,3}(?:,\d{3})+)',candidate): return None
    return int(candidate.replace(',',''))


def arithmetic(text,item):
    value=extract_integer(text)
    return float(value is not None and value==int(item['references'][0]))


def numeric_close(actual,expected,atol=1e-6,rtol=1e-5):
    try: a,b=float(actual),float(expected)
    except (ValueError,TypeError): return False
    return math.isfinite(a) and math.isfinite(b) and abs(a-b)<=atol+rtol*abs(b)


def set_f1(predicted,reference):
    p,g=set(predicted),set(reference)
    if not p and not g: return 1.0
    return 2*len(p & g)/(len(p)+len(g))


def constraint_details(text,item):
    r=item['metadata']['constraints']; checks={}
    words=text.split(); lexical=re.findall(r'\b\w+\b',text)
    for key,value in r.items():
        if key=='words': checks[key]=len(words)==value
        elif key=='words_max': checks[key]=len(words)<=value
        elif key=='contains': checks[key]=value in lexical
        elif key=='forbidden': checks[key]=value.casefold() not in [w.casefold() for w in lexical]
        elif key=='upper': checks[key]=text.isupper()
        elif key=='lines': checks[key]=len(text.splitlines())==value and all(x.strip() for x in text.splitlines())
        elif key=='prefix': checks[key]=all(x.startswith(value) for x in text.splitlines()) and bool(text)
        elif key=='regex': checks[key]=re.fullmatch(value,text.strip()) is not None
        elif key in ('json_keys','json_values'):
            try:
                def no_duplicates(pairs):
                    d={}
                    for k,v in pairs:
                        if k in d: raise ValueError('duplicate key')
                        d[k]=v
                    return d
                obj=json.loads(text,object_pairs_hook=no_duplicates)
                checks[key]=isinstance(obj,dict) and (set(obj)==set(value) if key=='json_keys' else all(obj.get(k)==v for k,v in value.items()))
            except (ValueError,TypeError): checks[key]=False
        else: raise ValueError(f'unknown constraint: {key}')
    return checks


def constraints(text,item): return float(all(constraint_details(text,item).values()))


def trusted_subprocess(code,timeout=1):
    """Resource-limited process isolation, NOT a hostile-code security sandbox.

    Only chapter-authored fixtures. No model-generated/untrusted code permitted.
    External isolation with no network/credentials is required for that use.
    """
    import os
    import signal
    with tempfile.TemporaryDirectory(prefix='ch58-',dir=Path(__file__).resolve().parents[2]/'runs/58') as directory:
        script=Path(directory)/'fixture.py'
        script.write_text('import resource\nresource.setrlimit(resource.RLIMIT_CPU,(1,1))\n'
                          'resource.setrlimit(resource.RLIMIT_AS,(268435456,268435456))\n'
                          'resource.setrlimit(resource.RLIMIT_FSIZE,(4096,4096))\n'+code)
        with (Path(directory)/'output').open('w+') as output:
            p=subprocess.Popen([sys.executable,'-I',str(script)],cwd=directory,env={'PATH':'/usr/bin:/bin'},
                               stdout=output,stderr=output,start_new_session=True)
            timed_out=False
            try: p.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                timed_out=True; os.killpg(p.pid,signal.SIGKILL); p.wait()
            output.seek(0)
            return {'passed':p.returncode==0,'timeout':timed_out,'returncode':p.returncode,'output':output.read(4096)}

SCORERS={'exact':exact,'normalized':normalized,'arithmetic':arithmetic,'constraints':constraints}
