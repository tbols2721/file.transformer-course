"""Execute every displayed snippet, then profile actual helper calls/returns."""
import contextlib
import io
import json
from pathlib import Path
import sys
import copy
root = Path(__file__).resolve().parents[1]
fixtures=[]
outputs={}
for kind in ['definitions','frames','iteration','branching','trees']:
    ns={}
    out=io.StringIO()
    with contextlib.redirect_stdout(out):
        exec(compile((root/'python'/f'{kind}.py').read_text(), str(root/'python'/f'{kind}.py'), 'exec'),ns)
    outputs[kind]=out.getvalue().strip()
    if kind != 'trees':
        for bad in [-1, 1.5, float('inf'), float('nan'), 9, True, '']:
            try: ns['require_n'](bad)
            except ValueError: pass
            else: raise AssertionError((kind,bad))
    modes=['naive','memo','warm'] if kind=='branching' else ['recursive','iterative'] if kind=='iteration' else ['recursive']
    for mode in modes:
        for n in (range(9) if kind!='trees' else range(5)):
            cache={0:0,1:1}
            fn=ns['fib' if mode=='naive' else 'memo'] if kind=='branching' else ns['factorial' if kind=='frames' else 'triangle_loop' if mode=='iterative' else 'tree_total' if kind=='trees' else 'triangle']
            tree=copy.deepcopy(ns.get('tree'))
            if kind=='trees':
                if n==1:tree['children'][0]['children'][1]['value']=4
                if n==2:tree['children'][1]['children'].append(ns['node']('G',4))
                if n==3:tree['children'].pop(0)
                if n==4:tree=ns['node']('Z',7)
                ns['validate_tree'](tree)
            if mode=='warm':fn(n,cache)
            events=[];stack=[];ids={};depth=0;calls=0;hits=0;misses=0
            def profile(frame,event,arg):
                global calls,depth,hits,misses
                if frame.f_code != fn.__code__: return
                if event=='call':
                    id_=calls;calls+=1;ids[id(frame)]=id_;stack.append(id_);depth=max(depth,len(stack))
                    k=frame.f_locals['t']['name'] if kind=='trees' else frame.f_locals['n']
                    if kind=='branching' and mode!='naive':
                        if k in frame.f_locals['cache']: hits+=1
                        else: misses+=1
                    events.append({'phase':'enter','id':id_,'k':k,'stack':stack.copy(),'calls':calls})
                elif event=='return':
                    id_=ids.pop(id(frame));assert stack.pop()==id_
                    events.append({'phase':'return','id':id_,'value':arg,'stack':stack.copy(),'calls':calls})
            sys.setprofile(profile)
            try:result=fn(tree) if kind=='trees' else fn(n,cache) if kind=='branching' and mode!='naive' else fn(n)
            finally:sys.setprofile(None)
            assert not stack
            fixtures.append({'kind':kind,'mode':mode,'n':n,'result':result,'calls':calls,'maxDepth':depth,'hits':hits,'misses':misses,'events':events,'cache':cache if kind=='branching' and mode!='naive' else None})
assert outputs=={'definitions':'10','frames':'24','iteration':'10 10','branching':'5\n5\n5','trees':'41'},outputs
# Reject cyclic data and excessive depth before computing.
t=ns['node']('cycle',1);t['children']=[t]
try:ns['validate_tree'](t)
except ValueError:pass
else:raise AssertionError('cycle admitted')
print(json.dumps({'python':sys.version,'outputs':outputs,'fixtures':fixtures},indent=2))
