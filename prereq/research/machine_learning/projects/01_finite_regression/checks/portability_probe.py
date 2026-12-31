import json,os,runpy,sys
from pathlib import Path
original=Path('/home/learner/file.oai')
blocked=[original/'staging/ml',original/'projects/06_numerical_qr',original/'WORKSPACE_SCOPE.md']
counts={'guard_control_denials':0,'operation_denials':0};phase='control'
def audit(event,args):
 if event!='open' or not args or not isinstance(args[0],(str,bytes)):return
 path=Path(os.fsdecode(args[0])).resolve()
 if any(path==p or path.is_relative_to(p) for p in blocked):
  counts['guard_control_denials' if phase=='control' else 'operation_denials']+=1
  raise PermissionError('original-stage/dependency open forbidden')
sys.addaudithook(audit)
try:(original/'staging/ml/first_module/projects/01_finite_regression/results.json').read_bytes()
except PermissionError:pass
else:raise RuntimeError('guard did not reject original-stage read')
phase='operation'
target=Path(sys.argv[1]).resolve();sys.path.insert(0,str(target.parent));sys.argv=[str(target),*sys.argv[2:]]
try:runpy.run_path(str(target),run_name='__main__')
except SystemExit as exc:
 if exc.code not in (None,0):raise
print('Active original-path guard:',json.dumps(counts,sort_keys=True))
assert counts=={'guard_control_denials':1,'operation_denials':0}
