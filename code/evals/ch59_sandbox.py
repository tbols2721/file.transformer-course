"""Restricted Python teaching executor: AST gate + isolated subprocess + rlimits + seccomp.
Not a general hostile-code isolation service. No imports, file APIs or arbitrary attributes.
Fails closed if Linux seccomp is unavailable. Hidden tests never enter model prompts.
"""
import ast
import ctypes
import errno
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import tempfile

ALLOWED_CALLS={'sum','len','abs','min','max','sorted','set','list','tuple','range','enumerate','zip','all','any','int','float','str','bool','reversed'}
ALLOWED_METHODS={'join','lower','upper','strip','split','count','append'}


def validate(source):
    tree=ast.parse(source)
    if len(tree.body)!=1 or not isinstance(tree.body[0],ast.FunctionDef) or tree.body[0].name!='solve':
        raise ValueError('exactly one solve function required')
    allowed=(ast.Module,ast.FunctionDef,ast.arguments,ast.arg,ast.Return,ast.Expr,ast.Assign,ast.AugAssign,
             ast.For,ast.While,ast.If,ast.Break,ast.Continue,ast.Pass,ast.Name,ast.Load,ast.Store,
             ast.Constant,ast.List,ast.Tuple,ast.Set,ast.Dict,ast.ListComp,ast.SetComp,ast.GeneratorExp,
             ast.comprehension,ast.Subscript,ast.Slice,ast.BinOp,ast.UnaryOp,ast.BoolOp,ast.Compare,
             ast.IfExp,ast.Call,ast.Attribute,ast.keyword,ast.operator,ast.unaryop,ast.boolop,ast.cmpop)
    for node in ast.walk(tree):
        if not isinstance(node,allowed):raise ValueError(f'disallowed AST {type(node).__name__}')
        if isinstance(node,ast.Name) and node.id.startswith('_'):raise ValueError('private name')
        if isinstance(node,ast.Attribute) and node.attr not in ALLOWED_METHODS:raise ValueError('attribute')
        if isinstance(node,ast.Call):
            f=node.func
            if not (isinstance(f,ast.Name) and f.id in ALLOWED_CALLS or isinstance(f,ast.Attribute) and f.attr in ALLOWED_METHODS):
                raise ValueError('call')
    return tree


def deny_syscalls():
    lib=ctypes.CDLL('libseccomp.so.2',use_errno=True)
    lib.seccomp_init.argtypes=[ctypes.c_uint32];lib.seccomp_init.restype=ctypes.c_void_p
    lib.seccomp_syscall_resolve_name.argtypes=[ctypes.c_char_p];lib.seccomp_syscall_resolve_name.restype=ctypes.c_int
    lib.seccomp_rule_add.argtypes=[ctypes.c_void_p,ctypes.c_uint32,ctypes.c_int,ctypes.c_uint]
    lib.seccomp_load.argtypes=[ctypes.c_void_p];lib.seccomp_release.argtypes=[ctypes.c_void_p]
    ctx=lib.seccomp_init(0x7fff0000)
    if not ctx:raise RuntimeError('seccomp init failed')
    # Deny network creation/use, process creation, filesystem opening/mutation, introspection.
    names='socket socketpair connect bind listen accept accept4 sendto recvfrom sendmsg recvmsg clone clone3 fork vfork execve execveat open openat openat2 creat unlink unlinkat rename renameat renameat2 mkdir mkdirat link linkat symlink symlinkat mount umount2 ptrace process_vm_readv process_vm_writev io_uring_setup bpf'.split()
    for name in names:
        nr=lib.seccomp_syscall_resolve_name(name.encode())
        if nr>=0 and lib.seccomp_rule_add(ctx,0x00050000|errno.EPERM,nr,0)!=0:
            raise RuntimeError('seccomp rule failed')
    if lib.seccomp_load(ctx)!=0:raise RuntimeError('seccomp load failed')
    lib.seccomp_release(ctx)


def worker(payload):
    import builtins
    tree=validate(payload['source']);code=compile(tree,'candidate','exec')
    resource.setrlimit(resource.RLIMIT_CPU,(1,1))
    resource.setrlimit(resource.RLIMIT_AS,(256*1024**2,256*1024**2))
    resource.setrlimit(resource.RLIMIT_FSIZE,(0,0))
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    deny_syscalls()
    env={'__builtins__':{name:getattr(builtins,name) for name in ALLOWED_CALLS}}
    exec(code,env)
    ok=all(env['solve'](x)==expected for x,expected in payload['tests'])
    return {'status':'pass' if ok else 'wrong','network':'seccomp-denied'}


def execute(source,tests,timeout=2):
    try:validate(source)
    except (SyntaxError,ValueError) as e:return {'status':'rejected','reason':str(e)}
    # A fresh system temporary directory per candidate (deleted afterwards); nothing is written into runs/.
    with tempfile.TemporaryDirectory(prefix='ch59-sandbox-') as tmp:
        try:
            p=subprocess.run([sys.executable,'-I',str(Path(__file__).resolve()),'--worker'],
                input=json.dumps({'source':source,'tests':tests}),text=True,capture_output=True,
                cwd=tmp,env={'PATH':'/usr/bin:/bin','OMP_NUM_THREADS':'1'},timeout=timeout)
        except subprocess.TimeoutExpired:return {'status':'timeout'}
    if p.returncode:return {'status':'resource_or_runtime','returncode':p.returncode}
    try:return json.loads(p.stdout)
    except ValueError:return {'status':'worker_error'}

if __name__=='__main__' and '--probe-network' in sys.argv:
    import socket
    deny_syscalls()
    try:
        socket.socket()
        print('NETWORK_BOUNDARY_FAILED')
        raise SystemExit(1)
    except PermissionError as e:
        print('socket_denied_errno='+str(e.errno))
    raise SystemExit(0)

if __name__=='__main__':
    try:print(json.dumps(worker(json.load(sys.stdin))))
    except Exception as e:print(json.dumps({'status':'runtime','error':type(e).__name__}))
