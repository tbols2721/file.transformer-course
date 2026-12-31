#!/usr/bin/env python3
"""Refuse allocation unless the expected cgroup hard limit is active."""
import pathlib
cg=pathlib.Path('/proc/self/cgroup').read_text().strip().split('::',1)[1]
base=pathlib.Path('/sys/fs/cgroup')/cg.lstrip('/')
limit=(base/'memory.max').read_text().strip()
print('memory.max='+limit,flush=True)
if limit!='536870912': raise SystemExit('refusing: expected 512 MiB hard limit')
print('requesting 768 MiB inside bounded cgroup',flush=True)
x=bytearray(768*1024*1024)
raise SystemExit('unexpected allocation success')
