"""Strict source/runtime-bound replay of this owned descriptor laboratory."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import platform
import subprocess
import sys
import unittest

BASE=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(BASE/"linux/labs/03_descriptors"))
import contract
import test_descriptor_lab as tests
import test_receipt as receipt_tests

SOURCE_FILES=['linux/lessons/07_descriptors/015_descriptor_references_and_exec_inheritance.md', 'linux/labs/03_descriptors/PRIMARY_SOURCES.md', 'linux/labs/03_descriptors/README.md', 'linux/labs/03_descriptors/PROTOCOL.md', 'linux/tools/check_descriptors.py', 'textbook/systems/labs/linux-descriptors.js', 'textbook/systems/tests/test_linux_descriptors.cjs', 'linux/labs/03_descriptors/descriptor_lab.py', 'linux/labs/03_descriptors/child_probe.py', 'linux/labs/03_descriptors/bash_fixtures.sh', 'linux/labs/03_descriptors/contract.py', 'linux/labs/03_descriptors/test_descriptor_lab.py', 'linux/labs/03_descriptors/test_receipt.py']


def load_suite():
    return unittest.TestSuite([unittest.defaultTestLoader.loadTestsFromModule(module) for module in (tests,receipt_tests)])


def hashes():
    return {name:hashlib.sha256((BASE/name).read_bytes()).hexdigest() for name in SOURCE_FILES}


def runtime():
    bash=subprocess.run(["/bin/bash","--version"],env={"PATH":"/usr/bin:/bin","LC_ALL":"C"},capture_output=True,check=True,timeout=2)
    return {"system":platform.system(),"machine":platform.machine(),"kernel":platform.release(),
            "python":platform.python_version(),"bash":bash.stdout.decode().splitlines()[0]}


def pairs(items):
    result={}
    for key,value in items:
        if key in result:raise ValueError("duplicate JSON key")
        result[key]=value
    return result


def load(path):
    raw=Path(path).read_bytes()
    if len(raw)>262144:raise ValueError("receipt byte limit")
    return json.loads(raw,object_pairs_hook=pairs,parse_constant=lambda _:(_ for _ in ()).throw(ValueError("nonfinite JSON")))


def validate(record,current_hashes,current_runtime):
    if type(record) is not dict or set(record)!={"protocol","sources","runtime","observations","tests","ok"}:
        raise ValueError("wrong receipt schema")
    if record["protocol"]!="linux015-owned-descriptors-v1" or record["ok"] is not True:
        raise ValueError("receipt is not successful fixed protocol evidence")
    if not contract.exact(record["sources"],current_hashes):raise ValueError("current source hashes differ")
    if not contract.exact(record["runtime"],current_runtime):raise ValueError("current runtime differs")
    contract.validate_observations(record["observations"])
    required=load_suite()
    names=[]
    def visit(suite):
        for t in suite:
            if isinstance(t,unittest.TestSuite):visit(t)
            else:names.append(t.id())
    visit(required)
    if not contract.exact(record["tests"],{"count":len(names),"names":sorted(names),"failures":0,"errors":0,"skipped":0}):
        raise ValueError("test names/count/result differs")


def run(current_hashes,current_runtime):
    suite=load_suite();names=[]
    def visit(suite):
        for t in suite:
            if isinstance(t,unittest.TestSuite):visit(t)
            else:names.append(t.id())
    visit(suite)
    result=unittest.TextTestRunner(stream=io.StringIO(),verbosity=0).run(suite)
    record={"protocol":"linux015-owned-descriptors-v1","sources":current_hashes,"runtime":current_runtime,
        "observations":getattr(tests.NativeFixtures,"observed",None),"tests":{"count":result.testsRun,
        "names":sorted(names),"failures":len(result.failures),"errors":len(result.errors),"skipped":len(result.skipped)},
        "ok":result.wasSuccessful() and not result.skipped and hashes()==current_hashes}
    return record


def main():
    parser=argparse.ArgumentParser(description=__doc__);group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--output",type=Path);group.add_argument("--check",type=Path);args=parser.parse_args()
    destination=None
    try:
        if args.output:destination=args.output.open("x") # reserve/preflight before launching owned children
        current_hashes=hashes();current_runtime=runtime()
        prior=load(args.check) if args.check else None
        if prior is not None:validate(prior,current_hashes,current_runtime)
        record=run(current_hashes,current_runtime)
        if destination:json.dump(record,destination,indent=2,sort_keys=True);destination.write("\n");destination.flush()
        validate(record,current_hashes,current_runtime)
        if prior is not None and not contract.exact(record,prior):raise ValueError("native replay differs from saved observations")
        print(json.dumps({"ok":True,"tests":record["tests"]["count"],"output":str(args.output) if args.output else None,"check":str(args.check) if args.check else None}))
        return 0
    except (OSError,ValueError,subprocess.SubprocessError) as error:
        print(json.dumps({"ok":False,"error_type":type(error).__name__,"error":str(error)}));return 1
    finally:
        if destination:destination.close()


if __name__=="__main__":sys.exit(main())
