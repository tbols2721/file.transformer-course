#!/usr/bin/env python3
"""Terraform's ideas as a small Python teaching model, plus HCL helpers.

This is a TEACHING MODEL, not Terraform. It keeps three things apart, exactly
as Terraform does: the desired state (configuration), the recorded state (what
Terraform remembers) and the real world (here an in-memory FakeCloud). It
plans, applies, refreshes, orders work with a dependency graph, resolves
version constraints and variable precedence, and models a state lock. The
lesson tutorial/00_terraform_from_zero.md compares each prediction with a real
Terraform run on the local/random providers.

Usage (from the repository root):
    python code/cloud/terraform/tf_steps.py --list
    python code/cloud/terraform/tf_steps.py --item first-plan
    python code/cloud/terraform/tf_steps.py --item all
    python code/cloud/terraform/tf_steps.py --validate-table runs/terraform_from_zero_20261208/cli/validate_aws

Importing this module has no side effects: no files, no network, no threads.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


# ---- 1. references between resources ------------------------------------------
class Ref:
    """A reference such as random_pet.name.id: (address, attribute)."""

    def __init__(self, address, attribute):
        self.address = address
        self.attribute = attribute

    def __repr__(self):
        return f"{self.address}.{self.attribute}"


class Unknown:
    """A value Terraform cannot know until apply: "(known after apply)"."""

    def __repr__(self):
        return "(known after apply)"


UNKNOWN = Unknown()

# Which arguments cannot change in place for each resource type ("forces
# replacement"). Modelled on the providers' documented behaviour.
SCHEMA = {
    "random_pet": {"force_new": {"length", "prefix", "separator", "keepers"}},
    "random_id": {"force_new": {"byte_length", "keepers"}},
    "local_file": {"force_new": {"filename", "content", "file_permission"}},
    "aws_s3_bucket": {"force_new": {"bucket"}},
}


def resolve(value, state, pending):
    """Replace each Ref with its value from state, or UNKNOWN if pending."""
    if isinstance(value, Ref):
        if value.address in pending or value.address not in state:
            return UNKNOWN
        return state[value.address]["attrs"][value.attribute]
    if isinstance(value, list):
        return [resolve(v, state, pending) for v in value]
    if isinstance(value, dict):
        return {k: resolve(v, state, pending) for k, v in value.items()}
    if isinstance(value, Template):
        parts = [resolve(p, state, pending) for p in value.parts]
        if any(p is UNKNOWN for p in parts):
            return UNKNOWN
        return "".join(str(p) for p in parts)
    return value


class Template:
    """A string with interpolations, e.g. Template("Hello, ", Ref(...), "!")."""

    def __init__(self, *parts):
        self.parts = parts


def refs_in(value):
    """Every address a value refers to."""
    if isinstance(value, Ref):
        return {value.address}
    if isinstance(value, Template):
        return set().union(*(refs_in(p) for p in value.parts))
    if isinstance(value, list):
        return set().union(set(), *(refs_in(v) for v in value))
    if isinstance(value, dict):
        return set().union(set(), *(refs_in(v) for v in value.values()))
    return set()


# ---- 2. the dependency graph ---------------------------------------------------
class CycleError(Exception):
    pass


def dependency_edges(config):
    """(from, to) pairs: 'from' needs 'to' first. From refs and depends_on."""
    edges = set()
    for address, block in config.items():
        needs = refs_in(block["args"]) | set(block.get("depends_on", []))
        for target in needs:
            if target in config:
                edges.add((address, target))
    return edges


def topo_order(nodes, edges):
    """Kahn's algorithm: repeatedly take a node whose needs are all done."""
    needs = {n: set() for n in nodes}
    for a, b in edges:
        needs[a].add(b)
    order = []
    while needs:
        ready = sorted(n for n, deps in needs.items() if not deps)
        if not ready:
            raise CycleError("Cycle: " + ", ".join(sorted(needs)))
        for n in ready:
            order.append(n)
            del needs[n]
        for deps in needs.values():
            deps.difference_update(ready)
    return order


# ---- 3. plan ----------------------------------------------------------------------
SYMBOL = {"create": "+", "update": "~", "replace": "-/+", "replace_cbd": "+/-",
          "delete": "-", "move": " "}
HEADLINE = {"create": "will be created", "update": "will be updated in-place",
            "replace": "must be replaced", "replace_cbd": "must be replaced",
            "delete": "will be destroyed"}


def diff_args(desired, recorded, force_new, ignore=()):
    """Return (changed argument names, the subset that forces replacement)."""
    changed = sorted(k for k in set(desired) | set(recorded)
                     if k not in ignore and desired.get(k) != recorded.get(k))
    forcing = [k for k in changed if k in force_new]
    return changed, forcing


def plan(config, state, schema=SCHEMA, moved=()):
    """Compare desired (config) with recorded (state). Return a list of changes."""
    state = dict(state)
    changes = []
    for old, new in moved:  # a moved block renames the address in state first
        if old in state and new not in state:
            state[new] = state.pop(old)
            changes.append({"address": new, "action": "move", "from": old})
    order = topo_order(config, dependency_edges(config))
    pending = set()  # addresses that will get new values during apply
    for address in order:
        block = config[address]
        args = resolve(block["args"], state, pending)
        life = block.get("lifecycle", {})
        if address not in state:
            changes.append({"address": address, "action": "create", "args": args})
            pending.add(address)
            continue
        force_new = schema.get(block["type"], {}).get("force_new", set())
        changed, forcing = diff_args(args, state[address]["args"], force_new,
                                     life.get("ignore_changes", ()))
        if forcing:
            if life.get("prevent_destroy"):
                raise PlanError(address)
            action = "replace_cbd" if life.get("create_before_destroy") else "replace"
            changes.append({"address": address, "action": action, "args": args,
                            "forces": forcing})
            pending.add(address)
        elif changed:
            changes.append({"address": address, "action": "update", "args": args,
                            "changed": changed})
            pending.add(address)
    for address in sorted(set(state) - set(config)):
        # No block, so no lifecycle setting: prevent_destroy protects nothing here.
        changes.append({"address": address, "action": "delete"})
    return changes


class PlanError(Exception):
    def __init__(self, address):
        super().__init__(
            f"Error: Instance cannot be destroyed\n\nResource {address} has "
            "lifecycle.prevent_destroy set, but the plan calls for this resource "
            "to be destroyed.")


def summary(changes):
    """Terraform's count: a replacement is one add plus one destroy."""
    add = sum(c["action"] in ("create", "replace", "replace_cbd") for c in changes)
    change = sum(c["action"] == "update" for c in changes)
    destroy = sum(c["action"] in ("delete", "replace", "replace_cbd") for c in changes)
    return f"Plan: {add} to add, {change} to change, {destroy} to destroy."


def render_plan(changes):
    """Print a plan in the same order and wording as Terraform's headlines."""
    real = [c for c in changes if c["action"] != "move"]
    if not real and not changes:
        return "No changes. Your infrastructure matches the configuration."
    lines = []
    for c in sorted(changes, key=lambda c: c["address"]):
        if c["action"] == "move":
            lines.append(f"  # {c['from']} has moved to {c['address']}")
            continue
        lines.append(f"  # {c['address']} {HEADLINE[c['action']]}")
        why = ""
        if c.get("forces"):
            why = f"   ({', '.join(c['forces'])} forces replacement)"
        elif c.get("changed"):
            why = f"   ({', '.join(c['changed'])} changes)"
        lines.append(f"{SYMBOL[c['action']]:>3} {c['address']}{why}")
    lines.append(summary(changes))
    return "\n".join(lines)


# ---- 4. the fake cloud, apply, refresh -------------------------------------------
class FakeCloud:
    """An in-memory 'real world'. Objects have ids; anyone can change them."""

    def __init__(self):
        self.objects = {}
        self.counter = 0

    def create(self, rtype, args):
        self.counter += 1
        oid = f"{rtype}-{self.counter}"
        self.objects[oid] = {"type": rtype, "args": dict(args)}
        return oid

    def update(self, oid, args):
        self.objects[oid]["args"] = dict(args)

    def delete(self, oid):
        del self.objects[oid]

    def read(self, oid):
        obj = self.objects.get(oid)
        return None if obj is None else dict(obj["args"])


def computed_attrs(rtype, oid, args):
    """Attributes the provider computes. random_pet's id is the pet name."""
    attrs = dict(args)
    attrs["id"] = oid
    if rtype == "random_pet":
        attrs["id"] = "pet-" + oid.rsplit("-", 1)[1]
    return attrs


def apply(changes, config, state, cloud):
    """Execute a plan. Creates follow dependency order; destroys run in reverse."""
    log = []
    by_address = {c["address"]: c for c in changes}
    for c in changes:  # moves only rewrite state
        if c["action"] == "move":
            state[c["address"]] = state.pop(c["from"])
    doomed = {c["address"] for c in changes if c["action"] == "delete"}
    for address in [a for a in destroy_order(state) if a in doomed]:
        log.append(f"{address}: Destroying... [id={state[address]['id']}]")
        cloud.delete(state.pop(address)["id"])
        log.append(f"{address}: Destruction complete")
    for address in topo_order(config, dependency_edges(config)):
        c = by_address.get(address)
        if c is None or c["action"] == "move":
            continue
        block = config[address]
        args = resolve(block["args"], state, set())  # dependencies are done now
        if c["action"] == "replace":
            log.append(f"{address}: Destroying... [id={state[address]['id']}]")
            cloud.delete(state.pop(address)["id"])
        old = state.get(address) if c["action"] == "replace_cbd" else None
        if c["action"] == "update":
            oid = state[address]["id"]
            cloud.update(oid, args)
            log.append(f"{address}: Modifications complete [id={oid}]")
        else:
            oid = cloud.create(block["type"], args)
            log.append(f"{address}: Creation complete [id={oid}]")
        if old is not None:
            log.append(f"{address} (deposed object): Destroying... [id={old['id']}]")
            cloud.delete(old["id"])
        state[address] = {"type": block["type"], "id": oid, "args": args,
                          "attrs": computed_attrs(block["type"], oid, args),
                          "deps": sorted(b for a, b in dependency_edges(config) if a == address)}
    return log


def destroy_order(state):
    """Reverse of the creation order recorded in state (dependencies)."""
    edges = {(a, d) for a, rec in state.items() for d in rec.get("deps", []) if d in state}
    return topo_order(state, edges)[::-1]


def refresh(state, cloud):
    """Read every recorded object from the real world; report drift."""
    report = []
    for address in sorted(state):
        real = cloud.read(state[address]["id"])
        if real is None:
            report.append(f"  # {address} has been deleted")
            del state[address]
        elif real != state[address]["args"]:
            report.append(f"  # {address} has changed")
            state[address]["args"] = real
            state[address]["attrs"].update(real)
    return report or ["No changes. Your infrastructure still matches the configuration."]


# ---- 5. count and for_each ---------------------------------------------------------
def expand_count(rtype, name, items, make_args):
    """count: instance addresses are numbers; the number is the identity."""
    return {f"{rtype}.{name}[{i}]": {"type": rtype, "args": make_args(i, item)}
            for i, item in enumerate(items)}


def expand_for_each(rtype, name, keys, make_args):
    """for_each: instance addresses are keys; the key is the identity."""
    return {f'{rtype}.{name}["{k}"]': {"type": rtype, "args": make_args(k)}
            for k in sorted(set(keys))}


# ---- 6. HCL: read real .tf files with python-hcl2 ------------------------------------
REF_RE = re.compile(
    r"\b(data\.[A-Za-z_][\w-]*\.[A-Za-z_][\w-]*"   # data.TYPE.NAME
    r"|module\.[A-Za-z_][\w-]*"                     # module.NAME
    r"|var\.[A-Za-z_][\w-]*|local\.[A-Za-z_][\w-]*"  # var.NAME, local.NAME
    r"|[a-z][a-z0-9]*_[\w]*\.[A-Za-z_][\w-]*)")     # TYPE.NAME (type has a _)
NOT_RESOURCE = ("path.", "each.", "count.", "self.", "terraform.")


def expressions(text):
    """Yield the inside of every ${ ... } in a python-hcl2 string, nested too."""
    i = 0
    while (start := text.find("${", i)) != -1:
        depth, j = 0, start + 1
        while j < len(text):
            depth += {"{": 1, "}": -1}.get(text[j], 0)
            if depth == 0:
                break
            j += 1
        inner = text[start + 2:j]
        yield re.sub(r'"(?:[^"\\]|\\.)*"', '""', inner)  # drop string literals
        yield from expressions(inner)
        i = j + 1


def find_references(value):
    """All references (var., local., module., data., TYPE.NAME) in a value."""
    found = set()
    if isinstance(value, str):
        for expr in expressions(value):
            found.update(m for m in REF_RE.findall(expr) if not m.startswith(NOT_RESOURCE))
    elif isinstance(value, list):
        for v in value:
            found |= find_references(v)
    elif isinstance(value, dict):
        for v in value.values():
            found |= find_references(v)
    return found


def _label(s):
    return s.strip('"')


def load_blocks(directory):
    """Parse every .tf file in one directory into {address: body}."""
    import hcl2  # imported here so the module imports without python-hcl2

    blocks = {}
    for path in sorted(Path(directory).glob("*.tf")):
        doc = hcl2.loads(path.read_text())
        for item in doc.get("resource", []):
            for rtype, named in item.items():
                for name, body in named.items():
                    blocks[f"{_label(rtype)}.{_label(name)}"] = body
        for item in doc.get("data", []):
            for dtype, named in item.items():
                for name, body in named.items():
                    blocks[f"data.{_label(dtype)}.{_label(name)}"] = body
        for item in doc.get("module", []):
            for name, body in item.items():
                blocks[f"module.{_label(name)}"] = body
        for item in doc.get("locals", []):
            for name, expr in item.items():
                if name != "__is_block__":
                    blocks[f"local.{name}"] = expr
        for item in doc.get("variable", []):
            for name, body in item.items():
                blocks[f"var.{_label(name)}"] = body
    return blocks


def reference_graph(directory):
    """Edges (from, to) for every reference between blocks in a directory."""
    blocks = load_blocks(directory)
    edges = set()
    for address, body in blocks.items():
        for ref in find_references(body):
            target = ref if ref in blocks else _owner(ref, blocks)
            if target and target != address:
                edges.add((address, target))
    return blocks, edges


def _owner(ref, blocks):
    """aws_s3_bucket.logs.arn -> aws_s3_bucket.logs, if that block exists."""
    parts = ref.split(".")
    for n in range(len(parts), 1, -1):
        if ".".join(parts[:n]) in blocks:
            return ".".join(parts[:n])
    return None


def resource_edges(blocks, edges):
    """Keep resource/data/module nodes; route through var. and local. nodes."""
    keep = {a for a in blocks if not a.startswith(("var.", "local."))}
    out = {}
    for a, b in edges:
        out.setdefault(a, set()).add(b)

    def reach(node, seen):
        for nxt in out.get(node, ()):
            if nxt in seen:
                continue
            seen.add(nxt)
            if nxt not in keep:
                reach(nxt, seen)
        return seen

    return sorted((a, b) for a in keep for b in reach(a, set()) if b in keep)


# ---- 7. version constraints -----------------------------------------------------------
def parse_version(text):
    """'1.2.3-beta' -> ((1, 2, 3), 'beta'). Missing parts count as 0."""
    core, _, pre = text.strip().partition("-")
    nums = [int(p) for p in core.split(".")]
    return tuple(nums + [0] * (3 - len(nums))), pre


def satisfies(version, constraint):
    """Does version meet every comma-separated condition in constraint?"""
    v, v_pre = parse_version(version)
    for cond in constraint.split(","):
        m = re.fullmatch(r"\s*(~>|>=|<=|!=|=|>|<)?\s*([0-9][0-9A-Za-z.\-]*)\s*", cond)
        op, target = (m.group(1) or "="), m.group(2)
        t, t_pre = parse_version(target)
        if op == "=":
            if (v, v_pre) != (t, t_pre):
                return False
            continue
        if v_pre and op != "!=":
            return False  # pre-releases match only an exact version
        if op == "!=" and (v, v_pre) == (t, t_pre):
            return False
        if op == ">" and not v > t:
            return False
        if op == ">=" and not v >= t:
            return False
        if op == "<" and not v < t:
            return False
        if op == "<=" and not v <= t:
            return False
        if op == "~>" and not pessimistic(v, target):
            return False
    return True


def pessimistic(v, target):
    """~>: only the right-most written component may increase."""
    written = [int(p) for p in target.partition("-")[0].split(".")]
    low = tuple(written + [0] * (3 - len(written)))
    if len(written) == 1:
        high = (written[0] + 1, 0, 0)
    else:
        bumped = written[:-2] + [written[-2] + 1]
        high = tuple(bumped + [0] * (3 - len(bumped)))
    return low <= v < high


# ---- 8. variable precedence ------------------------------------------------------------
def resolve_variable(name, default=None, env=None, tfvars=None, tfvars_json=None,
                     auto_files=None, cli=None):
    """Return (value, source) using Terraform's documented precedence.

    Lowest to highest: default, TF_VAR_ environment variable, terraform.tfvars,
    terraform.tfvars.json, *.auto.tfvars(.json) in lexical filename order,
    then -var / -var-file in command-line order (the last one wins).
    """
    value, source = default, "default"
    if env and f"TF_VAR_{name}" in env:
        value, source = env[f"TF_VAR_{name}"], "environment variable"
    if tfvars and name in tfvars:
        value, source = tfvars[name], "terraform.tfvars"
    if tfvars_json and name in tfvars_json:
        value, source = tfvars_json[name], "terraform.tfvars.json"
    for filename in sorted(auto_files or {}):
        if name in auto_files[filename]:
            value, source = auto_files[filename][name], filename
    for flag, assigned in cli or []:
        if name in assigned:
            value, source = assigned[name], flag
    return value, source


# ---- 9. a state lock -------------------------------------------------------------------
class LockError(Exception):
    pass


class StateLock:
    """A lock file next to the state. os.link creates it atomically, content included."""

    def __init__(self, directory):
        self.path = Path(directory) / ".terraform.tfstate.lock.info"

    def acquire(self, who, operation, timeout=0.0, poll=0.05):
        deadline = time.monotonic() + timeout
        draft = self.path.with_name(f"{self.path.name}.{os.getpid()}.{id(self)}")
        draft.write_text(json.dumps({"Who": who, "Operation": operation,
                                     "Path": "terraform.tfstate"}))
        try:
            while True:
                try:
                    os.link(draft, self.path)  # fails if the lock file already exists
                    return
                except FileExistsError:
                    holder = self._holder()
                    if holder and time.monotonic() >= deadline:
                        raise LockError("Error acquiring the state lock\n"
                                        f"  Who:       {holder['Who']}\n"
                                        f"  Operation: {holder['Operation']}")
                    time.sleep(poll)
        finally:
            draft.unlink()

    def _holder(self):
        try:
            return json.loads(self.path.read_text())
        except FileNotFoundError:  # released between our attempt and this read
            return None

    def release(self):
        self.path.unlink()


# ---- the lesson's runnable items --------------------------------------------------------
PREAMBLE = ("import sys\n"
            "sys.path.insert(0, 'code/cloud/terraform')\n")

EXAMPLES = {
    "imperative-vs-declarative": '''\
# An imperative script: a list of steps. Running it twice repeats the steps.
world = {}

def create_bucket(name):
    if name in world:
        raise RuntimeError(f"BucketAlreadyExists: {name}")
    world[name] = {"versioning": False}

def script():
    create_bucket("logs")
    world["logs"]["versioning"] = True

script()
print("after run 1:", world)
try:
    script()
except RuntimeError as err:
    print("run 2 failed:", err)

# A declarative description plus a reconciler: run it as often as you like.
desired = {"logs": {"versioning": True}, "data": {"versioning": True}}

def reconcile(desired, world):
    actions = []
    for name, settings in desired.items():
        if name not in world:
            world[name] = dict(settings)
            actions.append(f"create {name}")
        elif world[name] != settings:
            world[name] = dict(settings)
            actions.append(f"update {name}")
    for name in sorted(set(world) - set(desired)):
        del world[name]
        actions.append(f"delete {name}")
    return actions or ["no changes"]

print("reconcile 1:", reconcile(desired, world))
print("reconcile 2:", reconcile(desired, world))
world["logs"]["versioning"] = False       # someone clicks in the console
print("reconcile 3:", reconcile(desired, world))
''',
    "first-plan": PREAMBLE + '''\
from tf_steps import Ref, Template, plan, render_plan

config = {
    "random_pet.name": {"type": "random_pet", "args": {"length": 2}},
    "local_file.greeting": {"type": "local_file", "args": {
        "filename": "./out/greeting.txt",
        "content": Template("Hello, ", Ref("random_pet.name", "id"), "!\\n"),
        "file_permission": "0644"}},
}
state = {}
changes = plan(config, state)
print(render_plan(changes))
print(changes[1]["args"]["content"])
''',
    "first-apply": PREAMBLE + '''\
from tf_steps import FakeCloud, Ref, Template, apply, plan, render_plan

config = {
    "random_pet.name": {"type": "random_pet", "args": {"length": 2}},
    "local_file.greeting": {"type": "local_file", "args": {
        "filename": "./out/greeting.txt",
        "content": Template("Hello, ", Ref("random_pet.name", "id"), "!\\n"),
        "file_permission": "0644"}},
}
state, cloud = {}, FakeCloud()
for line in apply(plan(config, state), config, state, cloud):
    print(line)
print("state:", {a: r["id"] for a, r in state.items()})
print("file content in the cloud:", repr(cloud.read(state["local_file.greeting"]["id"])["content"]))
print(render_plan(plan(config, state)))
''',
    "edit-replace": PREAMBLE + '''\
from tf_steps import FakeCloud, Ref, Template, apply, plan, render_plan

def make_config(word):
    return {
        "random_pet.name": {"type": "random_pet", "args": {"length": 2}},
        "local_file.greeting": {"type": "local_file", "args": {
            "filename": "./out/greeting.txt",
            "content": Template(word, ", ", Ref("random_pet.name", "id"), "!\\n"),
            "file_permission": "0644"}},
    }

state, cloud = {}, FakeCloud()
apply(plan(make_config("Hello"), state), make_config("Hello"), state, cloud)
changes = plan(make_config("Goodbye"), state)
print(render_plan(changes))
print([(c["address"], c["action"]) for c in changes])
''',
    "drift": PREAMBLE + '''\
from tf_steps import FakeCloud, Ref, Template, apply, plan, refresh, render_plan

config = {
    "random_pet.name": {"type": "random_pet", "args": {"length": 2}},
    "local_file.greeting": {"type": "local_file", "args": {
        "filename": "./out/greeting.txt",
        "content": Template("Hello, ", Ref("random_pet.name", "id"), "!\\n"),
        "file_permission": "0644"}},
}
state, cloud = {}, FakeCloud()
apply(plan(config, state), config, state, cloud)

cloud.delete(state["local_file.greeting"]["id"])   # someone deletes the file
print("\\n".join(refresh(state, cloud)))
print(render_plan(plan(config, state)))
''',
    "graph-order": PREAMBLE + '''\
from tf_steps import CycleError, topo_order

nodes = ["aws_vpc.main", "aws_subnet.a", "aws_subnet.b",
         "aws_route_table.private", "aws_vpc_endpoint.s3"]
edges = {("aws_subnet.a", "aws_vpc.main"), ("aws_subnet.b", "aws_vpc.main"),
         ("aws_route_table.private", "aws_vpc.main"),
         ("aws_vpc_endpoint.s3", "aws_vpc.main"),
         ("aws_vpc_endpoint.s3", "aws_route_table.private")}
create = topo_order(nodes, edges)
print("create: ", create)
print("destroy:", create[::-1])

try:
    topo_order(["chicken", "egg"], {("chicken", "egg"), ("egg", "chicken")})
except CycleError as err:
    print(err)
''',
    "destroy": PREAMBLE + '''\
from tf_steps import FakeCloud, Ref, Template, apply, destroy_order, plan, render_plan

config = {
    "random_pet.name": {"type": "random_pet", "args": {"length": 2}},
    "local_file.greeting": {"type": "local_file", "args": {
        "filename": "./out/greeting.txt",
        "content": Template("Hello, ", Ref("random_pet.name", "id"), "!\\n"),
        "file_permission": "0644"}},
}
state, cloud = {}, FakeCloud()
apply(plan(config, state), config, state, cloud)
print("recorded deps:", {a: r["deps"] for a, r in state.items()})
print("destroy order:", destroy_order(state))
changes = plan({}, state)            # an empty configuration: destroy everything
print(render_plan(changes))
for line in apply(changes, {}, state, cloud):
    print(line)
''',
    "hcl-references": PREAMBLE + '''\
from tf_steps import reference_graph, resource_edges

blocks, edges = reference_graph("code/cloud/terraform/examples/01_first_run")
for a, b in sorted(edges):
    print(f'"{a}" -> "{b}";')

blocks, edges = reference_graph("code/cloud/terraform/modules/secure_bucket")
print(len(blocks), "blocks in modules/secure_bucket")
for a, b in resource_edges(blocks, edges):
    print(f"{a}  needs  {b}")
''',
    "hcl-raw": PREAMBLE + '''\
import hcl2
from tf_steps import find_references

text = open("code/cloud/terraform/examples/01_first_run/main.tf").read()
doc = hcl2.loads(text)
body = doc["resource"][1]['"local_file"']['"greeting"']
print(repr(body["content"]))
print(sorted(find_references(body)))
''',
    "version-constraints": PREAMBLE + '''\
from tf_steps import satisfies

rows = [("1.0.5", "~> 1.0.4"), ("1.0.10", "~> 1.0.4"), ("1.1.0", "~> 1.0.4"),
        ("1.2.0", "~> 1.1"), ("1.10.0", "~> 1.1"), ("2.0.0", "~> 1.1"),
        ("6.75.0", "~> 6.0"), ("7.0.0", "~> 6.0"),
        ("1.17.3", ">= 1.11, < 2.0"), ("1.17.3", "~> 1.16.0"),
        ("1.2.0-beta", ">= 1.0"), ("1.2.0-beta", "= 1.2.0-beta")]
for version, constraint in rows:
    print(f"{version:<11} {constraint:<16} {satisfies(version, constraint)}")
''',
    "precedence": PREAMBLE + '''\
from tf_steps import resolve_variable

sources = dict(
    default="from-default",
    env={"TF_VAR_color": "from-env"},
    tfvars={"color": "from-terraform.tfvars"},
    tfvars_json={"color": "from-terraform.tfvars.json"},
    auto_files={"b.auto.tfvars": {"color": "from-b.auto.tfvars"},
                "a.auto.tfvars": {"color": "from-a.auto.tfvars"}},
    cli=[("-var", {"color": "from-cli"})],
)
print(resolve_variable("color", **sources))
sources["cli"] = [("-var", {"color": "first"}), ("-var", {"color": "second"})]
print(resolve_variable("color", **sources))
for remove in ["cli", "auto_files", "tfvars_json", "tfvars", "env"]:
    sources[remove] = None
    print(resolve_variable("color", **sources))
''',
    "state-lock": PREAMBLE + '''\
import tempfile, threading
from tf_steps import LockError, StateLock

folder = tempfile.mkdtemp()
a_has_lock, b_tried = threading.Event(), threading.Event()

def apply_a():
    lock = StateLock(folder)
    lock.acquire("alice@laptop", "OperationTypeApply")
    print("A: lock acquired, applying...")
    a_has_lock.set()
    b_tried.wait()
    lock.release()
    print("A: apply complete, lock released")

def apply_b(timeout):
    a_has_lock.wait()
    try:
        StateLock(folder).acquire("bob@ci", "OperationTypeApply", timeout=timeout)
        print("B: lock acquired")
    except LockError as err:
        print("B:", err)
    b_tried.set()

a = threading.Thread(target=apply_a)
b = threading.Thread(target=apply_b, args=(0.0,))
a.start(); b.start(); a.join(); b.join()

lock = StateLock(folder)
lock.acquire("alice@laptop", "OperationTypeApply")
threading.Timer(0.2, lock.release).start()
StateLock(folder).acquire("bob@ci", "OperationTypeApply", timeout=5.0)
print("B with -lock-timeout: lock acquired after A finished")
''',
    "count-shift": PREAMBLE + '''\
from tf_steps import FakeCloud, apply, expand_count, expand_for_each, plan, render_plan

def build(names):
    by_count = expand_count("local_file", "by_count", names, lambda i, n: {
        "filename": f"./out/count-{i}.txt", "content": f"{n}\\n"})
    by_key = expand_for_each("local_file", "by_key", names, lambda k: {
        "filename": f"./out/key-{k}.txt", "content": f"{k}\\n"})
    return {**by_count, **by_key}

state, cloud = {}, FakeCloud()
first = build(["alpha", "beta", "gamma"])
apply(plan(first, state), first, state, cloud)
print(sorted(state))
print(render_plan(plan(build(["beta", "gamma"]), state)))
''',
    "lifecycle": PREAMBLE + '''\
from tf_steps import FakeCloud, PlanError, apply, plan, render_plan

def build(generation, precious_generation, note):
    return {
        "random_id.blue_green": {"type": "random_id",
            "args": {"byte_length": 4, "keepers": {"generation": generation}},
            "lifecycle": {"create_before_destroy": True}},
        "random_id.precious": {"type": "random_id",
            "args": {"byte_length": 4, "keepers": {"generation": precious_generation}},
            "lifecycle": {"prevent_destroy": True}},
        "terraform_data.tolerant": {"type": "terraform_data",
            "args": {"input": note}, "lifecycle": {"ignore_changes": ["input"]}},
    }

state, cloud = {}, FakeCloud()
apply(plan(build("1", "1", "first"), state), build("1", "1", "first"), state, cloud)
print(render_plan(plan(build("2", "1", "first"), state)))
try:
    plan(build("1", "2", "first"), state)
except PlanError as err:
    print(err)
print(render_plan(plan(build("1", "1", "second"), state)))
without = build("1", "1", "first")
del without["random_id.precious"]        # the whole block is removed, lifecycle and all
print(render_plan(plan(without, state)))
''',
    "moved": PREAMBLE + '''\
from tf_steps import FakeCloud, apply, plan, render_plan

def file(name):
    return {name: {"type": "local_file", "args": {
        "filename": "./out/report.txt", "content": "quarterly report\\n"}}}

state, cloud = {}, FakeCloud()
apply(plan(file("local_file.tmp"), state), file("local_file.tmp"), state, cloud)
print(render_plan(plan(file("local_file.report"), state)))
print("---")
print(render_plan(plan(file("local_file.report"), state,
                       moved=[("local_file.tmp", "local_file.report")])))
''',
}


# ---- comparing the model with real Terraform transcripts ---------------------------------
HEADLINE_RE = re.compile(r"^\s*# (\S+) (will be created|will be updated in-place|must be replaced"
                         r"|will be destroyed|has moved to \S+)$")

# (real transcript under the evidence folder, model item, which plan in its output)
COMPARISONS = [
    ("first_run/04_plan.txt", "first-plan", 0),
    ("first_run/11_plan_replace.txt", "edit-replace", 0),
    ("first_run/15_plan_after_drift.txt", "drift", 0),
    ("first_run/18_destroy.txt", "destroy", 0),
    ("count_vs_for_each/04_plan_remove_alpha.txt", "count-shift", 0),
    ("lifecycle/03_plan_cbd.txt", "lifecycle", 0),
    ("refactor/03_plan_moved.txt", "moved", 1),
]


def plan_segments(text):
    """Split output into plans: each is (sorted headline lines, 'Plan: ...' line)."""
    segments, heads = [], []
    for line in text.splitlines():
        m = HEADLINE_RE.match(line)
        if m:
            heads.append(f"# {m.group(1)} {m.group(2)}")
        elif line.startswith("Plan: "):
            plan_line = re.sub(r"\d+ to import, ", "", line)
            segments.append((tuple(sorted(heads)), plan_line))
            heads = []
    return segments


def compare_with_real(evidence_dir):
    """Rows of (transcript, item, model plan, real plan, match)."""
    rows = []
    for rel, item, index in COMPARISONS:
        real = plan_segments(Path(evidence_dir, rel).read_text())[0]
        model = plan_segments(run_item(item))[index]
        rows.append((rel, item, model, real, model == real))
    return rows


# ---- reading the saved validate transcripts of the AWS configurations ----------------------
STEP_RE = re.compile(r"^(\d+)_(init|validate)_(modules|examples|environments)_(.+)\.txt$")
EXIT_RE = re.compile(r"\[exit code (\d+)\]\s*$")


def _exit_code(text):
    """The exit code a transcript ends with; None when the transcript has no such line."""
    m = EXIT_RE.search(text)
    return int(m.group(1)) if m else None


def _headline(text):
    """The line that says what happened: 'Success! ...' or the first 'Error: ...' line."""
    for line in text.splitlines():
        if line.startswith(("Success!", "Error: ")):
            return line if len(line) <= 110 else line[:110].rsplit(" ", 1)[0] + " ..."
    return "(no Success or Error line)"


def validate_results(directory):
    """One row per AWS configuration, read from the transcripts tf_record.py saved.

    Each row: configuration, exit code of init, exit code of validate, 'validated' or
    'FAILED', and the line of the first failing transcript (or the success line).
    A configuration counts as validated only when both commands ended with exit code 0.
    """
    steps = {}
    for path in sorted(Path(directory).iterdir()):
        m = STEP_RE.match(path.name)
        if m:
            steps.setdefault(f"{m.group(3)}/{m.group(4)}", {})[m.group(2)] = (path.name, path.read_text())
    rows = []
    for config, found in steps.items():
        init, validate = found["init"], found["validate"]
        codes = (_exit_code(init[1]), _exit_code(validate[1]))
        ok = codes == (0, 0)
        first_bad = validate if codes[0] == 0 else init
        rows.append({"config": config, "init": codes[0], "validate": codes[1],
                     "result": "validated" if ok else "FAILED",
                     "shows": _headline((validate if ok else first_bad)[1]),
                     "files": (init[0], validate[0])})
    return rows


def render_validate_table(rows):
    """The rows of validate_results as a Markdown table, plus a one-line count."""
    lines = ["| Configuration | `init -backend=false` | `validate` | Result | What the saved transcript shows |",
             "|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| `{r['config']}` | exit code {r['init']} | exit code {r['validate']} "
                     f"| {r['result']} | `{r['shows']}` |")
    passed = sum(r["result"] == "validated" for r in rows)
    lines += ["", f"{passed} of {len(rows)} configurations validated; {len(rows) - passed} failed."]
    return "\n".join(lines) + "\n"


def run_item(name):
    """Run one example in a fresh namespace and return what it printed."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(compile(EXAMPLES[name], f"<{name}>", "exec"), {"__name__": "__item__"})
    return buf.getvalue()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--item", choices=[*EXAMPLES, "all"], help="run one named item")
    ap.add_argument("--list", action="store_true", help="list item names")
    ap.add_argument("--show", action="store_true", help="print the item's code instead of running it")
    ap.add_argument("--compare", metavar="DIR",
                    help="compare model plans with real transcripts recorded by tf_record.py in DIR")
    ap.add_argument("--validate-table", metavar="DIR",
                    help="tabulate the saved init/validate transcripts of the AWS configurations in DIR")
    a = ap.parse_args(argv)
    if a.validate_table:
        sys.stdout.write(render_validate_table(validate_results(a.validate_table)))
        return 0
    if a.compare:
        rows = compare_with_real(a.compare)
        for rel, item, model, real, ok in rows:
            print(f"{'MATCH' if ok else 'DIFFER'}  {item:<13} {real[1]:<42} {rel}")
            if not ok:
                print("   model:", model)
                print("   real: ", real)
        print(f"{sum(r[4] for r in rows)}/{len(rows)} plans match")
        return 0 if all(r[4] for r in rows) else 1
    if a.list or not a.item:
        print("\n".join(EXAMPLES))
        return 0
    names = list(EXAMPLES) if a.item == "all" else [a.item]
    for name in names:
        if a.item == "all":
            print(f"== {name}")
        sys.stdout.write(EXAMPLES[name] if a.show else run_item(name))
    return 0


if __name__ == "__main__":
    sys.exit(main())
