# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: -all
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.6
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Notebook 0p-terraform: Terraform from zero, as a Python model beside the real transcripts
#
# Companion to [Day 0 course: Terraform from zero](../tutorial/00_terraform_from_zero.md).
# The lesson teaches Terraform twice: with a small **Python teaching model** (`code/cloud/terraform/tf_steps.py`) and
# with the **real Terraform CLI**, whose output was recorded under `runs/terraform_from_zero_20261208/cli/`.
# This notebook imports the model, gives it values you can change, and after each result prints the matching recorded
# transcript and says whether the two agree.
#
# **What this notebook does not do.** It never runs `terraform init`, `plan` or `apply`. Those commands download
# providers from a registry, and this notebook uses no network. The only real commands it may run are
# `terraform version` and `terraform fmt`, on a temporary copy of one file, and only if the program is installed. If it
# is not installed, the notebook prints the recorded transcript instead and says so.
#
# **What you can tinker with**
# - a small **configuration**: its plan (create / update / replace / destroy), the apply, and the second plan
# - **one attribute**: an in-place update against a replacement
# - the **fake cloud** behind Terraform's back: drift
# - a **dependency edge**: the graph, the order of work (drawn), and a cycle that is rejected
# - `count` against `for_each` when one item is removed: how many resources each plan destroys
# - a **version constraint** and a list of versions
# - **variable precedence**: default, environment, `terraform.tfvars`, auto files, command line
# - two writers racing for the **state lock**, with and without a timeout
#
# **Run time:** about two seconds.

# %% [markdown]
# ## 0. Setup: the model, the transcripts, a scratch folder and a network guard
#
# The cell imports `tf_steps` (the model; importing it has no side effects) and `tf_record` (only for its `safe_env`
# function, which builds a safe environment for a Terraform command). It defines three helpers:
#
# - `show_real(rel)` prints a recorded transcript. Long transcripts are cut down to their **key lines**: the command,
#   the headline of each resource, the `Plan:` line, and errors. It tells you how many lines it left out.
# - `compare_plans(model_text, rel)` reduces both the model's plan and the real plan to the same form (sorted
#   headlines plus the `Plan:` line) with the lesson's own `plan_segments`, and prints `AGREE` or `DIFFER`.
# - `refuse` is a socket guard: it replaces Python's connect functions with one that records the attempt and raises an
#   error. The last cell prints how many attempts it saw.
#
# **Say it aloud:** "The model predicts; the transcript is what Terraform really printed; `compare_plans` checks one
# against the other."
#
# **Predict first:** the transcripts are text files. Does reading them need Terraform to be installed?

# %%
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import matplotlib.pyplot as plt

sys.dont_write_bytecode = True           # do not leave __pycache__ folders in the repository
sys.path.insert(0, ".")
from nbhelpers import CODE               # the repository's code/ folder

sys.path.insert(0, str(CODE / "cloud" / "terraform"))
import tf_record                         # only for safe_env()
import tf_steps as tf                    # the lesson's teaching model

# %matplotlib inline

ROOT = CODE.parent
CLI = ROOT / "runs" / "terraform_from_zero_20261208" / "cli"      # recorded real-CLI transcripts (read only)
SCRATCH = Path(tempfile.mkdtemp(prefix="nb00p_tf_"))

ATTEMPTS = []
_ORIGINAL = {"connect": socket.socket.connect, "connect_ex": socket.socket.connect_ex,
             "create_connection": socket.create_connection, "getaddrinfo": socket.getaddrinfo}


def refuse(*args, **kwargs):
    ATTEMPTS.append(repr(args[-1])[:60] if args else "?")
    raise OSError("network disabled by the notebook's guard")


socket.socket.connect = socket.socket.connect_ex = refuse
socket.create_connection = socket.getaddrinfo = refuse

KEY_LINE = re.compile(r"^\$ |^\s*# \S+ (will be|must be|has )|^Plan: |^No changes|^Apply complete|^Error|"
                      r"^\s+(Who|Operation):|^\"|^# (terminal|environment)|^\[exit code")


def show_real(rel, full_if_at_most=10):
    """Print a recorded real-CLI transcript: all of it if short, its key lines if long."""
    lines = (CLI / rel).read_text().splitlines()
    keep = lines if len(lines) <= full_if_at_most else [l for l in lines if KEY_LINE.search(l)]
    print(f"--- recorded real Terraform: cli/{rel} ---")
    for line in keep:
        print("  | " + line[:110])
    if len(keep) < len(lines):
        print(f"  ({len(lines) - len(keep)} other lines of this transcript are not shown)")


def compare_plans(model_text, rel, real_index=0):
    """Reduce both plans to (sorted headlines, Plan line) and say whether they agree."""
    model = tf.plan_segments(model_text)[0]
    real = tf.plan_segments((CLI / rel).read_text())[real_index]
    print("model:", model)
    print("real :", real)
    print("==> the model and real Terraform", "AGREE" if model == real else "DIFFER")
    return model == real


print("model functions :", ", ".join(n for n in ("plan", "apply", "refresh", "topo_order", "satisfies",
                                                 "resolve_variable", "StateLock") if hasattr(tf, n)))
print("transcript sets :", sorted(p.name for p in CLI.iterdir() if p.is_dir()))
print("scratch folder  :", SCRATCH, "| inside the repo:", ROOT in SCRATCH.parents)
try:
    socket.create_connection(("192.0.2.1", 443), timeout=1)      # self-test of the guard (a documentation address)
except OSError as err:
    print("guard self-test :", err, "| attempts seen:", len(ATTEMPTS))
assert len(ATTEMPTS) == 1
ATTEMPTS.clear()

# %% [markdown]
# **What to notice.** Reading a transcript needs no Terraform: it is a text file that the lesson recorded once. The
# guard's self-test was refused and counted, then the count was reset, so any later attempt would show up at the end.

# %% [markdown]
# ## 1. A configuration, its plan, the apply, and the second plan
#
# Terraform keeps **three things** apart:
#
# | Thing | What it is | In the model |
# |---|---|---|
# | **configuration** | what you *want* (your `.tf` files) | the dictionary `config` |
# | **state** | what Terraform *remembers* it made | the dictionary `state` |
# | **real world** | what actually exists | the `FakeCloud` object |
#
# `plan` compares the configuration with the state and lists the differences. `apply` carries the list out and writes
# the result into the state. A second `plan` then finds nothing to do.
#
# The configuration below is the lesson's first example: a random pet name, and a file whose content mentions that
# name. `Ref("random_pet.name", "id")` is a **reference**: "the `id` of the pet". Before the pet exists, nobody knows
# its name, so the plan prints `(known after apply)`.
#
# **Say it aloud:** "Plan is desired minus recorded. Nothing is recorded yet, so everything is to be created."
#
# **Predict first:** how many resources will the plan add? Which one must be created first, and why?

# %%
GREETING_WORD = "Hello"          # <- edit me
PET_LENGTH = 2                   # <- edit me


def make_config(word=GREETING_WORD, length=PET_LENGTH):
    return {
        "random_pet.name": {"type": "random_pet", "args": {"length": length}},
        "local_file.greeting": {"type": "local_file", "args": {
            "filename": "./out/greeting.txt",
            "content": tf.Template(word, ", ", tf.Ref("random_pet.name", "id"), "!\n"),
            "file_permission": "0644"}},
    }


IN_WORDS = {"create": "create", "update": "update in place", "replace": "replace (destroy, then create)",
            "replace_cbd": "replace (create, then destroy)", "delete": "destroy"}


def describe(changes):
    for c in changes:
        print(f"  {IN_WORDS.get(c['action'], c['action']):<32} {c['address']}")
    if not changes:
        print("  (no changes)")


config = make_config()
state, cloud = {}, tf.FakeCloud()
changes = tf.plan(config, state)
plan_text = tf.render_plan(changes)
print("MODEL PLAN\n" + plan_text)
describe(changes)
print("the file's content at plan time:", changes[1]["args"]["content"], "\n")
show_real("first_run/04_plan.txt")
_ = compare_plans(plan_text, "first_run/04_plan.txt")

# %% [markdown]
# **What to notice.** The model lists the pet first because the file *refers* to it. Terraform prints its headlines in
# alphabetical order instead, so `compare_plans` sorts both before it compares. The content is unknown at plan time,
# because one of its parts is.
# The model marks every reference to a changing resource unknown. Real Terraform tracks this per attribute:
# an input update can leave a referenced ID known and its dependent unchanged (lesson §2.2).
#
# ### Apply
#
# `apply` walks the plan in dependency order. For each `create` it asks the cloud for a new object and records the
# object's id in the state.
#
# **Predict first:** after the apply, how many objects exist in the fake cloud, and how many addresses are in the state?

# %%
log = tf.apply(changes, config, state, cloud)
for line in log:
    print("MODEL:", line)
print("state (address -> id)      :", {a: r["id"] for a, r in state.items()})
print("objects in the fake cloud  :", sorted(cloud.objects))
print("file content, now known    :", repr(cloud.read(state["local_file.greeting"]["id"])["content"]), "\n")
show_real("first_run/05_apply.txt")
real_added = int(re.search(r"Resources: (\d+) added", (CLI / "first_run/05_apply.txt").read_text()).group(1))
model_added = sum("Creation complete" in line for line in log)
print(f"model created {model_added}, real Terraform added {real_added} ==>",
      "AGREE" if model_added == real_added else "DIFFER")

# %% [markdown]
# **What to notice.** The reference is resolved now: the content holds the pet's id. The model's ids (`pet-1`) are
# invented; real Terraform's pet was called something else. The *count* and the *order* are what the model predicts.
#
# ### The second plan
#
# Nothing in the configuration changed. So desired equals recorded.
#
# **Say it aloud:** "A plan with no changes is the proof that the apply did what the configuration says."

# %%
second = tf.render_plan(tf.plan(config, state))
print("MODEL PLAN\n" + second, "\n")
show_real("first_run/10_plan_no_changes.txt")
real_text = (CLI / "first_run/10_plan_no_changes.txt").read_text()
print("==> both say 'No changes.':", "AGREE" if second.startswith("No changes.") and "\nNo changes." in real_text else "DIFFER")

# %% [markdown]
# **What to notice.** Running the same thing twice changes nothing the second time. The word for this is
# **idempotent**. If you edited `GREETING_WORD` above, the first comparison still agrees, because the real plan also
# creates two resources whatever the word is.

# %% [markdown]
# ## 2. One attribute changed: update in place, or replace?
#
# When an argument changes, the provider (the plug-in that knows the resource type) decides one of two things:
# - it can change the existing object: an **update in place**, printed with `~`;
# - it cannot, so the object must be destroyed and a new one created: a **replacement**, printed with `-/+`.
#
# The model keeps that knowledge in `tf.SCHEMA`: for each type, the set of arguments that **force a new** object. A
# type that is not listed has no such arguments, so every change to it is an update.
#
# We add one more resource, `terraform_data.slow`, whose `input` can change in place. Then we change **one** thing.
#
# **Say it aloud:** "`content` forces replacement for a `local_file`; `input` does not for `terraform_data`."
#
# **Predict first:** for each of the two edits below, which symbol will the plan print, and what will the `Plan:` line
# say? (A replacement counts as one to add **and** one to destroy.)

# %%
EDITS = {                                                        # <- edit me: one change per experiment
    "change the greeting word": {"word": "Goodbye"},
    "change terraform_data's input": {"note": "3"},
}
RECORDED = {"change the greeting word": ("first_run/11_plan_replace.txt", 0),
            "change terraform_data's input": ("lock/03_apply_with_timeout.txt", 0)}


def with_data(word="Hello", length=2, note="1"):
    cfg = make_config(word, length)
    cfg["terraform_data.slow"] = {"type": "terraform_data", "args": {"input": note}}
    return cfg


print("arguments that force a new object, by type:")
for rtype in ("local_file", "random_pet", "terraform_data"):
    print(f"  {rtype:<15} {sorted(tf.SCHEMA.get(rtype, {}).get('force_new', set())) or 'none'}")

for title, edit in EDITS.items():
    st, cl = {}, tf.FakeCloud()
    base = with_data()
    tf.apply(tf.plan(base, st), base, st, cl)                    # build the starting point
    edited_changes = tf.plan(with_data(**edit), st)
    text = tf.render_plan(edited_changes)
    print(f"\n=== {title}: {edit} ===\nMODEL PLAN\n{text}")
    describe(edited_changes)
    if title in RECORDED:
        rel, index = RECORDED[title]
        show_real(rel)
        compare_plans(text, rel, index)
    else:
        print("(no recorded transcript for this edit)")

# %% [markdown]
# **What to notice.**
# - Changing the word changes `content`, which is in the force-new set: the file **must be replaced**, and the plan
#   line counts it as one to add and one to destroy.
# - Changing `input` is **updated in place**: nothing is added and nothing is destroyed.
# - The pet is in neither plan: it did not change, so the plan does not mention it.
# - The real transcript for the update comes from the lesson's lock scenario, whose third run changes
#   `terraform_data.slow`'s input in the same way.
#
# On a real system this difference matters a great deal: replacing a database deletes its data.

# %% [markdown]
# ## 3. Drift: the real world changed behind Terraform's back
#
# **Drift** means the real world no longer matches the state. Someone deleted an object by hand, or changed it in a
# web console. Terraform does not know until it looks.
#
# `refresh` looks: it reads every recorded object from the cloud and corrects the state. After that, an ordinary
# `plan` compares the configuration with the corrected state and proposes the repair.
#
# **Say it aloud:** "Refresh makes the state true again; plan then puts the world back to what the configuration says."
#
# **Predict first:** if someone deletes the file, what will the repair plan do? What if they only change its content?

# %%
DRIFT = "delete"                 # <- edit me: "delete" or "tamper" (change the file's content by hand)

config3 = make_config("Goodbye")                                 # the recorded run had "Goodbye" at this point
state3, cloud3 = {}, tf.FakeCloud()
tf.apply(tf.plan(config3, state3), config3, state3, cloud3)
file_id = state3["local_file.greeting"]["id"]

if DRIFT == "delete":
    cloud3.delete(file_id)                                       # behind Terraform's back
else:
    cloud3.update(file_id, dict(cloud3.read(file_id), content="edited by hand\n"))
print("state still records the file    :", "local_file.greeting" in state3)
print("the cloud still has the object  :", file_id in cloud3.objects)
print("plan BEFORE looking at the world:", tf.render_plan(tf.plan(config3, state3)).splitlines()[0])

report = tf.refresh(state3, cloud3)
print("\nMODEL REFRESH\n" + "\n".join(report))
repair = tf.render_plan(tf.plan(config3, state3))
print("MODEL PLAN after the refresh\n" + repair, "\n")

show_real("first_run/14_plan_refresh_only.txt")
show_real("first_run/15_plan_after_drift.txt")
if DRIFT == "delete":
    real_refresh = (CLI / "first_run/14_plan_refresh_only.txt").read_text()
    print("refresh line found in the real transcript ==>", "AGREE" if report[0] in real_refresh else "DIFFER")
    compare_plans(repair, "first_run/15_plan_after_drift.txt")
else:
    print("(the recorded run deleted the file, so there is no transcript to compare with a hand edit)")

# %% [markdown]
# **What to notice.** Before the refresh, the model's plan saw no changes: it compared the configuration with a state
# that was no longer true. After the refresh the state admits the file is gone, and the plan recreates it. Real
# `terraform plan` refreshes first by default, which is why the real plan found the drift in one step.

# %% [markdown]
# ## 4. The dependency graph: edges, order of work, and a cycle
#
# Every reference is an **edge** in a graph: "A needs B first". Terraform sorts the graph so that each resource comes
# after everything it needs. This is a **topological order**. Destroying runs in the reverse order.
#
# The model's `dependency_edges(config)` finds the edges from the references and from `depends_on`, and
# `topo_order(nodes, edges)` sorts them with Kahn's algorithm: take every node whose needs are all done, then repeat.
#
# First the real check: the lesson's first example has one edge, and `terraform graph` printed it.
#
# **Say it aloud:** "An edge from the file to the pet means: the file needs the pet, so the pet is made first."

# %%
edges_first = tf.dependency_edges(make_config())
print("MODEL edges:", sorted(edges_first))
show_real("first_run/17_graph.txt")
real_edges = set(re.findall(r'"([^"]+)" -> "([^"]+)";', (CLI / "first_run/17_graph.txt").read_text()))
print("real edges :", sorted(real_edges))
print("==> the model and real Terraform", "AGREE" if edges_first == real_edges else "DIFFER")

# %% [markdown]
# Now a larger configuration, the lesson's network example (item `graph-order`): a VPC, two subnets, a route table and
# an endpoint. You add an extra edge with `depends_on` and watch the order change.
#
# **Predict first:** with the extra edge below, can `aws_subnet.b` still be created at the same time as `aws_subnet.a`?

# %%
EXTRA_DEPENDS_ON = {"aws_subnet.b": ["aws_subnet.a"]}            # <- edit me: address -> list of addresses it needs


def network_config(extra=None):
    vpc_id = tf.Ref("aws_vpc.main", "id")
    cfg = {
        "aws_vpc.main": {"type": "aws_vpc", "args": {"cidr_block": "10.0.0.0/16"}},
        "aws_subnet.a": {"type": "aws_subnet", "args": {"vpc_id": vpc_id, "cidr_block": "10.0.0.0/24"}},
        "aws_subnet.b": {"type": "aws_subnet", "args": {"vpc_id": vpc_id, "cidr_block": "10.0.1.0/24"}},
        "aws_route_table.private": {"type": "aws_route_table", "args": {"vpc_id": vpc_id}},
        "aws_vpc_endpoint.s3": {"type": "aws_vpc_endpoint", "args": {
            "vpc_id": vpc_id, "route_table_ids": [tf.Ref("aws_route_table.private", "id")]}},
    }
    for address, needs in (extra or {}).items():
        cfg[address]["depends_on"] = list(needs)
    return cfg


def layers(nodes, edges):
    """Depth of each node: 0 if it needs nothing, else one more than the deepest thing it needs."""
    needs = {n: {b for a, b in edges if a == n} for n in nodes}
    depth = {}
    for n in tf.topo_order(nodes, edges):                        # needs come before the node, so depth[d] exists
        depth[n] = 1 + max((depth[d] for d in needs[n]), default=-1)
    return depth


def draw_graph(cfg, title, extra_edges=()):
    edges = tf.dependency_edges(cfg)
    order = tf.topo_order(cfg, edges)
    depth = layers(list(cfg), edges)
    columns = {}
    for n in order:
        columns.setdefault(depth[n], []).append(n)
    pos = {n: (d, -(i - (len(col) - 1) / 2)) for d, col in columns.items() for i, n in enumerate(col)}
    fig, ax = plt.subplots(figsize=(10, 3.4))
    ax.set_xlim(-0.6, max(depth.values()) + 0.6)
    label = {n: f"{order.index(n) + 1}. {n}" for n in cfg}
    inches_per_unit = 10 * 0.775 / (max(depth.values()) + 1.2)   # to start each arrow at the edge of its box
    half = {n: (len(label[n]) * 0.075 / 2 + 0.1) / inches_per_unit for n in cfg}
    for a, b in sorted(edges):                                   # "a needs b": draw the arrow from b to a
        ax.annotate("", xy=(pos[a][0] - half[a], pos[a][1]), xytext=(pos[b][0] + half[b], pos[b][1]), zorder=1,
                    arrowprops=dict(arrowstyle="->", lw=1.6, shrinkA=0, shrinkB=0,
                                    color="#D55E00" if (a, b) in extra_edges else "#555555"))
    for n, (x, y) in pos.items():
        ax.text(x, y, label[n], ha="center", va="center", fontsize=9, zorder=2,
                bbox=dict(boxstyle="round,pad=0.35", fc="#DCEBF7", ec="#0072B2"))
    ax.set_ylim(min(y for _, y in pos.values()) - 0.7, max(y for _, y in pos.values()) + 0.7)
    ax.set_xticks(sorted(columns))
    ax.set_xticklabels([f"step {d + 1}" for d in sorted(columns)])
    ax.set_yticks([])
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.set_title(title + "  (arrow: made first -> made later; numbers: create order)", fontsize=10)
    plt.show()
    return edges, order, depth


plain_edges, plain_order, plain_depth = draw_graph(network_config(), "without the extra edge")
extra_pairs = {(a, b) for a, needs in EXTRA_DEPENDS_ON.items() for b in needs}
new_edges, new_order, new_depth = draw_graph(network_config(EXTRA_DEPENDS_ON), "with depends_on", extra_pairs)
print("edges added by depends_on:", sorted(new_edges - plain_edges))
print("create order without     :", plain_order)
print("create order with        :", new_order)
print("destroy order with       :", new_order[::-1])
print("steps needed             :", max(plain_depth.values()) + 1, "without,", max(new_depth.values()) + 1, "with")
moved = sorted(n for n in new_depth if new_depth[n] != plain_depth[n])
print("resources that moved to a later step:", moved or "none")

# %% [markdown]
# **What to notice.** Resources in the same column need nothing from each other, so Terraform may create them at the
# same time. The extra edge (drawn in orange) pushed one resource into a later column. `depends_on` is for a
# dependency that Terraform cannot see in any reference; an unnecessary one only makes the work slower.
#
# ### A cycle is rejected
#
# If A needs B and B needs A, no order exists. The model raises `CycleError`; real Terraform stops at `validate`.
#
# **Predict first:** which two names will the error list?

# %%
CYCLE = {"terraform_data.chicken": ["terraform_data.egg"],       # <- edit me: remove one line to break the cycle
         "terraform_data.egg": ["terraform_data.chicken"]}

cycle_config = {address: {"type": "terraform_data", "args": {}, "depends_on": needs} for address, needs in CYCLE.items()}
try:
    print("MODEL order:", tf.topo_order(cycle_config, tf.dependency_edges(cycle_config)))
    model_cycle = None
except tf.CycleError as err:
    model_cycle = str(err)
    print("MODEL CycleError:", model_cycle)
show_real("cycle/02_validate.txt")
real_names = set(re.findall(r"^\s+(terraform_data\.\w+)$", (CLI / "cycle/02_validate.txt").read_text(), re.M))
if model_cycle:
    model_names = set(model_cycle.removeprefix("Cycle: ").split(", "))
    print("==> both reject the same cycle:", "AGREE" if model_names == real_names else "DIFFER")
else:
    print("(you broke the cycle, so the model found an order; the recorded run had the cycle)")

# %% [markdown]
# **What to notice.** Both name the same two resources. The fix is always the same: find the edge that is not really
# needed and remove it.

# %% [markdown]
# ## 5. `count` against `for_each` when one item is removed
#
# Both make several copies of one resource. They differ in what **identifies** a copy:
# - with `count`, a copy is identified by its **position**: `local_file.by_count[0]`, `[1]`, `[2]`;
# - with `for_each`, a copy is identified by its **key**: `local_file.by_key["alpha"]`.
#
# Remove the first name from a list. With `count` every later item slides down one position, so position 0 now has
# different content. With `for_each` the other keys do not move.
#
# **Say it aloud:** "With count the number is the identity; with for_each the key is the identity."
#
# **Predict first:** three names, the first one removed. How many resources does each plan destroy? (Remember that a
# replacement counts as a destroy.)

# %%
NAMES = ["alpha", "beta", "gamma"]       # <- edit me
REMOVE = "alpha"                         # <- edit me: which name to take out


def by_count(names):
    return tf.expand_count("local_file", "by_count", names, lambda i, n: {
        "filename": f"./out/count-{i}.txt", "content": f"{n}\n"})


def by_key(names):
    return tf.expand_for_each("local_file", "by_key", names, lambda k: {
        "filename": f"./out/key-{k}.txt", "content": f"{k}\n"})


def destroyed(build, names, remove):
    """Apply `names`, then plan without `remove`; return (plan text, planned destructions)."""
    st, cl = {}, tf.FakeCloud()
    first = build(names)
    tf.apply(tf.plan(first, st), first, st, cl)
    changes = tf.plan(build([n for n in names if n != remove]), st)
    return tf.render_plan(changes), sum(c["action"] in ("delete", "replace", "replace_cbd") for c in changes)


count_text, count_destroyed = destroyed(by_count, NAMES, REMOVE)
key_text, key_destroyed = destroyed(by_key, NAMES, REMOVE)
print("MODEL PLAN with count\n" + count_text)
print("\nMODEL PLAN with for_each\n" + key_text)
print(f"\nplanned destructions: count = {count_destroyed}, for_each = {key_destroyed}")

both_text, _ = destroyed(lambda names: {**by_count(names), **by_key(names)}, NAMES, REMOVE)
print()
show_real("count_vs_for_each/04_plan_remove_alpha.txt")
if (NAMES, REMOVE) == (["alpha", "beta", "gamma"], "alpha"):
    compare_plans(both_text, "count_vs_for_each/04_plan_remove_alpha.txt")
else:
    print("(the recorded run removed 'alpha' from alpha/beta/gamma; your edit has no transcript to compare)")

# %% [markdown]
# **What to notice.** The recorded configuration holds both kinds at once, so its single `Plan:` line is the sum of
# the two model plans; the comparison uses a model configuration with both kinds as well. With `count`, removing one
# name would disturb every position from that name onward. With `for_each`, one resource would be destroyed.
# These are planned actions; the recorded run did not apply this change.
#
# The chart below repeats the experiment for every position you could remove.

# %%
positions = list(range(len(NAMES)))
count_bars = [destroyed(by_count, NAMES, NAMES[i])[1] for i in positions]
key_bars = [destroyed(by_key, NAMES, NAMES[i])[1] for i in positions]
fig, ax = plt.subplots(figsize=(6.5, 3.2))
width = 0.38
ax.bar([p - width / 2 for p in positions], count_bars, width, label="count", color="#D55E00")
ax.bar([p + width / 2 for p in positions], key_bars, width, label="for_each", color="#0072B2")
for p, (c, k) in enumerate(zip(count_bars, key_bars)):
    ax.text(p - width / 2, c, str(c), ha="center", va="bottom")
    ax.text(p + width / 2, k, str(k), ha="center", va="bottom")
ax.set_xticks(positions)
ax.set_xticklabels([f"remove {n!r}\n(position {i})" for i, n in enumerate(NAMES)])
ax.set_ylabel("planned destructions")
ax.set_ylim(0, max(count_bars + key_bars) + 1)
ax.set_yticks(range(max(count_bars + key_bars) + 2))
ax.set_title("Removing one item: count against for_each")
ax.legend(frameon=False)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
plt.show()
print("count   :", dict(zip(NAMES, count_bars)))
print("for_each:", dict(zip(NAMES, key_bars)))

# %% [markdown]
# **What to notice.** `for_each` is flat: one item removed, one destruction planned. `count` is worst when you remove
# the first item and matches `for_each` only when you remove the last. Use `count` for "N identical copies" and
# `for_each` for "one per named thing".

# %% [markdown]
# ## 6. A version constraint and a list of versions
#
# A version has three numbers: **major.minor.patch**. A constraint says which versions are acceptable.
#
# | Operator | Meaning |
# |---|---|
# | `>= 1.11` | this version or newer |
# | `< 2.0` | older than this |
# | `~> 1.16.0` | the **pessimistic** operator: only the right-most number you wrote may grow (so 1.16.x) |
# | `~> 1.1` | here the right-most written number is the minor one (so 1.x from 1.1 upward) |
# | `a, b` | both conditions must hold |
#
# **Say it aloud:** "Tilde-greater one-sixteen-zero allows one-sixteen-anything and nothing else."
#
# **Predict first:** which of the versions below satisfy the constraint?

# %%
CONSTRAINT = "~> 1.16.0"                                         # <- edit me, e.g. ">= 1.11, < 2.0" or "~> 1.1"
VERSIONS = ["1.15.9", "1.16.0", "1.16.7", "1.17.0", "1.17.3", "2.0.0", "1.16.1-beta"]   # <- edit me

print(f"constraint: {CONSTRAINT!r}")
for version in VERSIONS:
    numbers, pre = tf.parse_version(version)
    ok = tf.satisfies(version, CONSTRAINT)
    what = f"{numbers}" + (f" pre-release {pre}" if pre else "")
    print(f"  {version:<13} parsed as {what:<30} -> {'allowed' if ok else 'rejected'}")
allowed = [v for v in VERSIONS if tf.satisfies(v, CONSTRAINT)]
print("allowed:", allowed)

# %% [markdown]
# **What to notice.** A pre-release such as `1.16.1-beta` is rejected by a range: it matches only when you name it
# exactly. Now the real check. The lesson pinned a configuration to `~> 1.16.0` and ran `terraform init` with a newer
# Terraform; Terraform refused. We ask the model the same question about the version written in the transcript.

# %%
show_real("version_pin/01_init.txt", full_if_at_most=20)
pin_text = (CLI / "version_pin/01_init.txt").read_text()
pinned = re.search(r'required_version = "([^"]+)"', pin_text).group(1)
running = re.search(r"Terraform version ([0-9.]+)\.", pin_text).group(1)
model_ok = tf.satisfies(running, pinned)
real_ok = "Unsupported Terraform Core version" not in pin_text
print(f"\nmodel: satisfies({running!r}, {pinned!r}) = {model_ok}; real Terraform accepted it: {real_ok}")
print("==> the model and real Terraform", "AGREE" if model_ok == real_ok else "DIFFER")

# %% [markdown]
# ## 7. Variable precedence: who wins when a variable is set in several places?
#
# A variable can get its value from many places. Terraform uses the **last** one in this list that sets it:
#
# 1. the `default` in the variable block
# 2. an environment variable `TF_VAR_<name>`
# 3. the file `terraform.tfvars`
# 4. the file `terraform.tfvars.json`
# 5. files named `*.auto.tfvars`, in alphabetical order of file name
# 6. `-var` and `-var-file` on the command line, in the order written
#
# The model's `resolve_variable` walks that list and returns the value **and where it came from**. The lesson recorded
# eight real runs of `terraform console`, each with one more source taken away. We do the same and compare all eight.
#
# **Say it aloud:** "The command line beats the files, the files beat the environment, the environment beats the default."
#
# **Predict first:** with every source set, who wins? Then, between `a.auto.tfvars` and `b.auto.tfvars`?

# %%
SOURCES = dict(                                                  # <- edit me: set any source to None to remove it
    default="from-default",
    env={"TF_VAR_color": "from-env"},
    tfvars={"color": "from-terraform.tfvars"},
    tfvars_json={"color": "from-terraform.tfvars.json"},
    auto_files={"b.auto.tfvars": {"color": "from-b.auto.tfvars"},
                "a.auto.tfvars": {"color": "from-a.auto.tfvars"}},
    cli=[("-var", {"color": "from-cli"})],
)
value, source = tf.resolve_variable("color", **SOURCES)
print(f"your sources -> value {value!r}, taken from: {source}\n")

# The lesson's ladder: the same eight situations as the recorded runs, one source removed each time.
ladder = dict(default="from-default", env={"TF_VAR_color": "from-env"}, tfvars={"color": "from-terraform.tfvars"},
              tfvars_json={"color": "from-terraform.tfvars.json"},
              auto_files={"b.auto.tfvars": {"color": "from-b.auto.tfvars"},
                          "a.auto.tfvars": {"color": "from-a.auto.tfvars"}},
              cli=[("-var", {"color": "from-cli"})])
situations = [("everything set", dict(ladder))]
ladder["cli"] = [("-var", {"color": "first"}), ("-var", {"color": "second"})]
situations.append(("two -var flags", dict(ladder)))
ladder["cli"] = None
situations.append(("no command line", dict(ladder)))
ladder["auto_files"] = {"a.auto.tfvars": {"color": "from-a.auto.tfvars"}}
situations.append(("b.auto.tfvars deleted", dict(ladder)))
for removed, label in [("auto_files", "no auto files"), ("tfvars_json", "no terraform.tfvars.json"),
                       ("tfvars", "no terraform.tfvars"), ("env", "no environment variable")]:
    ladder[removed] = None
    situations.append((label, dict(ladder)))

transcripts = sorted((CLI / "precedence").glob("0[2-9]_console_*.txt"))
print(f"{'situation':<26}{'model value':<30}{'model source':<24}{'real terraform console':<30}agree")
all_agree = True
for (label, sources), path in zip(situations, transcripts):
    model_value, model_source = tf.resolve_variable("color", **sources)
    real_value = next(l for l in path.read_text().splitlines() if l.startswith('"')).strip('"')
    all_agree &= model_value == real_value
    print(f"{label:<26}{model_value:<30}{model_source:<24}{real_value:<30}{model_value == real_value}")
print(f"==> the model and real Terraform {'AGREE' if all_agree else 'DIFFER'} on {len(transcripts)} recorded runs")
print()
show_real("precedence/03_console_2_cli_twice.txt")

# %% [markdown]
# **What to notice.** With two `-var` flags the **later** one wins. Between the two auto files, `b` wins because it is
# read after `a`. The environment variable is weak: any file beats it. That surprises people who expect "the
# environment overrides the file", as in many other tools.

# %% [markdown]
# ## 8. Two writers race for the state lock
#
# The state is one file. If two people apply at the same moment, both read the old state, and the slower one
# overwrites what the faster one wrote. Terraform prevents this with a **lock**: before it writes, it creates a small
# lock file; a second writer finds that file and stops.
#
# The model's `StateLock` creates the lock file with `os.link`, which either succeeds or fails as one step, so two
# writers can never both succeed. A writer can give up at once (`timeout=0`) or keep trying for a while (the real
# flag is `-lock-timeout`).
#
# Below, writer A takes the lock and holds it for `A_HOLDS_FOR` seconds. Writer B starts as soon as A has it.
#
# **Say it aloud:** "The lock makes two applies take turns; it does not merge them."
#
# **Predict first:** with a timeout of zero, what happens to B? With a timeout longer than A's hold?

# %%
A_HOLDS_FOR = 0.3                # <- edit me: seconds that writer A keeps the lock
B_TIMEOUTS = [0.0, 5.0]          # <- edit me: one race per timeout that writer B is willing to wait


def race(b_timeout, a_holds_for=A_HOLDS_FOR):
    folder = tempfile.mkdtemp(prefix="lock_", dir=SCRATCH)
    events, a_has_lock = [], threading.Event()

    def writer_a():
        lock = tf.StateLock(folder)
        lock.acquire("alice@laptop", "OperationTypeApply")
        events.append("A: lock acquired, applying...")
        a_has_lock.set()
        time.sleep(a_holds_for)
        events.append("A: apply complete, releasing the lock")
        lock.release()

    def writer_b():
        a_has_lock.wait()
        lock = tf.StateLock(folder)
        try:
            lock.acquire("bob@ci", "OperationTypeApply", timeout=b_timeout)
            events.append("B: lock acquired after A finished")
            lock.release()
        except tf.LockError as err:
            events.append("B: " + str(err))

    threads = [threading.Thread(target=writer_a), threading.Thread(target=writer_b)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return events, sorted(p.name for p in Path(folder).iterdir())


outcomes = {}
for b_timeout in B_TIMEOUTS:
    events, leftover = race(b_timeout)
    outcomes[b_timeout] = any("Error acquiring the state lock" in e for e in events)
    print(f"=== MODEL: B waits at most {b_timeout} s ===")
    for event in events:
        print("  " + event.replace("\n", "\n     "))
    print("  lock files left in the folder:", leftover)
print()
show_real("lock/02_race.txt")
show_real("lock/03_apply_with_timeout.txt")
race_text = (CLI / "lock/02_race.txt").read_text()
real_refused = "Error acquiring the state lock" in race_text
real_waited_ok = "Apply complete!" in (CLI / "lock/03_apply_with_timeout.txt").read_text()
if 0.0 in outcomes:
    print("no timeout: model refused B =", outcomes[0.0], "| real Terraform refused B =", real_refused,
          "==>", "AGREE" if outcomes[0.0] == real_refused else "DIFFER")
patient = [t for t in outcomes if t > A_HOLDS_FOR]
if patient:
    print("with a timeout: model let B in =", not outcomes[patient[0]], "| real Terraform let it in =", real_waited_ok,
          "==>", "AGREE" if (not outcomes[patient[0]]) == real_waited_ok else "DIFFER")

# %% [markdown]
# **What to notice.** Without a timeout B fails at once, and the error names **who** holds the lock and for **which
# operation**: the same two facts the real error prints. With a timeout B waits, then runs after A. Nothing was lost in
# either case. No lock file is left behind, because each writer released what it took.

# %% [markdown]
# ## 9. The real program, for two harmless commands only
#
# Two Terraform commands need no provider, no registry and no cloud:
# - `terraform version` prints the version;
# - `terraform fmt` rewrites a file into the standard layout (`-check -diff` only reports what it would change).
#
# If `terraform` is installed, the cell runs both in the scratch folder, on a **copy** of the lesson's first example
# with one line deliberately mis-spaced. The environment comes from the lesson's `tf_record.safe_env`: dummy AWS
# values, an empty CLI configuration file, and `CHECKPOINT_DISABLE=1`, which switches off the version check that
# `terraform version` would otherwise send to HashiCorp. If the Linux tool `unshare` can make an empty network
# namespace here, the commands also run inside one, where no network exists at all.
#
# If `terraform` is not installed, the cell prints the recorded transcripts instead.
#
# **Say it aloud:** "`fmt -check` changes nothing; its exit code tells me whether the file was already tidy."
#
# **Predict first:** what exit code does `fmt -check` give for a file that needs reformatting: zero or not zero?

# %%
USE_REAL_BINARY = True           # <- edit me: False shows the recorded path even if terraform is installed

terraform = shutil.which("terraform") if USE_REAL_BINARY else None
recorded_version = re.search(r"Terraform v([0-9.]+)", (CLI / "terraform_version.txt").read_text()).group(1)
recorded_fmt = (CLI / "fmt_demo/01_fmt_check_fails.txt").read_text()
recorded_exit = int(re.search(r"\[exit code (\d+)\]", recorded_fmt).group(1))

if terraform:
    workdir = SCRATCH / "fmt_demo"
    workdir.mkdir()
    env = tf_record.safe_env(workdir)
    isolate = ["unshare", "-rn"] if shutil.which("unshare") and subprocess.run(
        ["unshare", "-rn", "true"], capture_output=True).returncode == 0 else []
    print("PATH THAT RAN: the real terraform program,",
          "inside an empty network namespace (unshare -rn)" if isolate else "with CHECKPOINT_DISABLE=1 (unshare unavailable)")
    done = subprocess.run(isolate + [terraform, "version", "-json"], capture_output=True, text=True, env=env,
                          cwd=workdir, timeout=30)
    installed = json.loads(done.stdout)["terraform_version"]
    print(f"$ terraform version -json   -> terraform_version = {installed} [exit code {done.returncode}]")
    print(f"recorded transcript's version: {recorded_version} | same as installed: {installed == recorded_version}")
    print(f"model: does the installed version satisfy {CONSTRAINT!r}? {tf.satisfies(installed, CONSTRAINT)}")

    source = (CODE / "cloud/terraform/examples/01_first_run/main.tf").read_text()
    assert "  length = 2\n" in source
    (workdir / "main.tf").write_text(source.replace("  length = 2\n", "  length=2\n"))   # mis-space one line
    check = subprocess.run(isolate + [terraform, "fmt", "-check", "-diff", "-no-color"], capture_output=True,
                           text=True, env=env, cwd=workdir, timeout=30)
    print("\n$ terraform fmt -check -diff -no-color")
    print("\n".join("  | " + line for line in check.stdout.splitlines()))
    print(f"  [exit code {check.returncode}]")
    fix = subprocess.run(isolate + [terraform, "fmt"], capture_output=True, text=True, env=env, cwd=workdir, timeout=30)
    again = subprocess.run(isolate + [terraform, "fmt", "-check"], capture_output=True, text=True, env=env,
                           cwd=workdir, timeout=30)
    print(f"$ terraform fmt        -> rewrote: {fix.stdout.split()} [exit code {fix.returncode}]")
    print(f"$ terraform fmt -check -> [exit code {again.returncode}]")
    print("the copy now equals the lesson's file:", (workdir / "main.tf").read_text() == source)
    print("no .terraform folder or state was created:", sorted(p.name for p in workdir.iterdir()))
    print(f"\nrecorded exit code for the failing check: {recorded_exit} | here: {check.returncode} ==>",
          "AGREE" if check.returncode == recorded_exit else "DIFFER")
else:
    print("PATH THAT RAN: recorded transcripts (terraform is not installed here, or USE_REAL_BINARY is False)")
    show_real("terraform_version.txt")
    for name in ("01_fmt_check_fails.txt", "02_fmt_fix.txt", "03_fmt_check_passes.txt"):
        show_real("fmt_demo/" + name, full_if_at_most=20)

# %% [markdown]
# **What to notice.** A failing `fmt -check` exits with a code that is not zero, and prints the one line it would
# change: the spaces around `=`. That non-zero code is what lets a CI job reject badly formatted files. After
# `terraform fmt` the copy is byte-for-byte the lesson's file again. The folder holds no `.terraform` directory and
# no state, because neither command initialises anything.

# %% [markdown]
# ## 10. Try it
#
# Each exercise says what to change. Write your prediction in one sentence first, then run the answer cell below it.
#
# 1. **Replace upstream.** Change the pet's `length` from 2 to 3. The pet must be replaced. What happens to the file
#    that refers to the pet's name?
# 2. **Destroy.** Give `plan` an empty configuration. In what order are the two resources destroyed, and why?
# 3. **Pessimistic operator.** Which of `1.2.0`, `1.10.0`, `2.0.0` satisfy `~> 1.1`? And `~> 1.1.0`?
# 4. **Precedence.** Only a default, an environment variable and `terraform.tfvars` are set. Who wins? Then add
#    `-var-file` after a `-var`.
# 5. **Lock.** B's timeout is shorter than the time A holds the lock. What happens?

# %% [markdown]
# **Answer 1.** The pet's new id is unknown until apply, so the file's `content` becomes unknown too. Unknown is not
# equal to the recorded content, and `content` forces replacement: the file is replaced as well. A change upstream
# travels down every reference.

# %%
st, cl = {}, tf.FakeCloud()
tf.apply(tf.plan(make_config("Hello", 2), st), make_config("Hello", 2), st, cl)
upstream = tf.plan(make_config("Hello", 3), st)
print(tf.render_plan(upstream))
print("file content at plan time:", next(c for c in upstream if c["address"] == "local_file.greeting")["args"]["content"])

# %% [markdown]
# **Answer 2.** Destroy runs in the reverse of the create order: the file first, because it depends on the pet. The
# real transcript shows the same order.

# %%
print("recorded dependencies:", {a: r["deps"] for a, r in st.items()})
print("destroy order        :", tf.destroy_order(st))
teardown = tf.plan({}, st)
teardown_text = tf.render_plan(teardown)
print(teardown_text)
destroy_log = tf.apply(teardown, {}, st, cl)
print("\n".join(destroy_log))
print("left in state:", st, "| left in the cloud:", cl.objects)
compare_plans(teardown_text, "first_run/18_destroy.txt")
real_order = re.findall(r"^(\S+): Destroying\.\.\.", (CLI / "first_run/18_destroy.txt").read_text(), re.M)
model_order = [line.split(":")[0] for line in destroy_log if "Destroying..." in line]
print("real destroy order:", real_order, "| model:", model_order, "==>", "AGREE" if real_order == model_order else "DIFFER")

# %% [markdown]
# **Answer 3.** In `~> 1.1` the right-most written number is the minor one, so any 1.x from 1.1 upward passes. In
# `~> 1.1.0` it is the patch number, so only 1.1.x passes.

# %%
for constraint in ("~> 1.1", "~> 1.1.0"):
    print(f"{constraint:<10}", {v: tf.satisfies(v, constraint) for v in ("1.1.4", "1.2.0", "1.10.0", "2.0.0")})

# %% [markdown]
# **Answer 4.** The file beats the environment variable. On the command line the last flag wins, whatever its kind.

# %%
few = dict(default="from-default", env={"TF_VAR_color": "from-env"}, tfvars={"color": "from-terraform.tfvars"})
print(tf.resolve_variable("color", **few))
print(tf.resolve_variable("color", **few, cli=[("-var", {"color": "from-var"}),
                                               ("-var-file=prod.tfvars", {"color": "from-prod-file"})]))

# %% [markdown]
# **Answer 5.** B keeps trying until its own timeout ends, then fails with the same error as with no timeout. A
# timeout shorter than the other writer's work only delays the failure.

# %%
events, leftover = race(b_timeout=0.1, a_holds_for=0.4)
for event in events:
    print(event.replace("\n", "\n   "))
print("lock files left:", leftover)

# %% [markdown]
# ## 11. Proof: no network connection, no Terraform state, nothing left behind
#
# The last cell prints the guard's count for this Python process (it must be zero), restores the socket functions,
# lists what the notebook wrote (all of it inside the scratch folder), deletes that folder, and checks that it is gone.
# It also checks that no Terraform working files (`.terraform`, `terraform.tfstate`, `.terraform.lock.hcl`) were ever
# created in the scratch folder: that is the trace `init`, `plan` or `apply` would have left.

# %%
print("network attempts by this notebook's Python process:", len(ATTEMPTS), ATTEMPTS)
assert not ATTEMPTS
socket.socket.connect, socket.socket.connect_ex = _ORIGINAL["connect"], _ORIGINAL["connect_ex"]
socket.create_connection, socket.getaddrinfo = _ORIGINAL["create_connection"], _ORIGINAL["getaddrinfo"]

written = sorted(str(p.relative_to(SCRATCH)) for p in SCRATCH.rglob("*"))
print("everything the notebook wrote, relative to the scratch folder:", written)
traces = [p for p in written if Path(p).name in (".terraform", "terraform.tfstate", ".terraform.lock.hcl")]
print("Terraform init/plan/apply traces:", traces or "none")
assert not traces
shutil.rmtree(SCRATCH)
print("scratch folder still exists:", SCRATCH.exists())
assert not SCRATCH.exists()
