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
# # Notebook 0p-aws: AWS from zero, with every answer computed on your own machine
#
# Companion to [Day 0 course: AWS from zero](../tutorial/00_aws_from_zero.md).
# The functions come from the lesson's own item scripts in `code/cloud/aws/items/` and from `code/cloud/aws/aws_steps.py`.
# This notebook only feeds them values that you can change.
#
# **This notebook never contacts AWS.** It has no account, no real key and no network use:
# - the second cell installs a **socket guard** that counts and refuses every attempt to open a network connection;
# - the third cell runs the lesson's **safety preamble** (dummy keys, empty configuration files, no instance metadata)
#   *before* `boto3` is imported;
# - every AWS call runs inside `moto`'s `mock_aws`, a fake AWS that lives in this Python process;
# - the last cell prints the guard's count and deletes the scratch folder.
#
# **What you can tinker with**
# - an **ARN** string, split into its fields
# - an IAM **policy document** and a **request** (principal, action, resource, context): the decision, and the
#   statement that decided it; an explicit `Deny` against an `Allow`
# - a **CIDR block** and a subnet size, drawn as a bar of address ranges
# - an **S3 bucket** in the mock: the keys you write and the page size of the listing
# - the **event** given to a Lambda handler that runs as a plain Python function
# - a **usage file** priced with the lesson's dated example prices, drawn as a stacked bar
#
# **Run time:** a few seconds. Most of it is importing `boto3` and `moto`.

# %% [markdown]
# ## 0. Setup: imports, a scratch folder, and a loader for the lesson's item scripts
#
# Each lesson item is a standalone script. When you run it, it defines its functions and then prints its own examples.
# We want the functions and not the prints. So `load_item(name)` executes the item's file with its printing switched
# off and returns the names it defined. Nothing is copied: the code still comes from `code/cloud/aws/items/`.
#
# The cell also creates one temporary folder, `SCRATCH`. Every file this notebook writes goes there.
#
# **Say it aloud:** "`exec(compile(source, name, 'exec'), namespace)` runs the text of a file as Python and stores every
# name it defines in the dictionary `namespace`."
#
# **Predict first:** will `SCRATCH` be inside the repository? (Python asks the operating system for a temporary
# directory.)

# %%
import contextlib
import importlib.util
import io
import ipaddress
import json
import os
import shutil
import socket
import sys
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt

sys.dont_write_bytecode = True          # do not leave __pycache__ folders in the repository
sys.path.insert(0, ".")
from nbhelpers import CODE              # the repository's code/ folder

# %matplotlib inline

ROOT = CODE.parent
AWS_DIR = CODE / "cloud" / "aws"
SCRATCH = Path(tempfile.mkdtemp(prefix="nb00p_aws_"))

spec = importlib.util.spec_from_file_location("aws_steps", AWS_DIR / "aws_steps.py")
steps = importlib.util.module_from_spec(spec)
spec.loader.exec_module(steps)          # the lesson's runner: importing it has no side effects


def load_item(name):
    """Execute one pure-Python lesson item with its prints discarded; return the names it defined."""
    namespace = {"__name__": "item"}
    with contextlib.redirect_stdout(io.StringIO()):
        exec(compile(steps.item_path(name).read_text(), name, "exec"), namespace)
    return namespace


COLOURS = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00", "#999999", "#F0E442"]
print("scratch folder :", SCRATCH)
print("inside the repo:", ROOT in SCRATCH.parents)
print("lesson items   :", len(steps.ITEMS), "scripts, for example", steps.item_path("arn-parser").relative_to(ROOT))

# %% [markdown]
# **What to notice.** The scratch folder is outside the repository, so nothing lands in `work/`, `runs/` or
# `tutorial/`. `steps.ITEMS` is the lesson's own list of items; the count printed above is its length.

# %% [markdown]
# ## 1. The socket guard: count and refuse every network connection
#
# A program reaches another computer by opening a **socket** and calling `connect`. Before it can connect to a name
# such as `s3.amazonaws.com`, it asks for the name's address with `getaddrinfo`. If we replace those functions with one
# that writes down the attempt and raises an error, then no code in this notebook can reach the network, and we can
# count how often anything tried.
#
# This is the same guard the lesson's tests use (`GUARD` in `code/cloud/aws/test_aws_steps.py`). The test runs it in a
# separate process; here we install the same four replacements in the notebook's own process and keep the originals so
# that the last cell can put them back.
#
# The cell then **tests the guard itself**: it tries to connect to `192.0.2.1`, an address reserved for documentation
# that belongs to no machine. The guard must refuse it and the count must go up by one. After that test the count is
# reset to zero.
#
# **Say it aloud:** "I replace `socket.socket.connect` with a function that records the call and raises `OSError`."
#
# **Predict first:** after the self-test, how many attempts are on the list? And after the reset?

# %%
ATTEMPTS = []                            # every refused attempt is appended here
_ORIGINAL = {"connect": socket.socket.connect, "connect_ex": socket.socket.connect_ex,
             "create_connection": socket.create_connection, "getaddrinfo": socket.getaddrinfo}


def refuse(*args, **kwargs):
    ATTEMPTS.append(repr(args[-1])[:60] if args else "?")
    raise OSError("network disabled by the notebook's guard")


socket.socket.connect = refuse
socket.socket.connect_ex = refuse
socket.create_connection = refuse
socket.getaddrinfo = refuse

# Self-test: the guard must catch a real attempt.
try:
    socket.create_connection(("192.0.2.1", 443), timeout=1)
    print("REACHED the network: the guard is broken")
except OSError as err:
    print("self-test blocked:", err)
print("attempts recorded by the self-test:", len(ATTEMPTS))
assert len(ATTEMPTS) == 1, "the guard did not see the self-test"
ATTEMPTS.clear()
print("attempts after the reset          :", len(ATTEMPTS))

# %% [markdown]
# **What to notice.** The self-test was refused *before* any packet left the machine, and the guard counted it. From
# here on, any line in `ATTEMPTS` would mean some code tried to use the network. The last cell prints the list.

# %% [markdown]
# ## 2. The safety preamble, run before `boto3` is imported
#
# `boto3` is the AWS library for Python. When it starts, it looks for credentials in a fixed order: environment
# variables first, then the files `~/.aws/credentials` and `~/.aws/config`, then (on an AWS machine) a metadata
# service. The lesson's **safety preamble** (section 4.3) closes every one of those doors:
#
# | Line | What it prevents |
# |---|---|
# | `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY` = `testing` | the search stops at the environment, with keys AWS would reject |
# | `AWS_DEFAULT_REGION` | no Region is read from a file |
# | `AWS_CONFIG_FILE`, `AWS_SHARED_CREDENTIALS_FILE` = an empty file | `~/.aws` is never opened |
# | `AWS_EC2_METADATA_DISABLED=true` | no call to the metadata address |
# | `AWS_PROFILE` removed | no named profile is selected |
#
# We do not retype the preamble. The cell cuts it out of the lesson's item `s10_s3_walkthrough.py`, between its two
# marker comments, and executes that text. While it runs, Python's temporary directory is pointed at `SCRATCH`, so the
# empty file it creates lives in our scratch folder. One extra line then sets `AWS_SESSION_TOKEN` to a dummy value as
# well, so that a real token in your shell cannot be picked up either.
#
# **Say it aloud:** "Dummy keys in the environment, empty files for config and credentials, metadata off, no profile:
# then, and only then, `import boto3`."
#
# **Predict first:** what access key will `boto3` report, and where will it say the key came from?

# %%
item_source = steps.item_path("s3-walkthrough").read_text()
start = item_source.index("# --- Safety preamble")
end = item_source.index("# --- end of preamble ---")
PREAMBLE = item_source[start:end]
assert "import boto3" not in PREAMBLE and "boto3" not in sys.modules, "the preamble must run before boto3 is imported"
print(PREAMBLE)

_old_tempdir, tempfile.tempdir = tempfile.tempdir, str(SCRATCH)
preamble_names = {}
exec(PREAMBLE, preamble_names)           # the lesson's own lines
tempfile.tempdir = _old_tempdir
EMPTY = Path(preamble_names["EMPTY"])
os.environ["AWS_SESSION_TOKEN"] = "testing"   # this notebook's addition: a dummy token as well

import boto3                             # noqa: E402  (deliberately after the preamble)
from moto import mock_aws                # noqa: E402

for key in ["AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN", "AWS_DEFAULT_REGION",
            "AWS_EC2_METADATA_DISABLED", "AWS_CONFIG_FILE", "AWS_SHARED_CREDENTIALS_FILE", "AWS_PROFILE"]:
    print(f"{key:<28} = {os.environ.get(key, '(not set)')}")
print("empty file is in SCRATCH :", EMPTY.parent == SCRATCH, "| size in bytes:", EMPTY.stat().st_size)
session = boto3.Session()
creds = session.get_credentials()
print("boto3 will sign with key :", creds.access_key, "| found by method:", creds.method)
print("profiles boto3 can see   :", session.available_profiles)
assert creds.access_key == "testing" and creds.method == "env"

# %% [markdown]
# **What to notice.** `boto3` found the key `testing` by the method `env`, which means "from environment variables".
# It lists no profiles, because the configuration file it was given is empty. The real `~/.aws` folder was never
# opened. A key called `testing` is not a key AWS would accept, so even a call that escaped the mock could not act on
# an account; the socket guard would refuse it first.

# %% [markdown]
# ## 3. An ARN, split into its fields
#
# An **ARN** (Amazon Resource Name) is the full name of one thing in AWS. It has six fields separated by colons:
#
# `arn : partition : service : region : account-id : resource`
#
# The lesson's `parse_arn` (item `arn-parser`, section 2.3) splits at the first five colons only, because the resource
# part may itself contain colons. Then it splits the resource part into a type and an id at the first `/` or `:`.
#
# **Say it aloud:** "`arn.split(':', 5)` splits at most five times, which gives at most six pieces."
#
# **Predict first:** for the ARN below, which fields are empty, and what is the resource type?

# %%
parse_arn = load_item("arn-parser")["parse_arn"]

ARN = "arn:aws:lambda:us-east-1:123456789012:function:my-function:PROD"   # <- edit me

print("pieces after split(':', 5):", ARN.split(":", 5))
fields = parse_arn(ARN)
for name, value in fields.items():
    print(f"  {name:<14} {value if value not in ('', None) else '(empty)'}")

# %% [markdown]
# **What to notice.** The last piece kept its own colons: the split stopped after five. Now compare three ARNs whose
# shapes differ. S3 names are global, so an S3 ARN has an empty Region *and* an empty account; IAM is a global service,
# so its Region is empty but its account is not.

# %%
MORE_ARNS = [                                                   # <- edit me: add your own
    "arn:aws:s3:::amzn-s3-demo-bucket/photos/cat.png",
    "arn:aws:iam::123456789012:user/johndoe",
    "arn:aws:sns:us-east-1:123456789012:example-sns-topic-name",
    "aws:s3:::missing-prefix",
]
for arn in MORE_ARNS:
    try:
        f = parse_arn(arn)
        print(f"{arn}\n   service={f['service']:<7} region={f['region'] or '(empty)':<10} "
              f"account={f['account'] or '(empty)':<13} type={f['resource_type']} id={f['resource_id']}")
    except ValueError as err:
        print(f"{arn}\n   ValueError: {err}")

# %% [markdown]
# **What to notice.** The last string does not start with `arn`, so the parser raises `ValueError` instead of guessing.
# A name that fails loudly is safer than a name that is silently read wrong.

# %% [markdown]
# ## 4. An IAM policy and one request: who decided?
#
# A **policy document** is JSON with a list of **statements**. Each statement has an `Effect` (`Allow` or `Deny`), one
# or more `Action` patterns, one or more `Resource` patterns, and an optional `Condition`.
#
# A **request** is four things: *who* asks (the principal), *what* they want to do (the action), *to what* (the
# resource ARN), and facts about the request (the context, for example whether it used TLS).
#
# The lesson's teaching model (item `policy-evaluator`, section 3.4) decides in three steps:
# 1. collect every statement that **applies** (action matches, resource matches, condition holds);
# 2. if any of them is a `Deny`, the answer is `EXPLICIT DENY`;
# 3. otherwise, if any is an `Allow`, the answer is `ALLOW`; otherwise `IMPLICIT DENY` (nothing matched).
#
# It is a model of identity-based policies in one account only, as its first comment says. It leaves out SCPs,
# permissions boundaries and resource-based policies.
#
# The model's `evaluate` returns only the decision. To see **which statement decided**, the helper `explain` below
# calls the lesson's own `statement_applies`, `wildcard_match` and `condition_holds` on each statement and prints the
# three tests one by one.
#
# **Say it aloud:** "A statement applies when the action matches AND the resource matches AND the condition holds."
#
# **Predict first:** `ada` asks for `s3:GetObject` on `runs/a.json` over TLS. Which statement decides?

# %%
iam = load_item("policy-evaluator")
evaluate, statement_applies = iam["evaluate"], iam["statement_applies"]
wildcard_match, condition_holds, as_list = iam["wildcard_match"], iam["condition_holds"], iam["as_list"]

BUCKET_ARN = "arn:aws:s3:::lesson-data-123456789012"
POLICIES = {                                                     # <- edit me: the policy documents
    "reader": {"Version": "2012-10-17", "Statement": [
        {"Sid": "ReadWriteRuns", "Effect": "Allow", "Action": ["s3:GetObject", "s3:PutObject"],
         "Resource": BUCKET_ARN + "/runs/*"},
        {"Sid": "ListTheBucket", "Effect": "Allow", "Action": "s3:ListBucket", "Resource": BUCKET_ARN}]},
    "guard": {"Version": "2012-10-17", "Statement": [
        {"Sid": "DenyWithoutTLS", "Effect": "Deny", "Action": "s3:*",
         "Resource": [BUCKET_ARN, BUCKET_ARN + "/*"],
         "Condition": {"Bool": {"aws:SecureTransport": "false"}}}]},
}
ATTACHED = {"ada": ["reader", "guard"], "bob": ["guard"]}        # <- edit me: principal -> attached policies


def explain(request, policies=POLICIES, attached=ATTACHED):
    """Print every statement's three tests, the decision, and the statement that decided it."""
    names = attached[request["principal"]]
    action, resource, context = request["action"], request["resource"], request.get("context", {})
    print(f"request: {request['principal']} wants {action} on {resource.split(':::')[-1]}  context={context}")
    matching = []
    for name in names:
        for st in as_list(policies[name]["Statement"]):
            a = any(wildcard_match(p, action, ignore_case=True) for p in as_list(st["Action"]))
            r = any(wildcard_match(p, resource) for p in as_list(st["Resource"]))
            c = condition_holds(st.get("Condition", {}), context)
            applies = statement_applies(st, action, resource, context)
            assert applies == (a and r and c)
            label = f"{name}/{st.get('Sid', '?')}"
            print(f"  {label:<24} {st['Effect']:<5} action={a!s:<5} resource={r!s:<5} condition={c!s:<5}"
                  f" -> {'APPLIES' if applies else 'does not apply'}")
            if applies:
                matching.append((label, st["Effect"]))
    decision = evaluate([policies[n] for n in names], action, resource, context)
    wanted = {"EXPLICIT DENY": "Deny", "ALLOW": "Allow"}.get(decision)
    decider = next((label for label, effect in matching if effect == wanted), None)
    print(f"  decision: {decision}   decided by: {decider or 'no statement (the default is deny)'}\n")
    return decision, decider


REQUEST = {"principal": "ada",                                   # <- edit me
           "action": "s3:GetObject",
           "resource": BUCKET_ARN + "/runs/a.json",
           "context": {"aws:SecureTransport": "true"}}
_ = explain(REQUEST)

# %% [markdown]
# **What to notice.** Three statements were tested. The `Deny` did not apply, because its condition asks for
# `aws:SecureTransport` to be `false` and the request said `true`. One `Allow` applied, so it decided.
#
# ### An explicit deny beats an allow
#
# Now send the *same* request without TLS. The `Allow` still applies. The `Deny` now applies too.
#
# **Say it aloud:** "Any matching Deny wins. The order of the policies does not matter."
#
# **Predict first:** the decision, and the name of the deciding statement.

# %%
no_tls = dict(REQUEST, context={"aws:SecureTransport": "false"})
decision_1, decider_1 = explain(no_tls)
decision_2, decider_2 = explain(no_tls, attached={"ada": ["guard", "reader"]})   # policies in the other order
print("same decision in both orders:", decision_1 == decision_2, "| same deciding statement:", decider_1 == decider_2)

# %% [markdown]
# **What to notice.** Both an `Allow` and a `Deny` applied, and the `Deny` won. Swapping the order of the attached
# policies changed nothing. That is why a guard-rail is written as a `Deny`: no later `Allow` can undo it.
#
# ### Nothing matched: the default is deny
#
# Three more requests. Each one fails a different test.

# %%
OTHER_REQUESTS = [                                               # <- edit me
    {"principal": "ada", "action": "s3:DeleteObject", "resource": BUCKET_ARN + "/runs/a.json",
     "context": {"aws:SecureTransport": "true"}},                # no statement names this action
    {"principal": "ada", "action": "s3:GetObject", "resource": BUCKET_ARN + "/RUNS/a.json",
     "context": {"aws:SecureTransport": "true"}},                # ARNs keep their case
    {"principal": "bob", "action": "s3:GetObject", "resource": BUCKET_ARN + "/runs/a.json",
     "context": {"aws:SecureTransport": "true"}},                # bob has no Allow at all
]
for request in OTHER_REQUESTS:
    explain(request)

# %% [markdown]
# **What to notice.** In all three the decision is `IMPLICIT DENY` and no statement decided: a request needs a
# matching `Allow`, and silence means no. Read the columns to see *which* test failed each time: the action in the
# first, the resource in the second (`RUNS` is not `runs`), and for `bob` there is no `Allow` to test.

# %% [markdown]
# ## 5. A CIDR block, split into subnets
#
# An IPv4 address is 32 bits. A **CIDR block** such as `10.0.0.0/16` means "the first 16 bits are fixed; the other
# 16 are free". So a `/n` block holds `2 ** (32 - n)` addresses. Splitting a block into subnets fixes more bits: each
# extra fixed bit halves the size and doubles the number of subnets.
#
# Python's `ipaddress` module does the arithmetic (lesson item `cidr-arithmetic`, section 7.1). AWS keeps five
# addresses in every subnet for itself: the first four and the last one.
#
# **Say it aloud:** "Slash twenty-four leaves eight free bits, and two to the eighth is two hundred and fifty-six."
#
# **Predict first:** how many subnets do you get, and how many addresses in each?

# %%
VPC_CIDR = "10.0.0.0/22"        # <- edit me: the block to split
NEW_PREFIX = 24                 # <- edit me: the subnet size (a larger number means smaller subnets)
AWS_RESERVED = 5                # the first four addresses and the last one of every subnet (lesson section 7.1)

vpc = ipaddress.ip_network(VPC_CIDR)
subnets = list(vpc.subnets(new_prefix=NEW_PREFIX))
print(f"{vpc}: 2 ** (32 - {vpc.prefixlen}) = {2 ** (32 - vpc.prefixlen)} addresses, "
      f"{vpc.network_address} to {vpc.broadcast_address}")
print(f"extra fixed bits: {NEW_PREFIX - vpc.prefixlen} -> 2 ** {NEW_PREFIX - vpc.prefixlen} = {len(subnets)} subnets")
print(f"{'subnet':<18}{'first':<14}{'last':<14}{'addresses':>10}{'usable in AWS':>15}")
for s in subnets[:16]:
    print(f"{str(s):<18}{str(s.network_address):<14}{str(s.broadcast_address):<14}"
          f"{s.num_addresses:>10}{max(0, s.num_addresses - AWS_RESERVED):>15}")
if len(subnets) > 16:
    print(f"... and {len(subnets) - 16} more")
print("sum of subnet sizes equals the block:", sum(s.num_addresses for s in subnets) == vpc.num_addresses)

# %% [markdown]
# **What to notice.** The subnets tile the block exactly: no gap and no overlap, which the last line checks. The
# picture below draws the same thing. Each coloured segment is one subnet, placed by its offset from the first address
# of the block. The dark slivers are the addresses AWS keeps.

# %%
shown = subnets[:32]
fig, ax = plt.subplots(figsize=(10, 1.9))
base = int(vpc.network_address)
for i, s in enumerate(shown):
    left = int(s.network_address) - base
    ax.barh(0, s.num_addresses, left=left, color=COLOURS[i % 2], edgecolor="white", height=0.6)
    ax.barh(0, min(4, s.num_addresses), left=left, color="#333333", height=0.6)                 # first four
    ax.barh(0, 1, left=left + s.num_addresses - 1, color="#333333", height=0.6)                  # last one
    if len(shown) <= 8:
        ax.text(left + s.num_addresses / 2, 0, f"{s}\n{max(0, s.num_addresses - AWS_RESERVED)} usable",
                ha="center", va="center", fontsize=8, color="white")
ax.set_xlim(0, sum(s.num_addresses for s in shown))
ax.set_yticks([])
ax.set_xlabel(f"offset from {vpc.network_address} (addresses)")
ax.set_title(f"{vpc} split into /{NEW_PREFIX} subnets ({len(shown)} of {len(subnets)} drawn); dark = kept by AWS")
for side in ("top", "right", "left"):
    ax.spines[side].set_visible(False)
plt.show()

# %% [markdown]
# **What to notice.** Every segment has the same width, because every subnet fixes the same number of bits. The
# reserved slivers cost the same five addresses whatever the subnet size, so small subnets lose a larger share.

# %% [markdown]
# ## 6. An S3 bucket in the mock: create, write, list in pages
#
# **S3** stores **objects** (bytes) in **buckets** under **keys** (names). A key such as `runs/2026-12-08/loss.csv` is
# one string; the `/` is just a character in it.
#
# A listing never returns everything at once. It returns a **page** and, if there is more, a token for the next page.
# `boto3`'s **paginator** follows the tokens for you. With a small page size you can watch the pages go by (lesson item
# `s3-walkthrough`, section 5.1; pagination is section 4.4).
#
# Everything here happens inside `with mock_aws():`. Inside that block `boto3` talks to `moto`, a fake AWS held in
# this process's memory. When the block ends, the fake account and everything in it are gone.
#
# **Say it aloud:** "`paginator.paginate(Bucket=..., PaginationConfig={'PageSize': 2})` gives me the listing two keys
# at a time."
#
# **Predict first:** with the keys and page size below, how many pages will there be, and in what order do keys come?

# %%
BUCKET = "lesson-data-123456789012"       # <- edit me (3 to 63 lower-case letters, digits or hyphens)
KEYS = ["runs/2026-12-08/loss.csv", "runs/2026-12-08/config.json",
        "runs/2026-12-09/loss.csv", "notes.txt", "data/train.txt"]      # <- edit me
PAGE_SIZE = 2                             # <- edit me

attempts_before_s3 = len(ATTEMPTS)
with mock_aws():
    s3 = boto3.client("s3")
    print("endpoint the client would use outside the mock:", s3.meta.endpoint_url)
    s3.create_bucket(Bucket=BUCKET)       # us-east-1 needs no LocationConstraint
    print("buckets:", [b["Name"] for b in s3.list_buckets()["Buckets"]])
    for key in KEYS:
        s3.put_object(Bucket=BUCKET, Key=key, Body=f"contents of {key}\n".encode())

    pages = list(s3.get_paginator("list_objects_v2").paginate(
        Bucket=BUCKET, PaginationConfig={"PageSize": PAGE_SIZE}))
    for number, page in enumerate(pages, 1):
        print(f"page {number}: {[o['Key'] for o in page.get('Contents', [])]}  "
              f"IsTruncated={page['IsTruncated']}")
    n_listed = sum(len(p.get("Contents", [])) for p in pages)
    print(f"{n_listed} keys in {len(pages)} pages; by arithmetic: ceil({len(set(KEYS))} / {PAGE_SIZE}) = "
          f"{-(-len(set(KEYS)) // PAGE_SIZE)}")

    view = s3.list_objects_v2(Bucket=BUCKET, Prefix="runs/", Delimiter="/")
    print("'folders' under runs/ (a prefix plus a delimiter):", [p["Prefix"] for p in view.get("CommonPrefixes", [])])
    with s3.get_object(Bucket=BUCKET, Key=KEYS[0])["Body"] as body:
        print(f"{KEYS[0]} says:", body.read().decode().strip())

    for key in KEYS:                      # clean up as the lesson does: empty the bucket, then delete it
        s3.delete_object(Bucket=BUCKET, Key=key)
    s3.delete_bucket(Bucket=BUCKET)
    print("buckets after clean-up:", s3.list_buckets()["Buckets"])
print("network attempts during the S3 cell:", len(ATTEMPTS) - attempts_before_s3)

# %% [markdown]
# **What to notice.**
# - Keys come back in **sorted order of the key string**, not in the order you wrote them.
# - `IsTruncated=True` means "there is another page". Only the last page says `False`. Code that reads one page and
#   stops silently loses the rest; that is the mistake the paginator prevents.
# - The "folders" line is a listing trick. S3 grouped the keys by the text up to the next `/` after the prefix.
# - The client printed a real-looking endpoint address, yet the guard counted no attempt: `moto` answered every call
#   before a socket was opened.

# %% [markdown]
# ## 7. A Lambda handler, called as a plain Python function
#
# **Lambda** runs a function of yours whenever an event arrives. The function is called the **handler** and always has
# the same shape: `handler(event, context)`. `event` is a dictionary that describes what happened. `context` is an
# object with facts about this call, such as its request id.
#
# Because a handler is an ordinary function, you can call it on your own machine with an event you wrote by hand. No
# AWS is involved. The lesson's handler (item `lambda-handler-local`, section 6.2) receives an S3 "object created"
# notification and reports each object's bucket, key and size. Keys arrive URL-encoded, so it decodes them.
#
# **Say it aloud:** "`unquote_plus` turns `+` into a space and `%28` into an opening bracket."
#
# **Predict first:** what key will the handler report for `loss+curve%281%29.csv`?

# %%
lam = load_item("lambda-handler-local")
handler, FakeContext = lam["handler"], lam["FakeContext"]

EVENT = {"Records": [                                            # <- edit me
    {"eventSource": "aws:s3", "eventName": "ObjectCreated:Put",
     "s3": {"bucket": {"name": "lesson-data-123456789012"},
            "object": {"key": "runs/2026-12-08/loss+curve%281%29.csv", "size": 2048}}},
    {"eventSource": "aws:s3", "eventName": "ObjectCreated:Put",
     "s3": {"bucket": {"name": "lesson-data-123456789012"},
            "object": {"key": "notes.txt"}}},                    # no "size" field in this record
]}
result = handler(EVENT, FakeContext())
print(json.dumps(result, indent=2))
print("records in:", len(EVENT["Records"]), "| objects out:", len(result["objects"]))
print("empty event ->", handler({}, FakeContext()))

# %% [markdown]
# **What to notice.** The encoded key came out readable. The record without a `size` reported zero bytes, because the
# handler asks with `.get("size", 0)`. An event with no `Records` gives an empty report instead of a `KeyError`. A
# handler that survives odd events on your laptop is much cheaper to fix than one that fails after deployment.

# %% [markdown]
# ## 8. The cost estimator, on a usage file you edit
#
# A bill is a sum of lines. Each line is `(usage - free allowance, floored at zero) x unit price`. The lesson's
# estimator (item `cost-estimator`, section 10) keeps every unit price as a **parameter with its source and the date it
# was read**. The values below are the lesson's dated examples. Prices change: for a real estimate, look each one up
# again on the official page.
#
# The cell writes two files into `SCRATCH`: `usage.json` (your numbers) and `prices.json` (the lesson's example
# prices). Then it calls `steps.write_estimate`, the same function as `aws_steps.py --estimate`, which writes
# `estimate.json` and `estimate.md` next to them and also prices the workload at half and at one and a half times the
# usage.
#
# **Say it aloud:** "Billable units are usage minus the free units, never below zero; cost is billable times price."
#
# **Predict first:** which line is the largest: the Lambda requests, or something that is charged by the hour?

# %%
cost = load_item("cost-estimator")
PRICES, lambda_gb_seconds = cost["PRICES"], cost["lambda_gb_seconds"]

REQUESTS = 2_000_000            # <- edit me: Lambda requests per month
AVG_SECONDS = 0.3               # <- edit me: average run time of one request
MEMORY_MB = 512                 # <- edit me: memory given to the function
USAGE = {                       # <- edit me: one month of usage
    "lambda_requests": REQUESTS,
    "lambda_gb_seconds": lambda_gb_seconds(REQUESTS, avg_seconds=AVG_SECONDS, memory_mb=MEMORY_MB),
    "nat_gateway_hours": steps.HOURS_PER_MONTH,
    "nat_gateway_gb": 50,
    "public_ipv4_hours": steps.HOURS_PER_MONTH,
    "s3_standard_gb_months": 20,
}

print("dated example prices from the lesson (not live prices):")
for name, entry in PRICES.items():
    print(f"  {name:<22} usd_per_unit={entry['usd_per_unit']}  free={entry.get('free_units', 0):>9,}  "
          f"read={entry.get('read', 'not read')}  {entry['source']}")

usage_file, prices_file = SCRATCH / "usage.json", SCRATCH / "prices.json"
usage_file.write_text(json.dumps(USAGE, indent=2) + "\n")
prices_file.write_text(json.dumps(PRICES, indent=2) + "\n")
out_dir = Path(tempfile.mkdtemp(prefix="estimate_", dir=SCRATCH))    # a new folder on every run of this cell
estimate_file = steps.write_estimate(prices_file, usage_file, out_dir)
ESTIMATE = json.loads(estimate_file.read_text())

print(f"\n{'item':<22}{'usage':>12}{'billable':>12}{'USD':>9}")
for line in sorted(ESTIMATE["lines"], key=lambda row: -row["usd"]):
    print(f"{line['item']:<22}{line['usage']:>12,.0f}{line['billable']:>12,.0f}{line['usd']:>9.2f}")
print(f"{'total (priced items)':<46}{ESTIMATE['total_usd']:>9.2f}")
print("not priced (price is null):", ESTIMATE["missing"])
top = max(ESTIMATE["lines"], key=lambda row: row["usd"])
print(f"largest line: {top['item']} = {100 * top['usd'] / ESTIMATE['total_usd']:.0f}% of the priced total")
print("wrote:", sorted(p.name for p in out_dir.iterdir()), "in", out_dir.parent.name + "/" + out_dir.name)

# %% [markdown]
# **What to notice.**
# - The largest line is a thing that is charged **by the hour whether you use it or not**. The requests, which feel
#   like "the workload", are a small line because the free allowance removes much of them.
# - `lambda_gb_seconds` has usage but may bill nothing: compare its usage with its free units in the price list.
# - One item is "not priced" because its price is `null`. The estimator names it instead of treating it as free.
# - With the default values this table equals the lesson's recorded transcript; the next cell checks that.

# %%
recorded = (steps.EVIDENCE / "items" / "cost-estimator.txt").read_text()
recorded_total = float(next(line for line in recorded.splitlines() if line.startswith("total")).split()[-1])
defaults = (REQUESTS, AVG_SECONDS, MEMORY_MB) == (2_000_000, 0.3, 512) and USAGE["nat_gateway_gb"] == 50
print("lesson's recorded total :", recorded_total)
print("this notebook's total   :", round(ESTIMATE["total_usd"], 2))
print("agree:", abs(recorded_total - ESTIMATE["total_usd"]) < 0.005 if defaults else "not compared: you edited the usage")

# %% [markdown]
# ### The estimate as a stacked bar
#
# One bar per usage level: half, as given, and one and a half times. Each colour is one priced item.
#
# **Predict first:** when usage halves, does the bill halve? (Think about the free allowances.)

# %%
factors = [0.5, 1.0, 1.5]
items_priced = [line["item"] for line in ESTIMATE["lines"]]
table = {}
for factor in factors:
    lines, _ = steps.estimate({k: v * factor for k, v in USAGE.items()}, PRICES)
    table[factor] = {name: usd for name, _, _, usd in lines}

fig, ax = plt.subplots(figsize=(7.5, 3.8))
bottom = [0.0] * len(factors)
for i, name in enumerate(sorted(items_priced, key=lambda n: -table[1.0][n])):
    heights = [table[f][name] for f in factors]
    ax.bar([f"usage x{f}" for f in factors], heights, bottom=bottom, color=COLOURS[i % len(COLOURS)],
           edgecolor="white", label=name, width=0.55)
    bottom = [b + h for b, h in zip(bottom, heights)]
for x, total in enumerate(bottom):
    ax.text(x, total, f"{total:.2f} USD", ha="center", va="bottom", fontsize=9)
ax.set_ylabel("USD per month (lesson's dated example prices)")
ax.set_ylim(0, max(bottom) * 1.15)
ax.set_title("Monthly estimate by item, at three usage levels")
ax.legend(fontsize=8, frameon=False, loc="upper left")
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
plt.show()
for factor in factors:
    saved = ESTIMATE["sensitivity"][str(factor)]
    print(f"usage x{factor}: total {sum(table[factor].values()):.2f} USD "
          f"(estimate.json says {saved['total_usd']:.2f}); largest {saved['largest']} "
          f"at {100 * saved['largest_share']:.0f}%")
ratio = sum(table[0.5].values()) / sum(table[1.0].values())
print(f"half the usage costs {100 * ratio:.1f}% of the full bill")

# %% [markdown]
# **What to notice.** The printed ratio answers the prediction. Two effects pull against each other: a **free
# allowance** makes a line fall faster than usage (it can reach zero), while in a real account an hourly charge for a
# thing that merely exists does not fall at all. This estimator scales *every* usage figure, hours included, so read
# the half-usage bar as "half as many gateways and addresses", not "half as busy".

# %% [markdown]
# ## 9. Try it
#
# Each exercise says what to change. Write your prediction in one sentence first, then run the answer cell below it.
#
# 1. **ARN.** Parse `arn:aws:logs:us-east-1:123456789012:log-group:/lesson/trainer:*`. The resource part contains both
#    `:` and `/`. Which one does the parser split at, and what is the resource id?
# 2. **Policy.** Give `ada` a third policy that allows `s3:*` on everything in the bucket. Does the request without
#    TLS now succeed?
# 3. **CIDR.** Split `10.0.0.0/24` into `/28` subnets. How many subnets, and what share of each one is usable in AWS?
# 4. **Pagination.** Twelve keys and a page size of five. How many pages, and how many keys on the last one?
# 5. **Cost.** At how many requests per month does the Lambda duration line (`lambda_gb_seconds`) first cost money,
#    with the memory and run time from section 8?

# %% [markdown]
# **Answer 1.** The parser splits at whichever separator comes **first**. Here that is the `:` after `log-group`, so
# the type is `log-group` and everything after it, slashes and the final `:*` included, is the id.

# %%
f = parse_arn("arn:aws:logs:us-east-1:123456789012:log-group:/lesson/trainer:*")
resource = "log-group:/lesson/trainer:*"
print("first ':' at index", resource.find(":"), "| first '/' at index", resource.find("/"))
print("type =", f["resource_type"], "| id =", f["resource_id"])

# %% [markdown]
# **Answer 2.** No. A broader `Allow` adds one more applying `Allow`, but the `Deny` still applies, and any applying
# `Deny` wins.

# %%
wide = {"Version": "2012-10-17", "Statement": [
    {"Sid": "AllowEverythingS3", "Effect": "Allow", "Action": "s3:*", "Resource": [BUCKET_ARN, BUCKET_ARN + "/*"]}]}
_ = explain(no_tls, policies=dict(POLICIES, wide=wide), attached={"ada": ["reader", "guard", "wide"]})

# %% [markdown]
# **Answer 3.** Four more fixed bits give sixteen times as many subnets, each one sixteenth of the size. The five
# reserved addresses are now a large share of every subnet.

# %%
small = list(ipaddress.ip_network("10.0.0.0/24").subnets(new_prefix=28))
size = small[0].num_addresses
print(f"subnets: 2 ** (28 - 24) = {len(small)}; addresses in each: 2 ** (32 - 28) = {size}")
print(f"usable in AWS: {size} - {AWS_RESERVED} = {size - AWS_RESERVED}, which is {100 * (size - AWS_RESERVED) / size:.0f}% of the subnet")
big = ipaddress.ip_network("10.0.0.0/24").num_addresses
print(f"for comparison, one /24 keeps {big - AWS_RESERVED} of {big} = {100 * (big - AWS_RESERVED) / big:.0f}%")

# %% [markdown]
# **Answer 4.** Divide and round up for the number of pages; the remainder is what the last page holds.

# %%
with mock_aws():
    s3 = boto3.client("s3")
    s3.create_bucket(Bucket="try-it-bucket")
    for i in range(12):
        s3.put_object(Bucket="try-it-bucket", Key=f"k{i:02d}", Body=b"x")
    sizes = [len(p.get("Contents", [])) for p in s3.get_paginator("list_objects_v2").paginate(
        Bucket="try-it-bucket", PaginationConfig={"PageSize": 5})]
print("keys per page:", sizes, "| pages:", len(sizes), "| by arithmetic: 12 = 2 x 5 +", 12 % 5)

# %% [markdown]
# **Answer 5.** The line costs money once the GB-seconds pass the free units. One request uses
# `seconds x memory in GB` GB-seconds, so divide the allowance by that.

# %%
free = PRICES["lambda_gb_seconds"]["free_units"]
per_request = lambda_gb_seconds(1, avg_seconds=AVG_SECONDS, memory_mb=MEMORY_MB)
threshold = free / per_request
print(f"one request = {AVG_SECONDS} s x {MEMORY_MB}/1024 GB = {per_request:.6f} GB-seconds")
print(f"free allowance {free:,} / {per_request:.6f} = {threshold:,.0f} requests per month")
for requests in (int(threshold), int(threshold) + 100_000):
    lines, _ = steps.estimate({"lambda_gb_seconds": lambda_gb_seconds(requests, AVG_SECONDS, MEMORY_MB)}, PRICES)
    print(f"  {requests:>10,} requests -> billable GB-seconds {lines[0][2]:>10,.0f}, cost {lines[0][3]:.4f} USD")

# %% [markdown]
# ## 10. Proof: no network connection was attempted, and nothing is left behind
#
# The last cell does four things, in this order:
# 1. prints the guard's list of attempts since the self-test (it must be empty);
# 2. checks that the credentials `boto3` holds are still the dummy ones;
# 3. puts the original socket functions back;
# 4. lists every file this notebook wrote (all of them inside the scratch folder), deletes that folder, and proves
#    that it is gone.
#
# The lesson's preamble asked Python to delete its empty file when the process exits. We delete the whole folder now,
# so the cell first cancels that request (`atexit.unregister`) to avoid an error at exit.

# %%
import atexit

print("network attempts since the self-test:", len(ATTEMPTS), ATTEMPTS)
assert not ATTEMPTS, "something tried to open a network connection"
final = boto3.Session().get_credentials()
print("credentials at the end              :", final.access_key, "via", final.method)
assert final.access_key == "testing"

socket.socket.connect = _ORIGINAL["connect"]
socket.socket.connect_ex = _ORIGINAL["connect_ex"]
socket.create_connection = _ORIGINAL["create_connection"]
socket.getaddrinfo = _ORIGINAL["getaddrinfo"]
print("socket functions restored           :", socket.create_connection is _ORIGINAL["create_connection"])

written = sorted(str(p.relative_to(SCRATCH)) for p in SCRATCH.rglob("*") if p.is_file())
print("files this notebook wrote (all in the scratch folder):", written)
atexit.unregister(os.remove)             # the preamble's "delete the empty file at exit" is no longer needed
shutil.rmtree(SCRATCH)
print("scratch folder still exists         :", SCRATCH.exists())
assert not SCRATCH.exists()
