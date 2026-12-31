# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: -all
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.8
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Notebook 0p-enterprise: AWS, Terraform and Git at enterprise scale, one decision at a time
#
# Companion to [Day 0 course: AWS, Terraform and Git for the enterprise](../tutorial/00_aws_terraform_git_enterprise.md).
# The functions come from the lesson's own code in `code/cloud/enterprise/`: the teaching models `org_model.py`,
# `oidc_trust.py` and `repo_tools.py`, the application `app/bedrock_app.py`, `retry_experiment.py` and
# `cost_worksheet.py`. This notebook only feeds them values that you can change.
#
# **This notebook never contacts AWS.** It has no account, no real key and no network use:
# - the first code cell installs a **socket guard** that counts and refuses every attempt to open a network connection;
# - the same cell calls the lesson's `ent_env.install_dummy_aws_env()` (dummy keys, empty configuration files, no
#   instance metadata) *before* `boto3` is imported;
# - every Bedrock call is answered by `botocore`'s **Stubber**, which hands back a prepared response without sending
#   anything; the retry experiment uses the lesson's fake client;
# - the last cell prints the guard's count and deletes the scratch folder.
#
# **What you can tinker with**
# - an **organisation tree**, a **service control policy** (SCP) and a **request**: allowed or denied, and at which level
# - the **claims** of a GitHub OIDC token against a role's **trust policy**: the wildcard mistake and the immutable subject
# - a **changed path** against the lesson's `CODEOWNERS` file: who must approve
# - a Bedrock **Converse request**, field by field, answered by the Stubber; then the **tool loop** with a tool you edit
# - the **retry experiment**: throttle rate and number of attempts, with attempts and waits plotted
# - the **cost worksheet**: requests per day and token counts, with the lesson's dated example prices
#
# **Run time:** about three seconds.

# %% [markdown]
# ## 0. Setup: the guard, the dummy AWS environment, then the imports
#
# The order of this cell matters, so read it from top to bottom.
#
# 1. **The scratch folder.** `SCRATCH` is a new temporary folder. Every file this notebook creates goes there.
# 2. **The socket guard.** A program reaches another computer by calling `connect` on a socket, after it looked the
#    name up with `getaddrinfo`. We replace those functions with `refuse`, which writes the attempt down and raises an
#    error. This is the guard from the AWS lesson's tests (`GUARD` in `code/cloud/aws/test_aws_steps.py`), installed in
#    this notebook's own process. A self-test then tries a documentation address that belongs to no machine; the guard
#    must count it. The count is then reset.
# 3. **The dummy AWS environment.** `ent_env.install_dummy_aws_env()` is the lesson's function. It sets keys that AWS
#    would reject, a fixed Region, switches the metadata lookup off, removes `AWS_PROFILE`, and points the AWS config
#    and credentials files at two empty files. While it runs, Python's temporary directory is `SCRATCH`, so those two
#    files live in our scratch folder.
# 4. **Only now** `import boto3`.
#
# **Say it aloud:** "Guard first, dummy credentials second, `import boto3` third."
#
# **Predict first:** which access key will `boto3` say it holds, and how many profiles will it see?

# %%
import json
import os
import random
import re
import shutil
import socket
import statistics
import sys
import tempfile
from decimal import Decimal
from pathlib import Path

import matplotlib.pyplot as plt

sys.dont_write_bytecode = True           # do not leave __pycache__ folders in the repository
sys.path.insert(0, ".")
from nbhelpers import CODE               # the repository's code/ folder

# %matplotlib inline

ROOT = CODE.parent
ENT = CODE / "cloud" / "enterprise"
EVIDENCE = ROOT / "runs" / "aws_terraform_git_enterprise_20261208"      # the lesson's recorded results (read only)
LESSON = ROOT / "tutorial" / "00_aws_terraform_git_enterprise.md"
SCRATCH = Path(tempfile.mkdtemp(prefix="nb00p_ent_"))

# 2. the socket guard
ATTEMPTS = []
_ORIGINAL = {"connect": socket.socket.connect, "connect_ex": socket.socket.connect_ex,
             "create_connection": socket.create_connection, "getaddrinfo": socket.getaddrinfo}


def refuse(*args, **kwargs):
    ATTEMPTS.append(repr(args[-1])[:60] if args else "?")
    raise OSError("network disabled by the notebook's guard")


socket.socket.connect = socket.socket.connect_ex = refuse
socket.create_connection = socket.getaddrinfo = refuse
try:
    socket.create_connection(("192.0.2.1", 443), timeout=1)
    print("REACHED the network: the guard is broken")
except OSError as err:
    print("guard self-test :", err, "| attempts counted:", len(ATTEMPTS))
assert len(ATTEMPTS) == 1
ATTEMPTS.clear()

# 3. the lesson's dummy AWS environment, with its two empty files placed in SCRATCH
sys.path[:0] = [str(ENT), str(ENT / "app")]
import ent_env

assert "boto3" not in sys.modules, "the dummy environment must be installed before boto3 is imported"
_old_tempdir, tempfile.tempdir = tempfile.tempdir, str(SCRATCH)
installed = ent_env.install_dummy_aws_env()
tempfile.tempdir = _old_tempdir
for key, value in installed.items():
    print(f"  {key:<28} = {value}")
print(f"  {'AWS_PROFILE':<28} = {os.environ.get('AWS_PROFILE', '(not set)')}")

# 4. only now: boto3 and the lesson's modules
import boto3
from botocore.exceptions import ParamValidationError
from botocore.stub import Stubber

import bedrock_app as ba
import cost_worksheet as cw
import oidc_trust as ot
import org_model as om
import repo_tools as rt
import retry_experiment as rx
import stub_data as sd

session = boto3.Session()
creds = session.get_credentials()
config_file = Path(os.environ["AWS_CONFIG_FILE"])
print("config file is inside SCRATCH:", SCRATCH in config_file.parents, "| its size in bytes:", config_file.stat().st_size)
print("boto3 holds the key          :", creds.access_key, "| found by method:", creds.method,
      "| profiles it can see:", session.available_profiles)
assert creds.access_key == "testing" and creds.method == "env" and not session.available_profiles
COLOURS = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00"]

# %% [markdown]
# **What to notice.** `boto3` holds the key `testing`, found by the method `env` (environment variables), and sees no
# profile, because its configuration file is empty. Your real `~/.aws` folder was never opened. From here on, any
# line in `ATTEMPTS` would mean that some code tried to use the network; the last cell prints the list.

# %% [markdown]
# ## 1. An organisation tree, an SCP and a request: which level said no?
#
# A company does not use one AWS account. It uses many, grouped in a tree:
#
# - the **root** at the top;
# - **organisational units** (OUs), which are folders of accounts;
# - **accounts** at the leaves. One special account, the **management account**, owns the organisation.
#
# A **service control policy** (SCP) is a policy attached to a node of the tree. It limits every account below that
# node. Two rules are easy to get wrong, so say them slowly:
#
# 1. An SCP **never grants** anything. It only sets the outer limit. The person still needs their own IAM policy.
# 2. **Every level** on the path from the root to the account must allow the action. One explicit `Deny` anywhere on
#    the path ends the question.
#
# The lesson's teaching model is `org_model.py` (section 1.4). `Node` is one node of the tree; `evaluate(account,
# identity_policy, action, context)` returns a decision and its reason. It is a model: it leaves out resource
# policies, permissions boundaries and most condition operators, and raises an error for a condition it does not know.
#
# The cell below builds a small tree that you can edit. The SCP `REGION_LOCK` reads aloud as: "Deny every action
# *except* the listed global ones, when the requested Region is not one of the approved Regions."
#
# **Say it aloud:** "`NotAction` with `Deny` means: deny everything that is *not* in this list."
#
# **Predict first:** a role in `dev` whose own policy allows everything asks for `s3:CreateBucket` in `eu-west-1`.
# Allowed or denied? At which level of the tree?

# %%
APPROVED_REGIONS = ["us-east-1", "us-west-2"]                    # <- edit me
REGION_LOCK = {                                                  # <- edit me: the SCP on the Workloads OU
    "Name": "AllowedRegionsOnly", "Version": "2012-10-17",
    "Statement": [{"Effect": "Deny",
                   "NotAction": ["iam:*", "organizations:*", "sts:*", "budgets:*", "support:*"],
                   "Resource": "*",
                   "Condition": {"StringNotEquals": {"aws:RequestedRegion": APPROVED_REGIONS}}}]}
PROTECT_TRAIL = {"Name": "ProtectCloudTrail", "Version": "2012-10-17",
                 "Statement": [{"Effect": "Deny", "Action": ["cloudtrail:StopLogging", "cloudtrail:DeleteTrail"],
                                "Resource": "*"}]}
SANDBOX_SERVICES = {"Name": "SandboxServices", "Version": "2012-10-17",
                    "Statement": [{"Effect": "Allow", "Action": ["s3:*", "lambda:*", "bedrock:*", "logs:*", "iam:*"],
                                   "Resource": "*"}]}


def build_org():                                                 # <- edit me: add OUs, accounts and SCPs
    root = om.Node("r-root", "root", scps=[om.FULL_AWS_ACCESS])
    root.add("management", "account", management=True)
    workloads = root.add("Workloads", "ou")
    workloads.scps = [om.FULL_AWS_ACCESS, PROTECT_TRAIL, REGION_LOCK]
    for name in ("dev", "prod"):
        workloads.add(name, "account").scps = [om.FULL_AWS_ACCESS]
    sandbox = root.add("Sandbox", "ou")
    sandbox.scps = [SANDBOX_SERVICES]                            # an allow-list: no FullAWSAccess at this level
    sandbox.add("sandbox-alice", "account").scps = [om.FULL_AWS_ACCESS]
    return root


def walk(org, request):
    """Print what every level on the path says about the request, then the model's decision."""
    account = org.find(request["account"])
    action, context = request["action"], request.get("context", {})
    print(f"request: in account {account.name!r}, {action} with context {context}")
    print("  path:", " -> ".join(f"{n.kind}:{n.name}" for n in account.path()))
    if account.management or request.get("service_linked_role", False):
        print("  SCPs do not apply to the management account or to a service-linked role: no level is consulted")
    else:
        for node in account.path():
            says, seen = [], set()
            for scp in node.scps:
                effects = {s["Effect"] for s in scp["Statement"] if om.statement_applies(s, action, context)}
                seen |= effects
                says.append(f"{scp['Name']}: {'/'.join(sorted(effects)) or 'silent'}")
            verdict = ("EXPLICIT DENY" if "Deny" in seen else "allows" if "Allow" in seen
                       else "NO ALLOW HERE (implicit deny)")
            print(f"  {node.kind + ':' + node.name:<22} {verdict:<30} [{'; '.join(says) or 'no SCP attached'}]")
    decision = om.evaluate(account, request["identity_policy"], action, context,
                           service_linked_role=request.get("service_linked_role", False))
    print(f"  model's decision: {decision}\n")
    return decision


ORG = build_org()
print(ORG.render(), "\n")
REQUEST = {"account": "dev",                                     # <- edit me
           "identity_policy": om.WIDEST_POLICY_DEMO_ONLY,        # allows everything: for this demonstration only
           "action": "s3:CreateBucket",
           "context": {"aws:RequestedRegion": "eu-west-1"}}
decision = walk(ORG, REQUEST)

# The lesson's own example organisation must give the same answer to the lesson's worked example.
lesson_decision = om.evaluate(om.example_organization().find("dev"), om.WIDEST_POLICY_DEMO_ONLY,
                              "s3:CreateBucket", {"aws:RequestedRegion": "eu-west-1"})
print("lesson's example organisation says:", lesson_decision)

# %% [markdown]
# **What to notice.** The role's own policy allows everything, and the request is still denied. The table shows where:
# the root and the account allow it, and the **Workloads OU** has the explicit `Deny`. The model's reason names the
# SCP and the level. The lesson's own example organisation, a larger tree, gives the same answer.
#
# ### Four more requests, each with a different reason
#
# **Predict first:** read each comment, then say "allowed" or "denied, at level ...", before you run the cell.

# %%
WIDE = om.WIDEST_POLICY_DEMO_ONLY
ENGINEER = {"Version": "2012-10-17", "Statement": [
    {"Effect": "Allow", "Action": ["s3:GetObject", "s3:PutObject", "bedrock:InvokeModel"], "Resource": "*"}]}
MORE_REQUESTS = [                                                # <- edit me
    # IAM is a global service: the Region lock's NotAction list exempts it
    {"account": "dev", "identity_policy": WIDE, "action": "iam:CreateRole",
     "context": {"aws:RequestedRegion": "eu-west-1"}},
    # the Sandbox OU has an allow-list without ec2
    {"account": "sandbox-alice", "identity_policy": WIDE, "action": "ec2:RunInstances",
     "context": {"aws:RequestedRegion": "us-east-1"}},
    # SCPs do not apply to the management account
    {"account": "management", "identity_policy": WIDE, "action": "cloudtrail:StopLogging",
     "context": {"aws:RequestedRegion": "us-east-1"}},
    # every SCP level allows ec2, but the engineer's own policy does not: an SCP never grants
    {"account": "dev", "identity_policy": ENGINEER, "action": "ec2:RunInstances",
     "context": {"aws:RequestedRegion": "us-east-1"}},
]
for request in MORE_REQUESTS:
    walk(ORG, request)

# %% [markdown]
# **What to notice.**
# - `iam:CreateRole` passes the Region lock because `iam:*` is in its `NotAction` list. Without that exemption, a
#   Region rule would break a service that has no Region.
# - In the sandbox there is **no `Deny` at all**. The OU simply has no SCP that allows `ec2`, and one silent level is
#   enough to block. That is the "every level must allow" rule.
# - The management account ignores SCPs. This is why nobody should work in it day to day.
# - In the last request all SCP levels allow the action, and the answer is still no: the engineer's own policy does
#   not grant it.

# %% [markdown]
# ## 2. A GitHub OIDC token against a trust policy
#
# A CI job needs AWS permissions. The old way was to store an AWS key in GitHub. The better way stores **no key**:
#
# 1. the job asks GitHub for a short-lived signed **token** (OpenID Connect, "OIDC");
# 2. the token carries **claims**: facts about the job, such as `aud` (the audience: who the token is for) and `sub`
#    (the subject: which repository and which branch, environment or event);
# 3. the job shows the token to AWS and asks to assume a role;
# 4. AWS checks the role's **trust policy**: its conditions compare the claims with fixed strings.
#
# The lesson's model `oidc_trust.py` (section 4.2) does step 4. `check_claims` answers "would this token get the
# role?", and `audit_trust_policy` looks for known mistakes in the policy itself.
#
# The subject of a job that deploys to the `prod` environment is `repo:OWNER/REPO:environment:prod`.
#
# **Say it aloud:** "StringEquals on `sub` pins one repository and one environment. Nothing else gets in."
#
# **Predict first:** the same repository opens a pull request and its job asks for the *production* role. In or out?

# %%
ACCOUNT_ID = "111122223333"
PROVIDER = ot.provider_arn(ACCOUNT_ID)
TRUSTED_SUBJECTS = ["repo:acme/platform-infra:environment:prod"]  # <- edit me
OPERATOR = "StringEquals"                                         # <- edit me: "StringEquals" or "StringLike"
TRUST_POLICY = ot.github_trust_policy(ACCOUNT_ID, TRUSTED_SUBJECTS, operator=OPERATOR)

CLAIMS = ot.example_claims(repo="acme/platform-infra",            # <- edit me
                           sub_suffix="environment:prod")

print("trust policy condition:", json.dumps(TRUST_POLICY["Statement"][0]["Condition"], indent=2))
print("token claims:")
for name in ("iss", "aud", "sub", "repository", "ref", "event_name"):
    print(f"  {name:<12} {CLAIMS[name]}")
print("\ndecision:", ot.check_claims(TRUST_POLICY, CLAIMS, PROVIDER))
print("audit   :", ot.audit_trust_policy(TRUST_POLICY) or "no known mistake found")

print("\nthe same policy, other tokens:")
OTHER_TOKENS = {                                                  # <- edit me
    "pull-request job of the same repo": ot.example_claims(sub_suffix="pull_request"),
    "another repo of the same owner": ot.example_claims(repo="acme/sandbox-toy"),
    "a stranger's repo": ot.example_claims(repo="mallory/evil"),
    "wrong audience": ot.example_claims(aud="https://github.com/acme"),
    "owner spelled in capitals": ot.example_claims(repo="ACME/platform-infra"),
}
for label, claims in OTHER_TOKENS.items():
    print(f"  {label:<36} sub={claims['sub']:<44} {ot.check_claims(TRUST_POLICY, claims, PROVIDER)}")

# %% [markdown]
# **What to notice.** Only the exact subject gets the role. The pull-request job is refused: its `sub` ends in
# `pull_request`, not `environment:prod`. That one line is what stops unreviewed code in a pull request from
# deploying to production. The comparison is case-sensitive, and the audience is checked as well.
#
# ### The wildcard mistake
#
# People loosen the subject "to make it work". Each policy below is looser than the one before. For each we ask three
# questions: who gets in, what does the auditor say, and would IAM itself refuse to save the policy?
#
# **Say it aloud:** "`repo:acme/*` with StringLike lets **every** repository of the owner in, on every branch."
#
# **Predict first:** which of these policies lets a stranger's repository assume the role?

# %%
NO_SUB = {"Version": "2012-10-17", "Statement": [{
    "Effect": "Allow", "Principal": {"Federated": PROVIDER}, "Action": ot.WEB_IDENTITY_ACTION,
    "Condition": {"StringEquals": {f"{ot.GITHUB_ISSUER_HOST}:aud": "sts.amazonaws.com"}}}]}
POLICIES = {                                                      # <- edit me
    "exact subject (StringEquals)": ot.github_trust_policy(ACCOUNT_ID, ["repo:acme/platform-infra:environment:prod"]),
    "any branch of one repo (StringLike)": ot.github_trust_policy(ACCOUNT_ID, ["repo:acme/platform-infra:*"], "StringLike"),
    "any repo of the owner (StringLike)": ot.github_trust_policy(ACCOUNT_ID, ["repo:acme/*"], "StringLike"),
    "any repo at all (StringLike)": ot.github_trust_policy(ACCOUNT_ID, ["repo:*"], "StringLike"),
    "only a star (StringLike)": ot.github_trust_policy(ACCOUNT_ID, ["*"], "StringLike"),
    "no sub condition": NO_SUB,
    "a star with StringEquals": ot.github_trust_policy(ACCOUNT_ID, ["repo:acme/*"], "StringEquals"),
}
TOKENS = {"prod job": ot.example_claims(),
          "PR job": ot.example_claims(sub_suffix="pull_request"),
          "intern's repo": ot.example_claims(repo="acme/intern-experiment"),
          "stranger": ot.example_claims(repo="mallory/evil")}

print(f"{'trust policy':<38}" + "".join(f"{t:<15}" for t in TOKENS))
let_stranger_in = []
for label, policy in POLICIES.items():
    row = [ot.check_claims(policy, claims, PROVIDER).allowed for claims in TOKENS.values()]
    if row[-1]:
        let_stranger_in.append(label)
    print(f"{label:<38}" + "".join(f"{'IN' if ok else 'out':<15}" for ok in row))
print("\npolicies that let the stranger in:", let_stranger_in)
print()
for label, policy in POLICIES.items():
    print(f"{label}")
    for finding in ot.audit_trust_policy(policy) or ["no known mistake found"]:
        print("   audit:", finding)
    print("   IAM at save time:", ot.iam_save_time_check(policy) or "would accept it")

# %% [markdown]
# **What to notice.**
# - Each step to the right in looseness adds a column of `IN`. `repo:acme/*` admits the pull-request job and the
#   intern's experiment; `repo:*` admits a stranger.
# - IAM's own save-time check catches very little: only a missing subject or a subject that is nothing but a
#   wildcard. `repo:*` passes that check and is still wide open. The auditor is what names the real problem.
# - The last row is the opposite mistake. With `StringEquals` the star is an ordinary character, so the policy
#   matches nobody. The job fails, and the tempting "fix" is to switch to `StringLike`, which opens the door.
#
# ### The immutable subject
#
# A repository name can be reused: delete `acme/platform-infra`, and somebody else may later create a repository with
# that name. The lesson describes the newer **immutable** subject form, which adds numeric ids that are never reused:
# `repo:OWNER@OWNER-ID/REPO@REPO-ID:...`.
#
# **Predict first:** a token in the immutable form meets a policy written in the old form. In or out?

# %%
OWNER_ID, REPO_ID = 123456, 456789                                # <- edit me
old_form = ot.github_trust_policy(ACCOUNT_ID, [ot.subject("acme/platform-infra", "environment:prod")])
immutable = ot.github_trust_policy(ACCOUNT_ID, [ot.subject("acme/platform-infra", "environment:prod", OWNER_ID, REPO_ID)])
tokens = {
    "old-form token": ot.example_claims(),
    "immutable token, same repo": ot.example_claims(owner_id=OWNER_ID, repo_id=REPO_ID),
    "repo recreated: same name, new id": ot.example_claims(owner_id=OWNER_ID, repo_id=REPO_ID + 1),
}
for label, claims in tokens.items():
    print(f"{label:<36} sub = {claims['sub']}")
    print(f"{'':<36} old-form policy : {ot.check_claims(old_form, claims, PROVIDER)}")
    print(f"{'':<36} immutable policy: {ot.check_claims(immutable, claims, PROVIDER)}")

# %% [markdown]
# **What to notice.** The two forms never match each other: when a repository starts to send immutable subjects, a
# policy in the old form refuses it until you update the policy. And a recreated repository with the same name has a
# new id, so the immutable policy keeps it out. The name alone could not do that.

# %% [markdown]
# ## 3. A changed path against CODEOWNERS
#
# `CODEOWNERS` is a file in a repository that says who must approve changes to which paths. Each line is a pattern
# followed by owners. One rule decides everything:
#
# > When several patterns match a file, the **last** matching line wins.
#
# The lesson's model is `repo_tools.py` (section 2.2), and the example file is
# `code/cloud/enterprise/repo_examples/CODEOWNERS`. The cell prints, for each changed path, *every* line that matches
# and marks the last one.
#
# **Say it aloud:** "Read the file from the bottom up; the first line that matches is the answer."
#
# **Predict first:** who must approve a change to `terraform/environments/prod/terraform.tfvars`? And to `README.md`?

# %%
CHANGED = [                                                       # <- edit me: the files a pull request touches
    "terraform/environments/prod/terraform.tfvars",
    "terraform/environments/dev/main.tf",
    "app/qa_handler.py",
    ".github/workflows/terraform-apply.yml",
    "README.md",
]
codeowners_text = (ENT / "repo_examples" / "CODEOWNERS").read_text()
RULES = rt.parse_codeowners(codeowners_text)
print(f"{len(RULES)} rules in the file, in order:")
for number, (pattern, owners) in enumerate(RULES, 1):
    print(f"  {number}. {pattern:<36} {' '.join(owners)}")
print()
for path in CHANGED:
    matching = [(number, pattern) for number, (pattern, owners) in enumerate(RULES, 1) if rt.matches(pattern, path)]
    print(path)
    for number, pattern in matching:
        print(f"   matches rule {number}: {pattern}" + ("   <- last match: this one decides" if (number, pattern) == matching[-1] else ""))
    print("   owners:", rt.owners_for(path, RULES))
needed = sorted({owner for owners in rt.required_reviews(CHANGED, RULES).values() for owner in owners})
print("\nteams named by at least one changed file:", needed)

# %% [markdown]
# **What to notice.** Every path matches rule 1 (`*`), which is why the general rule sits at the top and the specific
# rules below it. A production input names the platform team and the security team; the application code belongs to
# its own team. A pull request that touches several areas needs an approval for each one. Two owners on one line
# does not mean two approvals: GitHub asks both teams, and an approval from either one is enough (lesson section
# 2.2). To require both teams, use a ruleset's "Required reviewers" rule, as the comment in the example file says.

# %% [markdown]
# ## 4. A Bedrock Converse request, field by field, answered by the Stubber
#
# **Amazon Bedrock** is the AWS service that runs foundation models. Its **Converse** operation takes a conversation
# and returns the model's next message. The request has a few fields (lesson section 5.3):
#
# | Field | Meaning |
# |---|---|
# | `modelId` | which model, or which inference profile |
# | `system` | standing instructions for the model |
# | `messages` | the conversation so far: a list of `{"role", "content"}`; `content` is a list of blocks |
# | `inferenceConfig` | limits and sampling: `maxTokens`, `temperature` |
# | `toolConfig` | the tools the model may ask for (next section) |
#
# The lesson's `BedrockChat.request(messages)` builds exactly the keyword arguments that go to `client.converse`.
#
# We do not call AWS. `botocore.stub.Stubber` sits inside the client: we tell it "the next call to `converse` must
# have exactly these parameters, and you answer with this response". If the request differs, the Stubber raises an
# error. It also checks our prepared response against the service's published shape, so a misspelled field fails.
# The response text and token counts are **invented for the lesson**; no model wrote them.
#
# **Say it aloud:** "A message is a role plus a list of content blocks; the simplest block is `{'text': ...}`."
#
# **Predict first:** how many top-level fields will the request have when there is a system prompt but no tool?

# %%
QUESTION = "What does a service control policy do?"               # <- edit me
SYSTEM_PROMPT = "Answer in one short sentence."                   # <- edit me ("" removes the system field)
MAX_TOKENS = 256                                                  # <- edit me
TEMPERATURE = 0.2                                                 # <- edit me (None leaves the field out)
STUB_ANSWER = "It caps what the accounts under it may do; it grants nothing."   # <- edit me: the prepared reply
STUB_INPUT_TOKENS, STUB_OUTPUT_TOKENS = 31, 17                    # <- edit me: the prepared token counts

client = boto3.client("bedrock-runtime", region_name="us-east-1")
chat = ba.BedrockChat(client, sd.STUB_MODEL_ID, system=SYSTEM_PROMPT or None, max_tokens=MAX_TOKENS,
                      temperature=TEMPERATURE)
messages = [{"role": "user", "content": [{"text": QUESTION}]}]
request = chat.request(messages)
print("the request, field by field:")
for field_name, value in request.items():
    print(f"  {field_name:<16} {json.dumps(value)}")
print("number of top-level fields:", len(request))

stub = Stubber(client)
stub.add_response("converse", sd.text_response(STUB_ANSWER, STUB_INPUT_TOKENS, STUB_OUTPUT_TOKENS), request)
attempts_before = len(ATTEMPTS)
with stub:
    turn = chat.ask([], QUESTION)
stub.assert_no_pending_responses()

print("\nthe response, as the application sees it:")
print("  text        :", turn.text)
print("  stop reason :", turn.stop_reason)
print("  usage       :", turn.usage.as_dict())
print("  roles in the conversation now:", [m["role"] for m in turn.messages])
print("  HTTP calls the application believes it made:", turn.attempts,
      "| network attempts counted by the guard:", len(ATTEMPTS) - attempts_before)

price_file = json.loads((ENT / "prices_example_us_east_1_2026-12-08.json").read_text())
prices = ba.Prices(input_per_million=Decimal(price_file["bedrock_input_per_million_tokens"]["value"]),
                   output_per_million=Decimal(price_file["bedrock_output_per_million_tokens"]["value"]),
                   looked_up_on=price_file["looked_up_on"])
print(f"\ncost of this turn at the lesson's example prices (read {prices.looked_up_on}): "
      f"{turn.usage.input_tokens} x {prices.input_per_million}/1M + {turn.usage.output_tokens} x "
      f"{prices.output_per_million}/1M = {ba.cost_usd(turn.usage, prices)} USD")

# %% [markdown]
# **What to notice.**
# - The request is a plain dictionary. `maxTokens` is always sent, because it also reserves quota.
# - The response carries `usage`: the input and output token counts. Cost is tokens times a price per million; the
#   two prices come from the lesson's dated example price file, not from a live price list.
# - The application "made a call", and the guard counted no network attempt: the Stubber answered inside the process.
#
# ### The Stubber checks shapes
#
# A stub would be useless if it accepted anything. Below, one field of the prepared response is misspelled
# (`stopReasn`). The Stubber compares the response with the real service definition that ships with `botocore`.

# %%
broken = sd.text_response("Hello.", 5, 2)
broken["stopReasn"] = broken.pop("stopReason")                   # a misspelled field
try:
    Stubber(client).add_response("converse", broken)
    print("accepted (unexpected)")
except ParamValidationError as err:
    print("the Stubber refused the misspelled response:")
    print("  " + str(err).strip().replace("\n", "\n  "))

# %% [markdown]
# **What to notice.** The stub is checked against the same definition the real client uses. So a test that passes
# with the Stubber has at least the right field names and types, even though no model ran.

# %% [markdown]
# ## 5. The tool loop, with a tool you edit
#
# A model cannot look anything up by itself. With **tools** it can *ask the application* to run a function:
#
# 1. the application sends the question and the list of tools (name, description, input schema);
# 2. the model answers with `stopReason = "tool_use"` and a `toolUse` block: "please call this tool with this input";
# 3. the application **checks the input** (model output is untrusted), runs the function, and sends the result back
#    as a `toolResult` block in a new `user` message;
# 4. the model answers in words. Steps 2 and 3 can repeat.
#
# The lesson's `BedrockChat.ask` runs this loop (section 5.5). Below you define a tool of your own: a function, a
# description and a schema. Two prepared responses play the model's part: first the tool request, then the answer.
#
# **Say it aloud:** "The model does not run the tool. It asks; my code decides, checks, runs, and reports back."
#
# **Predict first:** how many messages will the conversation hold at the end, and with which roles?

# %%
ACCOUNT_OWNERS = {"dev": "qa-app-team", "prod": "platform-team", "log-archive": "security-team"}   # <- edit me


def account_owner(args):                                          # <- edit me: the tool's Python function
    name = args["account"].strip().lower()
    return {"account": name, "owner": ACCOUNT_OWNERS.get(name), "known": name in ACCOUNT_OWNERS}


MY_TOOL = ba.Tool(
    name="account_owner",
    description="Look up which team owns an AWS account of the organisation.",
    input_schema={"type": "object",
                  "properties": {"account": {"type": "string", "description": "account name", "maxLength": 30}},
                  "required": ["account"]},
    func=account_owner,
)
TOOL_INPUT_FROM_MODEL = {"account": "prod"}                       # <- edit me: what the "model" asks for
FINAL_ANSWER = "The prod account is owned by the platform team."  # <- edit me: the prepared final reply


def run_tool_turn(question, tool_input, final_answer, tools=(MY_TOOL, ba.LOOKUP_TERM)):
    tool_client = boto3.client("bedrock-runtime", region_name="us-east-1")
    tool_chat = ba.BedrockChat(tool_client, sd.STUB_MODEL_ID, system="Answer briefly.", tools=list(tools))
    tool_stub = Stubber(tool_client)
    tool_stub.add_response("converse", sd.tool_use_response("tooluse_N1", "account_owner", tool_input, 310, 42))
    tool_stub.add_response("converse", sd.text_response(final_answer, 402, 25))
    with tool_stub:
        result = tool_chat.ask([], question)
    tool_stub.assert_no_pending_responses()
    return tool_chat, result


tool_chat, result = run_tool_turn("Who owns the prod account?", TOOL_INPUT_FROM_MODEL, FINAL_ANSWER)
print("tools offered to the model (toolConfig):")
for spec in tool_chat.request([])["toolConfig"]["tools"]:
    print(f"  {spec['toolSpec']['name']:<14} {spec['toolSpec']['description']}")
print("\nthe conversation, message by message:")
for number, message in enumerate(result.messages, 1):
    for block in message["content"]:
        kind = next(iter(block))
        print(f"  {number}. {message['role']:<9} {kind:<10} {json.dumps(block[kind])[:110]}")
print("\ntool calls the application ran:", result.tool_calls)
print("model calls:", result.usage.calls, "| tokens summed over both calls:", result.usage.input_tokens, "in,",
      result.usage.output_tokens, "out")
print("final text:", result.text)

# %% [markdown]
# **What to notice.** One question became **two** model calls and four messages: user, assistant (the tool request),
# user (the tool result), assistant (the answer). Both calls are billed, and the second call sends the whole
# exchange so far as its input again. So a turn that uses a tool costs clearly more than a plain turn.
#
# ### Untrusted input: the model asks for something the schema forbids
#
# The same loop again, but the prepared "model" sends a bad input. The lesson's `validate_tool_input` runs before
# the function does.
#
# **Predict first:** does `account_owner` run? What does the model receive instead?

# %%
BAD_INPUTS = [{"account": "prod", "delete": True},                # <- edit me: an unexpected field
              {"account": "x" * 200},                             # too long for the schema
              {}]                                                 # the required field is missing
for bad in BAD_INPUTS:
    _, bad_result = run_tool_turn("Who owns the prod account?", bad, "I could not look that up.")
    report = bad_result.messages[2]["content"][0]["toolResult"]
    print(f"model asked with {json.dumps(bad)[:50]:<52} -> status {report['status']}: {report['content'][0]['text']}")

# %% [markdown]
# **What to notice.** In all three cases the function did not run. The model received a `toolResult` with status
# `error` and a short reason, so it can apologise or try again. Treat every tool input as data from a stranger.

# %% [markdown]
# ## 6. The retry experiment: what do retries buy?
#
# Bedrock limits how many calls you may make per minute. Over the limit, a call fails with a
# `ThrottlingException`. The right reaction is to **wait and try again**, with two refinements (section 5.7):
#
# - **exponential backoff**: the ceiling of the wait doubles with each retry (base, 2 x base, 4 x base, ...), up to a cap;
# - **full jitter**: the actual wait is a random time between zero and that ceiling, so that many clients do not all
#   retry at the same instant.
#
# The lesson's experiment (`retry_experiment.py`, the 🔬 block) uses a fake client that throttles each call
# independently with probability `p`. Waits are **recorded, not slept**, so the experiment is fast. If calls fail
# independently, a turn with `n` attempts fails only when all `n` are throttled: probability `p ** n`.
#
# First one run, turn by turn, so that you can see the raw data. The setup is the same as the lesson's `run_seed`,
# and the cell checks that the two give identical numbers.
#
# **Say it aloud:** "With throttle rate p and n attempts, the failure rate is p to the power n."
#
# **Predict first:** with the values below, what fraction of turns will fail after all attempts?

# %%
THROTTLE_RATE = 0.3             # <- edit me: probability that one call is throttled
MAX_ATTEMPTS = 4                # <- edit me
TURNS = 400                     # <- edit me
BASE_DELAY, MAX_DELAY = 0.5, 8.0   # <- edit me: seconds
SEED = 0                        # <- edit me

waits = []                                                       # every recorded wait, in order
retry_chat = ba.BedrockChat(rx.ThrottlingFakeClient(THROTTLE_RATE, random.Random(SEED)), "fake-model",
                            max_attempts=MAX_ATTEMPTS, base_delay=BASE_DELAY, max_delay=MAX_DELAY,
                            sleep=waits.append, rng=random.Random(SEED + 10_000))
turn_attempts, turn_failed, turn_wait, wait_points = [], [], [], []
for _ in range(TURNS):
    before = len(waits)
    try:
        r = retry_chat.ask([], "hi")
        turn_attempts.append(r.attempts)
        turn_failed.append(False)
    except ba.BedrockError as err:
        turn_attempts.append(err.attempts)
        turn_failed.append(True)
    turn_wait.append(sum(waits[before:]))
    wait_points += [(retry_number, w) for retry_number, w in enumerate(waits[before:], 1)]

failure_rate = sum(turn_failed) / TURNS
print(f"turns: {TURNS} | throttle rate p = {THROTTLE_RATE} | attempts n = {MAX_ATTEMPTS}")
for n in range(1, MAX_ATTEMPTS + 1):
    ok = sum(a == n and not f for a, f in zip(turn_attempts, turn_failed))
    print(f"  succeeded on attempt {n}: {ok:>4} turns")
print(f"  failed after {MAX_ATTEMPTS} attempts : {sum(turn_failed):>4} turns")
print(f"measured failure rate: {failure_rate:.4f} | predicted p ** n = {THROTTLE_RATE ** MAX_ATTEMPTS:.4f}")
print(f"mean attempts per turn: {statistics.fmean(turn_attempts):.3f} | mean added wait per turn: "
      f"{statistics.fmean(turn_wait):.3f} s | longest wait in one turn: {max(turn_wait):.2f} s")
lesson_row = rx.run_seed(SEED, THROTTLE_RATE, MAX_ATTEMPTS, TURNS, BASE_DELAY, MAX_DELAY)
print("same numbers as the lesson's run_seed():",
      (lesson_row["failure_rate"], lesson_row["mean_attempts"], lesson_row["mean_wait_s"])
      == (failure_rate, statistics.fmean(turn_attempts), statistics.fmean(turn_wait)))

# %% [markdown]
# **What to notice.** Most turns succeed at once. Each further attempt rescues most of what is left. The measured
# failure rate of one run is close to `p ** n` but not equal to it: a few hundred turns is a small sample of a rare
# event. That is why the next cell repeats the run with several seeds.
#
# ### Attempts and waits, plotted
#
# Left: how many turns needed 1, 2, ... attempts, with the failed turns in a second colour. Right: every recorded
# wait as a dot, by retry number, under the ceiling `min(cap, base x 2 ** k)` that full jitter draws below.

# %%
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.6))
numbers = list(range(1, MAX_ATTEMPTS + 1))
succeeded = [sum(a == n and not f for a, f in zip(turn_attempts, turn_failed)) for n in numbers]
failed = [sum(a == n and f for a, f in zip(turn_attempts, turn_failed)) for n in numbers]
ax1.bar(numbers, succeeded, color=COLOURS[0], label="turn succeeded")
ax1.bar(numbers, failed, bottom=succeeded, color=COLOURS[5], label="turn failed")
for n, s, f in zip(numbers, succeeded, failed):
    ax1.text(n, s + f, str(s + f), ha="center", va="bottom", fontsize=9)
ax1.set_xticks(numbers)
ax1.set_ylim(0, max(x + y for x, y in zip(succeeded, failed)) * 1.12)
ax1.set_xlabel("attempts used by the turn")
ax1.set_ylabel("number of turns")
ax1.set_title(f"Attempts per turn (p = {THROTTLE_RATE}, {TURNS} turns)")
ax1.legend(frameon=False)

spread = random.Random(1)                                        # only to spread the dots sideways
ax2.scatter([k + spread.uniform(-0.18, 0.18) for k, _ in wait_points], [w for _, w in wait_points],
            s=10, alpha=0.5, color=COLOURS[0], label="one recorded wait")
retries = list(range(1, max(2, MAX_ATTEMPTS)))
ceilings = [min(MAX_DELAY, BASE_DELAY * 2 ** (k - 1)) for k in retries]
ax2.step([k - 0.5 for k in retries] + [retries[-1] + 0.5], ceilings + ceilings[-1:], where="post",
         color=COLOURS[5], label="ceiling: min(cap, base x 2^k)")
ax2.set_xticks(retries)
ax2.set_xlabel("retry number within a turn")
ax2.set_ylabel("wait before the retry (s)")
ax2.set_title("Full jitter: waits are uniform below a doubling ceiling")
ax2.legend(frameon=False, loc="upper left")
for ax in (ax1, ax2):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
plt.tight_layout()
plt.show()
for k, ceiling in zip(retries, ceilings):
    seen = [w for kk, w in wait_points if kk == k]
    if seen:
        print(f"retry {k}: ceiling {ceiling:.2f} s | {len(seen):>3} waits, largest {max(seen):.3f} s, mean {statistics.fmean(seen):.3f} s")

# %% [markdown]
# **What to notice.** The bars fall quickly: each attempt is needed by roughly a fraction `p` of the turns that
# needed the one before. On the right, the dots fill the space under the ceiling evenly, and the ceiling doubles. A
# uniform draw has a mean of half its ceiling; the printed means come close where there are many waits, and wander
# at the later retries, where the printed counts are small.
#
# ### Several seeds: how much does the answer move?
#
# One run is one sample. The lesson repeats the run with ten seeds and reports the **range**, not only the mean. With
# the default settings the result must equal the lesson's recorded file.
#
# **Predict first:** can a seed range miss `p ** n` even when the model is correct?
# The range is descriptive, not a calibrated probability interval. Before a fresh run, choose
# the two-sided binomial test and the lesson's three-comparison threshold `0.05 / 3`.

# %%
SEEDS = 10                      # <- edit me

rows = [rx.run_seed(s, THROTTLE_RATE, MAX_ATTEMPTS, TURNS, BASE_DELAY, MAX_DELAY) for s in range(SEEDS)]
rates = [row["failure_rate"] for row in rows]
mean_waits = [row["mean_wait_s"] for row in rows]
predicted = THROTTLE_RATE ** MAX_ATTEMPTS
print(f"predicted p ** n           = {predicted:.4f}")
print(f"measured failure rate      = {statistics.fmean(rates):.4f}  (range over {SEEDS} seeds {min(rates):.4f}-{max(rates):.4f})")
print(f"mean added wait per turn   = {statistics.fmean(mean_waits):.3f} s (range {min(mean_waits):.3f}-{max(mean_waits):.3f})")
print("prediction inside the seed range (descriptive only):", min(rates) <= predicted <= max(rates))
from scipy.stats import binomtest
failures = sum(round(row["failure_rate"] * TURNS) for row in rows)
test = binomtest(failures, SEEDS * TURNS, predicted, alternative="two-sided")
print(f"pooled failures: {failures}/{SEEDS * TURNS}; binomial p-value: {test.pvalue:.6f}; reject: {test.pvalue < 0.05 / 3}")
print(f"probability of zero pooled failures under this model: {(1 - predicted)**(SEEDS * TURNS):.7f}")

fig, ax = plt.subplots(figsize=(6.5, 2.6))
ax.scatter(rates, [0] * len(rates), s=60, color=COLOURS[0], alpha=0.6, label="one seed", zorder=3)
ax.axvline(predicted, color=COLOURS[5], label=f"predicted p^n = {predicted:.4f}")
ax.axvline(statistics.fmean(rates), color=COLOURS[0], linestyle="--", label=f"mean of seeds = {statistics.fmean(rates):.4f}")
ax.set_yticks([])
ax.set_xlabel("failure rate of a turn")
ax.set_title(f"{SEEDS} seeds x {TURNS} turns, p = {THROTTLE_RATE}, n = {MAX_ATTEMPTS}")
ax.legend(frameon=False, fontsize=8, loc="upper right")
for side in ("top", "right", "left"):
    ax.spines[side].set_visible(False)
plt.show()

recorded_file = EVIDENCE / f"retry_{THROTTLE_RATE}.json"
same_setup = (MAX_ATTEMPTS, TURNS, SEEDS, BASE_DELAY, MAX_DELAY) == (4, 400, 10, 0.5, 8.0)
if recorded_file.is_file() and same_setup:
    recorded = json.loads(recorded_file.read_text())
    print(f"lesson's recorded run ({recorded_file.name}): failure rate {recorded['failure_rate_mean']:.4f} "
          f"(range {recorded['failure_rate_min']:.4f}-{recorded['failure_rate_max']:.4f}), "
          f"mean wait {recorded['mean_wait_s_mean']:.3f} s")
    print("this notebook agrees with the recorded run:",
          abs(recorded["failure_rate_mean"] - statistics.fmean(rates)) < 1e-12
          and abs(recorded["mean_wait_s_mean"] - statistics.fmean(mean_waits)) < 1e-12)
else:
    print("(no recorded lesson run for these settings; the lesson recorded p = 0.1, 0.3 and 0.5 with the defaults)")

# %% [markdown]
# **What to notice.** The range describes these seeds. It need not contain the prediction: at a low throttle
# rate, zero failures across every seed can be quite likely. The binomial test assesses the pooled count under
# independent turns; a non-rejection does not prove independence. Real throttling can arrive in bursts, so
# real failure rates can differ from `p ** n`. A burst model needs its own experiment.

# %% [markdown]
# ## 7. The cost worksheet
#
# The lesson's `cost_worksheet.py` (section 6.6) estimates one month of the question-answering application, line by
# line: quantity times unit price. Every price is a parameter read from a file.
#
# **The prices here are the lesson's dated example values**, from
# `code/cloud/enterprise/prices_example_us_east_1_2026-12-08.json`. They are not live prices. For a real estimate, look
# each one up on the page named in that file, and write down the date.
#
# You edit the **workload**: how many requests arrive per day, and how many tokens one model call reads and writes.
#
# **Say it aloud:** "Tokens per month are requests per day, times days, times model calls per request, times tokens
# per call."
#
# **Predict first:** which line will be the largest: Lambda, the database, or the model's tokens?

# %%
REQUESTS_PER_DAY = 1000         # <- edit me
INPUT_TOKENS_PER_CALL = 600     # <- edit me: system prompt + tool list + history + question
OUTPUT_TOKENS_PER_CALL = 150    # <- edit me
MODEL_CALLS_PER_REQUEST = 1.3   # <- edit me: some requests use a tool, which needs a second call

price_path = ENT / "prices_example_us_east_1_2026-12-08.json"
PRICES = cw.load_prices(price_path)
raw_prices = json.loads(price_path.read_text())
print("price file:", price_path.name, "| read on:", raw_prices["looked_up_on"], "| the lesson's example values")
for key in ("bedrock_input_per_million_tokens", "bedrock_output_per_million_tokens"):
    print(f"  {key:<36} {PRICES[key]} {raw_prices[key]['unit']}")

workload = cw.Workload(requests_per_day=REQUESTS_PER_DAY, input_tokens_per_call=INPUT_TOKENS_PER_CALL,
                       output_tokens_per_call=OUTPUT_TOKENS_PER_CALL, model_calls_per_request=MODEL_CALLS_PER_REQUEST)
estimate = cw.estimate(workload, PRICES)
calls = REQUESTS_PER_DAY * workload.days * MODEL_CALLS_PER_REQUEST
print(f"\nby hand: {REQUESTS_PER_DAY} x {workload.days} days x {MODEL_CALLS_PER_REQUEST} calls = {calls:,.0f} model calls; "
      f"x {INPUT_TOKENS_PER_CALL} = {calls * INPUT_TOKENS_PER_CALL:,.0f} input tokens\n")
print(estimate.table())
model_cost = sum(l.cost for l in estimate.lines if l.item.startswith("Bedrock"))
print(f"\nthe model's tokens are {100 * model_cost / estimate.total:.0f}% of the total; "
      f"cost per request = {estimate.total / (REQUESTS_PER_DAY * workload.days):.5f} USD")

lesson_total = Decimal(re.search(r"^TOTAL\s+([\d.]+)$", LESSON.read_text(), re.M).group(1))
if workload == cw.Workload():
    print(f"lesson's printed total: {lesson_total} | this notebook: {estimate.total:.2f} | agree:",
          abs(lesson_total - estimate.total) < Decimal("0.005"))
else:
    print(f"(you edited the workload; the lesson's total for its default workload is {lesson_total})")

# %% [markdown]
# **What to notice.** With the default workload the model's tokens are most of the bill, and the **output** tokens
# cost more than the input tokens although there are far fewer of them, because one output token has a higher price. Everything else
# (the API, Lambda, the database, the logs) is small next to them. So the levers are: shorter answers, a shorter
# prompt, fewer second calls, or a cheaper model.
#
# ### The same worksheet at three volumes
#
# Some lines do not depend on traffic at all: an alarm or an encryption key costs the same in a quiet month. The
# chart groups the lines into four kinds and shows each volume as shares of its own total.
#
# **Predict first:** at one tenth of the traffic, does the fixed part matter more or less?

# %%
FIXED = {"DynamoDB storage", "CloudWatch alarms", "KMS customer managed key"}


def grouped(w):
    groups = {"Bedrock input tokens": Decimal(0), "Bedrock output tokens": Decimal(0),
              "other, per request": Decimal(0), "fixed per month": Decimal(0)}
    for line in cw.estimate(w, PRICES).lines:
        key = line.item if line.item in groups else "fixed per month" if line.item in FIXED else "other, per request"
        groups[key] += line.cost
    return groups


volumes = [max(1, REQUESTS_PER_DAY // 10), REQUESTS_PER_DAY, REQUESTS_PER_DAY * 10]
tables = []
for volume in volumes:
    w = cw.Workload(requests_per_day=volume, input_tokens_per_call=INPUT_TOKENS_PER_CALL,
                    output_tokens_per_call=OUTPUT_TOKENS_PER_CALL, model_calls_per_request=MODEL_CALLS_PER_REQUEST)
    tables.append(grouped(w))

fig, ax = plt.subplots(figsize=(8, 3.8))
labels = [f"{v:,} requests/day\n{sum(t.values()):,.2f} USD/month" for v, t in zip(volumes, tables)]
bottom = [0.0] * len(volumes)
for i, name in enumerate(tables[0]):
    shares = [100 * float(t[name] / sum(t.values())) for t in tables]
    ax.bar(labels, shares, bottom=bottom, color=COLOURS[i], edgecolor="white", label=name, width=0.6)
    for x, (b, s) in enumerate(zip(bottom, shares)):
        if s >= 6:
            ax.text(x, b + s / 2, f"{s:.0f}%", ha="center", va="center", color="white", fontsize=9)
    bottom = [b + s for b, s in zip(bottom, shares)]
ax.set_ylabel("share of the monthly total (%)")
ax.set_title("Where the money goes, at three volumes (lesson's dated example prices)")
ax.legend(frameon=False, fontsize=8, bbox_to_anchor=(1.01, 1), loc="upper left")
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
plt.tight_layout()
plt.show()
for volume, t in zip(volumes, tables):
    total = sum(t.values())
    print(f"{volume:>7,} requests/day: total {total:>8.2f} USD | fixed {t['fixed per month']:.2f} USD = "
          f"{100 * t['fixed per month'] / total:.1f}% | per request {total / (volume * 30):.5f} USD")

# %% [markdown]
# **What to notice.** The fixed part is the same number of dollars at every volume, so its share shrinks as traffic
# grows and the cost per request falls towards the pure per-request cost. At low traffic the fixed lines are a visible
# slice. This is the general shape of serverless costs: a small floor, then a straight line.

# %% [markdown]
# ## 8. Try it
#
# Each exercise says what to change. Write your prediction in one sentence first, then run the answer cell below it.
#
# 1. **SCP.** Add `eu-west-1` to the approved Regions. Is `s3:CreateBucket` in `eu-west-1` now allowed in `dev`? And in
#    `sandbox-alice`, is `ec2:RunInstances` allowed if you attach `FullAWSAccess` to the account itself?
# 2. **OIDC.** Write a trust policy that lets in the `prod` and `stage` environments of one repository and nothing
#    else, without a wildcard.
# 3. **CODEOWNERS.** Move the line `*  @acme/platform-team` to the **end** of the file. Who owns
#    `terraform/environments/prod/main.tf` now?
# 4. **Retries.** With a throttle rate of 0.5, how many attempts are needed to bring the predicted failure rate
#    under one in a hundred?
# 5. **Cost.** Halve the output tokens per call, then instead halve the input tokens per call. Which saves more?

# %% [markdown]
# **Answer 1.** The Region change removes the `Deny`, so `dev` is allowed. The sandbox is not fixed by the account's
# own SCP: the **OU** level still has no SCP that allows `ec2`, and every level must allow.

# %%
saved_regions = list(APPROVED_REGIONS)
APPROVED_REGIONS.append("eu-west-1")                             # REGION_LOCK holds this same list object
_ = walk(build_org(), REQUEST)
APPROVED_REGIONS[:] = saved_regions                              # put the original list back
_ = walk(build_org(), {"account": "sandbox-alice", "identity_policy": WIDE, "action": "ec2:RunInstances",
                   "context": {"aws:RequestedRegion": "us-east-1"}})

# %% [markdown]
# **Answer 2.** `StringEquals` with a **list** of exact subjects: any listed value may match, and nothing else does.

# %%
two_envs = ot.github_trust_policy(ACCOUNT_ID, ["repo:acme/platform-infra:environment:prod",
                                               "repo:acme/platform-infra:environment:stage"])
for suffix in ("environment:prod", "environment:stage", "environment:dev", "pull_request", "ref:refs/heads/main"):
    print(f"{suffix:<22} {ot.check_claims(two_envs, ot.example_claims(sub_suffix=suffix), PROVIDER).allowed}")
print("audit:", ot.audit_trust_policy(two_envs) or "no known mistake found")

# %% [markdown]
# **Answer 3.** The last matching line wins, and `*` matches everything. At the end of the file it overrides every
# specific rule: the security team silently drops out of production reviews.

# %%
lines = codeowners_text.splitlines()
star = next(line for line in lines if line.startswith("*"))
moved_rules = rt.parse_codeowners("\n".join([line for line in lines if line != star] + [star]))
path = "terraform/environments/prod/main.tf"
print("original file  :", rt.owners_for(path, RULES))
print("star moved last:", rt.owners_for(path, moved_rules))

# %% [markdown]
# **Answer 4.** Solve `0.5 ** n < 0.01` by trying each `n`, then check the answer with the experiment.

# %%
n = 1
while 0.5 ** n >= 0.01:
    n += 1
print("attempts needed:", n, "| predicted failure rate:", 0.5 ** n)
check = [rx.run_seed(s, 0.5, n, 400, 0.5, 8.0) for s in range(10)]
print(f"measured over 10 seeds: mean {statistics.fmean(r['failure_rate'] for r in check):.4f}, "
      f"mean added wait per turn {statistics.fmean(r['mean_wait_s'] for r in check):.2f} s")
fewer = [rx.run_seed(s, 0.5, 4, 400, 0.5, 8.0) for s in range(10)]
print(f"with 4 attempts       : mean {statistics.fmean(r['failure_rate'] for r in fewer):.4f}, "
      f"mean added wait per turn {statistics.fmean(r['mean_wait_s'] for r in fewer):.2f} s")

# %% [markdown]
# **Answer 5.** Compare the two totals with the unchanged one. The saving of each change is the difference.

# %%
base_total = cw.estimate(cw.Workload(), PRICES).total
half_out = cw.estimate(cw.Workload(output_tokens_per_call=75), PRICES).total
half_in = cw.estimate(cw.Workload(input_tokens_per_call=300), PRICES).total
print(f"unchanged          : {base_total:.2f} USD/month")
print(f"half the output    : {half_out:.2f} USD/month, saves {base_total - half_out:.2f}")
print(f"half the input     : {half_in:.2f} USD/month, saves {base_total - half_in:.2f}")
print("halving the output saves more:", base_total - half_out > base_total - half_in)

# %% [markdown]
# ## 9. Proof: no network connection was attempted, and nothing is left behind
#
# The last cell prints the guard's list of attempts since the self-test (it must be empty), checks that `boto3` still
# holds the dummy key, restores the socket functions, lists every file this notebook created (all inside the scratch
# folder), deletes that folder and checks that it is gone.

# %%
print("network attempts since the self-test:", len(ATTEMPTS), ATTEMPTS)
assert not ATTEMPTS, "something tried to open a network connection"
final = boto3.Session().get_credentials()
print("credentials at the end              :", final.access_key, "via", final.method)
assert final.access_key == "testing"

socket.socket.connect, socket.socket.connect_ex = _ORIGINAL["connect"], _ORIGINAL["connect_ex"]
socket.create_connection, socket.getaddrinfo = _ORIGINAL["create_connection"], _ORIGINAL["getaddrinfo"]
print("socket functions restored           :", socket.create_connection is _ORIGINAL["create_connection"])

written = sorted(str(p.relative_to(SCRATCH)) for p in SCRATCH.rglob("*") if p.is_file())
print("files this notebook created (all in the scratch folder):", written)
shutil.rmtree(SCRATCH)
print("scratch folder still exists         :", SCRATCH.exists())
assert not SCRATCH.exists()
