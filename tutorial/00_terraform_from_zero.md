# Day 0 course: Terraform from zero — infrastructure as code, one block at a time

> **Level:** 101 → 301. Assumes [Git for teams and enterprises](00_git_for_teams_and_enterprises.md) and [AWS from zero](00_aws_from_zero.md), or the short re-teaching in §0.3 below. You need a terminal and the [Python primer](00_primer_python.md) level of Python: functions, dictionaries, lists, `for` loops and `print`.
> **Goal:** read, write, plan, apply and repair Terraform configurations; explain what Terraform compares, in what order it acts, and where its records live; predict a plan before Terraform prints it; and keep secrets and state safe on AWS.
> **Code:** [Terraform course folder](../code/cloud/terraform/): `tf_steps.py` (the Python teaching model, with named items), `tf_record.py` (records real Terraform transcripts in a temporary directory), `test_tf_steps.py`, and real `.tf` configurations under `examples/`, `modules/` and `environments/`. · notebook: [notebooks/nb00p_terraform_from_zero.ipynb](../notebooks/nb00p_terraform_from_zero.ipynb)
> **Time:** about 18–24 hours over two to three weeks: 6 hours for the model and HCL (§1–§3), 6 hours for providers, workflow, state and variables (§4–§7), 6 hours for meta-arguments, modules, environments and AWS (§8–§11), and the rest for testing, secrets, failure recovery, the comparison and the experiment.

Terraform is a program that reads text files describing the infrastructure you want, compares that description with what it remembers creating, and then makes the smallest set of changes that brings the real world into line. This course teaches that sentence one word at a time. You will build the comparison in Python first, so that nothing Terraform prints is a mystery. Then you will run the real Terraform CLI on configurations that touch only files in a temporary folder, and check that your Python model predicted every plan.

## 0. How to work through this course

### 0.1 Labels: what is real and what is a model

Every output in this course carries one of these labels. Read the label before you read the output.

- **[run here]** — real output. It was produced on 2026-12-08 on a Linux laptop. Two kinds of program produced it:
  - the Python teaching model `tf_steps.py`, which is **not Terraform** but a small program that imitates Terraform's decisions so you can read every line of the logic;
  - the real **Terraform CLI v1.17.3** (`/usr/bin/terraform`), run by `tf_record.py` inside a temporary directory, with only the `hashicorp/local` and `hashicorp/random` providers and the built-in `terraform_data` resource. These create files and random values on the local disk and nothing else. Every transcript is saved under the evidence folder (local/historical artifact omitted).
- **[from docs]** — a fact taken from official documentation, with the link. All documentation links were opened on 2026-12-08.
- **(unverified)** — a claim I could not confirm against a primary source. It is listed again under "Unverified claims" in the Sources section.
- **(my estimate)** — a judgment, not a measurement.

The AWS configurations in §9–§13 are different. They were formatted with `terraform fmt`, initialised with `terraform init -backend=false` (which downloads the AWS provider from the public registry and contacts no AWS service) and checked with `terraform validate`, which "does not validate remote services, such as remote state or provider APIs" [from docs, 2026-12-08](https://developer.hashicorp.com/terraform/cli/commands/validate). Three of the eight saved validate runs did not reach the configuration at all, because the provider download failed on the recording machine; §12 names them, and §14.3 reads one of those errors line by line. They were **never planned or applied**. No command in this course contacted AWS. When the course shows what an AWS plan looks like, it reads the plan grammar from the real local runs and from the documentation; it never pastes an invented AWS plan.

The table below is not typed by hand. A script reads the sixteen saved transcripts (one `init` and one `validate` for each of the eight AWS configurations) and prints the exit code each one ends with. A configuration counts as validated only when both commands ended with exit code 0.

**[run here]** `OMP_NUM_THREADS=4 .venv/bin/python code/cloud/terraform/tf_steps.py --validate-table runs/terraform_from_zero_20261208/cli/validate_aws`

| Configuration | `init -backend=false` | `validate` | Result | What the saved transcript shows |
|---|---|---|---|---|
| `modules/secure_bucket` | exit code 0 | exit code 0 | validated | `Success! The configuration is valid.` |
| `examples/11_two_buckets` | exit code 0 | exit code 0 | validated | `Success! The configuration is valid.` |
| `examples/12_aws_vpc_bucket_role` | exit code 0 | exit code 0 | validated | `Success! The configuration is valid.` |
| `examples/13_s3_backend` | exit code 0 | exit code 1 | FAILED | `Error: registry.terraform.io/hashicorp/aws: the cached package for registry.terraform.io/hashicorp/aws 6.75.0 ...` |
| `examples/14_secrets` | exit code 0 | exit code 1 | FAILED | `Error: registry.terraform.io/hashicorp/aws: the cached package for registry.terraform.io/hashicorp/aws 6.75.0 ...` |
| `environments/dev` | exit code 1 | exit code 1 | FAILED | `Error: Failed to install provider` |
| `environments/stage` | exit code 0 | exit code 0 | validated | `Success! The configuration is valid.` |
| `environments/prod` | exit code 0 | exit code 0 | validated | `Success! The configuration is valid.` |

5 of 8 configurations validated; 3 failed.

Read one row aloud: "examples 13, S3 backend: init ended with exit code 0, validate ended with exit code 1, so it failed." Whenever this lesson says a configuration validated, this table is the evidence, and the tests compare the lesson's sentences with it.

Every `.tf` file in the course folder is also parsed by `python-hcl2` in the tests, so a typing mistake in a quoted file fails the test suite even on a machine without Terraform.

### 0.2 Running things

Run every command from the repository root. The Python items need no network:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/cloud/terraform/tf_steps.py --list
OMP_NUM_THREADS=4 .venv/bin/python code/cloud/terraform/tf_steps.py --item first-plan
```

`--item NAME` runs one named example and prints exactly what the lesson shows. `--show` prints the item's code instead of running it. The real Terraform runs need the Terraform CLI and a network connection the first time, because `terraform init` downloads providers from the public registry:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/cloud/terraform/tf_record.py --list
OMP_NUM_THREADS=4 .venv/bin/python code/cloud/terraform/tf_record.py --scenario first_run --out work/day0/terraform/transcripts
```

`tf_record.py` copies the examples into a fresh temporary directory, runs Terraform there, writes one transcript file per command into `--out`, and deletes the temporary directory. It sets dummy AWS variables (`AWS_ACCESS_KEY_ID=testing` and so on) and points every AWS and Terraform configuration file at an empty file, so a real credential on your machine can never be read. Set `TF_PLUGIN_CACHE_DIR` to a folder of your own if you want provider downloads reused between runs.

Your own work goes in `work/day0/terraform/`: your log `work/day0/terraform/log.md`, your transcripts and your experiment. The author's transcripts are evidence for the lesson, not answers to copy.

### 0.3 What this course assumes, re-taught in brief

From [Git for teams and enterprises](00_git_for_teams_and_enterprises.md) you need three ideas. A **commit** is a saved snapshot of files with a message. A **pull request** is a proposal to merge one branch into another, which other people review before it is merged. A file listed in **`.gitignore`** is never added to the repository by accident. If these are new, read the [Git primer](00_primer_git.md) first.

From [AWS from zero](00_aws_from_zero.md) you need four ideas. An **AWS account** is a container for resources and bills. A **region** such as `us-east-1` is a geographic location holding AWS data centres. An **IAM role** is an identity with permissions that a person or service can assume for a short time, receiving temporary credentials. An **ARN** (Amazon Resource Name) is the unique name of an AWS resource, such as `arn:aws:s3:::my-bucket`; say it aloud as "A-R-N, a-w-s, s-3, colon colon colon, my bucket".

The final lesson of this section, [AWS, Terraform and Git for an enterprise](00_aws_terraform_git_enterprise.md), assumes this one. §16 builds the bridge.

### 0.4 Reading route

1. [The problem: clicking cannot be reviewed, repeated or undone](#1-the-problem-clicking-cannot-be-reviewed-repeated-or-undone)
2. [Terraform's model, built in Python](#2-terraforms-model-built-in-python)
3. [HCL read aloud](#3-hcl-read-aloud)
4. [Providers, the registry, versions and the lock file](#4-providers-the-registry-versions-and-the-lock-file)
5. [The workflow: init, fmt, validate, plan, apply, destroy](#5-the-workflow-init-fmt-validate-plan-apply-destroy)
6. [Your first real run: a checklist that costs nothing](#6-your-first-real-run-a-checklist-that-costs-nothing)
7. [State in depth](#7-state-in-depth)
8. [Variables, tfvars, environment variables and precedence](#8-variables-tfvars-environment-variables-and-precedence)
9. [Expressions and meta-arguments](#9-expressions-and-meta-arguments)
10. [Modules](#10-modules)
11. [Environments: directories or workspaces](#11-environments-directories-or-workspaces)
12. [AWS with Terraform](#12-aws-with-terraform)
13. [Testing and quality](#13-testing-and-quality)
14. [Secrets](#14-secrets)
15. [Failure modes and recovery](#15-failure-modes-and-recovery)
16. [Terraform, OpenTofu, CloudFormation, CDK and Pulumi](#16-terraform-opentofu-cloudformation-cdk-and-pulumi)
17. [The bridge: Git as the control plane for infrastructure](#17-the-bridge-git-as-the-control-plane-for-infrastructure)

Each concept follows the same pattern: a plain statement with every new word defined; a **Say it aloud** line; **How to think**, the questions an experienced engineer asks in order; a worked example; Python and the matching HCL or CLI; a **common mistake** with its real error message; and a **Check yourself** item with a worked solution behind a fold. Try each Check yourself on paper before you open the solution.

### 🧠 Think: the question behind this course

Why should a text file, and not a person at a web console, decide what infrastructure exists? Kief Morris (2016, first edition of *Infrastructure as Code*; edition details unverified) is the standard book-length treatment of the question. The case in one sentence: if a system can be rebuilt from definitions kept under version control, then every change can be reviewed, repeated and reversed like any other code change. Terraform's own documentation says its "configuration files are declarative, meaning that they describe the end state of your infrastructure" [from docs, 2026-12-08](https://developer.hashicorp.com/terraform/intro).

Here is the question this course will answer with a measurement. In §9 you will create three files with `count`, and three identical files with `for_each`, from the list `["alpha", "beta", "gamma"]`. Then you will remove `"alpha"` from the front of the list and ask Terraform for a plan.

How many objects in total will that plan destroy, counting both the `count` files and the `for_each` files, and counting every replacement as one destruction?

Prediction: ____ (write it in your log before continuing, together with one sentence explaining your reasoning)

Do not search for the answer. The course reaches it in §9.2, first with the Python model and then with the real CLI.

## 1. The problem: clicking cannot be reviewed, repeated or undone

### 1.1 Infrastructure, and the trouble with clicking

**Plain statement.** *Infrastructure* means the computers, networks, storage and permissions that software runs on. On AWS, each of these is a *resource*: a thing with a type (an S3 bucket, a VPC, an IAM role), a unique identifier and settings. You can create a resource in three ways: click in the AWS web console, type a command, or describe it in a file and let a tool create it.

Clicking has three faults.

1. **It cannot be reviewed.** A colleague cannot read your clicks before they happen. A change to a firewall rule reaches production without a second pair of eyes.
2. **It cannot be repeated.** To build the same network in a second region, someone must remember every click, in order, with every setting. People forget settings.
3. **It cannot be undone.** The console records some events, but it does not record the intended state. To return to last Tuesday's network, you must know what last Tuesday's network was.

**Infrastructure as code** (IaC) fixes all three by moving the description into text files kept in Git. A pull request shows the change before it happens (review). Running the same files in another account builds the same thing (repeat). Reverting the commit and running the tool again moves the infrastructure back (undo), within limits §15 explains. Terraform describes itself as "an infrastructure as code tool that lets you build, change, and version cloud and on-prem resources safely and efficiently" [from docs, 2026-12-08](https://developer.hashicorp.com/terraform/intro).

**Say it aloud.** "Infrastructure as code: the desired infrastructure is written in files under version control, and a tool makes reality match the files."

**How to think.** When someone proposes a change to infrastructure, ask, in order:
1. Where is the change written down? (A file in a pull request, or a memory of clicks?)
2. Who reviewed it before it happened?
3. Could I build the same thing again from the files alone?
4. If it goes wrong, what do I revert, and what will the tool do when I revert it?

### 1.2 Imperative and declarative

**Plain statement.** An *imperative* program is a list of steps: "create bucket `logs`; turn on versioning." A *declarative* description states the end result: "a bucket called `logs` exists, with versioning on." A declarative tool needs a second part, a *reconciler*: a program that compares the description with the world and decides which steps to take. Terraform is a reconciler for declarative files.

The difference matters most on the second run. Running an imperative script twice repeats its steps, and the second "create" fails because the thing already exists. Running a reconciler twice does nothing the second time, because the world already matches. An operation that has the same effect however many times you run it is called *idempotent*; say "eye-dem-POH-tent".

**Say it aloud.** "Imperative says how; declarative says what. A reconciler turns what into how by comparing the description with the world."

**How to think.** Faced with any automation script, ask: what happens if I run it twice? What happens if someone changed the world by hand in between? A declarative tool should answer "nothing" and "it puts it back".

**Worked example.** Start with an empty world. The imperative script creates `logs`, then sets its versioning. Run 1 succeeds. Run 2 tries to create `logs` again and fails with an "already exists" error. Now describe the desired world instead: buckets `logs` and `data`, both versioned. The reconciler looks at the world after run 1: `logs` exists and matches, `data` is missing. It creates `data`. Its second pass finds nothing to do. Then someone turns off versioning on `logs` by hand. The third pass notices the difference and updates `logs`.

**Python check.** Item `imperative-vs-declarative`:

```python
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
```

**[run here]** `OMP_NUM_THREADS=4 .venv/bin/python code/cloud/terraform/tf_steps.py --item imperative-vs-declarative`

```text
after run 1: {'logs': {'versioning': True}}
run 2 failed: BucketAlreadyExists: logs
reconcile 1: ['create data']
reconcile 2: ['no changes']
reconcile 3: ['update logs']
```

Read the output line by line. "after run 1" shows one versioned bucket. "run 2 failed" is the imperative script's weakness. "reconcile 1" creates only what is missing; "reconcile 2" finds no changes, which is idempotence; "reconcile 3" repairs the hand-made change, which Terraform calls *drift* (§2.6).

The same desired state in Terraform's language, HCL, is two short blocks. This snippet is parsed by the tests but not planned; §12 builds a complete, validated S3 configuration.

```hcl
resource "aws_s3_bucket" "logs" {
  bucket = "example-org-logs"
}

resource "aws_s3_bucket_versioning" "logs" {
  bucket = aws_s3_bucket.logs.id

  versioning_configuration {
    status = "Enabled"
  }
}
```

**Common mistake.** Writing a declarative file and then treating it as a script: for example, deleting a resource from the file "to stop it for a while". A reconciler reads a missing description as "this should not exist" and destroys the resource. In the Python model, `reconcile` deletes every bucket that is in the world but not in `desired`. You will see the real Terraform version of this, "will be destroyed", in §2.7.

**Check yourself 1.2.** In the Python example, suppose that after "reconcile 3" you remove `"data"` from `desired` and call `reconcile` again. What does it print, and what is left in `world`?

<details><summary>Solution</summary>

It prints `['delete data']`. The loop over `desired` finds `logs` matching (versioning is `True` again after reconcile 3), so it adds nothing. The second loop finds `data` in `world` but not in `desired` and deletes it. `world` is left as `{'logs': {'versioning': True}}`. The point: removing a description is an instruction to destroy.
</details>

## 2. Terraform's model, built in Python

This section builds a **teaching model** of Terraform in about 550 lines of Python (the model itself; the rest of the file is the lesson's runnable items): [`tf_steps.py`](../code/cloud/terraform/tf_steps.py). It is not Terraform and it does not talk to any provider. It exists so that you can read every decision Terraform makes as ordinary code, predict a plan, and then check your prediction against the real CLI. §2.8 shows that, on the seven scenarios this course uses, the model's plans and the real Terraform v1.17.3 plans agree headline for headline.

### 2.1 Three things that must not be confused: configuration, state, real world

**Plain statement.** Terraform keeps three separate pictures of your infrastructure.

1. The **configuration** (also called *desired state*): the `.tf` files you write. They say what should exist.
2. The **state**: Terraform's own record of what it created, saved by default in a JSON file named `terraform.tfstate`. Terraform "uses your workspace's state to map real world resources to your configuration, keep track of metadata", and to improve performance [from docs, 2026-12-08](https://developer.hashicorp.com/terraform/language/state).
3. The **real world**: the objects that actually exist at AWS, or, in this course's real runs, the files that actually exist on disk.

Each resource in the configuration has an **address**, written `TYPE.NAME`, such as `local_file.greeting`. The state maps each address to the identifier of one real object. Without state, Terraform could not tell "the bucket I created last week" from "a bucket someone else created by hand".

**Say it aloud.** "Configuration is what I want. State is what Terraform remembers. The real world is what exists. A plan compares the first with the second, after checking the second against the third."

**How to think.** When Terraform surprises you, ask which of the three pictures is out of step:
1. Did the configuration change? (`git diff`)
2. Is the state stale or wrong? (`terraform state list`, `terraform state show`)
3. Did the real world change behind Terraform's back? (`terraform plan -refresh-only`)

In the model, the three pictures are three Python values: `config` (a dictionary from address to block), `state` (a dictionary from address to a record with the real object's `id`), and `cloud` (a `FakeCloud` object holding real objects by id).

**Model source** (`tf_steps.py`, `FakeCloud`):

```python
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
```

`FakeCloud` stands in for AWS. It gives each new object an identifier made from its type and a counter (`random_pet-1`, `local_file-2`). Anyone can call `delete` or `update` on it directly, just as a colleague can click in the AWS console. That is how the model creates drift in §2.6.

**Check yourself 2.1.** A colleague deletes a file that Terraform created. Which of the three pictures changed, and which two still say the file exists?

<details><summary>Solution</summary>

The real world changed: the file is gone. The configuration still describes the file, and the state still records its identifier. Only a refresh (reading the real world) reveals the difference. §2.6 runs exactly this case, in Python and with the real CLI.
</details>

### 2.2 References and values known only after apply

**Plain statement.** One resource often needs a value that another resource produces. The greeting file needs the random pet's name; the pet's name does not exist until the pet is created. A **reference** is an expression that names another resource's attribute, such as `random_pet.name.id`. This pet's ID is *unknown* until creation, so Terraform prints it as `(known after apply)`. Other attributes can be known from the configuration before their resource exists.

**Say it aloud.** `random_pet.name.id`: "the id attribute of the random pet resource named name."

In the model, a reference is a `Ref(address, attribute)` object, a string with references inside is a `Template`, and `resolve` turns references into values using state. If the referenced address has not been created yet, or will change during this apply (it is *pending*), `resolve` returns `UNKNOWN`.

**Model source** (`tf_steps.py`, `resolve`):

```python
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
```

Two lessons hide in this short function. First, an unknown part makes the whole string unknown: `"Hello, " + unknown + "!"` is unknown. Second, this model conservatively marks every reference to a pending resource unknown. Real Terraform tracks unknown values per attribute: an update can leave a referenced ID known, so its dependent need not change. Only references to unknown attributes carry that uncertainty forward [from docs, 2026-12-08](https://developer.hashicorp.com/terraform/language/expressions/references#values-not-yet-known). Replacing a resource can make its ID unknown and force a dependent replacement (Check yourself 2.5); an unrelated update need not.

### 2.3 Plan: the comparison

**Plain statement.** A **plan** is the list of actions Terraform proposes: create, update in place, replace, destroy, or nothing. `terraform plan` "reads the current state of any already-existing remote objects to make sure that the Terraform state is up-to-date", compares the configuration to the prior state, and proposes changes [from docs, 2026-12-08](https://developer.hashicorp.com/terraform/cli/commands/plan). The documentation lists the rules [from docs, 2026-12-08](https://developer.hashicorp.com/terraform/language/resources): Terraform "creates resources in the configuration that do not yet exist as real infrastructure objects", "destroys resources that exist in the state but no longer exist in the configuration", "updates any resources in place if their arguments have changed", and "destroys and re-creates resources whose arguments have changed but cannot be updated in-place".

Some arguments can change on a live object (a tag on a bucket). Others cannot (the bucket's name): the provider must destroy the object and create a new one. The provider documentation marks such arguments "Forces new resource". For example, the AWS provider documents `bucket` on `aws_s3_bucket` as "(Optional, Forces new resource) Name of the bucket" [from docs, 2026-12-08](https://github.com/hashicorp/terraform-provider-aws/blob/main/website/docs/r/s3_bucket.html.markdown). The model keeps a small table of such arguments:

```python
SCHEMA = {
    "random_pet": {"force_new": {"length", "prefix", "separator", "keepers"}},
    "random_id": {"force_new": {"byte_length", "keepers"}},
    "local_file": {"force_new": {"filename", "content", "file_permission"}},
    "aws_s3_bucket": {"force_new": {"bucket"}},
}
```

The plan prints each action with a symbol. These are the symbols the real CLI printed in this course's runs; the first four also appear in the plan documentation's example [from docs, 2026-12-08](https://developer.hashicorp.com/terraform/cli/commands/plan#understand-plan-output).

| Symbol | Terraform's words | Meaning | Say it aloud |
|---|---|---|---|
| `+` | create | a new object | "plus, create" |
| `~` | update in-place | change arguments on the existing object | "tilde, update in place" |
| `-` | destroy | remove the object | "minus, destroy" |
| `-/+` | destroy and then create replacement | the old object goes first, then the new one is created | "minus plus, destroy then create" |
| `+/-` | create replacement and then destroy | the new object is created first (`create_before_destroy`, §9.4) | "plus minus, create then destroy" |
| `<=` | read (data resources) | a data source is read (§3.5) | "read" |

Now the model's `plan` function. Read it top to bottom; each line has a reason.

**Model source** (`tf_steps.py`, `diff_args`):

```python
def diff_args(desired, recorded, force_new, ignore=()):
    """Return (changed argument names, the subset that forces replacement)."""
    changed = sorted(k for k in set(desired) | set(recorded)
                     if k not in ignore and desired.get(k) != recorded.get(k))
    forcing = [k for k in changed if k in force_new]
    return changed, forcing
```

**Model source** (`tf_steps.py`, `plan`):

```python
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
```

How the function works, step by step:

1. Moved blocks (§7.6) rename addresses in a copy of state first, so a renamed resource is not mistaken for "one destroyed, one created".
2. It visits resources in dependency order (`topo_order`, §2.7), so that when it reaches the greeting file it already knows the pet is pending.
3. For each address in the configuration but not in state: **create**, and mark it pending.
4. For each address in both: compare the resolved arguments with the recorded arguments. If any changed argument is in `force_new`, the action is **replace** (or `replace_cbd` with `create_before_destroy`), unless `prevent_destroy` forbids it. If arguments changed but none forces replacement: **update**.
5. Every address in state but not in the configuration: **destroy**. This loop reads no `lifecycle` setting, because there is no block left to hold one.

Read steps 4 and 5 together, because they treat `prevent_destroy` differently, as real Terraform does. In step 4 the block exists, so the model reads its `lifecycle` setting and raises `PlanError` instead of planning a replacement. In step 5 the block is gone, its `lifecycle` setting is gone with it, and the model plans the destroy with no error. The recorded state holds no copy of the setting: `prevent_destroy` lives in the configuration only. §9.4 shows the real run of both cases and says what that means for protecting data.

`summary` counts the way Terraform counts: a replacement is one addition plus one destruction.

**Model source** (`tf_steps.py`, `summary`):

```python
def summary(changes):
    """Terraform's count: a replacement is one add plus one destroy."""
    add = sum(c["action"] in ("create", "replace", "replace_cbd") for c in changes)
    change = sum(c["action"] == "update" for c in changes)
    destroy = sum(c["action"] in ("delete", "replace", "replace_cbd") for c in changes)
    return f"Plan: {add} to add, {change} to change, {destroy} to destroy."
```

**Worked example: the first plan.** The configuration has two resources: `random_pet.name` (length 2) and `local_file.greeting`, whose content is `"Hello, " + random_pet.name.id + "!\n"`. State is empty. Predict before you read on: which actions, in which order, and what is the content of the file in the plan?

Both addresses are missing from state, so both are created. The plan prints addresses in alphabetical order, so `local_file.greeting` comes first even though it is created second. The content is unknown, because the pet's name does not exist yet.

**Python check.** Item `first-plan`:

```python
import sys
sys.path.insert(0, 'code/cloud/terraform')
from tf_steps import Ref, Template, plan, render_plan

config = {
    "random_pet.name": {"type": "random_pet", "args": {"length": 2}},
    "local_file.greeting": {"type": "local_file", "args": {
        "filename": "./out/greeting.txt",
        "content": Template("Hello, ", Ref("random_pet.name", "id"), "!\n"),
        "file_permission": "0644"}},
}
state = {}
changes = plan(config, state)
print(render_plan(changes))
print(changes[1]["args"]["content"])
```

**[run here]** `OMP_NUM_THREADS=4 .venv/bin/python code/cloud/terraform/tf_steps.py --item first-plan`

```text
  # local_file.greeting will be created
  + local_file.greeting
  # random_pet.name will be created
  + random_pet.name
Plan: 2 to add, 0 to change, 0 to destroy.
(known after apply)
```

Here is the real Terraform CLI on the same configuration, [`examples/01_first_run/main.tf`](../code/cloud/terraform/examples/01_first_run/main.tf), which §6 walks through block by block:

**[run here]** Terraform v1.17.3, transcript `first_run/04_plan.txt` (local/historical artifact omitted):

```text
$ terraform plan -no-color

Terraform used the selected providers to generate the following execution
plan. Resource actions are indicated with the following symbols:
  + create

Terraform will perform the following actions:

  # local_file.greeting will be created
  + resource "local_file" "greeting" {
      + content              = (known after apply)
      + content_base64sha256 = (known after apply)
      + content_base64sha512 = (known after apply)
      + content_md5          = (known after apply)
      + content_sha1         = (known after apply)
      + content_sha256       = (known after apply)
      + content_sha512       = (known after apply)
      + directory_permission = "0777"
      + file_permission      = "0644"
      + filename             = "./out/greeting.txt"
      + id                   = (known after apply)
    }

  # random_pet.name will be created
  + resource "random_pet" "name" {
      + id        = (known after apply)
      + length    = 2
      + separator = "-"
    }

Plan: 2 to add, 0 to change, 0 to destroy.

Changes to Outputs:
  + greeting_path = "./out/greeting.txt"
  + pet           = (known after apply)

─────────────────────────────────────────────────────────────────────────────

Note: You didn't use the -out option to save this plan, so Terraform can't
guarantee to take exactly these actions if you run "terraform apply" now.
[exit code 0]
```

**Reading the real plan line by line.** Read every plan this way, including AWS plans:

1. `Resource actions are indicated with the following symbols:` then a legend containing only the symbols this plan uses. Here: `+ create`.
2. `# local_file.greeting will be created` is the **headline**: address, then action. Read every headline before any detail. The headlines are the plan; the rest is evidence.
3. `+ resource "local_file" "greeting" {` repeats the action symbol and the resource type and name.
4. Each attribute line: `+ filename = "./out/greeting.txt"` is a value Terraform already knows; `(known after apply)` is a value it will learn only from the provider during apply. The content is unknown because it refers to the pet.
5. Attributes you did not set appear with provider defaults. Here `directory_permission = "0777"` is the local provider's default for any directory it creates; the configuration sets `file_permission = "0644"` deliberately, because the default for the file is also `"0777"` (readable, writable and executable by everyone). The author checked that default **[run here]** by deleting the `file_permission` line from an applied copy: the next plan showed `~ file_permission = "0644" -> "0777" # forces replacement` (transcript (local/historical artifact omitted)).
6. `Plan: 2 to add, 0 to change, 0 to destroy.` is the summary. Check it against the headlines.
7. `Changes to Outputs:` lists output values (§8.5) that will change.
8. The final note says the plan was not saved with `-out`; §5 explains why saved plans matter.

The model printed the same two headlines and the same summary line. It did not print attribute values, because it has no provider schema with defaults; that is the main thing the model leaves out.

**Common mistake: reading only the summary line.** "1 to add, 0 to change, 1 to destroy" looks harmless. It can mean "replace the production database". Always read the headlines, and search the plan for `must be replaced` and `will be destroyed` before you approve it.

**Check yourself 2.3.** In the model, state contains `random_pet.name` with arguments `{"length": 2}`. You change the configuration to `{"length": 3}`. Which action does `plan` return, and why?

<details><summary>Solution</summary>

`replace`. `diff_args` finds `length` changed, and `length` is in `SCHEMA["random_pet"]["force_new"]`, so `forcing` is non-empty. With no `create_before_destroy`, the action is `replace`, printed as `-/+` with "must be replaced". The summary counts it as one to add and one to destroy.
</details>

### 2.4 Apply: carrying out the plan

**Plain statement.** `terraform apply` "executes the actions proposed in a Terraform plan". Without a saved plan, Terraform "automatically creates a new execution plan as if you had run" `terraform plan`, shows it, and asks for approval; `-auto-approve` "skips interactive approval of the plan before applying" [from docs, 2026-12-08](https://developer.hashicorp.com/terraform/cli/commands/apply). Apply creates objects in dependency order, records each new object's identifier in state, and resolves references from state as it goes, so the greeting file is written with the real pet name.

**Model source** (`tf_steps.py`, `apply`):

```python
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
```

Notice four things in `apply`:

1. Moves only rewrite state; no real object is touched.
2. Destroys of removed resources run first, in `destroy_order`: the reverse of the dependency order recorded in state (§2.7). An earlier draft of this model destroyed them in reverse alphabetical order; the test `test_destroy_runs_in_reverse_dependency_order` failed, because it destroyed the pet before the file that depended on it. A test that can fail found a real ordering bug.
3. Creates and updates run in dependency order. When the greeting file is reached, `resolve(..., set())` is called with no pending addresses, because the pet now exists in state.
4. For `replace`, the old object is deleted before the new one is created. For `replace_cbd`, the new object is created first, and the old one, which Terraform calls the *deposed* object, is deleted afterwards.

**Python check.** Item `first-apply`:

```python
import sys
sys.path.insert(0, 'code/cloud/terraform')
from tf_steps import FakeCloud, Ref, Template, apply, plan, render_plan

config = {
    "random_pet.name": {"type": "random_pet", "args": {"length": 2}},
    "local_file.greeting": {"type": "local_file", "args": {
        "filename": "./out/greeting.txt",
        "content": Template("Hello, ", Ref("random_pet.name", "id"), "!\n"),
        "file_permission": "0644"}},
}
state, cloud = {}, FakeCloud()
for line in apply(plan(config, state), config, state, cloud):
    print(line)
print("state:", {a: r["id"] for a, r in state.items()})
print("file content in the cloud:", repr(cloud.read(state["local_file.greeting"]["id"])["content"]))
print(render_plan(plan(config, state)))
```

**[run here]** `OMP_NUM_THREADS=4 .venv/bin/python code/cloud/terraform/tf_steps.py --item first-apply`

```text
random_pet.name: Creation complete [id=random_pet-1]
local_file.greeting: Creation complete [id=local_file-2]
state: {'random_pet.name': 'random_pet-1', 'local_file.greeting': 'local_file-2'}
file content in the cloud: 'Hello, pet-1!\n'
No changes. Your infrastructure matches the configuration.
```

The model created the pet first (`random_pet-1`), then the file (`local_file-2`). The file's content in the fake cloud contains the pet's computed name. The final plan reports no changes: configuration, state and real world agree.

The real CLI, same configuration, `terraform apply -auto-approve`:

**[run here]** Terraform v1.17.3, transcript `first_run/05_apply.txt` (local/historical artifact omitted) (excerpt: some lines omitted):

```text
random_pet.name: Creating...
random_pet.name: Creation complete after 0s [id=known-gobbler]
local_file.greeting: Creating...
local_file.greeting: Creation complete after 0s [id=9d52e6aa8a1fa39b7d3900551c3c9d2b5047680f]

Apply complete! Resources: 2 added, 0 changed, 0 destroyed.

Outputs:

greeting_path = "./out/greeting.txt"
pet = "known-gobbler"
[exit code 0]
```

The full transcript first repeats the plan from §2.3; only the apply part is shown here. Terraform created `random_pet.name` and waited for it to finish before creating `local_file.greeting`, because the file's content refers to the pet. The real pet name, `known-gobbler`, was chosen at random; your run will print a different name. The order is the same in every run.

**What this costs and how to undo it.** These two resources are a random value held only in the state file, and one text file in `out/`. They cost nothing. `terraform destroy` removes both (§2.7).

### 2.5 Replacement: a change that cannot happen in place

**Worked example.** Change `"Hello"` to `"Goodbye"` in the greeting file's content. Before reading on, predict the plan: which resource changes, with which symbol, and what does the summary say?

The pet's arguments did not change, so the pet stays. The file's `content` changed, and the local provider cannot edit a file's content in place: `content` forces replacement.

**Python check.** Item `edit-replace`:

```python
import sys
sys.path.insert(0, 'code/cloud/terraform')
from tf_steps import FakeCloud, Ref, Template, apply, plan, render_plan

def make_config(word):
    return {
        "random_pet.name": {"type": "random_pet", "args": {"length": 2}},
        "local_file.greeting": {"type": "local_file", "args": {
            "filename": "./out/greeting.txt",
            "content": Template(word, ", ", Ref("random_pet.name", "id"), "!\n"),
            "file_permission": "0644"}},
    }

state, cloud = {}, FakeCloud()
apply(plan(make_config("Hello"), state), make_config("Hello"), state, cloud)
changes = plan(make_config("Goodbye"), state)
print(render_plan(changes))
print([(c["address"], c["action"]) for c in changes])
```

**[run here]** `OMP_NUM_THREADS=4 .venv/bin/python code/cloud/terraform/tf_steps.py --item edit-replace`

```text
  # local_file.greeting must be replaced
-/+ local_file.greeting   (content forces replacement)
Plan: 1 to add, 0 to change, 1 to destroy.
[('local_file.greeting', 'replace')]
```

**[run here]** Terraform v1.17.3, transcript `first_run/11_plan_replace.txt` (local/historical artifact omitted) (excerpt: some lines omitted):

```text
$ terraform plan -no-color -detailed-exitcode -out=tfplan
random_pet.name: Refreshing state... [id=known-gobbler]
local_file.greeting: Refreshing state... [id=9d52e6aa8a1fa39b7d3900551c3c9d2b5047680f]

Terraform used the selected providers to generate the following execution
plan. Resource actions are indicated with the following symbols:
-/+ destroy and then create replacement

Terraform will perform the following actions:

  # local_file.greeting must be replaced
-/+ resource "local_file" "greeting" {
      ~ content              = <<-EOT # forces replacement
          - Hello, known-gobbler!
          + Goodbye, known-gobbler!
        EOT
      ~ id                   = "9d52e6aa8a1fa39b7d3900551c3c9d2b5047680f" -> (known after apply)
        # (3 unchanged attributes hidden)
    }

Plan: 1 to add, 0 to change, 1 to destroy.

─────────────────────────────────────────────────────────────────────────────

Saved the plan to: tfplan

To perform exactly these actions, run the following command to apply:
    terraform apply "tfplan"
[exit code 2]
```

The real plan adds detail the model omits. The line `~ content = <<-EOT # forces replacement` names the argument responsible, and the heredoc shows the old line `- Hello, known-gobbler!` and the new line `+ Goodbye, known-gobbler!`. The computed hashes and `id` change to `(known after apply)`. `# (3 unchanged attributes hidden)` hides the attributes that stay the same. The `[exit code 2]` comes from `-detailed-exitcode`, where "0 = Succeeded with empty diff (no changes)", "1 = Error" and "2 = Succeeded with non-empty diff (changes present)" [from docs, 2026-12-08](https://developer.hashicorp.com/terraform/cli/commands/plan#detailed-exitcode). Automation uses that exit code to detect drift.

This plan was saved with `-out=tfplan`. A saved plan can be converted to JSON with `terraform show -json`; the JSON lists, for each resource, the exact actions Terraform will take [from docs, 2026-12-08](https://developer.hashicorp.com/terraform/cli/commands/show#json-output). The recorder reduced it to the two fields that matter:

**[run here]** Terraform v1.17.3, transcript `first_run/12_show_json_actions.txt` (local/historical artifact omitted):

```text
$ terraform show -json tfplan   # reduced to resource_changes[].address and .change.actions
local_file.greeting: ['delete', 'create']
random_pet.name: ['no-op']
format_version: 1.2
terraform_version: 1.17.3
[exit code 0]
```

Terraform's own data structure says the same as the model: `["delete", "create"]` for the file (destroy, then create) and `["no-op"]` for the pet.

**Common mistake: renaming a bucket "to tidy up".** On AWS the same logic applies to `aws_s3_bucket.bucket`: changing the name plans a replacement, and destroying a bucket that holds objects either fails (the default) or deletes the data (if `force_destroy` is true; the AWS provider documents it as deleting all objects "(including any locked objects)" "when the bucket is destroyed" [from docs, 2026-12-08](https://github.com/hashicorp/terraform-provider-aws/blob/main/website/docs/r/s3_bucket.html.markdown)). Renaming the Terraform *address* is different and safe with a `moved` block (§7.6).

**Check yourself 2.5.** Instead of editing the content, you change the pet's `length` from 2 to 3. Predict the real plan's headlines and summary. Use the model if you like: the pet becomes pending, so what happens to the file's content?

<details><summary>Solution</summary>

Both resources are replaced. The pet is replaced because `length` forces replacement. That makes the pet pending, so `resolve` returns `UNKNOWN` for the file's content. The recorded content is a known string, the new content is unknown, they differ, and `content` forces replacement. Headlines: `# local_file.greeting must be replaced` and `# random_pet.name must be replaced`; summary: `Plan: 2 to add, 0 to change, 2 to destroy.` The author confirmed this with the real CLI **[run here]**: after editing `length = 2` to `length = 3` in a copy of example 01, the plan showed `~ length = 2 -> 3 # forces replacement` for the pet, `EOT -> (known after apply) # forces replacement` for the file's content, and `Plan: 2 to add, 0 to change, 2 to destroy.` (transcript (local/historical artifact omitted)).
</details>

### 2.6 Drift and refresh: when the real world changes behind Terraform's back

**Plain statement.** **Drift** is a difference between the state and the real world caused by something other than Terraform: a console click, a script, a colleague. A **refresh** reads every recorded object from the real world and updates the state's picture of it. A normal `terraform plan` refreshes first. `terraform plan -refresh-only` refreshes and reports the differences without proposing any changes to the infrastructure. The old `terraform refresh` command "is deprecated. Instead, add the `-refresh-only` flag to `terraform apply` and `terraform plan` commands" [from docs, 2026-12-08](https://developer.hashicorp.com/terraform/cli/commands/refresh).

**Say it aloud.** "Refresh-only plan: show me what changed outside Terraform, and change nothing."

**How to think.** When a refresh shows drift, ask: was the outside change right? If yes, change the configuration to match it, so the next plan is empty. If no, run a normal plan and apply, which puts the real world back. Never leave drift unexplained.

**Model source** (`tf_steps.py`, `refresh`):

```python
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
```

**Worked example.** Someone deletes `out/greeting.txt` by hand. Predict: what does a refresh report, and what does the next plan propose?

**Python check.** Item `drift`:

```python
import sys
sys.path.insert(0, 'code/cloud/terraform')
from tf_steps import FakeCloud, Ref, Template, apply, plan, refresh, render_plan

config = {
    "random_pet.name": {"type": "random_pet", "args": {"length": 2}},
    "local_file.greeting": {"type": "local_file", "args": {
        "filename": "./out/greeting.txt",
        "content": Template("Hello, ", Ref("random_pet.name", "id"), "!\n"),
        "file_permission": "0644"}},
}
state, cloud = {}, FakeCloud()
apply(plan(config, state), config, state, cloud)

cloud.delete(state["local_file.greeting"]["id"])   # someone deletes the file
print("\n".join(refresh(state, cloud)))
print(render_plan(plan(config, state)))
```

**[run here]** `OMP_NUM_THREADS=4 .venv/bin/python code/cloud/terraform/tf_steps.py --item drift`

```text
  # local_file.greeting has been deleted
  # local_file.greeting will be created
  + local_file.greeting
Plan: 1 to add, 0 to change, 0 to destroy.
```

The real CLI. First the refresh-only plan, after `rm out/greeting.txt`:

**[run here]** Terraform v1.17.3, transcript `first_run/14_plan_refresh_only.txt` (local/historical artifact omitted) (excerpt: some lines omitted):

```text
$ terraform plan -refresh-only -no-color
random_pet.name: Refreshing state... [id=known-gobbler]
local_file.greeting: Refreshing state... [id=ead08a86c6d880aad0bc5c7da339f0f44290de3f]

Note: Objects have changed outside of Terraform

Terraform detected the following changes made outside of Terraform since the
last "terraform apply" which may have affected this plan:

  # local_file.greeting has been deleted
  - resource "local_file" "greeting" {
      - content              = <<-EOT
            Goodbye, known-gobbler!
        EOT -> null
      - directory_permission = "0777" -> null
      - file_permission      = "0644" -> null
      - filename             = "./out/greeting.txt" -> null
      - id                   = "ead08a86c6d880aad0bc5c7da339f0f44290de3f" -> null
    }


This is a refresh-only plan, so Terraform will not take any actions to undo
these. If you were expecting these changes then you can apply this plan to
record the updated values in the Terraform state without changing any remote
objects.

─────────────────────────────────────────────────────────────────────────────

Changes to Outputs:
  ~ greeting_path = "./out/greeting.txt" -> (known after apply)

You can apply this plan to save these new output values to the Terraform
state, without changing any real infrastructure.

─────────────────────────────────────────────────────────────────────────────

Note: You didn't use the -out option to save this plan, so Terraform can't
guarantee to take exactly these actions if you run "terraform apply" now.
[exit code 0]
```

Then a normal plan:

**[run here]** Terraform v1.17.3, transcript `first_run/15_plan_after_drift.txt` (local/historical artifact omitted) (excerpt: some lines omitted):

```text
$ terraform plan -no-color
random_pet.name: Refreshing state... [id=known-gobbler]
local_file.greeting: Refreshing state... [id=ead08a86c6d880aad0bc5c7da339f0f44290de3f]

Terraform used the selected providers to generate the following execution
plan. Resource actions are indicated with the following symbols:
  + create

Terraform will perform the following actions:

  # local_file.greeting will be created
  + resource "local_file" "greeting" {
      + content              = <<-EOT
            Goodbye, known-gobbler!
        EOT
      + directory_permission = "0777"
      + file_permission      = "0644"
      + filename             = "./out/greeting.txt"
      + id                   = (known after apply)
    }

Plan: 1 to add, 0 to change, 0 to destroy.

─────────────────────────────────────────────────────────────────────────────

Note: You didn't use the -out option to save this plan, so Terraform can't
guarantee to take exactly these actions if you run "terraform apply" now.
[exit code 0]
```

The refresh reported `# local_file.greeting has been deleted` and changed nothing. The normal plan proposes to create the file again. The model printed the same two lines.

**Common mistake: "fixing" drift by hand.** If you recreate the file by hand, Terraform's state still records the old identifier, and the next plan may still differ. Let Terraform repair drift it owns, or change the configuration to accept the new reality.

**Check yourself 2.6.** In the model, instead of deleting the file, you call `cloud.update(oid, {...})` with different content. What does `refresh` print, and what does the next `plan` propose?

<details><summary>Solution</summary>

`refresh` prints `  # local_file.greeting has changed` and copies the real arguments into state. The next `plan` compares the configuration's content with the drifted content in state; `content` forces replacement, so it proposes `must be replaced`.

The real local provider reaches the same end by a different route, and the difference is worth knowing. A reviewer of this lesson ran it **[run here]** (Terraform v1.17.3, `hashicorp/local` 2.9.1): after `echo "edited by hand" > out/greeting.txt`, the refresh-only plan printed `# local_file.greeting has been deleted`, not "has changed", and the normal plan printed `# local_file.greeting will be created` with `Plan: 1 to add, 0 to change, 0 to destroy.` (transcript, check 6 (local/historical artifact omitted)). The reason: a `local_file`'s identifier is the hash of its content (compare `id` with `content_sha1` in §7.1), so when the provider finds different content on disk it reports "the object I recorded is gone". Either way the file ends up rewritten with the configured content. The general lesson: *how* a provider reports drift (changed, or deleted) is the provider's decision, which the model cannot know; read the real refresh-only plan.
</details>

### 2.7 The dependency graph: deciding the order

**Plain statement.** A **graph** is a set of nodes joined by arrows. Terraform builds a graph in which each resource is a node and an arrow from A to B means "A needs B first". Terraform "builds a resource graph to determine resource dependencies and creates or modifies non-dependent resources in parallel" [from docs, 2026-12-08](https://developer.hashicorp.com/terraform/intro). When walking the graph, "a node is walked as soon as all of its dependencies are walked", and "by default, up to 10 nodes in the graph will be processed concurrently" [from docs, 2026-12-08](https://developer.hashicorp.com/terraform/internals/graph). A graph with no loops is a **DAG** (directed acyclic graph). An order that puts every node after the nodes it needs is a **topological sort**.

**Say it aloud.** "A DAG: arrows with no loops. A topological order: everything after what it needs."

**How to think.** For any set of resources, ask: what does each one refer to? Draw the arrows. Is there a loop? If not, which nodes have no arrows leaving them? Those can be created first, in parallel.

**Model source** (`tf_steps.py`, `topo_order`):

```python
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
```

Kahn's algorithm repeats one step: take every node whose needs are all done, in alphabetical order, append them to the order, and cross them off the other nodes' lists. If no node is ready but some remain, the remaining nodes form a loop, a **cycle**, and there is no valid order.

**Worked example.** A VPC, two subnets in it, a route table in it, and a gateway endpoint that needs the VPC and the route table. Predict the creation order and the destruction order.

**Python check.** Item `graph-order`:

```python
import sys
sys.path.insert(0, 'code/cloud/terraform')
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
```

**[run here]** `OMP_NUM_THREADS=4 .venv/bin/python code/cloud/terraform/tf_steps.py --item graph-order`

```text
create:  ['aws_vpc.main', 'aws_route_table.private', 'aws_subnet.a', 'aws_subnet.b', 'aws_vpc_endpoint.s3']
destroy: ['aws_vpc_endpoint.s3', 'aws_subnet.b', 'aws_subnet.a', 'aws_route_table.private', 'aws_vpc.main']
Cycle: chicken, egg
```

The VPC has no needs, so it comes first. The route table and both subnets need only the VPC. The endpoint needs the route table, so it comes last. **Destruction runs in reverse:** a VPC cannot be deleted while subnets are inside it, so the things that depend on others go first. The documentation says only that "the destroy order is often different from the create order" [from docs, 2026-12-08](https://developer.hashicorp.com/terraform/internals/graph); the real destroy below shows the reverse order directly.

`terraform graph` prints the real graph in the DOT language, which Graphviz can draw. For example 01:

**[run here]** Terraform v1.17.3, transcript `first_run/17_graph.txt` (local/historical artifact omitted):

```text
$ terraform graph
digraph G {
  rankdir = "RL";
  node [shape = rect, fontname = "sans-serif"];
  "local_file.greeting" [label="local_file.greeting"];
  "random_pet.name" [label="random_pet.name"];
  "local_file.greeting" -> "random_pet.name";
}
[exit code 0]
```

The line `"local_file.greeting" -> "random_pet.name";` is the one arrow: the file needs the pet. The model's HCL reader finds the same arrow in §3.6.

The model's `destroy_order` reverses the creation order recorded in state, and `apply` follows it:

**Python check.** Item `destroy`:

```python
import sys
sys.path.insert(0, 'code/cloud/terraform')
from tf_steps import FakeCloud, Ref, Template, apply, destroy_order, plan, render_plan

config = {
    "random_pet.name": {"type": "random_pet", "args": {"length": 2}},
    "local_file.greeting": {"type": "local_file", "args": {
        "filename": "./out/greeting.txt",
        "content": Template("Hello, ", Ref("random_pet.name", "id"), "!\n"),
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
```

**[run here]** `OMP_NUM_THREADS=4 .venv/bin/python code/cloud/terraform/tf_steps.py --item destroy`

```text
recorded deps: {'random_pet.name': [], 'local_file.greeting': ['random_pet.name']}
destroy order: ['local_file.greeting', 'random_pet.name']
  # local_file.greeting will be destroyed
  - local_file.greeting
  # random_pet.name will be destroyed
  - random_pet.name
Plan: 0 to add, 0 to change, 2 to destroy.
local_file.greeting: Destroying... [id=local_file-2]
local_file.greeting: Destruction complete
random_pet.name: Destroying... [id=random_pet-1]
random_pet.name: Destruction complete
```

And the real `terraform destroy`, which "is just a convenience alias for" `terraform apply -destroy` [from docs, 2026-12-08](https://developer.hashicorp.com/terraform/cli/commands/destroy):

**[run here]** Terraform v1.17.3, transcript `first_run/18_destroy.txt` (local/historical artifact omitted) (excerpt: some lines omitted):

```text
$ terraform destroy -auto-approve -no-color
random_pet.name: Refreshing state... [id=known-gobbler]
local_file.greeting: Refreshing state... [id=ead08a86c6d880aad0bc5c7da339f0f44290de3f]

Terraform used the selected providers to generate the following execution
plan. Resource actions are indicated with the following symbols:
  - destroy

Terraform will perform the following actions:

  # local_file.greeting will be destroyed
  - resource "local_file" "greeting" {
      - content              = <<-EOT
            Goodbye, known-gobbler!
        EOT -> null
      - directory_permission = "0777" -> null
      - file_permission      = "0644" -> null
      - filename             = "./out/greeting.txt" -> null
      - id                   = "ead08a86c6d880aad0bc5c7da339f0f44290de3f" -> null
    }

  # random_pet.name will be destroyed
  - resource "random_pet" "name" {
      - id        = "known-gobbler" -> null
      - length    = 2 -> null
      - separator = "-" -> null
    }

Plan: 0 to add, 0 to change, 2 to destroy.

Changes to Outputs:
  - greeting_path = "./out/greeting.txt" -> null
  - pet           = "known-gobbler" -> null
local_file.greeting: Destroying... [id=ead08a86c6d880aad0bc5c7da339f0f44290de3f]
local_file.greeting: Destruction complete after 0s
random_pet.name: Destroying... [id=known-gobbler]
random_pet.name: Destruction complete after 0s

Destroy complete! Resources: 2 destroyed.
[exit code 0]
```

`local_file.greeting: Destruction complete` comes before `random_pet.name: Destroying...`: the file, which depended on the pet, went first.

**Common mistake: a cycle.** Two resources that each refer to the other cannot be ordered. [`examples/09_cycle/main.tf`](../code/cloud/terraform/examples/09_cycle/main.tf) does this on purpose:

**File** [`examples/09_cycle/main.tf`](../code/cloud/terraform/examples/09_cycle/main.tf):

```hcl
# Example 09: a dependency cycle. Each value refers to the other, so
# there is no order in which Terraform can create them.
terraform {
  required_version = ">= 1.11, < 2.0"
}

resource "terraform_data" "chicken" {
  input = terraform_data.egg.output
}

resource "terraform_data" "egg" {
  input = terraform_data.chicken.output
}
```

**[run here]** Terraform v1.17.3, transcript `cycle/02_validate.txt` (local/historical artifact omitted):

```text
$ terraform validate -no-color

Error: Cycle:
  terraform_data.egg
  terraform_data.chicken

[exit code 1]
```

Read the error as "these nodes form a loop". The fix is to break one reference, usually by moving the shared value into a variable or a third resource that both refer to.

**Check yourself 2.7.** Add a sixth node, `aws_instance.app`, which needs `aws_subnet.a`. Where does it appear in the creation order, and where in the destruction order?

<details><summary>Solution</summary>

Round 1: `aws_vpc.main`. Round 2 (alphabetical among the ready): `aws_route_table.private`, `aws_subnet.a`, `aws_subnet.b`. Round 3: `aws_instance.app` and `aws_vpc_endpoint.s3` are both ready; alphabetical order puts `aws_instance.app` first. Creation: VPC, route table, subnet a, subnet b, instance, endpoint. Destruction is the reverse: endpoint, instance, subnet b, subnet a, route table, VPC. The instance is destroyed before the subnet it lives in.
</details>

### 2.8 Does the model predict the real plans?

`tf_steps.py --compare` takes the transcripts recorded by `tf_record.py`, extracts each plan's headlines and summary line, runs the matching model item, and compares the two:

**[run here]** `OMP_NUM_THREADS=4 .venv/bin/python code/cloud/terraform/tf_steps.py --compare runs/terraform_from_zero_20261208/cli`

```text
MATCH  first-plan    Plan: 2 to add, 0 to change, 0 to destroy. first_run/04_plan.txt
MATCH  edit-replace  Plan: 1 to add, 0 to change, 1 to destroy. first_run/11_plan_replace.txt
MATCH  drift         Plan: 1 to add, 0 to change, 0 to destroy. first_run/15_plan_after_drift.txt
MATCH  destroy       Plan: 0 to add, 0 to change, 2 to destroy. first_run/18_destroy.txt
MATCH  count-shift   Plan: 2 to add, 0 to change, 4 to destroy. count_vs_for_each/04_plan_remove_alpha.txt
MATCH  lifecycle     Plan: 1 to add, 0 to change, 1 to destroy. lifecycle/03_plan_cbd.txt
MATCH  moved         Plan: 0 to add, 0 to change, 0 to destroy. refactor/03_plan_moved.txt
7/7 plans match
```

Seven of seven plans match, including the `count` and `for_each` plan (§9.2), the `create_before_destroy` plan (§9.4) and the `moved` plan (§7.6). The author repeated the four scenarios three times; every repeat matched 7/7 while the random pet names differed (`harmless-mullet`, `delicate-dragon`, `wanted-killdeer`; summary (local/historical artifact omitted)). The names are random; the actions are not.

What the comparison does **not** show: the model has no provider schemas, so it cannot predict attribute values, defaults or provider-side validation; it does not run providers in parallel; it ignores data sources, modules and provisioners. It is a model of the decisions, not of the providers. The 🔬 Do block at the end asks you to find a case where it breaks.

## 3. HCL read aloud

Terraform configurations are written in **HCL**, the HashiCorp Configuration Language, in files ending `.tf`. Terraform reads every `.tf` file in one directory as a single configuration; the file names are for people. This section reads HCL aloud, one construct at a time, then reads real files with Python.

### 3.1 Blocks, labels, arguments

**Plain statement.** HCL has two building pieces. An **argument** "assigns a value to a particular name" [from docs, 2026-12-08](https://developer.hashicorp.com/terraform/language/syntax/configuration#arguments-and-blocks): `length = 2`. A **block** is a container with a **type**, zero or more **labels** (quoted in canonical style), and a **body** in braces. The body holds arguments and nested blocks.

```hcl
resource "random_pet" "name" {
  length = 2
}
```

**Say it aloud.** "A resource block, labelled random_pet and name. Inside: length equals two." The first label of a `resource` block is the **resource type**, chosen by the provider (`random_pet` comes from the `random` provider; the part before the first underscore names the provider). The second label is the **local name**, chosen by you; it must be unique among resources of that type in the module. Together they form the address `random_pet.name`.

Comments: "`#` begins a single-line comment, ending at the end of the line", and `//` and `/* ... */` also work [from docs, 2026-12-08](https://developer.hashicorp.com/terraform/language/syntax/configuration#comments).

**How to think.** For every block, ask: what is its type? How many labels does that type take? Which labels are chosen by a provider and which by me? What does the body configure?

**Common mistake.** Using `=` before a block's brace (`versioning_configuration = { ... }` instead of `versioning_configuration { ... }`). Some nested settings are blocks, some are arguments holding a map; the provider documentation says which. `terraform validate` reports the wrong form as an unsupported argument or block. Write block labels in quotes to follow Terraform's canonical style. Bare identifier labels also validate; `terraform fmt` adds their quotes. The local CLI check confirmed both behaviours (evidence (local/historical artifact omitted), F13).

### 3.2 Expressions and types

**Plain statement.** The right-hand side of an argument is an **expression**: a literal (`2`, `"hello"`, `true`), a reference (`random_pet.name.id`), a function call (`length(var.owners)`), an operator (`var.max_files > 10`), or a combination. Every value has a **type**. The language "uses the following types for its values": `string`, `number`, `bool`, `list` (or `tuple`), `set`, and `map` (or `object`) [from docs, 2026-12-08](https://developer.hashicorp.com/terraform/language/expressions/types#types), plus `null`, "a value that represents absence or omission".

| Type | Example | Say it aloud |
|---|---|---|
| string | `"us-east-1"` | "the string us-east-1" |
| number | `20` | "twenty" |
| bool | `true` | "true" |
| list | `["ada", "grace"]` | "a list of ada and grace" |
| set | `toset(["b", "a"])` | "the set of a and b" (no order, no duplicates) |
| map | `{ Team = "data" }` | "a map with key Team, value data" |
| object | `{ name = "x", size = 2 }` | "an object with attributes name and size" |
| null | `null` | "null: leave it unset" |

**String templates.** Inside a quoted string, `${ ... }` inserts an expression's value: `"Hello, ${random_pet.name.id}!\n"`. Say it: "Hello, then the pet's id, then an exclamation mark and a newline." `\n` is a newline character.

**Python parallels.** `"Hello, ${x}!"` is Python's `f"Hello, {x}!"`. An HCL list is a Python list; a map or object is a dictionary; `null` is `None`.

The snippet below shows each kind of expression. The tests parse it with `python-hcl2`; it is not part of a planned configuration.

```hcl
locals {
  region      = "us-east-1"
  max_files   = 20
  enabled     = true
  owners      = ["ada", "grace"]
  tags        = { Team = "data", CostCenter = "research" }
  owner_count = length(local.owners)
  first_owner = upper(local.owners[0])
  label       = "files-${local.region}-${local.max_files}"
  is_big      = local.max_files > 10
}
```

**Check yourself 3.2.** What type is each of `local.owner_count`, `local.first_owner` and `local.is_big`, and what value does each hold?

<details><summary>Solution</summary>

`owner_count` is a number, `2` (`length` of a two-element list). `first_owner` is a string, `"ADA"` (`upper` of element 0). `is_big` is a bool, `true` (20 > 10). You can check any expression with `terraform console`, which reads expressions from standard input; §8.3 uses it.
</details>

### 3.3 The block types, one at a time

The configuration [`examples/02_blocks_tour/`](../code/cloud/terraform/examples/02_blocks_tour/) uses every top-level block type that matters for daily work, split into files the way HashiCorp's style guide recommends: `terraform.tf` holds "a single `terraform` block which defines your `required_version` and `required_providers`"; `providers.tf` holds "all `provider` blocks and configuration"; `variables.tf` "all variable blocks in alphabetical order"; `main.tf` "all resource and data source blocks"; `outputs.tf` "all output blocks in alphabetical order" [from docs, 2026-12-08](https://developer.hashicorp.com/terraform/language/style). It uses only the `local` provider, so you can apply it on a laptop for free.

#### The `terraform` block

**File** [`examples/02_blocks_tour/terraform.tf`](../code/cloud/terraform/examples/02_blocks_tour/terraform.tf):

```hcl
# The terraform block: settings for Terraform itself.
terraform {
  required_version = ">= 1.11, < 2.0"

  required_providers {
    local = {
      source  = "hashicorp/local"
      version = "~> 2.9"
    }
  }
}
```

**Say it aloud.** "Terraform settings: this configuration needs Terraform 1.11 or newer but below 2.0, and the local provider from hashicorp/local, version about 2.9."

The `terraform` block configures Terraform itself, not your infrastructure. `required_version` refuses to run on Terraform versions outside the constraint (§4.2 shows the real error). `required_providers` names each provider this configuration uses, with a **source address** and a **version constraint**. It "must be nested inside the top-level `terraform` block" [from docs, 2026-12-08](https://developer.hashicorp.com/terraform/language/providers/requirements). A `backend` block, which says where state is stored, also lives here (§7.3).

#### The `provider` block

**File** [`examples/02_blocks_tour/providers.tf`](../code/cloud/terraform/examples/02_blocks_tour/providers.tf):

```hcl
# The provider block: configuration for one provider. The local
# provider has no settings, so the body is empty.
provider "local" {}
```

**Say it aloud.** "Configure the local provider; it takes no settings." A **provider** is a plugin that knows how to manage one kind of system: AWS, files on disk, random values. A provider block holds its settings, such as the AWS region (§12.1). Credentials never belong here (§12.2).

#### The `variable` block

**File** [`examples/02_blocks_tour/variables.tf`](../code/cloud/terraform/examples/02_blocks_tour/variables.tf):

```hcl
# Input variables: the parameters of this configuration.
variable "environment" {
  description = "Short environment name used in file names."
  type        = string
  default     = "dev"

  validation {
    condition     = contains(["dev", "stage", "prod"], var.environment)
    error_message = "The environment must be dev, stage or prod."
  }
}

variable "owners" {
  description = "People who own this configuration."
  type        = list(string)
  default     = ["ada", "grace"]
}
```

**Say it aloud.** "An input variable named environment: a string, default dev, which must be dev, stage or prod." A **variable** is a parameter of the configuration, read with `var.environment`. `type` constrains the value, `default` makes it optional, and a `validation` block "lets you enforce that a variable value meets your specific requirements" [from docs, 2026-12-08](https://developer.hashicorp.com/terraform/language/block/variable). §8 covers every way to set a variable.

#### The `locals` block, the `resource` block, the `data` block and the `module` block

**File** [`examples/02_blocks_tour/main.tf`](../code/cloud/terraform/examples/02_blocks_tour/main.tf):

```hcl
# Local values: names for expressions used more than once.
locals {
  prefix      = "tour-${var.environment}"
  owner_count = length(var.owners)
}

# A resource: something Terraform creates, updates and destroys.
resource "local_file" "readme" {
  filename        = "${path.module}/out/${local.prefix}-README.txt"
  content         = "Owners (${local.owner_count}): ${join(", ", var.owners)}\n"
  file_permission = "0644"
}

# A data source: something Terraform only reads. It reads the file the
# resource wrote, so it depends on local_file.readme.
data "local_file" "readme_back" {
  filename = local_file.readme.filename
}

# A module call: reuse the configuration in ../../modules/greeting.
module "greeting" {
  source = "../../modules/greeting"

  name      = var.owners[0]
  directory = "${path.module}/out"
}
```

**`locals`.** Say it aloud: "local prefix equals tour dash the environment." **Local values** "assign names to expressions, letting you use the name multiple times within a module" [from docs, 2026-12-08](https://developer.hashicorp.com/terraform/language/values/locals). Note the block is `locals` (plural) and the reference is `local.prefix` (singular). The same page warns that locals "can make configuration harder to read because they obscure where values originate"; use them for a value repeated in several places or an expression that needs a name.

**`resource`.** Say it aloud: "a local_file resource named readme, whose file name is out slash the prefix dash README dot txt." `path.module` is "the filesystem path of the module where the expression is placed" [from docs, 2026-12-08](https://developer.hashicorp.com/terraform/language/expressions/references#filesystem-and-workspace-info); here it is `.`. `join(", ", var.owners)` joins the list into one string.

**`data`.** Say it aloud: "a local_file data source named readme_back, reading the file that local_file.readme wrote." A **data source** reads something; it never creates anything. "Data sources fetch data from the provider, but do not create or modify resources" [from docs, 2026-12-08](https://developer.hashicorp.com/terraform/language/data-sources#introduction). Its address starts with `data.`: `data.local_file.readme_back`. On AWS, data sources look up things such as the current account ID, an existing VPC, or the list of availability zones (§12.4).

**`module`.** Say it aloud: "a module called greeting, from the folder ../../modules/greeting, with name set to the first owner." A **module** "is a container for multiple resources that are used together" [from docs, 2026-12-08](https://developer.hashicorp.com/terraform/language/modules/develop#when-to-write-a-module). Calling a module is like calling a function: `source` says where its code is, the other arguments are its inputs, and `module.greeting.path` reads one of its outputs. §10 builds a real module. The called module here is [`modules/greeting/main.tf`](../code/cloud/terraform/modules/greeting/main.tf).

#### The `output` block

**File** [`examples/02_blocks_tour/outputs.tf`](../code/cloud/terraform/examples/02_blocks_tour/outputs.tf):

```hcl
# Output values: what this configuration reports back.
output "readme_bytes" {
  description = "Length of the README content read back by the data source."
  value       = length(data.local_file.readme_back.content)
}

output "greeting_file" {
  description = "The file the greeting module wrote."
  value       = module.greeting.path
}
```

**Say it aloud.** "Output readme_bytes: the length of the content the data source read back." An **output** is a value the configuration reports after apply, and the way a module returns values to its caller.

#### The tour, run for real

`terraform init`, then `terraform validate`, then `terraform apply -auto-approve`:

**[run here]** Terraform v1.17.3, transcript `blocks_tour/02_validate.txt` (local/historical artifact omitted):

```text
$ terraform validate -no-color
Success! The configuration is valid.

[exit code 0]
```

**[run here]** Terraform v1.17.3, transcript `blocks_tour/03_apply.txt` (local/historical artifact omitted) (excerpt: some lines omitted):

```text
$ terraform apply -auto-approve -no-color

Terraform used the selected providers to generate the following execution
plan. Resource actions are indicated with the following symbols:
  + create
 <= read (data resources)

Terraform will perform the following actions:

  # data.local_file.readme_back will be read during apply
  # (depends on a resource or a module with changes pending)
 <= data "local_file" "readme_back" {
      + content              = (known after apply)
      + content_base64       = (known after apply)
      + filename             = "./out/tour-dev-README.txt"
      + id                   = (known after apply)
    }

  # local_file.readme will be created
  + resource "local_file" "readme" {
      + content              = <<-EOT
            Owners (2): ada, grace
        EOT
      + directory_permission = "0777"
      + file_permission      = "0644"
      + filename             = "./out/tour-dev-README.txt"
      + id                   = (known after apply)
    }

  # module.greeting.local_file.this will be created
  + resource "local_file" "this" {
      + content              = <<-EOT
            Hello, ada.
        EOT
      + directory_permission = "0777"
      + file_permission      = "0644"
      + filename             = "./out/greeting-ada.txt"
      + id                   = (known after apply)
    }

Plan: 2 to add, 0 to change, 0 to destroy.

Changes to Outputs:
  + greeting_file = "./out/greeting-ada.txt"
  + readme_bytes  = (known after apply)
local_file.readme: Creating...
module.greeting.local_file.this: Creating...
local_file.readme: Creation complete after 0s [id=01ffc5eb7c376531776b79292850e50fd4ff9152]
module.greeting.local_file.this: Creation complete after 0s [id=e7a8ac58a44be626152ee5f761dfb2e124526e81]
data.local_file.readme_back: Reading...
data.local_file.readme_back: Read complete after 0s [id=01ffc5eb7c376531776b79292850e50fd4ff9152]

Apply complete! Resources: 2 added, 0 changed, 0 destroyed.

Outputs:

greeting_file = "./out/greeting-ada.txt"
readme_bytes = 23
[exit code 0]
```

Three new things appear. The legend has a new symbol, `<= read (data resources)`, and the data source's headline says `will be read during apply`, with the reason `(depends on a resource or a module with changes pending)`: it cannot read a file that does not exist yet. The module's resource has the address `module.greeting.local_file.this`: a module's resources live under `module.NAME.`. And `local_file.readme` and `module.greeting.local_file.this` started `Creating...` one after the other before either finished, because neither depends on the other; this is the parallel graph walk of §2.7.

**[run here]** Terraform v1.17.3, transcript `blocks_tour/04_output.txt` (local/historical artifact omitted):

```text
$ terraform output -no-color
greeting_file = "./out/greeting-ada.txt"
readme_bytes = 23
[exit code 0]
```

**[run here]** Terraform v1.17.3, transcript `blocks_tour/05_graph.txt` (local/historical artifact omitted):

```text
$ terraform graph
digraph G {
  rankdir = "RL";
  node [shape = rect, fontname = "sans-serif"];
  "data.local_file.readme_back" [label="data.local_file.readme_back"];
  "local_file.readme" [label="local_file.readme"];
  subgraph "cluster_module.greeting" {
    label = "module.greeting"
    fontname = "sans-serif"
    "module.greeting.local_file.this" [label="local_file.this"];
  }
  "data.local_file.readme_back" -> "local_file.readme";
}
[exit code 0]
```

The real graph has one arrow, `data.local_file.readme_back -> local_file.readme`, and draws the module's resource inside a box labelled `module.greeting`.

**Common mistake: a value that breaks validation.** The variable's `validation` block rejects `qa`:

**[run here]** Terraform v1.17.3, transcript `blocks_tour/06_bad_variable.txt` (local/historical artifact omitted):

```text
$ terraform plan -no-color -var environment=qa
module.greeting.local_file.this: Refreshing state... [id=e7a8ac58a44be626152ee5f761dfb2e124526e81]

Planning failed. Terraform encountered an error while generating this plan.


Error: Invalid value for variable

  on variables.tf line 2:
   2: variable "environment" {
    ├────────────────
    │ var.environment is "qa"

The environment must be dev, stage or prod.

This was checked by the validation rule at variables.tf:7,3-13.
[exit code 1]
```

Read it bottom-up: the last line names the rule (`variables.tf:7,3-13`, line 7, columns 3 to 13); the line above is your own `error_message`; the box shows the offending value. Terraform stopped before planning anything.

**Check yourself 3.3.** Without running anything, list every address that `terraform state list` prints after the tour's apply, and say which block produced each.

<details><summary>Solution</summary>

`data.local_file.readme_back` (the `data` block; data sources are recorded in state too), `local_file.readme` (the `resource` block), and `module.greeting.local_file.this` (the resource inside the module). Variables, locals and outputs are not resources and have no state address (outputs are stored in state, but not as resources).
</details>

### 3.4 References create implicit dependencies

**Plain statement.** You never write the dependency graph by hand. Every reference from one block to another becomes an arrow. The documentation lists the reference forms: `<RESOURCE TYPE>.<NAME>`, `var.<NAME>`, `local.<NAME>`, `module.<MODULE NAME>`, `data.<DATA TYPE>.<NAME>`, and block-local values such as `count.index`, `each.key` and `self` [from docs, 2026-12-08](https://developer.hashicorp.com/terraform/language/expressions/references). `depends_on` exists for "hidden resource or module dependencies that Terraform cannot automatically infer", and "you should only use `depends_on` as a last resort because it can cause Terraform to create more conservative plans" [from docs, 2026-12-08](https://developer.hashicorp.com/terraform/language/meta-arguments/depends_on).

**Say it aloud.** `aws_s3_bucket.logs.arn`: "the ARN attribute of the S3 bucket resource named logs." Saying it is enough to know the arrow: whatever contains this expression needs the bucket first.

**How to think.** For a block, find every expression containing a dot. Discard `path.`, `each.`, `count.`, `self.` and `terraform.`, which name built-in values. What remains names another block: that is an arrow.

### 3.5 Reading real HCL with Python

`python-hcl2` parses HCL into Python dictionaries and lists. It keeps each expression as a string, wrapping string literals in quotes and expressions in `${...}`:

**Python check.** Item `hcl-raw`:

```python
import sys
sys.path.insert(0, 'code/cloud/terraform')
import hcl2
from tf_steps import find_references

text = open("code/cloud/terraform/examples/01_first_run/main.tf").read()
doc = hcl2.loads(text)
body = doc["resource"][1]['"local_file"']['"greeting"']
print(repr(body["content"]))
print(sorted(find_references(body)))
```

**[run here]** `OMP_NUM_THREADS=4 .venv/bin/python code/cloud/terraform/tf_steps.py --item hcl-raw`

```text
'"Hello, ${random_pet.name.id}!\\n"'
['random_pet.name']
```

The content argument came back as the text `"Hello, ${random_pet.name.id}!\n"`, quotes included. `find_references` looks inside every `${ ... }`, removes quoted string literals (so a bucket named `"data.example.com"` is not mistaken for a reference), and matches the reference forms:

**Model source** (`tf_steps.py`, `expressions`):

```python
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
```

**Model source** (`tf_steps.py`, `find_references`):

```python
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
```

`reference_graph` loads every `.tf` file in a directory, turns each block into an address, and adds an arrow for each reference that names another block. `resource_edges` then removes `var.` and `local.` nodes while keeping the arrows that pass through them, so you see only resource-to-resource dependencies:

**Python check.** Item `hcl-references`:

```python
import sys
sys.path.insert(0, 'code/cloud/terraform')
from tf_steps import reference_graph, resource_edges

blocks, edges = reference_graph("code/cloud/terraform/examples/01_first_run")
for a, b in sorted(edges):
    print(f'"{a}" -> "{b}";')

blocks, edges = reference_graph("code/cloud/terraform/modules/secure_bucket")
print(len(blocks), "blocks in modules/secure_bucket")
for a, b in resource_edges(blocks, edges):
    print(f"{a}  needs  {b}")
```

**[run here]** `OMP_NUM_THREADS=4 .venv/bin/python code/cloud/terraform/tf_steps.py --item hcl-references`

```text
"local_file.greeting" -> "random_pet.name";
13 blocks in modules/secure_bucket
aws_s3_bucket_lifecycle_configuration.this  needs  aws_s3_bucket.this
aws_s3_bucket_lifecycle_configuration.this  needs  aws_s3_bucket_versioning.this
aws_s3_bucket_ownership_controls.this  needs  aws_s3_bucket.this
aws_s3_bucket_policy.this  needs  aws_s3_bucket.this
aws_s3_bucket_policy.this  needs  aws_s3_bucket_public_access_block.this
aws_s3_bucket_policy.this  needs  data.aws_iam_policy_document.tls_only
aws_s3_bucket_public_access_block.this  needs  aws_s3_bucket.this
aws_s3_bucket_server_side_encryption_configuration.this  needs  aws_s3_bucket.this
aws_s3_bucket_versioning.this  needs  aws_s3_bucket.this
data.aws_iam_policy_document.tls_only  needs  aws_s3_bucket.this
```

The first line is the same arrow, in the same DOT notation, as the real `terraform graph` output for example 01 in §2.7. The module [`modules/secure_bucket`](../code/cloud/terraform/modules/secure_bucket/) (§10.3) has 13 blocks (resources, the data source and the variables). Every resource needs the bucket, because each refers to `aws_s3_bucket.this.id`. Two arrows come from explicit `depends_on`: the lifecycle configuration waits for versioning, and the bucket policy waits for the public access block.

**Common mistake: hiding a dependency inside a string Terraform cannot see.** If you hard-code a bucket name as text in a policy instead of referring to `aws_s3_bucket.this.arn`, Terraform sees no arrow, may create the policy first, and the AWS API rejects it because the bucket does not exist yet. Prefer a reference to `depends_on`; prefer `depends_on` to luck.

**Check yourself 3.5.** In [`examples/12_aws_vpc_bucket_role/iam.tf`](../code/cloud/terraform/examples/12_aws_vpc_bucket_role/iam.tf), the data source `app_data_access` uses `module.data_bucket.arn`. Which arrow does that create, and what does `resource_edges` print for `aws_iam_role_policy.app_data_access`?

<details><summary>Solution</summary>

`data.aws_iam_policy_document.app_data_access` needs `module.data_bucket`. The role policy refers to `aws_iam_role.app.id` and `data.aws_iam_policy_document.app_data_access.json`, so `resource_edges` prints `aws_iam_role_policy.app_data_access needs aws_iam_role.app` and `aws_iam_role_policy.app_data_access needs data.aws_iam_policy_document.app_data_access`. The test suite checks these arrows (`test_reference_edges_aws_example`).
</details>

## 4. Providers, the registry, versions and the lock file

### 4.1 Providers and source addresses

**Plain statement.** Terraform itself knows nothing about AWS or files. A **provider** is a separate program, downloaded by `terraform init`, that translates "create this `aws_s3_bucket`" into AWS API calls. The **Terraform Registry** (`registry.terraform.io`) is the public catalogue where providers and modules are published. A provider's **source address** has the form `[<HOSTNAME>/]<NAMESPACE>/<TYPE>`; if the hostname is omitted, "this defaults to `registry.terraform.io`, the hostname of the public Terraform Registry" [from docs, 2026-12-08](https://developer.hashicorp.com/terraform/language/providers/requirements). So `hashicorp/aws` means `registry.terraform.io/hashicorp/aws`: namespace `hashicorp`, type `aws`.

**Say it aloud.** `source = "hashicorp/aws"`: "the aws provider published by hashicorp on the public registry."

**How to think.** Before adding a provider, ask: who publishes it (an official `hashicorp/` provider, a partner, a stranger)? What version constraint will I set? Is it pinned in the lock file after init?

The registry's API reports each provider's newest version. On 2026-12-08 it reported `hashicorp/aws` 6.75.0, `hashicorp/local` 2.9.1, `hashicorp/random` 3.9.1 and `hashicorp/null` 3.3.2 [from docs, 2026-12-08](https://registry.terraform.io/v1/providers/hashicorp/aws). The real `terraform init` runs in this course installed exactly local 2.9.1, random 3.9.1 and aws 6.75.0 (validate transcripts (local/historical artifact omitted)). The AWS provider's current major version is 6; its upgrade guide says "Version 6.0.0 of the AWS provider for Terraform is a major release" and that it "adds `region` to most resources" [from docs, 2026-12-08](https://github.com/hashicorp/terraform-provider-aws/blob/main/website/docs/guides/version-6-upgrade.html.markdown).

### 4.2 Version constraints, and what `~>` means

**Plain statement.** A **version** such as `2.9.1` has three numbers: *major*, *minor* and *patch*. By convention a major change may break your configuration; minor and patch changes should not. A **version constraint** is a string of one or more conditions separated by commas; Terraform "uses versions that meet all applicable constraints" [from docs, 2026-12-08](https://developer.hashicorp.com/terraform/language/expressions/version-constraints). The operators are `=` (or no operator), `!=`, `>`, `>=`, `<`, `<=` and `~>`.

The `~>` operator, the *pessimistic constraint*, "allows only the right-most version component to increment". The documentation's examples: "`~> 1.0.4`: Allows Terraform to install `1.0.5` and `1.0.10` but not `1.1.0`." and "`~> 1.1`: Allows Terraform to install `1.2` and `1.10` but not `2.0`." Pre-releases such as `1.2.0-beta` are special: "Terraform does not match pre-release versions on `>`, `>=`, `<`, `<=`, or `~>` operators"; to select one, "set the exact version number using the `=` operator" [from docs, 2026-12-08](https://developer.hashicorp.com/terraform/language/expressions/version-constraints).

**Say it aloud.** `~> 6.0`: "approximately six point zero: at least 6.0, below 7." `~> 1.0.4`: "at least 1.0.4, below 1.1."

**How to think.** Count the written components. The right-most written component may grow; everything to its left is frozen. `~> 6.0` freezes the major version 6. `~> 6.0.0` freezes 6.0. Then ask what kind of module this is: the documentation recommends that "reusable modules should constrain only their minimum allowed versions", such as `>= 0.12.0`, and that "root modules should use a `~>` constraint to set both a lower and upper bound on versions for each provider they depend on" [from docs, 2026-12-08](https://developer.hashicorp.com/terraform/language/expressions/version-constraints). That is why [`modules/secure_bucket/versions.tf`](../code/cloud/terraform/modules/secure_bucket/versions.tf) says `>= 6.0` and the root configurations say `~> 6.0`.

**Worked example.** Does `1.17.3` satisfy `>= 1.11, < 2.0`? Check each condition: `1.17.3 >= 1.11` is true, because 17 > 11 in the minor place; `1.17.3 < 2.0` is true. Both hold, so yes. Does it satisfy `~> 1.16.0`? Three components are written, so the patch may grow and `1.16` is frozen: the range is `>= 1.16.0, < 1.17.0`. `1.17.3` is outside. No.

The model implements the rules in two functions:

**Model source** (`tf_steps.py`, `parse_version`):

```python
def parse_version(text):
    """'1.2.3-beta' -> ((1, 2, 3), 'beta'). Missing parts count as 0."""
    core, _, pre = text.strip().partition("-")
    nums = [int(p) for p in core.split(".")]
    return tuple(nums + [0] * (3 - len(nums))), pre
```

**Model source** (`tf_steps.py`, `satisfies`):

```python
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
```

**Model source** (`tf_steps.py`, `pessimistic`):

```python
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
```

`pessimistic` builds the upper bound by adding one to the second-to-last written component and dropping the last: `~> 1.0.4` gives `< 1.1.0`, `~> 1.1` gives `< 2.0.0`. The one-component case `~> 1` is not covered by the documentation's examples; the model treats it as `>= 1, < 2`, and the test suite checks that choice against the real CLI.

**Python check.** Item `version-constraints`:

```python
import sys
sys.path.insert(0, 'code/cloud/terraform')
from tf_steps import satisfies

rows = [("1.0.5", "~> 1.0.4"), ("1.0.10", "~> 1.0.4"), ("1.1.0", "~> 1.0.4"),
        ("1.2.0", "~> 1.1"), ("1.10.0", "~> 1.1"), ("2.0.0", "~> 1.1"),
        ("6.75.0", "~> 6.0"), ("7.0.0", "~> 6.0"),
        ("1.17.3", ">= 1.11, < 2.0"), ("1.17.3", "~> 1.16.0"),
        ("1.2.0-beta", ">= 1.0"), ("1.2.0-beta", "= 1.2.0-beta")]
for version, constraint in rows:
    print(f"{version:<11} {constraint:<16} {satisfies(version, constraint)}")
```

**[run here]** `OMP_NUM_THREADS=4 .venv/bin/python code/cloud/terraform/tf_steps.py --item version-constraints`

```text
1.0.5       ~> 1.0.4         True
1.0.10      ~> 1.0.4         True
1.1.0       ~> 1.0.4         False
1.2.0       ~> 1.1           True
1.10.0      ~> 1.1           True
2.0.0       ~> 1.1           False
6.75.0      ~> 6.0           True
7.0.0       ~> 6.0           False
1.17.3      >= 1.11, < 2.0   True
1.17.3      ~> 1.16.0        False
1.2.0-beta  >= 1.0           False
1.2.0-beta  = 1.2.0-beta     True
```

Every row with a documented answer matches the documentation's examples. The last two rows show the pre-release rule.

**Checked against the real CLI.** `required_version` applies the same rules to Terraform itself. [`examples/10_version_pin/main.tf`](../code/cloud/terraform/examples/10_version_pin/main.tf) asks for `~> 1.16.0`, and the installed Terraform is 1.17.3:

**[run here]** Terraform v1.17.3, transcript `version_pin/01_init.txt` (local/historical artifact omitted):

```text
$ terraform init -no-color
Initializing the backend...


Error: Unsupported Terraform Core version

  on main.tf line 3, in terraform:
   3:   required_version = "~> 1.16.0"

This configuration does not support Terraform version 1.17.3. To proceed,
either choose another supported Terraform version or update this version
constraint. Version constraints are normally set for good reason, so updating
the constraint may lead to other errors or unexpected behavior.
[exit code 1]
```

The model said `False` for `1.17.3` against `~> 1.16.0`, and Terraform refused. The test suite goes further when Terraform is installed: it writes a configuration containing only `required_version`, runs `terraform init` for a table of constraints, and checks that Terraform accepts exactly the constraints the model accepts (no provider download is needed, so this test runs offline).

**Common mistake: no upper bound.** `version = ">= 5.0"` in a root module accepted 6.0 the day it was released, with its breaking changes. Use `~>` in root modules and upgrade on purpose.

**Check yourself 4.2.** Which of `6.0.0`, `6.75.0`, `6.75.1` and `7.0.0` satisfy `~> 6.75`? Which satisfy `~> 6.75.0`?

<details><summary>Solution</summary>

`~> 6.75` means `>= 6.75, < 7.0`: `6.75.0`, `6.75.1` yes; `6.0.0` no (below 6.75); `7.0.0` no. `~> 6.75.0` means `>= 6.75.0, < 6.76.0`: `6.75.0` and `6.75.1` yes; the others no. Check with `satisfies("6.75.1", "~> 6.75.0")`.
</details>

### 4.3 The dependency lock file, and why it is committed

**Plain statement.** A constraint like `~> 2.9` allows many versions. The **dependency lock file**, `.terraform.lock.hcl`, records the exact version `terraform init` chose and checksums of the provider package, so that everyone who runs `init` later gets the same bytes. "At present, the dependency lock file tracks only *provider* dependencies. Terraform does not remember version selections for remote modules" [from docs, 2026-12-08](https://developer.hashicorp.com/terraform/language/files/dependency-lock). "You should include this file in your version control repository". To move to newer versions within the constraint, run `terraform init -upgrade`, which makes Terraform "disregard the existing selections".

Here is the real lock file from the first run:

**[run here]** Terraform v1.17.3, transcript `first_run/02_lockfile.txt` (local/historical artifact omitted):

```text
$ cat .terraform.lock.hcl
# This file is maintained automatically by "terraform init".
# Manual edits may be lost in future updates.

provider "registry.terraform.io/hashicorp/local" {
  version     = "2.9.1"
  constraints = "~> 2.9"
  hashes = [
    "h1:qGLHCuYSus+uHNnoEL4SuJqOs5yrNOcB7gnuHoVqizo=",
    "zh:25606c7a5e308144fb627f6e31611bb52ff72bb9ae2d27af39673ab1a6b3c1bf",
    "zh:2568c4ef4dab31821f6f7040af0d1a2aa2b9455b8d9cc546598b791b8ada34cd",
    "zh:25ac210f136042047975896e5e11fe6012425301c826d6b7ce22a49f96a1e0e8",
    "zh:55d3a7bf01eced8e1f259b548020ef1221c5687e0fe6b5b30f81ad0b4121ff12",
    "zh:6168d6934777b853c57815baa18a54101c604a6f1124ca47cd23d016c6f2f1e5",
    "zh:63c0aa17c8373f761123376226debffd1f2259901ff259d4547c520def9a6787",
    "zh:6d1f1572db6c85bd6d6b1b1deef247084e189816875f67e6bcc5d4736794e0a9",
    "zh:78d5eefdd9e494defcb3c68d282b8f96630502cac21d1ea161f53cfe9bb483b3",
    "zh:a8ea1c155bd5e0d695a28d3c0e2f542de8844e1791ea021f015a3f08e1c059e1",
    "zh:ccd790f97269509ade0574ef63c955d3943cb1d812c59177bd85ce4c1d17ca0f",
    "zh:dcfc17bb666e659a9daa9ff52fd8f6ec9ea519868726015e645955c372296332",
    "zh:eb83abbfa7f52cba609b48cbb9a6a5cab07780a672b2020fc2ba190e699a2516",
    "zh:eedffca70074ae153790fb23c4ace8d1637a60ceba4e3c42c8eaeda7c1f9d10f",
  ]
}

provider "registry.terraform.io/hashicorp/random" {
  version     = "3.9.1"
  constraints = "~> 3.9"
  hashes = [
    "h1:g40qr7yDmIpaur4SsK5BcOda3HSo1RJ6zHVMqN4EJ+0=",
    "zh:05f4734c1f0be840b711b3eff259ebc5fca436784c728955b1678078466f48d7",
    "zh:0b91bf19371d012434eba1deeb6aab77158def9b39601dcbd94450b3974a2a26",
    "zh:0ee6eacd47ec00183d55d726a4b6c4ce951a199f944bf22f1aa58392ebdfa7a2",
    "zh:19388a4074b76a89a43a6c8328d7ae8ee2e7de3d346af51e80d3e6d3d12925f1",
    "zh:23e74d48c5e2ac2e823fd527f49fee9db37d32a1990c9e3bf126ead697b843eb",
    "zh:3cabf7fbd096c520064aae3aba61aba670af83ab91291a71fa1b1332929c2b7f",
    "zh:5c0a3b8af0be60be4eca12ddee385cfa8babc1ec8e98cdf9de2f2274c73eabfa",
    "zh:60b4f8a8ef18f52bf8e19215229dae408bee732825964092db7c989fd2de4097",
    "zh:7359015acfedcbd6366f2329c854cf8d3c8ca5cd0faa89d2d37db358d6eba6c5",
    "zh:78d5eefdd9e494defcb3c68d282b8f96630502cac21d1ea161f53cfe9bb483b3",
    "zh:7b38758402f0e13a1071162da28994023cd2ac676e54af350c9ffd8dfa73fa7b",
    "zh:7c7fbb8895eb75bb4de1f933e98553bd99c8d048c89a925ddba490aa5a67f7dc",
    "zh:8c2b8c6a7ccdec16b73e2fb9f3700ea097f58c592571e4c5de60c93d2301732c",
  ]
}
[exit code 0]
```

**Reading it.** One `provider` block per provider, labelled with the full source address. `version` is the exact version chosen. `constraints` repeats your constraint. `hashes` holds checksums: `h1:` is "a mnemonic for 'hash scheme 1', which is the current preferred hashing scheme", and each `zh:` ("zip hash") is a SHA-256 checksum of one of the registry's zip packages, one per platform [from docs, 2026-12-08](https://developer.hashicorp.com/terraform/language/files/dependency-lock). If a downloaded package does not match a recorded checksum, `init` refuses it.

The `init` transcript itself says the same thing:

**[run here]** Terraform v1.17.3, transcript `first_run/01_init.txt` (local/historical artifact omitted) (excerpt: some lines omitted):

```text
$ terraform init -no-color
Initializing the backend...

Initializing provider plugins...
- Finding hashicorp/random versions matching "~> 3.9"...
- Finding hashicorp/local versions matching "~> 2.9"...
- Installing hashicorp/local v2.9.1...
- Installed hashicorp/local v2.9.1 (signed by HashiCorp)
- Installing hashicorp/random v3.9.1...
- Installed hashicorp/random v3.9.1 (signed by HashiCorp)

Terraform has created a lock file .terraform.lock.hcl to record the provider
selections it made above. Include this file in your version control repository
so that Terraform can guarantee to make the same selections by default when
you run "terraform init" in the future.
```

**Say it aloud.** "The lock file pins exact provider versions and checksums. Commit it. Upgrade with init dash upgrade, in a pull request."

**How to think.** A lock file change can select a new provider version or add platform checksums. Check which changed. For an upgrade, ask: which provider, from which version to which, and why now?

**Common mistake: a lock file missing a platform.** On a first installation from the registry, Terraform normally records signed package checksums for other platforms as well as the current platform's `h1:` checksum. The missing-platform risk arises when the **first installation** uses a filesystem or network mirror: the new lock file may contain checksums only for that platform. A later installation through a mirror need not fail if the lock file already contains a matching checksum. Use `terraform providers lock` with a `-platform=` option for each required platform to populate its hashes in advance [from docs, 2026-12-08](https://developer.hashicorp.com/terraform/language/files/dependency-lock#checksum-verification). For example, `terraform providers lock -platform=linux_amd64 -platform=linux_arm64` prepares for the laptop and Spark; review and commit the lock file change.

**Check yourself 4.3.** Your teammate's pull request changes only `.terraform.lock.hcl`: `version = "6.70.0"` becomes `version = "6.75.0"` for `hashicorp/aws`. What command produced this, and what should you ask before approving?

<details><summary>Solution</summary>

`terraform init -upgrade`, which chose the newest version allowed by the constraint (`~> 6.0`) instead of the recorded one. Ask: what changed between 6.70.0 and 6.75.0 (read the provider's changelog), does a plan against every environment show no unexpected changes, and why upgrade now. The lock file is the only file that changed, so the plan is the evidence.
</details>

## 5. The workflow: init, fmt, validate, plan, apply, destroy

**Plain statement.** Six commands make up daily Terraform work. Each one reads some files and writes others. Knowing which is how you avoid surprises.

| Command | What it does | Reads | Writes |
|---|---|---|---|
| `terraform init` | Prepares the working directory: initialises the backend, installs providers and modules [from docs, 2026-12-08](https://developer.hashicorp.com/terraform/cli/commands/init) | `.tf` files, `.terraform.lock.hcl`, the registry, configured backend storage | `.terraform/` (downloaded providers, module copies, backend settings), `.terraform.lock.hcl`; backend state during migration |
| `terraform fmt` | Rewrites `.tf` files into the canonical layout; `-check` only reports, with a non-zero exit status if anything would change; `-recursive` includes subdirectories [from docs, 2026-12-08](https://developer.hashicorp.com/terraform/cli/commands/fmt) | `.tf` files | the same `.tf` files (not with `-check`) |
| `terraform validate` | Checks syntax, references and argument names against provider schemas; "does not validate remote services"; "requires an initialized working directory" [from docs, 2026-12-08](https://developer.hashicorp.com/terraform/cli/commands/validate) | `.tf` files, `.terraform/` | nothing |
| `terraform plan` | Refreshes, compares, proposes [from docs, 2026-12-08](https://developer.hashicorp.com/terraform/cli/commands/plan) | `.tf` files, variables, state, the real world (through providers) | nothing, or a plan file with `-out=FILE` |
| `terraform apply` | Executes a plan (a saved one, or a fresh one after approval) [from docs, 2026-12-08](https://developer.hashicorp.com/terraform/cli/commands/apply) | everything `plan` reads, or the saved plan | the real world, state (and `terraform.tfstate.backup` with the local backend) |
| `terraform destroy` | "A convenience alias for" `terraform apply -destroy` [from docs, 2026-12-08](https://developer.hashicorp.com/terraform/cli/commands/destroy) | state, the real world | the real world, state |

**Say it aloud.** "Init prepares, fmt tidies, validate checks, plan proposes, apply acts, destroy removes."

**How to think.** Before each command, ask what it reads and writes. A normal `plan` reads provider objects and refreshes state in memory. An `apply` without a saved plan normally does that planning refresh too; `destroy` plans removals before executing them. An apply of a saved plan uses its recorded decisions without a new planning refresh. `apply`, `destroy`, `import` and the editing `state` subcommands write state. `init` initialises the configured backend and can contact its storage service; `init -migrate-state` can copy state to a new backend [from docs, 2026-12-08](https://developer.hashicorp.com/terraform/cli/commands/init#backend-initialization). Use `init -backend=false` for this course's AWS validation-only exercises. `fmt` and `validate` do not contact remote services. Before applying, inspect the complete plan and the environment it targets.

**`fmt`, for real.** The recorder broke one line's spacing (`length=2`) and ran `fmt -check -diff`, then `fmt`, then `fmt -check` again:

**[run here]** Terraform v1.17.3, transcript `fmt_demo/01_fmt_check_fails.txt` (local/historical artifact omitted):

```text
$ terraform fmt -check -diff -no-color
main.tf
--- old/main.tf
+++ new/main.tf
@@ -17,7 +17,7 @@
 
 # A random two-word name such as "lucky-gopher".
 resource "random_pet" "name" {
-  length=2
+  length = 2
 }
 
 # A file whose content refers to the pet name. The reference
[exit code 3]
```

**[run here]** Terraform v1.17.3, transcript `fmt_demo/02_fmt_fix.txt` (local/historical artifact omitted):

```text
$ terraform fmt
main.tf
[exit code 0]
```

**[run here]** Terraform v1.17.3, transcript `fmt_demo/03_fmt_check_passes.txt` (local/historical artifact omitted):

```text
$ terraform fmt -check
[exit code 0]
```

`-check` printed the file name, the diff, and exit code 3; a CI job treats any non-zero exit as failure. `fmt` fixed the file and printed its name. The second check printed nothing and exited 0. Formatting is never a matter of opinion in Terraform: there is one layout.

**`validate`, for real.** It passes quietly (`Success! The configuration is valid.`) or names the problem: §2.7 showed a cycle, §14.3 shows an ephemeral value used where it is not allowed.

**`plan -out`, then `apply PLANFILE`.** A plan made without `-out` ends with a warning that Terraform "can't guarantee to take exactly these actions if you run "terraform apply" now", because the world or the files might change in between. Saving the plan fixes the selected actions; it does not stop infrastructure changing before execution. Applying it makes no new planning refresh [from docs, 2026-12-08](https://developer.hashicorp.com/terraform/cli/commands/apply#saved-plan-mode). Terraform rejects a saved plan if its state has changed, but outside changes can still make execution fail or leave its assumptions stale:

**[run here]** Terraform v1.17.3, transcript `first_run/13_apply_saved.txt` (local/historical artifact omitted):

```text
$ terraform apply -no-color tfplan
local_file.greeting: Destroying... [id=9d52e6aa8a1fa39b7d3900551c3c9d2b5047680f]
local_file.greeting: Destruction complete after 0s
local_file.greeting: Creating...
local_file.greeting: Creation complete after 0s [id=ead08a86c6d880aad0bc5c7da339f0f44290de3f]

Apply complete! Resources: 1 added, 0 changed, 1 destroyed.

Outputs:

greeting_path = "./out/greeting.txt"
pet = "known-gobbler"
[exit code 0]
```

Applying a saved plan asks no question: approving the plan file was the approval. In a team, the plan file is produced in a pull request, reviewed, and applied after merge (§13.5, §17).

**Common mistake: running `plan` in the wrong directory.** Each directory is a separate configuration with its own state. `No changes` in the wrong directory proves nothing about the right one. Print `pwd` and `terraform state list` before trusting a plan.

**Check yourself 5.** You ran `terraform plan -out=tfplan`, reviewed it, and went to lunch. A colleague merged a change to the same configuration. What happens when you run `terraform apply tfplan`?

<details><summary>Solution</summary>

Terraform applies the saved plan or refuses it; it never silently re-plans. If the state changed after the plan was made (for example, your colleague applied), Terraform refuses. The author reproduced this **[run here]**: plan saved, a second apply changed the state, then `terraform apply tfplan` printed `Error: Saved plan is stale` and "The given plan file can no longer be applied because the state was changed by another operation after the plan was created." (transcript (local/historical artifact omitted)). If your colleague merged but has not applied, the state is unchanged and Terraform applies exactly what you reviewed, which does not include your colleague's change. Either way, plan again after a merge.
</details>

## 6. Your first real run: a checklist that costs nothing

This checklist runs the real Terraform CLI on [`examples/01_first_run/main.tf`](../code/cloud/terraform/examples/01_first_run/main.tf). It uses only the `hashicorp/local` and `hashicorp/random` providers. It needs no cloud account, creates one text file and one random value, and costs nothing. Do it by hand, typing each command, before using `tf_record.py`.

**File** [`examples/01_first_run/main.tf`](../code/cloud/terraform/examples/01_first_run/main.tf):

```hcl
# Example 01: the first real run. It uses only the local and random
# providers, so it costs nothing and needs no cloud account.
terraform {
  required_version = ">= 1.11, < 2.0"

  required_providers {
    local = {
      source  = "hashicorp/local"
      version = "~> 2.9"
    }
    random = {
      source  = "hashicorp/random"
      version = "~> 3.9"
    }
  }
}

# A random two-word name such as "lucky-gopher".
resource "random_pet" "name" {
  length = 2
}

# A file whose content refers to the pet name. The reference
# random_pet.name.id is an implicit dependency: the pet comes first.
resource "local_file" "greeting" {
  filename        = "${path.module}/out/greeting.txt"
  content         = "Hello, ${random_pet.name.id}!\n"
  file_permission = "0644"
}

output "greeting_path" {
  value = local_file.greeting.filename
}

output "pet" {
  value = random_pet.name.id
}
```

**Say it aloud, block by block.** "Terraform settings: Terraform 1.11 up to but not including 2.0; local provider about 2.9; random provider about 3.9. A random pet named name, two words long. A local file named greeting, written to out slash greeting dot txt, containing Hello, the pet's id, exclamation mark, newline, with permission 0644. Output greeting_path: the file's name. Output pet: the pet's id."

1. **Install Terraform** using [HashiCorp's installation instructions](https://developer.hashicorp.com/terraform/tutorials/aws-get-started/install-cli). Choose your operating system and follow its package-manager or manual-install steps, then check the version. This course used `Terraform v1.17.3 on linux_amd64`; on 2026-12-08 HashiCorp's release index listed 1.17.3 as the newest release [from docs, 2026-12-08](https://releases.hashicorp.com/terraform/).

   ```bash
   terraform version
   ```

2. **Copy the example into your own folder.** Never run Terraform inside `code/`: it would leave `.terraform/`, state files and the `out/` folder in the repository.

   ```bash
   mkdir -p work/day0/terraform/first_run
   cp code/cloud/terraform/examples/01_first_run/main.tf work/day0/terraform/first_run/
   cd work/day0/terraform/first_run
   ```

3. **Protect yourself from accidents.** Make sure no cloud credentials are in your environment for this exercise (`env | grep -c '^AWS_'` should print `0`). This configuration has no AWS provider, so nothing could reach AWS anyway; the habit matters later.

4. **Predict, then initialise.** Predict which providers and versions `init` will install. Then run `terraform init`. Compare with §4.3: the recorded run selected local 2.9.1 and random 3.9.1 and created `.terraform.lock.hcl`. This fresh copy has no lock file. Its constraints permit local `>= 2.9.0, < 3.0.0` and random `>= 3.9.0, < 4.0.0`, so a later minor version can be selected (§4.2).

5. **Format and validate.** `terraform fmt -check` (exit status 0 means already formatted) and `terraform validate` (`Success! The configuration is valid.`).

6. **Predict the plan, then plan.** Write the headlines and the summary line in your log. Run `terraform plan`. Compare with §2.3.

7. **Apply.** `terraform apply`, read the plan again, type `yes`. Note the pet name Terraform chose. Run `cat out/greeting.txt`.

8. **Look at what Terraform remembers.** `terraform state list`, `terraform state show local_file.greeting`, and `ls -A`. §7.1 explains every file.

9. **Change, predict, plan.** Change `Hello` to `Goodbye`. Predict (replacement, §2.5), then `terraform plan -out=tfplan`. Read the plan, then apply that reviewed file with `terraform apply tfplan`. Run `cat out/greeting.txt` to confirm the replacement before continuing.

10. **Make drift.** `rm out/greeting.txt`, then `terraform plan -refresh-only`, then `terraform plan`. Compare with §2.6. Run `terraform apply`, read its plan, and type `yes` to recreate the missing file. Check it with `cat out/greeting.txt` before the destroy step.

11. **Destroy.** Predict the order, then `terraform destroy` and type `yes`. Check that `out/greeting.txt` is gone and that `terraform state list` prints nothing.

12. **Clean up the folder.** `cd` back to the repository root. `work/day0/terraform/first_run/` now holds `.terraform/`, `.terraform.lock.hcl`, `terraform.tfstate` and `terraform.tfstate.backup`. Delete the folder when you finish, or keep it as a record; never copy state files into `code/` or commit them (§7.2).

**What this costs and how to undo it.** Nothing; step 11 undoes it. Two providers are downloaded (a few tens of megabytes, (my estimate)) into `.terraform/`.

The author's run of the same steps, command by command, is in `cli/first_run/` (local/historical artifact omitted). Your pet name will differ; your headlines and summary lines should not.

## 7. State in depth

### 7.1 What the state file contains

**Plain statement.** The state file is JSON. "Terraform stores your workspaces state as a JSON text file. Do not directly edit this file." [from docs, 2026-12-08](https://developer.hashicorp.com/terraform/language/state). The documentation also warns that "the state format is subject to change in new Terraform versions", and points programs to `terraform show -json` and `terraform output -json` instead [from docs, 2026-12-08](https://developer.hashicorp.com/terraform/language/state). So read the raw file to understand it, never to automate against it.

Here is the real `terraform.tfstate` after the first apply:

**[run here]** Terraform v1.17.3, transcript `first_run/09_cat_state.txt` (local/historical artifact omitted):

```text
$ cat terraform.tfstate
{
  "version": 4,
  "terraform_version": "1.17.3",
  "serial": 3,
  "lineage": "8c3c3a4c-6f87-f140-b834-ee4cad8993d8",
  "outputs": {
    "greeting_path": {
      "value": "./out/greeting.txt",
      "type": "string"
    },
    "pet": {
      "value": "known-gobbler",
      "type": "string"
    }
  },
  "resources": [
    {
      "mode": "managed",
      "type": "local_file",
      "name": "greeting",
      "provider": "provider[\"registry.terraform.io/hashicorp/local\"]",
      "instances": [
        {
          "schema_version": 0,
          "attributes": {
            "content": "Hello, known-gobbler!\n",
            "content_base64": null,
            "content_base64sha256": "ck9ac5yWtFkkJ4GaXi9I+NRqldG7rX57YBvXkRBMt9Q=",
            "content_base64sha512": "hrM+BcQUQWMmziz1M9zd+XN5Z0xjrLaewzmgypMVS8PAzhXRbUpkZ0XgoRsPrQQbVCBAim3bSCcfQRxdKPN6bA==",
            "content_md5": "7a26c926ca86a11e381c8186af42474f",
            "content_sha1": "9d52e6aa8a1fa39b7d3900551c3c9d2b5047680f",
            "content_sha256": "724f5a739c96b4592427819a5e2f48f8d46a95d1bbad7e7b601bd791104cb7d4",
            "content_sha512": "86b33e05c414416326ce2cf533dcddf97379674c63acb69ec339a0ca93154bc3c0ce15d16d4a646745e0a11b0fad041b5420408a6ddb48271f411c5d28f37a6c",
            "directory_permission": "0777",
            "file_permission": "0644",
            "filename": "./out/greeting.txt",
            "id": "9d52e6aa8a1fa39b7d3900551c3c9d2b5047680f",
            "sensitive_content": null,
            "source": null
          },
          "sensitive_attributes": [
            [
              {
                "type": "get_attr",
                "value": "sensitive_content"
              }
            ]
          ],
          "identity_schema_version": 0,
          "dependencies": [
            "random_pet.name"
          ]
        }
      ]
    },
    {
      "mode": "managed",
      "type": "random_pet",
      "name": "name",
      "provider": "provider[\"registry.terraform.io/hashicorp/random\"]",
      "instances": [
        {
          "schema_version": 0,
          "attributes": {
            "id": "known-gobbler",
            "keepers": null,
            "length": 2,
            "prefix": null,
            "separator": "-"
          },
          "sensitive_attributes": [],
          "identity_schema_version": 0
        }
      ]
    }
  ],
  "check_results": null
}
[exit code 0]
```

**Reading it, field by field.**

- `version: 4` — the version of the state file format (observed; the raw format is not formally documented, as quoted above).
- `terraform_version` — the Terraform version that last wrote it.
- `serial` — a counter that increases each time the state is written. Here it is 3 after a single apply of two resources, so that apply wrote the state more than once (observed; the exact write schedule is not documented).
- `lineage` — a random identifier given to this state when it was first created. Two state files with different lineages are different histories, and Terraform refuses to treat one as an update of the other.
- `outputs` — every output value, with its type.
- `resources` — one entry per resource block: `mode` (`managed` for resources, `data` for data sources), `type`, `name`, `provider`, and `instances`. Each instance holds every `attributes` value the provider returned, including the full file content and its hashes, and `dependencies`, the addresses it depended on when it was created. That list is what lets Terraform destroy in the right order even after you delete the configuration.
- `sensitive_attributes` — paths of attributes the provider marks sensitive. Marking is for display only; the values themselves are stored in the clear (§14.1).

**Say it aloud.** "The state maps each address to the provider's full record of the real object, plus its dependencies, with a serial number and a lineage."

**How to think.** Whenever you see a state file, ask: who can read it? What secrets are in its attributes? Is this the only copy? Who else could write it at the same time?

### 7.2 Why state is sensitive and must not be committed

The documentation is direct: "Treat your state file as sensitive data by excluding it from Git workflows" [from docs, 2026-12-08](https://developer.hashicorp.com/terraform/language/state/sensitive-data). The style guide's `.gitignore` advice says not to commit "your `terraform.tfstate` state file, including `terraform.tfstate.*` backup state files", the `.terraform` directory, or "any `.tfvars` files that contain sensitive information", and to always commit "your `.terraform.lock.hcl` dependency lock file" [from docs, 2026-12-08](https://developer.hashicorp.com/terraform/language/style). A `.gitignore` for a Terraform repository therefore starts like this (a sketch to adapt, not a file in this repository):

```text
.terraform/
*.tfstate
*.tfstate.*
*.tfplan
tfplan
crash.log
secret.auto.tfvars
```

Three reasons state stays out of Git. It contains every attribute of every resource, which can include passwords and keys (§14.1 shows a real password in a real state file). It changes on every apply, so two people's commits would conflict, and a merge of two state files is meaningless. And Git has no lock: two people could apply from two copies and both "win".

**Common mistake: committing `terraform.tfstate` once.** Deleting it in the next commit does not remove it from history. If it contained a secret, treat the secret as leaked: rotate it first, then clean history, as the [Git course §3.9](00_git_and_github_for_research.md#39-secrets-rotate-first-then-repair-storage) teaches.

### 7.3 Backends: local and remote

**Plain statement.** A **backend** decides where state is stored and how it is locked. "Terraform uses a backend called `local` by default", which writes `terraform.tfstate` in the working directory [from docs, 2026-12-08](https://developer.hashicorp.com/terraform/language/backend). A remote backend stores state in a shared service, so a team and a CI pipeline all read and write one copy. A backend is configured with a nested `backend` block inside the `terraform` block, and "a backend block cannot refer to named values (like input variables, locals, or data source attributes)" — Terraform needs the backend before it evaluates anything else. Values left out can be supplied at `init` time with `-backend-config` (a *partial configuration*); the same page warns that such values end up "in both the `.terraform` subdirectory and in plan files", so never pass secrets that way.

**Say it aloud.** "The backend is where state lives. Local by default; S3 for a team."

#### The S3 backend and its locking: what the documentation says today

On AWS, the usual remote backend is `s3`. Its current documentation says: "This backend also supports state locking which can be enabled by setting the `use_lockfile` argument to `true`." and "Locking can be enabled via S3 or DynamoDB. However, DynamoDB-based locking is deprecated and will be removed in a future minor version." The `dynamodb_table` argument is marked "(Optional, Deprecated)" [from docs, 2026-12-08](https://developer.hashicorp.com/terraform/language/backend/s3). The history is in Terraform's changelogs: v1.10.0 (November 27, 2024) noted that "the s3 backend now supports S3 native state locking" [from docs, 2026-12-08](https://github.com/hashicorp/terraform/blob/v1.10/CHANGELOG.md), and v1.11.0 (February 27, 2025) made "S3 native state locking ... generally available" and deprecated "the DynamoDB-related arguments in favor of this new locking mechanism" [from docs, 2026-12-08](https://github.com/hashicorp/terraform/blob/v1.11/CHANGELOG.md).

**File** [`examples/13_s3_backend/backend.tf`](../code/cloud/terraform/examples/13_s3_backend/backend.tf):

```hcl
# Example 13: remote state in S3 with S3-native locking (use_lockfile).
# Validate with "terraform init -backend=false"; a real init needs the
# bucket to exist and credentials that can read and write the key.
terraform {
  required_version = ">= 1.11, < 2.0"

  backend "s3" {
    bucket       = "example-org-terraform-state"
    key          = "network/dev/terraform.tfstate"
    region       = "us-east-1"
    encrypt      = true
    use_lockfile = true
  }

  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 6.0"
    }
  }
}

provider "aws" {
  region = "us-east-1"
}

output "backend_note" {
  value = "state lives in s3://example-org-terraform-state/network/dev/terraform.tfstate"
}
```

**Say it aloud.** "State lives in the bucket example-org-terraform-state under the key network slash dev slash terraform dot tfstate, in us-east-1, encrypted, locked with an S3 lock file."

The same page lists what the backend needs. It is "highly recommended that you enable Bucket Versioning on the S3 bucket to allow for state recovery". The identity running Terraform needs `s3:ListBucket` on the bucket and `s3:GetObject` and `s3:PutObject` on the state key; with `use_lockfile`, "`s3:GetObject`, `s3:PutObject`, and `s3:DeleteObject` are required on the lock file, e.g., `arn:aws:s3:::mybucket/path/to/my/key.tflock`" [from docs, 2026-12-08](https://developer.hashicorp.com/terraform/language/backend/s3). `encrypt = true` enables "server side encryption of the state and lock files".

Be exact about what was and was not checked for this file. A real `init` would need the bucket to exist and real credentials, so it was not run. The recorder ran `terraform init -backend=false` and then `terraform validate`, and that tells you less than it seems, for two reasons a reviewer of this lesson found:

1. `-backend=false` skips the backend, and `validate` does not read the `backend` block's arguments at all. The reviewer wrote a backend block containing `no_such_argument = "misspelt on purpose"`, ran the same two commands, and got `Success! The configuration is valid.` **[run here]** (transcript (local/historical artifact omitted)). So no command in this course has tested the spelling of `use_lockfile`, `encrypt` or `key`; they rest on the documentation quoted above. A misspelt backend argument is first reported by a real `terraform init`.
2. The saved validate transcript for this example (local/historical artifact omitted) does not show success. It shows `Error: ... the cached package for registry.terraform.io/hashicorp/aws 6.75.0 (in .terraform/providers) does not match any of the checksums recorded in the dependency lock file`. That error is about the provider download on the recording machine (the lock-file check of §4.3 refusing a package), not about this file; §14.3 reads the same error line by line. The author's notes report that the test suite's online run validated every AWS configuration, but that run's output was not saved, so for this file treat "validates" as **(unverified)** until you run it yourself.

**What this costs and how to undo it.** The state bucket is an ordinary S3 bucket; S3 charges for "storage pricing, request and data retrieval pricing, data transfer" and other features [from docs, 2026-12-08](https://aws.amazon.com/s3/pricing/). A few state files are tiny, but look up the current price for your region on that page rather than trusting any number here. Undo: move state back with `terraform init -migrate-state` after removing the backend block (the command's prompts were not run in this course **(unverified)**), then empty and delete the bucket. Create the state bucket itself once, outside the configuration that uses it (a "bootstrap" configuration with local state, or by hand with review), because a configuration cannot store its state in a bucket it has not created yet.

**Common mistake: one state file for everything.** A single state for network, databases and applications means every plan reads everything, every apply locks everything, and one mistake can touch anything. Split state by lifecycle and ownership: one backend `key` per component and environment, as [`environments/`](../code/cloud/terraform/environments/) does (§11).

### 7.4 State locking: two applies at once

**Plain statement.** If two applies wrote the same state at the same time, one would overwrite the other's record, and Terraform would lose track of real objects. A **lock** prevents that: "Terraform will lock your state for all operations that could write state" [from docs, 2026-12-08](https://developer.hashicorp.com/terraform/language/state/locking). The local backend locks the state file on disk; the S3 backend writes a `.tflock` object next to the state key.

**Say it aloud.** "Only one writer at a time. The second one waits or fails."

**The model.** Each would-be holder writes its details to a private draft file, then asks the operating system to `os.link` the draft to the lock file's name. Creating a link fails with `FileExistsError` if the name already exists, and the check and the creation happen as one atomic step, so exactly one caller succeeds, and the lock file has its full content from the moment it exists. An earlier draft created an empty file with `O_CREAT | O_EXCL` and then wrote the details into it; the test that starts eight threads at once caught a loser reading the lock in the gap before the winner had written anything, and crashing on an empty file. Two steps are a race even when each step is atomic.

**Model source** (`tf_steps.py`, `StateLock`):

```python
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
```

**Python check.** Item `state-lock`:

```python
import sys
sys.path.insert(0, 'code/cloud/terraform')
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
```

**[run here]** `OMP_NUM_THREADS=4 .venv/bin/python code/cloud/terraform/tf_steps.py --item state-lock`

```text
A: lock acquired, applying...
B: Error acquiring the state lock
  Who:       alice@laptop
  Operation: OperationTypeApply
A: apply complete, lock released
B with -lock-timeout: lock acquired after A finished
```

Two threads stand in for two engineers. The events force the order: A takes the lock; B tries while A holds it and fails, naming the holder; A releases. Then B tries again with a timeout, waits, and succeeds after A releases. That is the model of `-lock-timeout`.

**The real CLI.** [`examples/07_lock/main.tf`](../code/cloud/terraform/examples/07_lock/main.tf) has one `terraform_data` resource whose `local-exec` provisioner runs `sleep 6`, so its creation apply holds the lock for six seconds. A **provisioner** runs an extra operation alongside a resource action; `local-exec` runs a shell command on the machine running Terraform. It normally runs after creation, not after an in-place update [from docs, 2026-12-08](https://developer.hashicorp.com/terraform/language/provisioners#determine-when-provisioners-perform-tasks). The recorder started apply A, waited for its lock file to appear, and started apply B:

**[run here]** Terraform v1.17.3, transcript `lock/02_race.txt` (local/historical artifact omitted):

```text
# terminal A (started first)
$ terraform apply -auto-approve -no-color -var run=1

Terraform used the selected providers to generate the following execution
plan. Resource actions are indicated with the following symbols:
  + create

Terraform will perform the following actions:

  # terraform_data.slow will be created
  + resource "terraform_data" "slow" {
      + id     = (known after apply)
      + input  = "1"
      + output = (known after apply)
    }

Plan: 1 to add, 0 to change, 0 to destroy.
terraform_data.slow: Creating...
terraform_data.slow: Provisioning with 'local-exec'...
terraform_data.slow (local-exec): Executing: ["/bin/sh" "-c" "sleep 6"]
terraform_data.slow: Creation complete after 6s [id=9457cf4a-c139-6848-634e-c592a3b3fe6b]

Apply complete! Resources: 1 added, 0 changed, 0 destroyed.
[exit code 0]

# terminal B (started while A was running)
$ terraform apply -auto-approve -no-color -var run=2

Error: Error acquiring the state lock

Error message: resource temporarily unavailable
Lock Info:
  ID:        b76643ce-0670-be98-0190-e50757848267
  Path:      terraform.tfstate
  Operation: OperationTypeApply
  Who:       <user>@<host>
  Version:   1.17.3
  Created:   2026-12-08 22:03:02.552845403 +0000 UTC
  Info:      


Terraform acquires a state lock to protect the state from being written
by multiple users at the same time. Please resolve the issue above and try
again. For most commands, you can disable locking with the "-lock=false"
flag, but this is not recommended.
[exit code 1]
```

Apply B failed at once with `Error acquiring the state lock`, printing the lock's metadata: its `ID`, the state `Path`, the `Operation`, `Who` (the user and host, replaced here by `<user>@<host>`), the Terraform `Version` and the time it was `Created`. The line `Error message: resource temporarily unavailable` is not Terraform's wording: it is the operating system's standard text for "you asked for a lock without waiting, and another process holds it" (Linux error `EAGAIN`). So on this machine the local backend's lock is an operating-system lock on the state file, with the holder's details written beside it for the error message to print (observed in this run; the locking page does not describe the local backend's internals, so treat the mechanism as **(unverified)**). The model's lock file imitates the behaviour, one holder at a time and a loser who is told who holds it, not the mechanism. Apply A completed normally. Then the recorder ran a third apply with `-lock-timeout=30s`, which tells Terraform to keep retrying for up to 30 seconds instead of failing at once. By then A had finished and no lock was held, so it proceeded immediately; the real run shows the flag, not a wait (the model above shows the wait):

**[run here]** Terraform v1.17.3, transcript `lock/03_apply_with_timeout.txt` (local/historical artifact omitted):

```text
$ terraform apply -auto-approve -no-color -lock-timeout=30s -var run=3
terraform_data.slow: Refreshing state... [id=9457cf4a-c139-6848-634e-c592a3b3fe6b]

Terraform used the selected providers to generate the following execution
plan. Resource actions are indicated with the following symbols:
  ~ update in-place

Terraform will perform the following actions:

  # terraform_data.slow will be updated in-place
  ~ resource "terraform_data" "slow" {
        id     = "9457cf4a-c139-6848-634e-c592a3b3fe6b"
      ~ input  = "1" -> "3"
      ~ output = "1" -> (known after apply)
    }

Plan: 0 to add, 1 to change, 0 to destroy.
terraform_data.slow: Modifying... [id=9457cf4a-c139-6848-634e-c592a3b3fe6b]
terraform_data.slow: Modifications complete after 0s [id=9457cf4a-c139-6848-634e-c592a3b3fe6b]

Apply complete! Resources: 0 added, 1 changed, 0 destroyed.
[exit code 0]
```

This transcript is also this course's real example of `~ update in-place`: `terraform_data`'s `input` can change on the existing object, so the plan says `1 to change`. The `sleep 6` provisioner did not run again: the modification took 0s (observed). Here the provisioner holds a lock open; §14.2 uses another to consume an ephemeral token.

**How to think.** When you see a lock error, ask: who holds it (read `Who` and `Created`)? Is that operation still running? If yes, wait. If the process died (a laptop closed mid-apply, a CI job killed), the lock is stale, and only then consider `terraform force-unlock LOCK_ID`. The documentation says "Be very careful with this command", that unlocking while someone else holds the lock "could cause multiple writers", and that force-unlock "should only be used to unlock your own lock in the situation where automatic unlocking failed" [from docs, 2026-12-08](https://developer.hashicorp.com/terraform/language/state/locking).

**Common mistake: `-lock=false` to "get past" the error.** The documentation allows it for most commands "but we do not recommend it" [from docs, 2026-12-08](https://developer.hashicorp.com/terraform/language/state/locking). The error is the protection working.

**Check yourself 7.4.** In the model, what would happen if `StateLock.acquire` checked `self.path.exists()` and then created the file in a separate step, instead of using `os.link`?

<details><summary>Solution</summary>

Both processes could run the existence check before either created the file; both would see "no lock" and both would proceed. This is a *race condition*: a gap between checking and acting. `os.link` (like `O_CREAT | O_EXCL`) makes check-and-create one atomic operation in the operating system, so exactly one caller succeeds; linking a finished draft also makes sure nobody ever reads a half-written lock. Remote backends need the same property from their storage service; S3 native locking relies on S3 refusing to create a lock object that already exists (the mechanism is not described on the backend page, so treat this sentence as **(unverified)**).
</details>

### 7.5 The `terraform state` subcommands

**Plain statement.** The `terraform state` command reads and edits state without touching real objects. The documentation lists the subcommands `identities`, `list`, `mv`, `pull`, `replace-provider`, `rm` and `show` [from docs, 2026-12-08](https://developer.hashicorp.com/terraform/cli/commands/state).

| Subcommand | What it does | Say it aloud |
|---|---|---|
| `state list` | every address in state | "list what Terraform manages" |
| `state show ADDRESS` | every recorded attribute of one instance | "show what Terraform knows about this one" |
| `state mv OLD NEW` | rename an address in state | "move the record, not the object" |
| `state rm ADDRESS` | "removes the binding to an existing remote object without first destroying it" [from docs, 2026-12-08](https://developer.hashicorp.com/terraform/cli/commands/state/rm) | "forget it, keep it" |
| `state pull` | print the current state (useful with a remote backend) | "fetch the state" |
| `state replace-provider` | change the provider source recorded for resources | "re-point the provider" |

The installed CLI has one more subcommand that the page's list leaves out: `terraform state -help` on v1.17.3 also prints `push`, "Update remote state from a local state file" **[run here]** (check 5 (local/historical artifact omitted)). `state push` overwrites the shared state with a file from your disk. It is a disaster-recovery tool; if you ever think you need it, stop and ask a second person first.

**[run here]** Terraform v1.17.3, transcript `first_run/07_state_list.txt` (local/historical artifact omitted):

```text
$ terraform state list
local_file.greeting
random_pet.name
[exit code 0]
```

**[run here]** Terraform v1.17.3, transcript `first_run/08_state_show.txt` (local/historical artifact omitted):

```text
$ terraform state show -no-color local_file.greeting
# local_file.greeting:
resource "local_file" "greeting" {
    content              = <<-EOT
        Hello, known-gobbler!
    EOT
    content_base64sha256 = "ck9ac5yWtFkkJ4GaXi9I+NRqldG7rX57YBvXkRBMt9Q="
    content_base64sha512 = "hrM+BcQUQWMmziz1M9zd+XN5Z0xjrLaewzmgypMVS8PAzhXRbUpkZ0XgoRsPrQQbVCBAim3bSCcfQRxdKPN6bA=="
    content_md5          = "7a26c926ca86a11e381c8186af42474f"
    content_sha1         = "9d52e6aa8a1fa39b7d3900551c3c9d2b5047680f"
    content_sha256       = "724f5a739c96b4592427819a5e2f48f8d46a95d1bbad7e7b601bd791104cb7d4"
    content_sha512       = "86b33e05c414416326ce2cf533dcddf97379674c63acb69ec339a0ca93154bc3c0ce15d16d4a646745e0a11b0fad041b5420408a6ddb48271f411c5d28f37a6c"
    directory_permission = "0777"
    file_permission      = "0644"
    filename             = "./out/greeting.txt"
    id                   = "9d52e6aa8a1fa39b7d3900551c3c9d2b5047680f"
}
[exit code 0]
```

For renames and removals, the documentation now prefers configuration blocks to these commands: "Instead of using the `terraform state rm` command, you can use `removed` blocks to remove resources" [from docs, 2026-12-08](https://developer.hashicorp.com/terraform/cli/commands/state/rm). A block in a pull request is reviewed and repeatable; a command typed on a laptop is neither. §7.6 shows both.

### 7.6 Refactoring without destruction: `moved`, `removed` and `import`

These examples use three blocks to change what Terraform manages while keeping the existing objects intact. This depends on their settings and on the rest of the plan: `removed` destroys by default, and an import plan can also update or replace an object. [`examples/05_refactor/`](../code/cloud/terraform/examples/05_refactor/) has four stages, applied in order to the same state.

#### `moved`: rename an address

**Plain statement.** If you rename `local_file.tmp` to `local_file.report` in the configuration, Terraform sees one address disappear and another appear, and plans a destroy and a create. A `moved` block says they are the same object; "as a result, Terraform does not destroy the resource during the Terraform run" [from docs, 2026-12-08](https://developer.hashicorp.com/terraform/language/block/moved).

**File** [`examples/05_refactor/2_moved/main.tf`](../code/cloud/terraform/examples/05_refactor/2_moved/main.tf):

```hcl
# Stage 2: rename the resource without destroying the file.
terraform {
  required_version = ">= 1.11, < 2.0"

  required_providers {
    local = {
      source  = "hashicorp/local"
      version = "~> 2.9"
    }
    random = {
      source  = "hashicorp/random"
      version = "~> 3.9"
    }
  }
}

resource "local_file" "report" {
  filename        = "${path.module}/out/report.txt"
  content         = "quarterly report\n"
  file_permission = "0644"
}

# The moved block tells Terraform the object at the old address is now
# the object at the new address. Without it, the plan destroys and recreates.
moved {
  from = local_file.tmp
  to   = local_file.report
}
```

**Say it aloud.** "Moved from local_file dot tmp to local_file dot report."

The model, without and then with the `moved` block:

**Python check.** Item `moved`:

```python
import sys
sys.path.insert(0, 'code/cloud/terraform')
from tf_steps import FakeCloud, apply, plan, render_plan

def file(name):
    return {name: {"type": "local_file", "args": {
        "filename": "./out/report.txt", "content": "quarterly report\n"}}}

state, cloud = {}, FakeCloud()
apply(plan(file("local_file.tmp"), state), file("local_file.tmp"), state, cloud)
print(render_plan(plan(file("local_file.report"), state)))
print("---")
print(render_plan(plan(file("local_file.report"), state,
                       moved=[("local_file.tmp", "local_file.report")])))
```

**[run here]** `OMP_NUM_THREADS=4 .venv/bin/python code/cloud/terraform/tf_steps.py --item moved`

```text
  # local_file.report will be created
  + local_file.report
  # local_file.tmp will be destroyed
  - local_file.tmp
Plan: 1 to add, 0 to change, 1 to destroy.
---
  # local_file.tmp has moved to local_file.report
Plan: 0 to add, 0 to change, 0 to destroy.
```

The real plan with the `moved` block:

**[run here]** Terraform v1.17.3, transcript `refactor/03_plan_moved.txt` (local/historical artifact omitted):

```text
$ terraform plan -no-color
local_file.report: Refreshing state... [id=b08f5c2b1517343080cb04853d60bdb5a13a27ce]

Terraform will perform the following actions:

  # local_file.tmp has moved to local_file.report
    resource "local_file" "report" {
        id                   = "b08f5c2b1517343080cb04853d60bdb5a13a27ce"
        # (10 unchanged attributes hidden)
    }

Plan: 0 to add, 0 to change, 0 to destroy.

─────────────────────────────────────────────────────────────────────────────

Note: You didn't use the -out option to save this plan, so Terraform can't
guarantee to take exactly these actions if you run "terraform apply" now.
[exit code 0]
```

`# local_file.tmp has moved to local_file.report` and `Plan: 0 to add, 0 to change, 0 to destroy.` After apply, `terraform state list` shows only the new address:

**[run here]** Terraform v1.17.3, transcript `refactor/05_state_list_moved.txt` (local/historical artifact omitted):

```text
$ terraform state list
local_file.report
[exit code 0]
```

Keep `moved` blocks in the configuration for a while after applying, so that every copy of the state (every environment, every teammate's branch) gets the same rename (my estimate of good practice).

#### `removed`: stop managing, keep the object

**File** [`examples/05_refactor/3_removed/main.tf`](../code/cloud/terraform/examples/05_refactor/3_removed/main.tf):

```hcl
# Stage 3: stop managing the file, but keep the file on disk.
terraform {
  required_version = ">= 1.11, < 2.0"

  required_providers {
    local = {
      source  = "hashicorp/local"
      version = "~> 2.9"
    }
    random = {
      source  = "hashicorp/random"
      version = "~> 3.9"
    }
  }
}

removed {
  from = local_file.report

  lifecycle {
    destroy = false
  }
}
```

A `removed` block destroys the object by default. "Set `destroy` to `false` to remove the resource from state without destroying the actual resource" [from docs, 2026-12-08](https://developer.hashicorp.com/terraform/language/block/removed#lifecycle). `removed` blocks need Terraform v1.7 or later [from docs, 2026-12-08](https://developer.hashicorp.com/terraform/language/modules/configuration).

**[run here]** Terraform v1.17.3, transcript `refactor/06_plan_removed.txt` (local/historical artifact omitted):

```text
$ terraform plan -no-color

Terraform used the selected providers to generate the following execution
plan. Resource actions are indicated with the following symbols:

Terraform will perform the following actions:

 # local_file.report will no longer be managed by Terraform, but will not be destroyed
 # (destroy = false is set in the configuration)
 . resource "local_file" "report" {
        id                   = "b08f5c2b1517343080cb04853d60bdb5a13a27ce"
        # (10 unchanged attributes hidden)
    }

Plan: 0 to add, 0 to change, 0 to destroy.

Warning: Some objects will no longer be managed by Terraform

If you apply this plan, Terraform will discard its tracking information for
the following objects, but it will not delete them:
 - local_file.report

After applying this plan, Terraform will no longer manage these objects. You
will need to import them into Terraform to manage them again.

─────────────────────────────────────────────────────────────────────────────

Note: You didn't use the -out option to save this plan, so Terraform can't
guarantee to take exactly these actions if you run "terraform apply" now.
[exit code 0]
```

**[run here]** Terraform v1.17.3, transcript `refactor/09_file_still_there.txt` (local/historical artifact omitted):

```text
$ cat out/report.txt
quarterly report
[exit code 0]
```

The plan used a new symbol, `.`, with the words "will no longer be managed by Terraform, but will not be destroyed", and a warning that you "will need to import them into Terraform to manage them again." After apply, the file is still on disk and the state is empty.

#### `import`: adopt an object that already exists

**Plain statement.** Sometimes an object was created by hand and you want Terraform to manage it. "The `import` block instructs Terraform to import existing infrastructure resources into Terraform" [from docs, 2026-12-08](https://developer.hashicorp.com/terraform/language/block/import). You write the resource block yourself, plus an `import` block naming the address and the provider's ID for the object. The older `terraform import` command does the same imperatively [from docs, 2026-12-08](https://developer.hashicorp.com/terraform/cli/commands/import). `terraform plan -generate-config-out=FILE` can draft the resource block for you; the documentation calls it experimental [from docs, 2026-12-08](https://developer.hashicorp.com/terraform/language/import/generating-configuration).

**File** [`examples/05_refactor/4_import/main.tf`](../code/cloud/terraform/examples/05_refactor/4_import/main.tf):

```hcl
# Stage 4: adopt an object that already exists with an import block.
terraform {
  required_version = ">= 1.11, < 2.0"

  required_providers {
    local = {
      source  = "hashicorp/local"
      version = "~> 2.9"
    }
    random = {
      source  = "hashicorp/random"
      version = "~> 3.9"
    }
  }
}

# random_string supports import: the import ID is the string itself.
import {
  to = random_string.adopted
  id = "made-by-hand"
}

resource "random_string" "adopted" {
  length  = 12
  special = true
}
```

`random_string` is one of the few local resources that supports import; its import ID is the string itself, so this "adopts" the value `made-by-hand`.

**[run here]** Terraform v1.17.3, transcript `refactor/10_plan_import.txt` (local/historical artifact omitted):

```text
$ terraform plan -no-color
random_string.adopted: Preparing import... [id=made-by-hand]
random_string.adopted: Refreshing state... [id=made-by-hand]

Terraform will perform the following actions:

  # random_string.adopted will be imported
    resource "random_string" "adopted" {
        id          = "made-by-hand"
        length      = 12
        lower       = true
        min_lower   = 0
        min_numeric = 0
        min_special = 0
        min_upper   = 0
        number      = true
        numeric     = true
        result      = "made-by-hand"
        special     = true
        upper       = true
    }

Plan: 1 to import, 0 to add, 0 to change, 0 to destroy.

─────────────────────────────────────────────────────────────────────────────

Note: You didn't use the -out option to save this plan, so Terraform can't
guarantee to take exactly these actions if you run "terraform apply" now.
[exit code 0]
```

The headline says `will be imported`, there is no `+` or `~`, and the summary begins `1 to import`. If the resource block disagreed with the real object (say `length = 10`), the plan would also show changes: an import plan is where you make your configuration match reality before Terraform takes ownership. Then `terraform state rm` forgets it again, leaving the value untouched:

**[run here]** Terraform v1.17.3, transcript `refactor/13_state_rm.txt` (local/historical artifact omitted):

```text
$ terraform state rm random_string.adopted
Removed random_string.adopted
Successfully removed 1 resource instance(s).
[exit code 0]
```

**What this costs and how to undo it.** Nothing on the local disk. These examples keep the objects intact because the import configuration matches the object, the move changes only its address, and the `removed` block explicitly sets `destroy = false`. The same conditions matter on AWS. Inspect the complete plan for updates, replacements or deletions. Reverse a move with a reverse `moved` block and a matching resource address; import an object you stopped managing; or undo an import with `removed` and `lifecycle { destroy = false }`. Review each resulting plan.

### 7.7 When state and reality disagree

| What you see | What it means | What to do |
|---|---|---|
| A refresh-only plan shows `has been deleted` | Someone deleted the object | Decide: recreate it (normal apply) or remove it from the configuration |
| A refresh-only plan shows `has changed` | Someone edited the object | Decide: copy the change into the configuration, or apply to revert it |
| Plan wants to create something that exists | The object exists but is not in this state | `import` it, after checking no other state manages it |
| Plan wants to destroy something you still need | It was removed from the configuration, or the address changed | Restore the block, or add a `moved` block |
| Two states manage the same object | A copy-paste between configurations | Remove it from one state with a `removed` block (`destroy = false`) |
| The state file is lost | No backup, no remote backend | `import` every object again; this is why remote state with versioning matters |

**Check yourself 7.** A teammate renamed `module.logs` to `module.audit_logs` in a pull request, without a `moved` block. The plan says `Plan: 8 to add, 0 to change, 8 to destroy.` What happened, and what do you ask for?

<details><summary>Solution</summary>

Every resource inside the module changed address, from `module.logs.…` to `module.audit_logs.…`. Terraform sees eight old addresses gone and eight new ones, so it plans to destroy the old objects and create new ones; for buckets that means losing data. Ask for a `moved` block with `from = module.logs` and `to = module.audit_logs`, written on separate lines like the one in §7.6. (HCL allows a one-line block only when it holds a single argument; `moved { from = …  to = … }` on one line fails with `Error: Invalid single-argument block definition`, as check 2 (local/historical artifact omitted) shows.) The next plan should show eight `has moved to` headlines and `0 to add, 0 to change, 0 to destroy`.
</details>

## 8. Variables, tfvars, environment variables and precedence

### 8.1 Six places a variable's value can come from

**Plain statement.** An input variable is declared once, in a `variable` block, but its value can come from six places. A **tfvars file** is a file of plain assignments such as `color = "blue"`. Terraform loads `terraform.tfvars` and `terraform.tfvars.json` automatically, and every file ending `.auto.tfvars` or `.auto.tfvars.json`. You can name other files with `-var-file=FILE`, and single values with `-var 'NAME=VALUE'`. An **environment variable** named `TF_VAR_` followed by the variable's name also sets it: "You can set environment variables using the `TF_VAR_` prefix to a variable name" [from docs, 2026-12-08](https://developer.hashicorp.com/terraform/language/values/variables#assign-values-to-variables).

When several sources set the same variable, the documentation gives the precedence for a root module, highest first [from docs, 2026-12-08](https://developer.hashicorp.com/terraform/language/values/variables#assign-values-to-variables):

1. "Any `-var` and `-var-file` options on the command line in the order provided and variables from HCP Terraform"
2. "Any `*.auto.tfvars` or `*.auto.tfvars.json` files in lexical order"
3. "The `terraform.tfvars.json` file"
4. "The `terraform.tfvars` file"
5. "Environment variables"
6. "The `default` argument of the `variable` block"

**Say it aloud.** "Command line beats auto files, auto files beat terraform.tfvars.json, which beats terraform.tfvars, which beats TF_VAR environment variables, which beat the default."

**How to think.** When a variable has a surprising value, walk the list from the top: is there a `-var` or `-var-file` in the command (or in a CI script, or a `TF_CLI_ARGS` variable)? Any `*.auto.tfvars` file? `terraform.tfvars.json`? `terraform.tfvars`? A `TF_VAR_` variable in your shell? In Bash, `compgen -e | grep '^TF_VAR_'` lists exported names without values. Inspect a value only after confirming it is not a secret; Terraform's `sensitive` flag cannot redact shell output. Only then check the default.

### 8.2 The resolver in Python

"In lexical order" means sorted as text, so `b.auto.tfvars` is loaded after `a.auto.tfvars` and wins. Within the command line, a later `-var` overrides an earlier one. The model applies the sources from lowest to highest, letting each overwrite the last:

**Model source** (`tf_steps.py`, `resolve_variable`):

```python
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
```

**Worked example.** Every source sets `color`. Predict the value, then remove the sources one at a time from the top.

**Python check.** Item `precedence`:

```python
import sys
sys.path.insert(0, 'code/cloud/terraform')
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
```

**[run here]** `OMP_NUM_THREADS=4 .venv/bin/python code/cloud/terraform/tf_steps.py --item precedence`

```text
('from-cli', '-var')
('second', '-var')
('from-b.auto.tfvars', 'b.auto.tfvars')
('from-terraform.tfvars.json', 'terraform.tfvars.json')
('from-terraform.tfvars', 'terraform.tfvars')
('from-env', 'environment variable')
('from-default', 'default')
```

### 8.3 The same experiment with the real CLI

[`examples/06_precedence/`](../code/cloud/terraform/examples/06_precedence/) declares one variable and one output, and ships four tfvars files:

**File** [`examples/06_precedence/main.tf`](../code/cloud/terraform/examples/06_precedence/main.tf):

```hcl
# Example 06: where does var.color come from? No providers are needed.
terraform {
  required_version = ">= 1.11, < 2.0"
}

variable "color" {
  type    = string
  default = "from-default"
}

output "color" {
  value = var.color
}
```

**File** [`examples/06_precedence/terraform.tfvars`](../code/cloud/terraform/examples/06_precedence/terraform.tfvars):

```hcl
color = "from-terraform.tfvars"
```

**File** [`examples/06_precedence/b.auto.tfvars`](../code/cloud/terraform/examples/06_precedence/b.auto.tfvars):

```hcl
color = "from-b.auto.tfvars"
```

`terraform console` evaluates an expression and prints its value; piping `var.color` into it shows which source won, without planning anything. The recorder set `TF_VAR_color=from-env` and then removed one source at a time:

**[run here]** Terraform v1.17.3, transcript `precedence/02_console_1_cli.txt` (local/historical artifact omitted):

```text
# environment: TF_VAR_color=from-env
$ echo 'var.color' | terraform console -var color=from-cli
"from-cli"
[exit code 0]
```

**[run here]** Terraform v1.17.3, transcript `precedence/03_console_2_cli_twice.txt` (local/historical artifact omitted):

```text
# environment: TF_VAR_color=from-env
$ echo 'var.color' | terraform console -var color=first -var color=second
"second"
[exit code 0]
```

**[run here]** Terraform v1.17.3, transcript `precedence/04_console_3_auto_b.txt` (local/historical artifact omitted):

```text
# environment: TF_VAR_color=from-env
$ echo 'var.color' | terraform console
"from-b.auto.tfvars"
[exit code 0]
```

**[run here]** Terraform v1.17.3, transcript `precedence/05_console_4_auto_a.txt` (local/historical artifact omitted):

```text
# environment: TF_VAR_color=from-env
$ echo 'var.color' | terraform console
"from-a.auto.tfvars"
[exit code 0]
```

**[run here]** Terraform v1.17.3, transcript `precedence/06_console_5_tfvars_json.txt` (local/historical artifact omitted):

```text
# environment: TF_VAR_color=from-env
$ echo 'var.color' | terraform console
"from-terraform.tfvars.json"
[exit code 0]
```

**[run here]** Terraform v1.17.3, transcript `precedence/07_console_6_tfvars.txt` (local/historical artifact omitted):

```text
# environment: TF_VAR_color=from-env
$ echo 'var.color' | terraform console
"from-terraform.tfvars"
[exit code 0]
```

**[run here]** Terraform v1.17.3, transcript `precedence/08_console_7_env.txt` (local/historical artifact omitted):

```text
# environment: TF_VAR_color=from-env
$ echo 'var.color' | terraform console
"from-env"
[exit code 0]
```

**[run here]** Terraform v1.17.3, transcript `precedence/09_console_8_default.txt` (local/historical artifact omitted):

```text
# environment: (no TF_VAR_)
$ echo 'var.color' | terraform console
"from-default"
[exit code 0]
```

Every value matches the documented order and the model's prediction. The test suite checks both: the model against the documented list, and the model against these transcripts.

**Common mistake: a forgotten `TF_VAR_` in your shell.** You set `export TF_VAR_environment=prod` last week to test something. Today, in a directory with no tfvars file, Terraform plans against production names. The environment variable sits low in the order, so any tfvars file would hide it, which makes it harder to notice when it does apply. Put environment-specific values in files under version control (§11), not in your shell.

**Check yourself 8.3.** A directory contains `terraform.tfvars` with `region = "eu-west-1"` and `prod.auto.tfvars` with `region = "us-east-1"`. You run `terraform plan -var-file=dev.tfvars`, and `dev.tfvars` sets `region = "us-west-2"`. Which region does the plan use? What if you remove `-var-file`?

<details><summary>Solution</summary>

`us-west-2`: `-var-file` on the command line is highest. Without it, `prod.auto.tfvars` (an auto file) beats `terraform.tfvars`, so `us-east-1`. That second answer surprises people: an auto file named `prod` is loaded in every run. Avoid auto files that differ per environment.
</details>

### 8.4 Sensitive variables

**Plain statement.** A variable can be marked `sensitive = true` "to prevent Terraform from displaying the value in CLI output" [from docs, 2026-12-08](https://developer.hashicorp.com/terraform/language/block/variable). That is all it does: "Terraform still stores the values of sensitive variables in your state" [from docs, 2026-12-08](https://developer.hashicorp.com/terraform/language/values/variables). §14 shows the real consequence and the real fix (`ephemeral`).

```hcl
variable "db_admin_password" {
  description = "Set from a secret store at run time, never in a committed file."
  type        = string
  sensitive   = true
}
```

**Say it aloud.** "Sensitive hides the value on screen. It does not hide it in state."

### 8.5 Outputs and locals, revisited

An `output` block reports a value after apply and returns values from a module. "Add the `sensitive` argument to an `output` block to hide that block's value in the CLI output of a Terraform operation"; "Terraform also records sensitive values in state, so anyone who can access your state data can access your sensitive values" [from docs, 2026-12-08](https://developer.hashicorp.com/terraform/language/block/output#sensitive). `terraform output NAME` prints one output. Know exactly when the hiding stops: only the list of all outputs (`terraform output` with no name) prints `<sensitive>`. Asking for one output by name prints its real value, "Terraform does not redact `sensitive` values when you specify the output by name", and "when using the `-json` or `-raw` command-line flags, Terraform displays `sensitive` values in plain text" [from docs, 2026-12-08](https://developer.hashicorp.com/terraform/cli/commands/output). A reviewer of this lesson confirmed all four cases on v1.17.3 **[run here]** (check 3 (local/historical artifact omitted)). So never run `terraform output NAME` for a secret in a CI job whose log other people can read.

Locals (§3.3) are internal names for expressions. A rule of thumb (my estimate): a variable is something the *caller* may change; a local is something *you* compute once and reuse; an output is something the caller may *read*.

## 9. Expressions and meta-arguments

A **meta-argument** is an argument that Terraform itself understands on any resource, whatever its type: `count`, `for_each`, `depends_on`, `lifecycle`, `provider`. This section covers the four that change plans, then the expression forms you will use daily.

### 9.1 `count`: N numbered copies

**Plain statement.** `count = 3` creates three instances of one resource block, addressed `TYPE.NAME[0]`, `[1]` and `[2]`. Inside the block, `count.index` is "the distinct index number starting with `0` corresponding to this instance" [from docs, 2026-12-08](https://developer.hashicorp.com/terraform/language/meta-arguments/count#referring-to-instances).

**Say it aloud.** `local_file.by_count[1]`: "local_file by_count, instance one" (the second one).

### 9.2 `for_each`: one copy per key, and why the key matters

**Plain statement.** "The `for_each` meta-argument accepts a map or a set of strings and creates an instance for each item in that map or set" [from docs, 2026-12-08](https://developer.hashicorp.com/terraform/language/meta-arguments/for_each). Instances are addressed by key, `TYPE.NAME["alpha"]`. Inside the block, `each.key` is "the map key or set member corresponding to this instance" and `each.value` "the map value corresponding to this instance". The keys "must be known before Terraform performs any remote resource operations", so you cannot key on an ID that only exists after apply. Note the words "a map or a set of strings": a plain list is refused. `for_each = ["a", "b"]` fails with `Error: Invalid for_each argument` and "must be a map, or set of strings, and you have provided a value of type tuple" **[run here]** (check 7 (local/historical artifact omitted)). That is why the example below wraps its list in `toset(...)`: a set has no positions and no duplicates, so each element can serve as a key.

**Say it aloud.** `local_file.by_key["alpha"]`: "local_file by_key, instance alpha."

**How to think.** Ask: what is the identity of each copy? If the copies are interchangeable and only their number matters (three identical workers), `count` is fine. If each copy is a particular thing (the `alpha` file, the `eu-west-1` bucket, the user `ada`), use `for_each`, so the identity is the key and not a position in a list. The documentation's rule: "Use `for_each` when some instance arguments must have distinct values that can't be directly derived from an integer index" [from docs, 2026-12-08](https://developer.hashicorp.com/terraform/language/meta-arguments/count#how-to-choose-between-count-and-for_each).

**File** [`examples/03_count_vs_for_each/main.tf`](../code/cloud/terraform/examples/03_count_vs_for_each/main.tf):

```hcl
# Example 03: the same three files made with count and with for_each.
# Remove "alpha" from var.names and compare the two plans.
terraform {
  required_version = ">= 1.11, < 2.0"

  required_providers {
    local = {
      source  = "hashicorp/local"
      version = "~> 2.9"
    }
  }
}

variable "names" {
  type    = list(string)
  default = ["alpha", "beta", "gamma"]
}

# count: instances are numbered 0, 1, 2. The number is the identity.
resource "local_file" "by_count" {
  count           = length(var.names)
  filename        = "${path.module}/out/count-${count.index}.txt"
  content         = "${var.names[count.index]}\n"
  file_permission = "0644"
}

# for_each: instances are keyed "alpha", "beta", "gamma". The key is the identity.
resource "local_file" "by_key" {
  for_each        = toset(var.names)
  filename        = "${path.module}/out/key-${each.key}.txt"
  content         = "${each.key}\n"
  file_permission = "0644"
}
```

**Worked example: the index shift.** Apply with `["alpha", "beta", "gamma"]`. Then remove `"alpha"`. With `count`, the list is now `["beta", "gamma"]`, so index 0 holds `beta` and index 1 holds `gamma`: instance 0's content changes from `alpha` to `beta`, instance 1's from `beta` to `gamma`, and instance 2 has no element any more. With `for_each`, the keys `beta` and `gamma` are unchanged and only `alpha` disappears. Now compare with the prediction you wrote in the 🧠 Think block.

The model:

**Python check.** Item `count-shift`:

```python
import sys
sys.path.insert(0, 'code/cloud/terraform')
from tf_steps import FakeCloud, apply, expand_count, expand_for_each, plan, render_plan

def build(names):
    by_count = expand_count("local_file", "by_count", names, lambda i, n: {
        "filename": f"./out/count-{i}.txt", "content": f"{n}\n"})
    by_key = expand_for_each("local_file", "by_key", names, lambda k: {
        "filename": f"./out/key-{k}.txt", "content": f"{k}\n"})
    return {**by_count, **by_key}

state, cloud = {}, FakeCloud()
first = build(["alpha", "beta", "gamma"])
apply(plan(first, state), first, state, cloud)
print(sorted(state))
print(render_plan(plan(build(["beta", "gamma"]), state)))
```

**[run here]** `OMP_NUM_THREADS=4 .venv/bin/python code/cloud/terraform/tf_steps.py --item count-shift`

```text
['local_file.by_count[0]', 'local_file.by_count[1]', 'local_file.by_count[2]', 'local_file.by_key["alpha"]', 'local_file.by_key["beta"]', 'local_file.by_key["gamma"]']
  # local_file.by_count[0] must be replaced
-/+ local_file.by_count[0]   (content forces replacement)
  # local_file.by_count[1] must be replaced
-/+ local_file.by_count[1]   (content forces replacement)
  # local_file.by_count[2] will be destroyed
  - local_file.by_count[2]
  # local_file.by_key["alpha"] will be destroyed
  - local_file.by_key["alpha"]
Plan: 2 to add, 0 to change, 4 to destroy.
```

The real CLI, after `terraform apply` with the default list, then `terraform plan -var 'names=["beta","gamma"]'`:

**[run here]** Terraform v1.17.3, transcript `count_vs_for_each/03_state_list.txt` (local/historical artifact omitted):

```text
$ terraform state list
local_file.by_count[0]
local_file.by_count[1]
local_file.by_count[2]
local_file.by_key["alpha"]
local_file.by_key["beta"]
local_file.by_key["gamma"]
[exit code 0]
```

**[run here]** Terraform v1.17.3, transcript `count_vs_for_each/04_plan_remove_alpha.txt` (local/historical artifact omitted) (excerpt: some lines omitted):

```text
$ terraform plan -no-color -var 'names=["beta","gamma"]'
local_file.by_count[0]: Refreshing state... [id=d046cd9b7ffb7661e449683313d41f6fc33e3130]
local_file.by_key["alpha"]: Refreshing state... [id=d046cd9b7ffb7661e449683313d41f6fc33e3130]
local_file.by_key["gamma"]: Refreshing state... [id=37f385b028bf2f93a4b497ca9ff44eea63945b7f]
local_file.by_key["beta"]: Refreshing state... [id=6c007a14875d53d9bf0ef5a6fc0257c817f0fb83]
local_file.by_count[2]: Refreshing state... [id=37f385b028bf2f93a4b497ca9ff44eea63945b7f]
local_file.by_count[1]: Refreshing state... [id=6c007a14875d53d9bf0ef5a6fc0257c817f0fb83]

Terraform used the selected providers to generate the following execution
plan. Resource actions are indicated with the following symbols:
  - destroy
-/+ destroy and then create replacement

Terraform will perform the following actions:

  # local_file.by_count[0] must be replaced
-/+ resource "local_file" "by_count" {
      ~ content              = <<-EOT # forces replacement
          - alpha
          + beta
        EOT
      ~ id                   = "d046cd9b7ffb7661e449683313d41f6fc33e3130" -> (known after apply)
        # (3 unchanged attributes hidden)
    }

  # local_file.by_count[1] must be replaced
-/+ resource "local_file" "by_count" {
      ~ content              = <<-EOT # forces replacement
          - beta
          + gamma
        EOT
      ~ id                   = "6c007a14875d53d9bf0ef5a6fc0257c817f0fb83" -> (known after apply)
        # (3 unchanged attributes hidden)
    }

  # local_file.by_count[2] will be destroyed
  # (because index [2] is out of range for count)
  - resource "local_file" "by_count" {
      - content              = <<-EOT
            gamma
        EOT -> null
      - directory_permission = "0777" -> null
      - file_permission      = "0644" -> null
      - filename             = "./out/count-2.txt" -> null
      - id                   = "37f385b028bf2f93a4b497ca9ff44eea63945b7f" -> null
    }

  # local_file.by_key["alpha"] will be destroyed
  # (because key ["alpha"] is not in for_each map)
  - resource "local_file" "by_key" {
      - content              = <<-EOT
            alpha
        EOT -> null
      - directory_permission = "0777" -> null
      - file_permission      = "0644" -> null
      - filename             = "./out/key-alpha.txt" -> null
      - id                   = "d046cd9b7ffb7661e449683313d41f6fc33e3130" -> null
    }

Plan: 2 to add, 0 to change, 4 to destroy.

─────────────────────────────────────────────────────────────────────────────

Note: You didn't use the -out option to save this plan, so Terraform can't
guarantee to take exactly these actions if you run "terraform apply" now.
[exit code 0]
```

The plan proposes four destructions: `count` instances 0 and 1 are replaced (two destructions and two creations), instance 2 is destroyed, and `for_each` instance `alpha` is destroyed. Terraform even explains the last two: `(because index [2] is out of range for count)` and `(because key ["alpha"] is not in for_each map)`. The plan proposes only the intended deletion for `for_each`. It proposes destruction of three `count` objects to delete one name. These are planned actions; the recorder stops before applying this change. On AWS, those could be three IAM users or three buckets.

**Common mistake: `count` over a list of names.** It works until someone removes an element that is not the last one. Switch to `for_each = toset(var.names)` early; switching later moves every instance to a new address, which needs one `moved` block per instance: `from = local_file.by_count[0]` with `to = local_file.by_key["alpha"]`, then `[1]` to `["beta"]`, then `[2]` to `["gamma"]`, each written over several lines as in §7.6.

**Check yourself 9.2.** With the original three names applied, you *append* `"delta"` to the end of the list instead. Predict the headlines for both resources. Then predict what happens if you insert `"aardvark"` at the front.

<details><summary>Solution</summary>

Appending: `count` creates `[3]` (content `delta`), nothing else changes; `for_each` creates `["delta"]`. `Plan: 2 to add, 0 to change, 0 to destroy.` Inserting at the front: `count` shifts every element, so `[0]`, `[1]`, `[2]` are replaced (contents become aardvark, alpha, beta) and `[3]` is created with `gamma`; `for_each` creates only `["aardvark"]`. `Plan: 5 to add, 0 to change, 3 to destroy.` Check both with the model by changing the list passed to `build`.
</details>

### 9.3 `depends_on`

`depends_on = [aws_s3_bucket_versioning.this]` adds an arrow that no reference implies. [`modules/secure_bucket/main.tf`](../code/cloud/terraform/modules/secure_bucket/main.tf) uses it twice: the lifecycle rule that expires old object versions waits for versioning to be enabled, and the bucket policy waits for the public access block. Neither waiting resource reads a value from the other, so no reference exists. Keep a comment next to every `depends_on` that says why; the documentation calls it "a last resort" (§3.4).

### 9.4 `lifecycle`: changing how Terraform replaces and destroys

**Plain statement.** The `lifecycle` block changes Terraform's default behaviour for one resource. The four arguments you will use [from docs, 2026-12-08](https://developer.hashicorp.com/terraform/language/meta-arguments/lifecycle):

- `create_before_destroy` — "instruct Terraform to create a replacement resource before destroying the current resource."
- `prevent_destroy` — "Terraform rejects plans that would destroy the infrastructure object associated with the resource".
- `ignore_changes` — for attributes that may legitimately change outside Terraform; listed attributes are left out of the comparison.
- `replace_triggered_by` — "Terraform replaces the resource when any of the referenced resources or specified attributes change."

The same page documents `precondition` and `postcondition` blocks, checked before and after creating the resource.

**File** [`examples/04_lifecycle/main.tf`](../code/cloud/terraform/examples/04_lifecycle/main.tf):

```hcl
# Example 04: the lifecycle meta-argument on resources that touch nothing
# outside this directory.
terraform {
  required_version = ">= 1.11, < 2.0"

  required_providers {
    random = {
      source  = "hashicorp/random"
      version = "~> 3.9"
    }
  }
}

variable "generation" {
  type    = string
  default = "1"
}

variable "precious_generation" {
  type    = string
  default = "1"
}

variable "note" {
  type    = string
  default = "first"
}

# create_before_destroy: make the replacement first, then remove the old one.
resource "random_id" "blue_green" {
  byte_length = 4
  keepers = {
    generation = var.generation
  }

  lifecycle {
    create_before_destroy = true
  }
}

# prevent_destroy: any plan that would destroy this instance is an error.
resource "random_id" "precious" {
  byte_length = 4
  keepers = {
    generation = var.precious_generation
  }

  lifecycle {
    prevent_destroy = true
  }
}

# ignore_changes: changes to input made outside review do not create a diff.
resource "terraform_data" "tolerant" {
  input = var.note

  lifecycle {
    ignore_changes = [input]
  }
}
```

The resources are a random ID, whose `keepers` map forces a new ID whenever any value in it changes, and `terraform_data`, a built-in resource that simply stores its `input`.

**Say it aloud.** "Lifecycle: create before destroy." "Lifecycle: prevent destroy." "Lifecycle: ignore changes to input."

**Worked example.** After one apply, (a) change `generation` to 2: `blue_green` must be replaced, and with `create_before_destroy` the symbol is `+/-`; (b) change `precious_generation` to 2: `precious` must be replaced, which needs a destroy, which `prevent_destroy` forbids, so the plan fails; (c) change `note` to `second`: `tolerant`'s `input` changed, but `ignore_changes` hides it, so no changes; (d) delete the whole `precious` block: the block carried the `prevent_destroy` line, so nothing forbids the destroy now, and the plan destroys `precious` without an error.

**Python check.** Item `lifecycle`:

```python
import sys
sys.path.insert(0, 'code/cloud/terraform')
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
```

**[run here]** `OMP_NUM_THREADS=4 .venv/bin/python code/cloud/terraform/tf_steps.py --item lifecycle`

```text
  # random_id.blue_green must be replaced
+/- random_id.blue_green   (keepers forces replacement)
Plan: 1 to add, 0 to change, 1 to destroy.
Error: Instance cannot be destroyed

Resource random_id.precious has lifecycle.prevent_destroy set, but the plan calls for this resource to be destroyed.
No changes. Your infrastructure matches the configuration.
  # random_id.precious will be destroyed
  - random_id.precious
Plan: 0 to add, 0 to change, 1 to destroy.
```

The output has four parts, one per case. Case (a) is the `+/-` plan. Case (b) is the error. Case (c) is the `No changes` line. Case (d) is the last three lines: `random_id.precious will be destroyed`, one to destroy, and no error.

The real CLI, for cases (a), (b) and (c). Case (d) follows below them, under "The gap in `prevent_destroy`":

**[run here]** Terraform v1.17.3, transcript `lifecycle/03_plan_cbd.txt` (local/historical artifact omitted):

```text
$ terraform plan -no-color -var generation=2
terraform_data.tolerant: Refreshing state... [id=7557ac06-127f-6594-cd83-4b0a1fb8bab8]
random_id.precious: Refreshing state... [id=lXyQGQ]
random_id.blue_green: Refreshing state... [id=nC81JQ]

Terraform used the selected providers to generate the following execution
plan. Resource actions are indicated with the following symbols:
+/- create replacement and then destroy

Terraform will perform the following actions:

  # random_id.blue_green must be replaced
+/- resource "random_id" "blue_green" {
      ~ b64_std     = "nC81JQ==" -> (known after apply)
      ~ b64_url     = "nC81JQ" -> (known after apply)
      ~ dec         = "2620339493" -> (known after apply)
      ~ hex         = "9c2f3525" -> (known after apply)
      ~ id          = "nC81JQ" -> (known after apply)
      ~ keepers     = { # forces replacement
          ~ "generation" = "1" -> "2"
        }
        # (1 unchanged attribute hidden)
    }

Plan: 1 to add, 0 to change, 1 to destroy.

─────────────────────────────────────────────────────────────────────────────

Note: You didn't use the -out option to save this plan, so Terraform can't
guarantee to take exactly these actions if you run "terraform apply" now.
[exit code 0]
```

**[run here]** Terraform v1.17.3, transcript `lifecycle/04_plan_prevent.txt` (local/historical artifact omitted):

```text
$ terraform plan -no-color -var precious_generation=2
terraform_data.tolerant: Refreshing state... [id=7557ac06-127f-6594-cd83-4b0a1fb8bab8]
random_id.blue_green: Refreshing state... [id=nC81JQ]
random_id.precious: Refreshing state... [id=lXyQGQ]

Terraform used the selected providers to generate the following execution
plan. Resource actions are indicated with the following symbols:
-/+ destroy and then create replacement

Terraform planned the following actions, but then encountered a problem:

  # random_id.precious must be replaced
-/+ resource "random_id" "precious" {
      ~ b64_std     = "lXyQGQ==" -> (known after apply)
      ~ b64_url     = "lXyQGQ" -> (known after apply)
      ~ dec         = "2507968537" -> (known after apply)
      ~ hex         = "957c9019" -> (known after apply)
      ~ id          = "lXyQGQ" -> (known after apply)
      ~ keepers     = { # forces replacement
          ~ "generation" = "1" -> "2"
        }
        # (1 unchanged attribute hidden)
    }

Plan: 1 to add, 0 to change, 1 to destroy.

Error: Instance cannot be destroyed

  on main.tf line 42:
  42: resource "random_id" "precious" {

Resource random_id.precious has lifecycle.prevent_destroy set, but the plan
calls for this resource to be destroyed. To avoid this error and continue
with the plan, either disable lifecycle.prevent_destroy or reduce the scope
of the plan using the -target option.
[exit code 1]
```

**[run here]** Terraform v1.17.3, transcript `lifecycle/05_plan_ignore.txt` (local/historical artifact omitted):

```text
$ terraform plan -no-color -var note=second
terraform_data.tolerant: Refreshing state... [id=7557ac06-127f-6594-cd83-4b0a1fb8bab8]
random_id.blue_green: Refreshing state... [id=nC81JQ]
random_id.precious: Refreshing state... [id=lXyQGQ]

No changes. Your infrastructure matches the configuration.

Terraform has compared your real infrastructure against your configuration
and found no differences, so no changes are needed.
[exit code 0]
```

The legend line `+/- create replacement and then destroy` appears only because of `create_before_destroy`. The `prevent_destroy` error names the resource, the file and line, and two ways out: disable the setting, or narrow the plan with `-target`. Even `terraform destroy` refuses while `prevent_destroy` is set (transcript (local/historical artifact omitted)); the recorder had to change the setting to `false` before destroying.

**The gap in `prevent_destroy`: deleting the block.** `prevent_destroy` is a line inside the resource block, so it protects the object only while the block exists. The documentation says so directly: "This rule doesn't prevent Terraform from destroying a resource if you remove its configuration" [from docs, 2026-12-08](https://developer.hashicorp.com/terraform/language/meta-arguments/lifecycle). This is case (d) of the item above. A real run on v1.17.3 shows the same thing **[run here]** (transcript of the four situations (local/historical artifact omitted), made with the built-in `terraform_data` resource; an earlier independent run is check 1 (local/historical artifact omitted)). A `terraform_data` resource named `precious` with `prevent_destroy = true` was applied. While the block was present, a change that forces replacement failed with `Error: Instance cannot be destroyed` (exit code 1), and so did `terraform destroy`. Then the whole block was deleted from the file. The next plan printed `# terraform_data.precious will be destroyed`, `# (because terraform_data.precious is not in configuration)` and `Plan: 0 to add, 0 to change, 1 to destroy.`, with exit code 0 and no error. `terraform apply` then destroyed the object: `Apply complete! Resources: 0 added, 0 changed, 1 destroyed.`

The Python model agrees on the two cases it can express: a forced replacement of a protected resource raises the error (case b), and a removed block is destroyed (case d). It has no separate `terraform destroy` command. Item `destroy` in §2.7 models that command as a plan against an empty configuration, which gives the same plan for every resource without `prevent_destroy`. For a protected resource the two differ in real Terraform, as the transcript shows: `terraform destroy` with the block present is refused, and an empty configuration is not. Say it aloud: "prevent destroy stops a replacement and a terraform destroy; it does not stop someone deleting the block." What does stop that: review of the plan (a `will be destroyed` headline on a data store), a policy check like §13.4's, and protections that live in AWS instead of in the file (an S3 bucket that is not empty refuses deletion unless `force_destroy` is set, §2.5).

**How to think.** Use `create_before_destroy` for things that must never be absent (a certificate behind a load balancer), after checking that two copies can exist at once (two buckets cannot share one name; a replacement retaining that name cannot coexist with the original). A replacement using a different, available name can be created first, but this does not copy the old bucket's data [from docs, 2026-12-08](https://developer.hashicorp.com/terraform/language/meta-arguments/lifecycle#create_before_destroy). Use `prevent_destroy` on data stores, and expect it to block clean-ups until someone removes it in a reviewed change. Use `ignore_changes` sparingly and narrowly, for attributes another system owns (a desired count managed by an autoscaler); each ignored attribute is drift you have chosen not to see.

**Common mistake: `ignore_changes = all`.** It turns off the comparison for every argument, so the configuration stops describing the object. Name the attributes.

### 9.5 Conditional expressions, `for` expressions and dynamic blocks

**Conditional.** `condition ? true_val : false_val`; "if `condition` is `true` then the result is `true_val`" [from docs, 2026-12-08](https://developer.hashicorp.com/terraform/language/expressions/conditionals#syntax). Say it: "if condition, then this, else that." Python: `true_val if condition else false_val`. The secure bucket module uses one to choose its encryption algorithm: `var.kms_key_arn == null ? "AES256" : "aws:kms"`.

**`for` expression.** "A `for` expression creates a complex type value by transforming another complex type value" [from docs, 2026-12-08](https://developer.hashicorp.com/terraform/language/expressions/for). `[for s in var.list : upper(s)]` is Python's `[s.upper() for s in var_list]`; `{for s in var.list : s => upper(s)}` is a dictionary comprehension. Say it: "for each s in the list, upper of s."

**Dynamic block.** A `dynamic` block generates repeated nested blocks from a collection. The documentation warns that "overuse of `dynamic` blocks can make configuration hard to read and maintain" [from docs, 2026-12-08](https://developer.hashicorp.com/terraform/language/expressions/dynamic-blocks#best-practices-for-dynamic-blocks).

All three, in one snippet the tests parse (not planned):

```hcl
variable "environment" {
  type = string
}

variable "allowed_prefixes" {
  type    = list(string)
  default = ["app/", "reports/"]
}

locals {
  retention_days = var.environment == "prod" ? 365 : 30
  upper_prefixes = [for p in var.allowed_prefixes : upper(p)]
  prefix_arns    = { for p in var.allowed_prefixes : p => "arn:aws:s3:::example-bucket/${p}*" }
}

data "aws_iam_policy_document" "prefixes" {
  dynamic "statement" {
    for_each = local.prefix_arns
    content {
      sid       = "Read${replace(statement.key, "/", "")}"
      actions   = ["s3:GetObject"]
      resources = [statement.value]
    }
  }
}
```

Inside a dynamic block, the iterator is named after the block (`statement.key`, `statement.value`).

**Functions.** The language "includes a number of built-in functions that you can call from within expressions", and "you cannot define your own functions in the Terraform configuration language" [from docs, 2026-12-08](https://developer.hashicorp.com/terraform/language/functions). This course uses `length`, `join`, `upper`, `contains`, `merge`, `toset`, `can`, `regex`, `cidrsubnet` and `replace`. Try any of them in `terraform console`, for example `cidrsubnet("10.20.0.0/16", 8, 1)`, which computes the second /24 subnet of the VPC range used in §12.4.

**Check yourself 9.5.** Evaluate by hand: `local.retention_days` when `environment` is `"stage"`, and the keys of `local.prefix_arns`.

<details><summary>Solution</summary>

`"stage" == "prod"` is false, so `30`. The keys are `"app/"` and `"reports/"`, the elements of `allowed_prefixes`, each mapped to an ARN ending in that prefix followed by `*`.
</details>

## 10. Modules

### 10.1 Why modules

**Plain statement.** Every configuration is a module: the directory where you run Terraform is the **root module**. A **child module** is another directory of `.tf` files that the root calls with a `module` block. Modules let you write a pattern once (a private, encrypted, versioned bucket) and use it many times with different inputs, so that every bucket in the organisation gets the same secure defaults.

HashiCorp's guidance on when to write one: "We do not recommend writing modules that are just thin wrappers around single other resource types" [from docs, 2026-12-08](https://developer.hashicorp.com/terraform/language/modules/develop#when-to-write-a-module). A module earns its place when it bundles several resources into one concept with a smaller, safer interface.

**Say it aloud.** "A module is a function for infrastructure: variables are its parameters, outputs are its return values, resources are its body."

**How to think.** Before writing a module, ask: what concept does it represent? Which inputs must the caller choose, and which should the module decide for them? What does a caller need back? Could a caller misuse it to create something insecure?

### 10.2 Inputs, outputs, sources and versions

A module's inputs are its `variable` blocks; its outputs are its `output` blocks; the caller reads them as `module.NAME.OUTPUT`. The `source` argument says where the module's code is: "You can specify modules hosted on the public or a private Terraform registry, Git repositories, object storage services, and the local file system" [from docs, 2026-12-08](https://developer.hashicorp.com/terraform/language/modules/configuration). "If you are using modules from a registry, you can add the `version` argument and specify a version constraint"; for Git sources you pin a tag or commit with a `ref` parameter in the source address instead.

```hcl
module "local_copy" {
  source = "../../modules/secure_bucket"

  bucket_name = "example-org-local"
}

module "from_git" {
  source = "git::https://github.com/example-org/terraform-modules.git//secure_bucket?ref=v1.4.0"

  bucket_name = "example-org-git"
}
```

**Say it aloud.** The second source: "from this Git repository, the secure_bucket subdirectory, at tag v1.4.0." The double slash separates the repository from the subdirectory. That repository is a placeholder; this snippet is parsed by the tests, not initialised. Remember from §4.3 that the lock file does not pin module versions: the `ref` or `version` is your only pin.

The **standard module structure** is "a file and directory layout we recommend for reusable modules": at minimum `README.md`, `main.tf`, `variables.tf` and `outputs.tf` [from docs, 2026-12-08](https://developer.hashicorp.com/terraform/language/modules/develop/structure). A published module also has a README describing its inputs and outputs, and a `LICENSE`. The course module below keeps its description in the comments of `main.tf`.

### 10.3 A real module: an S3 bucket with secure defaults

[`modules/secure_bucket/`](../code/cloud/terraform/modules/secure_bucket/) creates one private bucket with versioning, default encryption, every public-access block, ACLs disabled, old versions expired, and a policy that refuses requests not using TLS.

**File** [`modules/secure_bucket/versions.tf`](../code/cloud/terraform/modules/secure_bucket/versions.tf):

```hcl
# A reusable module states only the minimum versions it needs.
terraform {
  required_version = ">= 1.11"

  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = ">= 6.0"
    }
  }
}
```

**File** [`modules/secure_bucket/variables.tf`](../code/cloud/terraform/modules/secure_bucket/variables.tf):

```hcl
variable "bucket_name" {
  description = "Globally unique S3 bucket name."
  type        = string

  validation {
    condition     = can(regex("^[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]$", var.bucket_name))
    error_message = "Use 3-63 lowercase letters, digits, dots or hyphens, starting and ending with a letter or digit."
  }
}

variable "force_destroy" {
  description = "Allow terraform destroy to delete a bucket that still holds objects. Keep false outside throwaway tests."
  type        = bool
  default     = false
}

variable "kms_key_arn" {
  description = "Customer managed KMS key for SSE-KMS. Null means SSE-S3 (AES256)."
  type        = string
  default     = null
}

variable "noncurrent_days" {
  description = "Days to keep old object versions before S3 expires them."
  type        = number
  default     = 90
}

variable "tags" {
  description = "Extra tags for the bucket."
  type        = map(string)
  default     = {}
}
```

The bucket name rule in the `validation` block follows AWS's documented naming rules: names "must be between 3 (min) and 63 (max) characters long", "can consist only of lowercase letters, numbers, periods (`.`), and hyphens (`-`)", and "must begin and end with a letter or number" [from docs, 2026-12-08](https://docs.aws.amazon.com/AmazonS3/latest/userguide/bucketnamingrules.html). The page lists further rules (no adjacent periods, reserved prefixes and suffixes) that this regular expression does not check; AWS still rejects those names at apply time. Names must also be unique "across all AWS accounts in all the AWS Regions within a partition", which is why every caller passes a prefix.

Before reading the encryption block: **AWS KMS** manages encryption keys. **SSE-KMS** means S3 encrypts objects using keys managed through KMS. An **S3 Bucket Key** is a temporary key that S3 obtains through KMS and uses to create object data keys. It reduces requests from S3 to KMS. The `bucket_key_enabled` argument enables this option when the module uses `aws:kms`; it does not apply to the `AES256` branch [from docs, 2026-12-08](https://docs.aws.amazon.com/AmazonS3/latest/userguide/bucket-key.html).

**File** [`modules/secure_bucket/main.tf`](../code/cloud/terraform/modules/secure_bucket/main.tf):

```hcl
# secure_bucket: one private S3 bucket with secure defaults.
# Versioning on, default encryption on, every public-access block on,
# ACLs disabled, and a bucket policy that refuses requests without TLS.

resource "aws_s3_bucket" "this" {
  bucket        = var.bucket_name
  force_destroy = var.force_destroy
  tags          = var.tags
}

resource "aws_s3_bucket_versioning" "this" {
  bucket = aws_s3_bucket.this.id

  versioning_configuration {
    status = "Enabled"
  }
}

resource "aws_s3_bucket_server_side_encryption_configuration" "this" {
  bucket = aws_s3_bucket.this.id

  rule {
    apply_server_side_encryption_by_default {
      sse_algorithm     = var.kms_key_arn == null ? "AES256" : "aws:kms"
      kms_master_key_id = var.kms_key_arn
    }
    bucket_key_enabled = var.kms_key_arn != null
  }
}

resource "aws_s3_bucket_public_access_block" "this" {
  bucket = aws_s3_bucket.this.id

  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

resource "aws_s3_bucket_ownership_controls" "this" {
  bucket = aws_s3_bucket.this.id

  rule {
    object_ownership = "BucketOwnerEnforced"
  }
}

resource "aws_s3_bucket_lifecycle_configuration" "this" {
  bucket = aws_s3_bucket.this.id

  rule {
    id     = "expire-old-versions"
    status = "Enabled"

    filter {}

    noncurrent_version_expiration {
      noncurrent_days = var.noncurrent_days
    }
  }

  depends_on = [aws_s3_bucket_versioning.this]
}

data "aws_iam_policy_document" "tls_only" {
  statement {
    sid     = "DenyInsecureTransport"
    effect  = "Deny"
    actions = ["s3:*"]
    resources = [
      aws_s3_bucket.this.arn,
      "${aws_s3_bucket.this.arn}/*",
    ]

    principals {
      type        = "*"
      identifiers = ["*"]
    }

    condition {
      test     = "Bool"
      variable = "aws:SecureTransport"
      values   = ["false"]
    }
  }
}

resource "aws_s3_bucket_policy" "this" {
  bucket = aws_s3_bucket.this.id
  policy = data.aws_iam_policy_document.tls_only.json

  depends_on = [aws_s3_bucket_public_access_block.this]
}
```

**File** [`modules/secure_bucket/outputs.tf`](../code/cloud/terraform/modules/secure_bucket/outputs.tf):

```hcl
output "id" {
  description = "Bucket name."
  value       = aws_s3_bucket.this.id
}

output "arn" {
  description = "Bucket ARN, for IAM policies."
  value       = aws_s3_bucket.this.arn
}
```

**Reading the module aloud, resource by resource.**

- `aws_s3_bucket.this` — "the bucket, named by the caller; force_destroy off unless the caller turns it on." The provider still accepts some settings inline on the bucket but marks them "(Optional, Deprecated)" with "Use the resource `aws_s3_bucket_versioning` instead" [from docs, 2026-12-08](https://github.com/hashicorp/terraform-provider-aws/blob/main/website/docs/r/s3_bucket.html.markdown), each setting has its own resource.
- `aws_s3_bucket_versioning.this` — `status = "Enabled"`; valid values are "`Enabled`, `Suspended`, or `Disabled`" [from docs, 2026-12-08](https://github.com/hashicorp/terraform-provider-aws/blob/main/website/docs/r/s3_bucket_versioning.html.markdown). Versioning keeps old object versions, so an overwrite or delete can be undone.
- `aws_s3_bucket_server_side_encryption_configuration.this` — default encryption. Valid algorithms "are `AES256`, `aws:kms`, and `aws:kms:dsse`" [from docs, 2026-12-08](https://github.com/hashicorp/terraform-provider-aws/blob/main/website/docs/r/s3_bucket_server_side_encryption_configuration.html.markdown). With no KMS key the module uses `AES256` (SSE-S3); with a key, `aws:kms` and an S3 Bucket Key. S3 already encrypts new uploads by default — "Starting January 5, 2023, all new object uploads to Amazon S3 are automatically encrypted" [from docs, 2026-12-08](https://docs.aws.amazon.com/AmazonS3/latest/userguide/default-encryption-faq.html) — so the resource's job is to make the choice explicit, reviewable, and switchable to a customer managed key.
- `aws_s3_bucket_public_access_block.this` — all four settings `true`. Each defaults to `false` in the resource [from docs, 2026-12-08](https://github.com/hashicorp/terraform-provider-aws/blob/main/website/docs/r/s3_bucket_public_access_block.html.markdown). AWS's own default is safer — "By default, new buckets, access points, and objects don't allow public access" [from docs, 2026-12-08](https://docs.aws.amazon.com/AmazonS3/latest/userguide/access-control-block-public-access.html) — and writing all four in code keeps it that way and makes any change visible in review.
- `aws_s3_bucket_ownership_controls.this` — `BucketOwnerEnforced` disables ACLs, so access is governed only by policies: with "Bucket owner enforced (default) – ACLs are disabled, and the bucket owner automatically owns and has full control over every object in the bucket", and "by default, all new buckets are created with the Bucket owner enforced setting applied and ACLs are disabled" [from docs, 2026-12-08](https://docs.aws.amazon.com/AmazonS3/latest/userguide/about-object-ownership.html). As with the public access block, the resource repeats AWS's default so that the choice is written down and a change to it shows up in review.
- `aws_s3_bucket_lifecycle_configuration.this` — expires noncurrent versions after `noncurrent_days`, so versioning does not keep every old version forever. `depends_on` waits for versioning.
- `data.aws_iam_policy_document.tls_only` and `aws_s3_bucket_policy.this` — a policy that denies every S3 action when `aws:SecureTransport` is `false`. A **Deny** statement in a bucket policy refuses matching requests even if another policy allows them. The data source "generates an IAM policy document in JSON format for use with resources that expect policy documents" [from docs, 2026-12-08](https://github.com/hashicorp/terraform-provider-aws/blob/main/website/docs/d/iam_policy_document.html.markdown): writing the policy in HCL means references (`aws_s3_bucket.this.arn`) and `terraform fmt` work, and the JSON is generated correctly. The principal `"*"` here appears only in a Deny; this module never grants anything to everyone.

**What the policy document produces.** The data source renders JSON. This Python builds the same document as a dictionary and prints it, so you can see the shape the AWS API receives (a sketch of the structure; the provider's exact key order and formatting may differ):

```python
import json

bucket_arn = "arn:aws:s3:::example-org-logs"
policy = {
    "Version": "2012-10-17",
    "Statement": [{
        "Sid": "DenyInsecureTransport",
        "Effect": "Deny",
        "Principal": "*",
        "Action": "s3:*",
        "Resource": [bucket_arn, f"{bucket_arn}/*"],
        "Condition": {"Bool": {"aws:SecureTransport": "false"}},
    }],
}
print(json.dumps(policy, indent=2))
```

**[run here]**

```text
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Sid": "DenyInsecureTransport",
      "Effect": "Deny",
      "Principal": "*",
      "Action": "s3:*",
      "Resource": [
        "arn:aws:s3:::example-org-logs",
        "arn:aws:s3:::example-org-logs/*"
      ],
      "Condition": {
        "Bool": {
          "aws:SecureTransport": "false"
        }
      }
    }
  ]
}
```

The module was formatted, initialised with the real AWS provider 6.75.0 and validated; it was not planned or applied:

**[run here]** Terraform v1.17.3, transcript `validate_aws/02_validate_modules_secure_bucket.txt` (local/historical artifact omitted):

```text
$ terraform validate -no-color
Success! The configuration is valid.

[exit code 0]
```

**What this costs and how to undo it.** IAM-style policy documents cost nothing. A bucket costs what its objects cost: S3 charges for storage, requests and data retrieval, data transfer and optional features [from docs, 2026-12-08](https://aws.amazon.com/s3/pricing/); look up your region's prices there. Versioning means old versions are billed until the lifecycle rule expires them. Undo: `terraform destroy` removes the bucket only if it is empty, because `force_destroy` defaults to `false`; empty it first (all versions), or set `force_destroy = true` in a reviewed change for throwaway buckets only.

### 10.4 A root configuration that calls the module twice

**File** [`examples/11_two_buckets/main.tf`](../code/cloud/terraform/examples/11_two_buckets/main.tf):

```hcl
# Example 11: a root configuration that calls the secure_bucket module twice.
# Validate only: planning or applying it needs a real AWS account.
terraform {
  required_version = ">= 1.11, < 2.0"

  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 6.0"
    }
  }
}

variable "region" {
  type    = string
  default = "us-east-1"
}

variable "name_prefix" {
  description = "Prefix that makes bucket names globally unique, e.g. your account alias."
  type        = string
}

# No credentials here. The provider finds them in the environment,
# a named profile, or an assumed role at run time.
provider "aws" {
  region = var.region

  default_tags {
    tags = {
      ManagedBy = "terraform"
      Project   = "terraform-from-zero"
    }
  }
}

module "logs" {
  source = "../../modules/secure_bucket"

  bucket_name     = "${var.name_prefix}-logs"
  noncurrent_days = 30
}

module "artifacts" {
  source = "../../modules/secure_bucket"

  bucket_name = "${var.name_prefix}-artifacts"
  tags        = { DataClass = "internal" }
}

output "bucket_arns" {
  value = {
    logs      = module.logs.arn
    artifacts = module.artifacts.arn
  }
}
```

**Say it aloud.** "Two calls to the secure_bucket module: logs, keeping old versions 30 days, and artifacts, tagged internal. One provider, with default tags on everything, and no credentials in the file."

Each call creates its own copy of the module's seven resources, at addresses such as `module.logs.aws_s3_bucket.this` and `module.artifacts.aws_s3_bucket.this`. `terraform plan` against a real account would therefore report 14 resources to add (7 per call; the data source is read, not added) **(my estimate from reading the code; never planned here)**.

**[run here]** Terraform v1.17.3, transcript `validate_aws/04_validate_examples_11_two_buckets.txt` (local/historical artifact omitted):

```text
$ terraform validate -no-color
Success! The configuration is valid.

[exit code 0]
```

**Common mistake: a module that hides its own provider configuration.** A reusable module should not contain a `provider "aws"` block; the caller passes the configured provider in. Then the same module works in every account and region. HashiCorp states it as a rule: "A module intended to be called by one or more other modules must not contain any `provider` blocks" [from docs, 2026-12-08](https://developer.hashicorp.com/terraform/language/modules/develop/providers). The module still declares *which* provider it needs in `required_providers` (as `versions.tf` above does); it does not *configure* it.

**Check yourself 10.** A teammate wants to add a variable `public = true` to the secure bucket module that turns off the public access block. What do you say?

<details><summary>Solution</summary>

Refuse it in this module. Its purpose is a bucket that cannot be made public; an input that turns that off makes every caller one typo away from a public bucket, and reviewers can no longer trust the module's name. If the organisation truly needs public content, write a separate, explicitly named module (for example a static-website module behind a CDN), reviewed on its own, so the dangerous case is visible in every call site.
</details>

## 11. Environments: directories or workspaces

**Plain statement.** You usually need the same infrastructure several times: `dev` for experiments, `stage` for rehearsal, `prod` for users. Each copy needs its own state, so that applying to dev cannot touch prod. Terraform offers two ways.

**Workspaces.** A **CLI workspace** is a named state within one backend and one directory. "Terraform starts with a single, default workspace named `default` that you cannot delete", and `${terraform.workspace}` returns the current name [from docs, 2026-12-08](https://developer.hashicorp.com/terraform/language/state/workspaces). The documentation is explicit about the limits: "Workspaces are not appropriate for system decomposition or deployments requiring separate credentials" (same page), and "CLI workspaces within a working directory use the same backend, so they are not a suitable isolation mechanism for this scenario" [from docs, 2026-12-08](https://developer.hashicorp.com/terraform/cli/workspaces).

**Directories.** One root configuration per environment, each with its own backend key (or its own backend and account) and its own variable values. The documentation's alternative is to "represent each instance as a separate configuration that instantiates those common elements in the context of a different backend" [from docs, 2026-12-08](https://developer.hashicorp.com/terraform/cli/workspaces).

| | Workspaces | Directories |
|---|---|---|
| State | one backend, one state per workspace | one backend configuration per environment |
| Credentials | the same for all workspaces | different per environment (dev role vs prod role) |
| What differs between environments | only what `terraform.workspace` or variables change | anything, visibly, in files |
| Risk | forgetting `terraform workspace select` and applying to the wrong one | duplicated boilerplate |
| Review | the diff does not show which workspace will be affected | the diff's path shows the environment |
| Good for | short-lived copies of the same thing (a feature branch's test stack) | long-lived environments with different access |

**Say it aloud.** "Workspaces: many states, one directory, same credentials. Directories: one state per directory, credentials and values per environment."

**How to think (my estimate).** If two environments need different credentials or different people may apply them, use directories. If a mistake in one must never affect the other, use directories with separate accounts. Use workspaces for disposable copies.

**A repository layout for dev, stage and prod.** This course's [`environments/`](../code/cloud/terraform/environments/) folder is the minimal version:

```text
modules/
  secure_bucket/          # reusable: versions.tf, variables.tf, main.tf, outputs.tf
environments/
  dev/   main.tf terraform.tfvars    # backend key app/dev/terraform.tfstate
  stage/ main.tf terraform.tfvars    # backend key app/stage/terraform.tfstate
  prod/  main.tf terraform.tfvars    # backend key app/prod/terraform.tfstate
```

**File** [`environments/prod/main.tf`](../code/cloud/terraform/environments/prod/main.tf):

```hcl
# environments/prod: one root configuration per environment, each with its own
# state file (backend key) and its own variable values.
terraform {
  required_version = ">= 1.11, < 2.0"

  backend "s3" {
    bucket       = "example-org-terraform-state"
    key          = "app/prod/terraform.tfstate"
    region       = "us-east-1"
    encrypt      = true
    use_lockfile = true
  }

  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 6.0"
    }
  }
}

variable "name_prefix" {
  type = string
}

variable "noncurrent_days" {
  type = number
}

provider "aws" {
  region = "us-east-1"

  default_tags {
    tags = {
      Environment = "prod"
      ManagedBy   = "terraform"
    }
  }
}

module "data" {
  source = "../../modules/secure_bucket"

  bucket_name     = "${var.name_prefix}-prod-data"
  noncurrent_days = var.noncurrent_days
}
```

**File** [`environments/prod/terraform.tfvars`](../code/cloud/terraform/environments/prod/terraform.tfvars):

```hcl
name_prefix     = "example-org"
noncurrent_days = 365
```

The three `main.tf` files differ only in the environment name; the tfvars files differ in retention (7, 30 and 365 days). A pull request that touches `environments/prod/` is visibly a production change, and a CI pipeline can require extra approval for that path (§17). The saved transcripts show `stage` and `prod` validating; the saved run for `dev` failed during `init` with a provider-download error on the recording machine (transcript (local/historical artifact omitted)), so its `validate` could not run. The `dev` file differs from `prod` only in the environment name, but "it validates" for `dev` rests on the author's unsaved online test run **(unverified)**. Remember also from §7.3 that `validate` does not check the `backend` block. The `prod` transcript:

**[run here]** Terraform v1.17.3, transcript `validate_aws/16_validate_environments_prod.txt` (local/historical artifact omitted):

```text
$ terraform validate -no-color
Success! The configuration is valid.

[exit code 0]
```

In a larger organisation each environment usually lives in its own AWS account, and the backend for each is in a dedicated state account; the [enterprise lesson](00_aws_terraform_git_enterprise.md) builds that structure.

**Common mistake: the same backend key in two directories.** Copying `dev/` to `prod/` and forgetting to change `key` makes both directories share one state: the prod plan would want to rename dev's buckets. Review the `backend` block of every new environment line by line.

**Check yourself 11.** Why does this layout put the `backend` block in each environment's `main.tf` instead of one shared file?

<details><summary>Solution</summary>

A backend block "cannot refer to named values" (§7.3), so the key cannot be computed from a variable such as `var.environment`. Each environment must state its key literally (or receive it through `-backend-config` at init). Writing it in each directory also makes the state location visible in review.
</details>

## 12. AWS with Terraform

Everything in this section was formatted, initialised with `-backend=false` and validated with the real AWS provider 6.75.0; the saved transcripts show success for five of the eight AWS configurations (the module, examples 11 and 12, `stage` and `prod`) and a provider-download error on the recording machine for the other three (examples 13 and 14, and `dev`; see §7.3, §11 and §14.3). **Nothing was planned or applied, and no command contacted AWS.** The dummy credentials `AWS_ACCESS_KEY_ID=testing` were set for every command, and the AWS configuration files pointed at an empty file.

### 12.1 The AWS provider

**Plain statement.** The `hashicorp/aws` provider turns resource blocks into AWS API calls. Its main settings are the `region` and how it finds credentials. It also has a `default_tags` block: "Configuration block with resource tag settings to apply across all resources handled by this provider" [from docs, 2026-12-08](https://github.com/hashicorp/terraform-provider-aws/blob/main/website/docs/index.html.markdown). The same page notes that "provider tags can be overridden with new values, but not excluded from specific resources."

**File** [`examples/12_aws_vpc_bucket_role/providers.tf`](../code/cloud/terraform/examples/12_aws_vpc_bucket_role/providers.tf):

```hcl
provider "aws" {
  region = var.region

  default_tags {
    tags = {
      ManagedBy   = "terraform"
      Environment = var.environment
    }
  }
}
```

**Say it aloud.** "The AWS provider, in the region from var.region, tagging everything ManagedBy terraform and with its environment."

Tags let you find, cost and own resources: "who made this, for what, in which environment?" A `ManagedBy = "terraform"` tag also warns anyone in the console that clicking will create drift.

### 12.2 Authentication: never keys in code

**Plain statement.** The provider needs AWS credentials at run time. It looks for them in a documented order: "Configuration for the AWS Provider can be derived from several sources, which are applied in the following order": parameters in the provider configuration, environment variables, shared credentials files, shared configuration files, container credentials, and instance profile credentials [from docs, 2026-12-08](https://github.com/hashicorp/terraform-provider-aws/blob/main/website/docs/index.html.markdown). The same page warns: "Hard-coded credentials are not recommended in any Terraform configuration and risks secret leakage should this file ever be committed to a public version control system."

AWS's IAM guidance points the same way: "Require human users to use federation with an identity provider to access AWS using temporary credentials", and "we recommend relying on temporary credentials instead of creating long-term credentials such as access keys" [from docs, 2026-12-08](https://docs.aws.amazon.com/IAM/latest/UserGuide/best-practices.html).

The four safe patterns, in the order you will meet them:

1. **A named profile on your laptop**, backed by single sign-on, so the credentials are temporary. The provider's `profile` argument is the "AWS profile name as set in the shared configuration and credentials files"; you can also set `AWS_PROFILE` in your shell and leave the provider block without credentials. [AWS from zero](00_aws_from_zero.md) teaches the profile setup.
2. **Environment variables** set by a tool that fetched temporary credentials (they include a session token and expire).
3. **An assumed role.** "If provided with a role ARN, the AWS Provider will attempt to assume this role using the supplied credentials" [from docs, 2026-12-08](https://github.com/hashicorp/terraform-provider-aws/blob/main/website/docs/index.html.markdown). A small identity is allowed only to assume a role, and the role holds the permissions; the provider's `assume_role` block names the role.
4. **OIDC in CI.** A CI system proves its identity with a short-lived token and exchanges it for temporary AWS credentials, with no stored secret. GitHub's documentation says OIDC lets workflows access AWS "without needing to store the AWS credentials as long-lived GitHub secrets"; the job needs "a `permissions` setting with `id-token: write`", the provider URL is `https://token.actions.githubusercontent.com`, the audience is `sts.amazonaws.com` "if you are using the official action", and GitHub "recommends that users evaluate the IAM condition key, `token.actions.githubusercontent.com:sub`" [from docs, 2026-12-08](https://docs.github.com/en/actions/security-for-github-actions/security-hardening-your-deployments/configuring-openid-connect-in-amazon-web-services). The provider's `assume_role_with_web_identity` block covers the case where Terraform itself performs the exchange.

**Say it aloud.** "No keys in code. A profile on my laptop, a role in my account, OIDC in CI."

**How to think.** Before any `terraform plan` against AWS, ask: which identity will this run as (`aws sts get-caller-identity`, a command this course did not run)? Are its credentials temporary? Is it the identity for *this* environment? What is the most it could do if the plan were wrong?

**Common mistake: `access_key` and `secret_key` in the provider block "just for a test".** The file gets committed, the key leaks, and it is valid until someone deletes it. If it happens: deactivate the key in IAM first, then clean the repository history.

### 12.3 A worked configuration: VPC, private bucket, least-privilege role

[`examples/12_aws_vpc_bucket_role/`](../code/cloud/terraform/examples/12_aws_vpc_bucket_role/) builds a small private network, a bucket from the secure module, an application role that can touch only one prefix of that bucket, and a CI role that GitHub Actions can assume through OIDC.

**File** [`examples/12_aws_vpc_bucket_role/terraform.tf`](../code/cloud/terraform/examples/12_aws_vpc_bucket_role/terraform.tf):

```hcl
terraform {
  required_version = ">= 1.11, < 2.0"

  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 6.0"
    }
  }
}
```

**File** [`examples/12_aws_vpc_bucket_role/variables.tf`](../code/cloud/terraform/examples/12_aws_vpc_bucket_role/variables.tf):

```hcl
variable "region" {
  type    = string
  default = "us-east-1"
}

variable "environment" {
  type    = string
  default = "dev"
}

variable "name_prefix" {
  description = "Prefix that makes bucket names globally unique."
  type        = string
}

variable "vpc_cidr" {
  type    = string
  default = "10.20.0.0/16"
}

variable "github_repository" {
  description = "owner/name of the GitHub repository allowed to assume the CI role."
  type        = string
}
```

#### The network

**File** [`examples/12_aws_vpc_bucket_role/network.tf`](../code/cloud/terraform/examples/12_aws_vpc_bucket_role/network.tf):

```hcl
# A VPC with two private subnets and no internet gateway or NAT gateway.
# Traffic to S3 goes through a gateway VPC endpoint instead.

data "aws_availability_zones" "available" {
  state = "available"
}

resource "aws_vpc" "main" {
  cidr_block           = var.vpc_cidr
  enable_dns_support   = true
  enable_dns_hostnames = true

  tags = { Name = "${var.name_prefix}-${var.environment}" }
}

resource "aws_subnet" "private" {
  for_each = {
    a = 0
    b = 1
  }

  vpc_id            = aws_vpc.main.id
  cidr_block        = cidrsubnet(var.vpc_cidr, 8, each.value)
  availability_zone = data.aws_availability_zones.available.names[each.value]

  tags = { Name = "${var.name_prefix}-private-${each.key}" }
}

resource "aws_route_table" "private" {
  vpc_id = aws_vpc.main.id
}

resource "aws_route_table_association" "private" {
  for_each = aws_subnet.private

  subnet_id      = each.value.id
  route_table_id = aws_route_table.private.id
}

resource "aws_vpc_endpoint" "s3" {
  vpc_id            = aws_vpc.main.id
  service_name      = "com.amazonaws.${var.region}.s3"
  vpc_endpoint_type = "Gateway"
  route_table_ids   = [aws_route_table.private.id]
}
```

**Reading it aloud.**

- `data.aws_availability_zones.available` — "look up the availability zones that are available in this region." An availability zone is one or more data centres within a region; spreading subnets across two makes the network survive one zone's failure.
- `aws_vpc.main` — "a VPC with the CIDR block from var.vpc_cidr, with DNS support and DNS hostnames on." A **VPC** (virtual private cloud) is your private network inside AWS. A **CIDR block** such as `10.20.0.0/16` is a range of IP addresses: say it "ten dot twenty dot zero dot zero slash sixteen"; an IPv4 address has 32 bits, and the `/16` means the first 16 are fixed, leaving 16 free bits and 65,536 addresses. `cidr_block` is the "IPv4 CIDR block for the VPC" and DNS hostnames default to `false` [from docs, 2026-12-08](https://github.com/hashicorp/terraform-provider-aws/blob/main/website/docs/r/vpc.html.markdown).
- `aws_subnet.private` — "two subnets keyed a and b, each a /24 slice of the VPC range, in the first and second availability zone." `for_each` over a map gives stable keys (§9.2). `cidrsubnet(var.vpc_cidr, 8, each.value)` adds 8 bits to the prefix length (`/16` becomes `/24`) and picks slice 0 or 1: `10.20.0.0/24` and `10.20.1.0/24`. Do the arithmetic for one subnet: a `/24` leaves 32 − 24 = 8 free bits, so 2⁸ = 256 addresses. You cannot use all of them. In every subnet "the first four IP addresses and the last IP address in each subnet CIDR block are not available for your use" [from docs, 2026-12-08](https://docs.aws.amazon.com/vpc/latest/userguide/subnet-sizing.html): in `10.20.0.0/24` those are `.0` (network address), `.1` (VPC router), `.2` (DNS), `.3` (reserved for future use) and `.255` (broadcast address, which a VPC does not support). So each of these subnets holds 256 − 5 = 251 usable addresses. Say it: "a slash twenty-four in AWS gives two hundred fifty-one usable addresses, not two hundred fifty-six." The same page gives the allowed subnet sizes, between `/28` and `/16`; a `/28` has 16 − 5 = 11 usable addresses.
- `aws_route_table.private` and `aws_route_table_association.private` — a route table with no route to the internet, attached to both subnets. `for_each = aws_subnet.private` iterates over the subnet instances themselves, so `each.value.id` is each subnet's ID.
- `aws_vpc_endpoint.s3` — a **gateway VPC endpoint** that lets the private subnets reach S3 without an internet gateway or NAT gateway.

There is deliberately no internet gateway and no NAT gateway. The subnets are private: nothing in them can reach the internet or be reached from it, and they can still reach S3 through the endpoint.

#### The bucket

**File** [`examples/12_aws_vpc_bucket_role/storage.tf`](../code/cloud/terraform/examples/12_aws_vpc_bucket_role/storage.tf):

```hcl
module "data_bucket" {
  source = "../../modules/secure_bucket"

  bucket_name = "${var.name_prefix}-${var.environment}-data"
}
```

#### The IAM roles and their least-privilege policies

**File** [`examples/12_aws_vpc_bucket_role/iam.tf`](../code/cloud/terraform/examples/12_aws_vpc_bucket_role/iam.tf):

```hcl
# An application role for EC2 instances, with a least-privilege policy:
# list one prefix, read and write objects under that prefix, nothing else.

data "aws_iam_policy_document" "ec2_trust" {
  statement {
    actions = ["sts:AssumeRole"]

    principals {
      type        = "Service"
      identifiers = ["ec2.amazonaws.com"]
    }
  }
}

resource "aws_iam_role" "app" {
  name               = "${var.name_prefix}-${var.environment}-app"
  assume_role_policy = data.aws_iam_policy_document.ec2_trust.json
}

data "aws_iam_policy_document" "app_data_access" {
  statement {
    sid       = "ListOwnPrefix"
    actions   = ["s3:ListBucket"]
    resources = [module.data_bucket.arn]

    condition {
      test     = "StringLike"
      variable = "s3:prefix"
      values   = ["app/*"]
    }
  }

  statement {
    sid       = "ReadWriteOwnPrefix"
    actions   = ["s3:GetObject", "s3:PutObject"]
    resources = ["${module.data_bucket.arn}/app/*"]
  }
}

resource "aws_iam_role_policy" "app_data_access" {
  name   = "data-bucket-app-prefix"
  role   = aws_iam_role.app.id
  policy = data.aws_iam_policy_document.app_data_access.json
}

resource "aws_iam_instance_profile" "app" {
  name = aws_iam_role.app.name
  role = aws_iam_role.app.name
}
```

**Least privilege** means granting "only the permissions required to perform a task" [from docs, 2026-12-08](https://docs.aws.amazon.com/IAM/latest/UserGuide/best-practices.html). Read the application policy aloud, statement by statement:

- `ec2_trust`: "allow the EC2 service to assume this role." A role has two policies: a **trust policy** (who may assume it; `assume_role_policy` is the "Policy that grants an entity permission to assume the role" [from docs, 2026-12-08](https://github.com/hashicorp/terraform-provider-aws/blob/main/website/docs/r/iam_role.html.markdown)) and **permission policies** (what it may do once assumed).
- `ListOwnPrefix`: "allow ListBucket on the data bucket, only when the requested prefix matches app slash anything." Without the condition, the role could list every key in the bucket.
- `ReadWriteOwnPrefix`: "allow GetObject and PutObject on objects whose key starts with app slash." No `DeleteObject`, no other prefix, no other bucket, no `s3:*`.
- `aws_iam_instance_profile.app` — the wrapper EC2 needs in order to give the role to an instance.

The policy names exact actions and exact resources, both built from references, so a renamed bucket updates the policy automatically. Never use `"Action": "*"` with `"Resource": "*"` in an Allow statement; this course never shows one as something to use.

**File** [`examples/12_aws_vpc_bucket_role/ci_oidc.tf`](../code/cloud/terraform/examples/12_aws_vpc_bucket_role/ci_oidc.tf):

```hcl
# A role that GitHub Actions in one repository can assume through OIDC,
# so the pipeline never stores long-lived AWS keys.

resource "aws_iam_openid_connect_provider" "github" {
  url            = "https://token.actions.githubusercontent.com"
  client_id_list = ["sts.amazonaws.com"]
}

data "aws_iam_policy_document" "github_trust" {
  statement {
    actions = ["sts:AssumeRoleWithWebIdentity"]

    principals {
      type        = "Federated"
      identifiers = [aws_iam_openid_connect_provider.github.arn]
    }

    condition {
      test     = "StringEquals"
      variable = "token.actions.githubusercontent.com:aud"
      values   = ["sts.amazonaws.com"]
    }

    condition {
      test     = "StringEquals"
      variable = "token.actions.githubusercontent.com:sub"
      values   = ["repo:${var.github_repository}:ref:refs/heads/main"]
    }
  }
}

resource "aws_iam_role" "ci_plan" {
  name               = "${var.name_prefix}-${var.environment}-ci"
  assume_role_policy = data.aws_iam_policy_document.github_trust.json
}
```

Read the CI trust policy aloud: "allow AssumeRoleWithWebIdentity, by principals federated through the GitHub OIDC provider, only when the token's audience is sts.amazonaws.com and its subject is repo, the given repository, ref refs heads main." The `sub` condition is what stops every other GitHub repository in the world from assuming the role. Pinning it to `refs/heads/main` means only workflows running on the main branch qualify; a role used to plan pull requests needs a different `sub` pattern (GitHub documents the formats on the page cited in §12.2). The CI role here has no permission policy yet; the [enterprise lesson](00_aws_terraform_git_enterprise.md) gives it a plan-only policy and a separate apply role.

**File** [`examples/12_aws_vpc_bucket_role/outputs.tf`](../code/cloud/terraform/examples/12_aws_vpc_bucket_role/outputs.tf):

```hcl
output "vpc_id" {
  value = aws_vpc.main.id
}

output "private_subnet_ids" {
  value = [for s in aws_subnet.private : s.id]
}

output "data_bucket" {
  value = module.data_bucket.id
}

output "app_role_arn" {
  value = aws_iam_role.app.arn
}

output "ci_role_arn" {
  value = aws_iam_role.ci_plan.arn
}
```

**[run here]** Terraform v1.17.3, transcript `validate_aws/06_validate_examples_12_aws_vpc_bucket_role.txt` (local/historical artifact omitted):

```text
$ terraform validate -no-color
Success! The configuration is valid.

[exit code 0]
```

**What this costs and how to undo it.** IAM roles and policies: "IAM is offered at no additional charge" [from docs, 2026-12-08](https://aws.amazon.com/iam/faqs/). Gateway endpoints: "There is no additional charge for using gateway endpoints" [from docs, 2026-12-08](https://docs.aws.amazon.com/vpc/latest/privatelink/gateway-endpoints.html). The VPC pricing page does not list a charge for the VPC, subnets or route tables themselves, but I could not find a sentence stating that they are free, so treat "no charge" for them as **(unverified)** and check the [VPC pricing page](https://aws.amazon.com/vpc/pricing/). The bucket costs what its objects cost (§10.3). This configuration deliberately has no NAT gateway, which is billed by the hour (see the same pricing page). Undo: `terraform destroy` removes everything in reverse dependency order, except a bucket that still holds objects.

### 12.4 Reading an AWS plan line by line

This course never produced an AWS plan, and it will not show an invented one. An AWS plan uses exactly the grammar you have read in the real local plans:

1. The legend lists only the symbols used (§2.3).
2. Each headline is `# ADDRESS will be created`, `will be updated in-place`, `must be replaced`, `will be destroyed`, `will be read during apply`, `has moved to`, or `will be imported`. Addresses inside modules start `module.NAME.`; `for_each` instances end `["key"]` (§9.2).
3. Attribute lines show known values, `(known after apply)` for values AWS assigns (ARNs, IDs), and `# forces replacement` on the argument that forces a replacement (§2.5).
4. The summary `Plan: N to add, N to change, N to destroy.`, whose format the documentation shows in its example `Plan: 2 to add, 1 to change, 2 to destroy.` [from docs, 2026-12-08](https://developer.hashicorp.com/terraform/cli/commands/plan#understand-plan-output).

For this configuration you should predict, before ever running it: every resource `will be created`; `data.aws_availability_zones.available` read during planning (it depends on nothing pending), and the policy documents that depend on new ARNs `will be read during apply`; ARNs and IDs `(known after apply)`. Write that prediction down the first time you plan against a real sandbox account, and compare.

**Check yourself 12.** A pull request changes `vpc_cidr` from `10.20.0.0/16` to `10.30.0.0/16`. Predict the plan's headlines, using what you know about forced replacement. What should the reviewer do?

<details><summary>Solution</summary>

A VPC's IPv4 CIDR block cannot be changed in place (the provider's `aws_vpc` page, read on 2026-12-08, describes `cidr_block` only as "(Optional) IPv4 CIDR block for the VPC" and carries no "Forces new resource" marker, so the replacement is not documented there; treat it as **(unverified)** until a real plan in a sandbox account shows `# forces replacement` on that line). So `aws_vpc.main` must be replaced; every subnet's CIDR changes too (`cidrsubnet` of the new range) and the subnets must be replaced; the route table, associations and endpoint refer to the VPC's ID, which becomes unknown, so they are replaced as well. The reviewer should treat this as rebuilding the network: anything running in the subnets would lose its network. Ask whether a second CIDR block can be added instead, and schedule the change.
</details>

## 13. Testing and quality

Quality checks for Terraform come in layers, from cheapest to most expensive. Run the cheap ones on every save and the expensive ones in a pipeline.

| Layer | Tool | Catches | Needs credentials? |
|---|---|---|---|
| Format | `terraform fmt -check` | layout differences | no |
| Syntax and schema | `terraform validate` | unknown arguments, wrong types, bad references, cycles | no |
| Lint | TFLint | provider-specific mistakes, deprecated syntax, unused declarations | no |
| Security and policy scan | Checkov, Trivy | misconfigurations such as public buckets or missing encryption | no |
| Unit and integration tests | `terraform test` | wrong behaviour of a module | depends on the provider |
| Policy as code | Sentinel, OPA | organisation rules on the plan | reads a plan |
| Review | `terraform plan` in the pull request | anything a human can see in the plan | yes, read access |

### 13.1 `terraform validate`, as a test

`validate` checks argument names against the provider's real schema. That makes it a real test of the AWS files, even without an account: had `secret_string_wo` in §14.3 not existed in AWS provider 6.75.0, validate would have failed. The test suite runs a negative control when `TF_ONLINE=1`: it misspells that argument in a temporary copy and checks that `validate` fails, proving the check can fail. Two limits, so that you do not over-trust the word "validated": the saved transcript for §14.3's file shows a provider-download error, not a pass (§14.3 explains), and `validate` never checks the arguments of a `backend` block (§7.3 shows a misspelt one passing).

### 13.2 `terraform test`

**Plain statement.** `terraform test` runs test files written in HCL. "Terraform discovers test files based on their file extension: `.tftest.hcl` or `.tftest.json`" [from docs, 2026-12-08](https://developer.hashicorp.com/terraform/language/tests), and "by default, the directory containing test files is named tests" [from docs, 2026-12-08](https://developer.hashicorp.com/terraform/cli/commands/test). The remaining quotations in this paragraph are from the first of those two pages unless another link follows them. Each `run` block performs one plan or apply; "the default operation, if you do not specify a `command` attribute or the `plan_options` block, is a normal Terraform apply operation". "Each `assert` block contains a `condition` argument and an `error_message` argument." Tests are real: "By default, tests within Terraform create real infrastructure", and "once Terraform fully executes each test file, Terraform attempts to destroy any remaining infrastructure." The framework is "available in Terraform v1.6.0 and later" [from docs, 2026-12-08](https://developer.hashicorp.com/terraform/language/tests); mocked providers, which avoid real infrastructure, are "available in Terraform v1.7.0 and later" [from docs, 2026-12-08](https://developer.hashicorp.com/terraform/language/tests/mocking).

**File** [`examples/08_tests/main.tf`](../code/cloud/terraform/examples/08_tests/main.tf):

```hcl
# Example 08: a small module with its own tests in tests/.
terraform {
  required_version = ">= 1.11, < 2.0"

  required_providers {
    local = {
      source  = "hashicorp/local"
      version = "~> 2.9"
    }
  }
}

variable "environment" {
  type = string

  validation {
    condition     = contains(["dev", "stage", "prod"], var.environment)
    error_message = "The environment must be dev, stage or prod."
  }
}

locals {
  filename = "${path.module}/out/${var.environment}.txt"
}

resource "local_file" "marker" {
  filename        = local.filename
  content         = "environment=${var.environment}\n"
  file_permission = "0644"
}

output "filename" {
  value = local_file.marker.filename
}
```

**File** `examples/08_tests/tests/marker.tftest.hcl` (not included in public edition):

```hcl
# Each run block is one plan or apply against the module in the parent folder.
variables {
  environment = "dev"
}

run "plan_names_the_file" {
  command = plan

  assert {
    condition     = local_file.marker.filename == "./out/dev.txt"
    error_message = "The marker file name must include the environment."
  }
}

run "apply_writes_the_content" {
  command = apply

  assert {
    condition     = local_file.marker.content == "environment=dev\n"
    error_message = "The marker file must record the environment."
  }
}

run "rejects_unknown_environment" {
  command = plan

  variables {
    environment = "qa"
  }

  expect_failures = [var.environment]
}
```

**Say it aloud.** "Run plan_names_the_file: plan, and assert the marker's file name is out slash dev dot txt. Run apply_writes_the_content: apply, and assert the content. Run rejects_unknown_environment: plan with environment qa, and expect the variable's validation to fail."

`expect_failures = [var.environment]` turns an expected error into a pass: the test passes only if the validation rule rejects `qa`.

**[run here]** Terraform v1.17.3, transcript `tests/02_test.txt` (local/historical artifact omitted):

```text
$ terraform test -no-color
tests/marker.tftest.hcl... in progress
  run "plan_names_the_file"... pass
  run "apply_writes_the_content"... pass
  run "rejects_unknown_environment"... pass
tests/marker.tftest.hcl... tearing down
tests/marker.tftest.hcl... pass

Success! 3 passed, 0 failed.
[exit code 0]
```

**[run here]** Terraform v1.17.3, transcript `tests/03_ls_after.txt` (local/historical artifact omitted):

```text
$ ls -A
main.tf
out
.terraform
.terraform.lock.hcl
tests
[exit code 0]
```

All three runs passed, and `tearing down` destroyed what the apply run created: the directory listing after the test has no state file.

**How to think.** For each module, test its promises: the names it generates, the inputs it rejects, the outputs it returns. Use `command = plan` where the plan alone proves the promise (fast, nothing created); use `apply` only where the value exists only after apply. For AWS modules, run apply tests in a sandbox account, or use mocked providers.

### 13.3 Linters and scanners: TFLint, Checkov, Trivy

These tools are categories, described here from their own documentation; none was run for this course.

- **TFLint**, "A Pluggable Terraform Linter", whose plugins "find possible errors (like invalid instance types) for Major Cloud providers (AWS/Azure/GCP)", "warn about deprecated syntax, unused declarations" and "enforce best practices, naming conventions" [from docs, 2026-12-08](https://github.com/terraform-linters/tflint).
- **Checkov** "scans cloud infrastructure configurations to find misconfigurations before they're deployed" and supports "Terraform, Terraform plan, CloudFormation, Kubernetes" and other formats [from docs, 2026-12-08](https://www.checkov.io/).
- **Trivy** finds "vulnerabilities (CVE) & misconfigurations (IaC) across code repositories" and more [from docs, 2026-12-08](https://trivy.dev/). Its predecessor for Terraform, tfsec, says "Tfsec is now part of Trivy" and encourages users to "transition over to Trivy" [from docs, 2026-12-08](https://github.com/aquasecurity/tfsec).

**How to think.** A scanner reports a finding; you decide. A finding such as "bucket has no access logging" may be right for a production bucket and noise for a test fixture. Record each suppression with a reason, in the file, so review sees it.

### 13.4 Policy as code: Sentinel and OPA

**Policy as code** means writing organisation rules ("no bucket without encryption", "only these instance types") as programs that check every plan automatically. HCP Terraform, HashiCorp's hosted service, supports "Sentinel: HashiCorp's policy-as-code framework" and "OPA: Open Policy Agent with Rego language" [from docs, 2026-12-08](https://developer.hashicorp.com/terraform/cloud-docs/policy-enforcement); "HCP Terraform and Terraform Enterprise use Sentinel to enforce policy on Terraform configurations, states, and plans" [from docs, 2026-12-08](https://developer.hashicorp.com/sentinel/docs/terraform). Open Policy Agent can also run on its own: "OPA policies operate on the JSON plan generated by Terraform", produced with `terraform show -json tfplan.binary > tfplan.json` [from docs, 2026-12-08](https://www.openpolicyagent.org/docs/terraform).

That JSON is the same structure §2.5 reduced to its action lists. A policy is, at heart, a function over it. In Python:

```python
plan_json = {"resource_changes": [
    {"address": "local_file.greeting", "type": "local_file",
     "change": {"actions": ["delete", "create"]}},
    {"address": "random_pet.name", "type": "random_pet",
     "change": {"actions": ["no-op"]}},
    {"address": 'module.a.aws_s3_bucket.this["logs.example.com"]', "type": "aws_s3_bucket",
     "change": {"actions": ["delete"]}},
]}

def deny_replacements(plan, protected_types):
    problems = []
    for rc in plan["resource_changes"]:
        rtype = rc["type"]                 # the resource type, as its own field
        if "delete" in rc["change"]["actions"] and rtype in protected_types:
            problems.append(f"{rc['address']} would be destroyed")
    return problems

print(deny_replacements(plan_json, {"local_file"}))
print(deny_replacements(plan_json, {"aws_db_instance"}))
print(deny_replacements(plan_json, {"aws_s3_bucket"}))

# Why not cut the type out of the address string? Try it on the third address.
address = plan_json["resource_changes"][2]["address"]
print(address.split("."))
print("second from last:", address.split(".")[-2], "| type field:", plan_json["resource_changes"][2]["type"])
```

**[run here]**

```text
['local_file.greeting would be destroyed']
[]
['module.a.aws_s3_bucket.this["logs.example.com"] would be destroyed']
['module', 'a', 'aws_s3_bucket', 'this["logs', 'example', 'com"]']
second from last: example | type field: aws_s3_bucket
```

The first two entries mirror the real actions recorded in §2.5. The third is a resource inside a module, made with `for_each`, whose key is a bucket name with dots in it. Every entry of `resource_changes` carries the resource type in its own field: the JSON format page lists `"address"`, `"module_address"`, `"mode"`, `"type"`, `"name"` and `"index"` for each change [from docs, 2026-12-08](https://developer.hashicorp.com/terraform/internals/json-format). The function reads `rc["type"]`, so the third print finds the bucket.

The last two lines show the tempting shortcut and why it is wrong. An address is not a list of names joined by dots. It can start with `module.a.`, and it can end with a key in brackets, and the key is any string. Splitting on `.` cuts the key `logs.example.com` into pieces, so "second from last" is `example`, which is not a resource type. A policy written that way would let this bucket be destroyed without a word. A real plan shows the same fields **[run here]** (Terraform v1.17.3, a `terraform_data` resource in a local module with that key, transcript (local/historical artifact omitted)): the address is `module.a.terraform_data.this["logs.example.com"]`, `module_address` is `module.a`, `type` is `terraform_data`, `name` is `this` and `index` is `logs.example.com`. Say it aloud: "Read the type from the type field. Never parse the address."

A real policy engine adds versioned policies, enforcement levels and audit records; the idea is this function.

### 13.5 The plan in pull requests

HashiCorp's guide to running Terraform in automation describes testing pull requests with `terraform plan -input=false`, notes that `-out` "is not used in this scenario because a plan produced for code review purposes will never be applied", and says that "a new plan can be created and applied from the primary version control branch once the change is merged" [from docs, 2026-12-08](https://developer.hashicorp.com/terraform/tutorials/automation/automate-terraform). Two environment variables help: `TF_INPUT` set to `0` makes commands "behave as if the `-input=false` flag was specified", and `TF_IN_AUTOMATION` makes Terraform adjust "its output to avoid suggesting specific commands to run next" [from docs, 2026-12-08](https://developer.hashicorp.com/terraform/cli/config/environment-variables#tf_in_automation). HashiCorp's GitHub Actions tutorial follows the same shape with HCP Terraform: "Generate a plan for every commit to a pull request branch" and "Apply the configuration when you update the `main` branch" [from docs, 2026-12-08](https://developer.hashicorp.com/terraform/tutorials/automation/github-actions).

The pull request shows the plan; reviewers read the headlines; merging is the approval; the pipeline applies from `main` with a role that only the `main` branch can assume (§12.3's `sub` condition). §17 and the enterprise lesson complete the picture.

**Check yourself 13.** Which layer would catch each problem first: (a) `resource "aws_s3_bucket" "x" { bukcet = "y" }`; (b) a bucket without a public access block; (c) a module whose name output drops the environment suffix; (d) a pull request that replaces the production database?

<details><summary>Solution</summary>

(a) `terraform validate` (unsupported argument `bukcet`). (b) A scanner such as Checkov or Trivy, or a policy. (c) `terraform test`, with an assert on the output. (d) The plan in the pull request, read by a reviewer, and ideally a policy like `deny_replacements` that fails automatically on protected types.
</details>

## 14. Secrets

### 14.1 What ends up in state: a real password in a real state file

**Plain statement.** "If you add secret values directly to your configuration, Terraform stores those secrets in its state and plan files", and "Terraform stores values with the `sensitive` argument in both state and plan files, and anyone who can access those files can access your sensitive values" [from docs, 2026-12-08](https://developer.hashicorp.com/terraform/language/manage-sensitive-data).

**File** [`examples/15_sensitive/1_in_state/main.tf`](../code/cloud/terraform/examples/15_sensitive/1_in_state/main.tf):

```hcl
# Stage 1: a managed random_password. Its result is stored in state.
terraform {
  required_version = ">= 1.11, < 2.0"

  required_providers {
    random = {
      source  = "hashicorp/random"
      version = "~> 3.9"
    }
  }
}

resource "random_password" "db" {
  length  = 20
  special = false
}

# sensitive hides the value in CLI output. It does not keep it out of state.
output "db_password" {
  value     = random_password.db.result
  sensitive = true
}
```

**[run here]** Terraform v1.17.3, transcript `sensitive/03_output_hidden.txt` (local/historical artifact omitted):

```text
$ terraform output -no-color
db_password = <sensitive>
[exit code 0]
```

**[run here]** Terraform v1.17.3, transcript `sensitive/04_grep_state_in_state.txt` (local/historical artifact omitted):

```text
$ grep '"result"' terraform.tfstate
            "result": "OxePSZbRiMj5uMJzIKlD",
                "value": "result"
[exit code 0]
```

The output is hidden on screen (`<sensitive>`); the state file holds the password in plain text on the `"result"` line. (It is a throwaway random value from a temporary directory that no longer exists.)

**Say it aloud.** "Sensitive means not printed. It does not mean not stored."

### 14.2 Ephemeral values: never stored

**Plain statement.** An **ephemeral** value exists only while Terraform runs. "Ephemeral values are available at runtime, but Terraform omits them from state and plan files entirely" [from docs, 2026-12-08](https://developer.hashicorp.com/terraform/language/manage-sensitive-data). An **ephemeral resource** (an `ephemeral` block) produces such a value: "Terraform does not store information about ephemeral resources in state or plan files" [from docs, 2026-12-08](https://developer.hashicorp.com/terraform/language/resources/ephemeral). They need Terraform 1.10 or later. Variables and child-module outputs can be marked `ephemeral = true` too; "you cannot add the `ephemeral` argument to outputs in the root module" [from docs, 2026-12-08](https://developer.hashicorp.com/terraform/language/manage-sensitive-data).

`provisioner "local-exec"` runs a shell command on the machine running Terraform (§7.4). Here it consumes the token and saves only its length. It normally runs when the `terraform_data` resource is created; changing `input` alone updates that resource without rerunning the provisioner.

**File** [`examples/15_sensitive/2_ephemeral/main.tf`](../code/cloud/terraform/examples/15_sensitive/2_ephemeral/main.tf):

```hcl
# Stage 2: an ephemeral random_password. Plan and state never hold it.
terraform {
  required_version = ">= 1.11, < 2.0"

  required_providers {
    random = {
      source  = "hashicorp/random"
      version = "~> 3.9"
    }
  }
}

ephemeral "random_password" "db" {
  length  = 20
  special = false
}

# A provisioner may use an ephemeral value. Here it only proves the value
# exists during apply by writing its length to a local file.
resource "terraform_data" "consumer" {
  input = "rotate-1"

  provisioner "local-exec" {
    command = "printf '%s' \"$TOKEN\" | wc -c > out/token_length.txt"
    environment = {
      TOKEN = ephemeral.random_password.db.result
    }
  }
}
```

In your copied `2_ephemeral` directory, create the output directory before applying. Shell redirection can create a file, but cannot create its missing parent directory:

```bash
mkdir -p out
terraform init
terraform apply
```

Review the plan and type `yes`. The recorder made the same directory before its apply.

**[run here]** Terraform v1.17.3, transcript `sensitive/07_apply_ephemeral.txt` (local/historical artifact omitted):

```text
$ terraform apply -auto-approve -no-color
ephemeral.random_password.db: Opening...
ephemeral.random_password.db: Opening complete after 0s
ephemeral.random_password.db: Closing...
ephemeral.random_password.db: Closing complete after 0s

Terraform used the selected providers to generate the following execution
plan. Resource actions are indicated with the following symbols:
  + create

Terraform will perform the following actions:

  # terraform_data.consumer will be created
  + resource "terraform_data" "consumer" {
      + id     = (known after apply)
      + input  = "rotate-1"
      + output = (known after apply)
    }

Plan: 1 to add, 0 to change, 0 to destroy.
ephemeral.random_password.db: Opening...
ephemeral.random_password.db: Opening complete after 1s
terraform_data.consumer: Creating...
terraform_data.consumer: Provisioning with 'local-exec'...
terraform_data.consumer (local-exec): (output suppressed due to ephemeral value in config)
terraform_data.consumer: Creation complete after 0s [id=2e35eac6-d967-1eca-53c2-17c6a69e07cd]
ephemeral.random_password.db: Closing...
ephemeral.random_password.db: Closing complete after 0s

Apply complete! Resources: 1 added, 0 changed, 0 destroyed.
[exit code 0]
```

**[run here]** Terraform v1.17.3, transcript `sensitive/08_token_length.txt` (local/historical artifact omitted):

```text
$ cat out/token_length.txt
20
[exit code 0]
```

**[run here]** Terraform v1.17.3, transcript `sensitive/09_grep_state_ephemeral.txt` (local/historical artifact omitted):

```text
$ grep -n random_password terraform.tfstate
32:            "ephemeral.random_password.db"
[exit code 0]
```

**[run here]** Terraform v1.17.3, transcript `sensitive/10_grep_result_ephemeral.txt` (local/historical artifact omitted):

```text
$ grep -c '"result"' terraform.tfstate
0
[exit code 1]
```

The apply shows the ephemeral resource being opened and closed around its use, and suppresses the provisioner's output "due to ephemeral value in config". The provisioner received a 20-character value. The state mentions the ephemeral resource's address only as a dependency, and contains no `"result"` at all.

### 14.3 Write-only arguments: sending a secret to AWS without storing it

**Plain statement.** An ordinary argument cannot hold an ephemeral value, because Terraform must store every ordinary argument in state. A **write-only argument** is an argument the provider accepts but Terraform never stores: "Terraform does not store write-only arguments in state files", and "also cannot create plan diffs for write-only arguments" [from docs, 2026-12-08](https://developer.hashicorp.com/terraform/language/manage-sensitive-data/write-only). They need "Terraform v.1.11 or later and ... a resource that supports write-only arguments". Because Terraform cannot see the old value, such arguments come with a version argument: change the version to send a new value.

The mistake first. Putting an ephemeral value into an ordinary argument:

**File** [`examples/15_sensitive/3_misuse/main.tf`](../code/cloud/terraform/examples/15_sensitive/3_misuse/main.tf):

```hcl
# Stage 3: a mistake. An ordinary argument cannot hold an ephemeral value.
terraform {
  required_version = ">= 1.11, < 2.0"

  required_providers {
    random = {
      source  = "hashicorp/random"
      version = "~> 3.9"
    }
  }
}

ephemeral "random_password" "db" {
  length  = 20
  special = false
}

resource "terraform_data" "leak" {
  input = ephemeral.random_password.db.result
}
```

**[run here]** Terraform v1.17.3, transcript `sensitive/12_validate_misuse.txt` (local/historical artifact omitted):

```text
$ terraform validate -no-color

Error: Invalid use of ephemeral value

  with terraform_data.leak,
  on main.tf line 19, in resource "terraform_data" "leak":
  19:   input = ephemeral.random_password.db.result

Ephemeral values are not valid for "input", because it is not a write-only
attribute and must be persisted to state.
[exit code 1]
```

The error explains itself: `input` "is not a write-only attribute and must be persisted to state."

The right way, on AWS: generate the secret ephemerally and pass it to a write-only argument of AWS Secrets Manager, a service that "helps you manage, retrieve, and rotate database credentials" and other secrets [from docs, 2026-12-08](https://docs.aws.amazon.com/secretsmanager/latest/userguide/intro.html).

**File** [`examples/14_secrets/main.tf`](../code/cloud/terraform/examples/14_secrets/main.tf):

```hcl
# Example 14: keep a generated secret out of plan and state files.
# Validate only. Do not apply: it creates billable AWS resources.
terraform {
  required_version = ">= 1.11, < 2.0"

  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 6.0"
    }
    random = {
      source  = "hashicorp/random"
      version = "~> 3.9"
    }
  }
}

provider "aws" {
  region = "us-east-1"
}

# An ephemeral resource: Terraform never writes its result to plan or state.
ephemeral "random_password" "api_token" {
  length  = 32
  special = false
}

resource "aws_secretsmanager_secret" "api_token" {
  name = "example/api-token"
}

# A write-only argument (secret_string_wo) accepts the ephemeral value.
# Terraform sends it to AWS and does not store it. Bump the version
# number to send a new value.
resource "aws_secretsmanager_secret_version" "api_token" {
  secret_id                = aws_secretsmanager_secret.api_token.id
  secret_string_wo         = ephemeral.random_password.api_token.result
  secret_string_wo_version = 1
}
```

**[run here]** Terraform v1.17.3, transcript `validate_aws/10_validate_examples_14_secrets.txt` (local/historical artifact omitted):

```text
$ terraform validate -no-color

Error: registry.terraform.io/hashicorp/aws: the cached package for registry.terraform.io/hashicorp/aws 6.75.0 (in .terraform/providers) does not match any of the checksums recorded in the dependency lock file

[exit code 1]
```

**Read that transcript honestly: it is a failure, and not the one this section is about.** The recorded `validate` exited with code 1. Read the error from left to right: `registry.terraform.io/hashicorp/aws` names the provider; "the cached package ... (in .terraform/providers)" is the copy `init` had just placed in the working directory; "does not match any of the checksums recorded in the dependency lock file" is the check from §4.3 refusing to load a package whose hash is not in `.terraform.lock.hcl`. Terraform stopped before it looked at a single line of `main.tf`. The likely cause is on the recording machine: the recorder's runs shared one provider cache folder, and the transcripts beside this one show the same trouble (`environments/dev` failed during `init` while opening a file in the cache). That cause is my reading of the transcripts, not something that was tested **(unverified)**.

So this transcript proves nothing about `secret_string_wo`. What supports the configuration instead:

- The provider's documentation lists both arguments: "`secret_string_wo` - (Optional, Write-Only) Text data that you want to encrypt and store in this version of the secret", "`secret_string_wo_version` - (Optional) Required when `secret_string_wo` is set", and a note that write-only arguments "are supported in HashiCorp Terraform 1.11.0 and later" [from docs, 2026-12-08](https://github.com/hashicorp/terraform-provider-aws/blob/main/website/docs/r/secretsmanager_secret_version.html.markdown).
- The author's notes report that the test suite's online run (`TF_ONLINE=1`) validated this configuration and that a misspelt copy failed (§13.1). That run's output was not saved as a transcript, so treat "this file validates against AWS provider 6.75.0" as **(unverified)** until you run `terraform init -backend=false` and `terraform validate` on a copy yourself. A passing `validate` would show that the two arguments exist in the provider's schema and accept an ephemeral value.

The habit to take from this: when a lesson, a colleague or your own notes say "it validated", open the transcript and read the exit code.

Applications then read the secret from Secrets Manager at run time, with an IAM permission to read that one secret; Terraform never holds it.

**What this costs and how to undo it.** "With Secrets Manager, you pay based on the number of secrets stored and API calls made" [from docs, 2026-12-08](https://aws.amazon.com/secrets-manager/pricing/); look up the current rates there. Undo: `terraform destroy` schedules the secret for deletion; it does not delete it at once. The provider's `recovery_window_in_days` is the "number of days that AWS Secrets Manager waits before it can delete the secret", "can be `0` to force deletion without recovery or range from `7` to `30` days", and "the default value is `30`" [from docs, 2026-12-08](https://github.com/hashicorp/terraform-provider-aws/blob/main/website/docs/r/secretsmanager_secret.html.markdown). This example does not set it, so a destroyed secret would wait 30 days. AWS Systems Manager Parameter Store is an alternative for configuration values; its parameters "support versioning and optional encryption with AWS Key Management Service" [from docs, 2026-12-08](https://docs.aws.amazon.com/systems-manager/latest/userguide/parameter-store-working-with.html).

**How to think.** For every secret, ask in order: can the service generate and hold it itself, so Terraform never sees it? If Terraform must create it, can it be ephemeral and go into a write-only argument? If it must be in state, is the state encrypted, access-controlled, versioned and audited? The documentation's advice for the last case: "If you store sensitive values in a state file, we recommend implementing additional security measures to keep your state safe" [from docs, 2026-12-08](https://developer.hashicorp.com/terraform/language/manage-sensitive-data).

**Common mistake: a data source that reads a secret.** Reading a secret value with an ordinary data source puts the value into state, exactly like §14.1. Prefer letting the application read the secret, or an ephemeral resource where the provider offers one.

**Check yourself 14.** Rank these from most to least exposure of a database password: (a) `password = "hunter2"` in `main.tf`; (b) `variable "pw" { sensitive = true }` set from `TF_VAR_pw`, passed to `password`; (c) an `ephemeral "random_password"` passed to a write-only `password_wo`.

<details><summary>Solution</summary>

(a) is worst: the password is in Git history and in state. (b) keeps it out of Git and off the screen, but it is still in state and in plan files. (c) keeps it out of Git, state and plan files; it exists only during the run and at the database. Note that (c) generates a value nobody knows, so the application must read it from wherever the database or a secret store keeps it.
</details>

## 15. Failure modes and recovery

**Partial applies.** An apply that fails halfway leaves some objects created and some not. Terraform writes state during the apply, not only at the end (§7.1's serial number showed several writes in one apply), so state records the objects that were created. Read the error, fix the cause, and run `plan` again. Inspect every action: Terraform retains completed work, but may update or replace partially configured resources as well as create missing ones. A failed creation provisioner can mark a resource **tainted**, meaning Terraform plans to replace it on the next apply. Failed applies do not automatically roll back [from docs, 2026-12-08](https://developer.hashicorp.com/terraform/cli/commands/apply#errors-during-an-apply-operation). Do not delete state to "start fresh".

**Locked state.** §7.4. Read `Who` and `Created`; wait, or `force-unlock` your own stale lock.

**Drift.** §2.6. Refresh-only plan, then decide which side is right.

**A resource that must be replaced.** §2.5 and §9.4. If the replacement would lose data, stop: can the change be avoided, staged with `create_before_destroy`, or done with a data migration? `terraform plan -replace=ADDRESS` "instructs Terraform to plan to replace the resource instance with the given address" [from docs, 2026-12-08](https://developer.hashicorp.com/terraform/cli/commands/plan), which is how you deliberately rebuild one broken object.

**Renames without destruction.** §7.6: `moved` blocks.

| Symptom | Likely cause | Action |
|---|---|---|
| `Error acquiring the state lock` | another run holds the lock, or a crashed run left it | read Lock Info; wait; `force-unlock LOCK_ID` only for your own dead run |
| `Error: Saved plan is stale` | state changed after the plan was saved | plan again |
| Plan wants to destroy and recreate everything in a module | module renamed, or `count` changed to `for_each`, without `moved` | add `moved` blocks; re-plan until the plan shows only moves |
| `must be replaced` on a database or bucket | a "Forces new resource" argument changed | revert or redesign the change; protect with `prevent_destroy` (which does not cover deleting the block, §9.4) |
| `Error: Instance cannot be destroyed` | `prevent_destroy` is doing its job | if the destruction is really intended, remove `prevent_destroy` in a reviewed change |
| Plan shows changes nobody made in Git | drift (console change) or a provider upgrade | `plan -refresh-only`; check the lock file diff |
| `Error: Cycle:` | two blocks refer to each other | break one reference (§2.7) |
| `Error: Unsupported Terraform Core version` | `required_version` excludes your CLI | use the pinned version, or update the constraint in a reviewed change |
| `Error: Invalid value for variable` | a `validation` rule rejected an input | read the rule's message; fix the input |
| `Error: Invalid use of ephemeral value` | an ephemeral value in an ordinary argument | use a write-only argument (§14.3) |
| Plan wants to create something that already exists | object created outside this state | `import` it |
| Apply fails halfway | an API error on one resource | fix the cause; plan again; never delete state |
| Plan in CI differs from plan on laptop | different variables, credentials or provider versions | compare tfvars, identity and lock file |

**Check yourself 15.** An apply created 4 of 7 resources, then failed with an AWS permission error on the fifth. A colleague suggests deleting `terraform.tfstate` and applying again. What happens if you do, and what should you do instead?

<details><summary>Solution</summary>

With the state deleted, Terraform no longer knows about the four objects it created. The next plan proposes to create all seven; the four that exist will fail with "already exists" errors, or, for resources without unique names, be duplicated (my estimate of the typical outcome). Instead: keep the state, fix the permission, and run `plan` again. If the four existing resources completed successfully and nothing else changed, it proposes the three missing resources. Inspect the whole plan: partially configured or tainted resources can also need updates or replacement.
</details>

## 16. Terraform, OpenTofu, CloudFormation, CDK and Pulumi

Each tool answers the same question, "how do I describe infrastructure as code and reconcile it?", with different trade-offs. This comparison sticks to facts each project documents.

| | Terraform | OpenTofu | AWS CloudFormation | AWS CDK | Pulumi |
|---|---|---|---|---|---|
| What you write | HCL | HCL | YAML or JSON templates | TypeScript, JavaScript, Python, Java, C#/.Net, Go | general-purpose languages (unverified) |
| Where state lives | a backend you choose (local, S3, HCP Terraform, …) | the same backends | in the CloudFormation service, as stacks | CloudFormation stacks | Pulumi Cloud by default, or self-managed (S3 and others) |
| Clouds | many, through providers | many, through Terraform's providers | AWS | AWS (deploys through CloudFormation) | many (unverified) |
| Licence | Business Source License 1.1 for versions 1.6.0 and later | Mozilla Public License 2.0 | AWS service | Apache License 2.0 | Apache License 2.0 (engine repository) |
| Preview of changes | `terraform plan` | `tofu plan` | change sets | `cdk diff` | `pulumi preview` |

Sources for each fact:

- **Terraform.** On August 10, 2023 HashiCorp announced it was "changing its source code license from Mozilla Public License v2.0 (MPL 2.0)" to the Business Source License "on all future releases of HashiCorp products" [from docs, 2026-12-08](https://www.hashicorp.com/blog/hashicorp-adopts-business-source-license). The LICENSE file says "Licensed Work: Terraform Version 1.6.0 or later." and names "International Business Machines Corporation (IBM)" as licensor [from docs, 2026-12-08](https://github.com/hashicorp/terraform/blob/main/LICENSE); HashiCorp's press page lists "IBM completes acquisition of HashiCorp" on Feb 27, 2025 [from docs, 2026-12-08](https://www.hashicorp.com/en/press). The BSL restricts certain competing commercial uses; read the licence and HashiCorp's [licence FAQ](https://www.hashicorp.com/license-faq) for what it allows, as this course does not interpret it.
- **OpenTofu.** "OpenTofu is an infrastructure as code tool that lets you define both cloud and on-prem resources" [from docs, 2026-12-08](https://opentofu.org/docs/intro/). Its licence is the "Mozilla Public License, version 2.0" [from docs, 2026-12-08](https://github.com/opentofu/opentofu/blob/main/LICENSE), and the project was given "to the Linux Foundation" [from docs, 2026-12-08](https://opentofu.org/faq/). Compatibility is stated narrowly: "OpenTofu will work with existing state files up to those created with Terraform versions 1.5.x", and "OpenTofu works with the current Terraform providers, but it uses a separate registry" (same FAQ). It adds features Terraform does not have, such as "encrypting state and plan files at rest" [from docs, 2026-12-08](https://opentofu.org/docs/language/state/encryption/). Its blog announced v1.13.0 on September 29, 2026 [from docs, 2026-12-08](https://opentofu.org/blog/opentofu-1-13-0/).
- **CloudFormation.** "CloudFormation is a service that helps you model and set up your AWS resources" [from docs, 2026-12-08](https://docs.aws.amazon.com/AWSCloudFormation/latest/UserGuide/Welcome.html); "A CloudFormation template is a YAML or JSON formatted text file"; "you manage related resources as a single unit called a stack"; and "before making changes to your resources, you can generate a change set, which is a summary of your proposed changes" [from docs, 2026-12-08](https://docs.aws.amazon.com/AWSCloudFormation/latest/UserGuide/cfn-whatis-concepts.html).
- **AWS CDK.** "The AWS Cloud Development Kit (AWS CDK) is an open-source set of libraries"; it "supports TypeScript, JavaScript, Python, Java, C#/.Net, and Go"; and "you deploy your CDK applications through AWS CloudFormation" [from docs, 2026-12-08](https://docs.aws.amazon.com/cdk/v2/guide/home.html). Licence: "Apache License Version 2.0" [from docs, 2026-12-08](https://github.com/aws/aws-cdk/blob/main/LICENSE).
- **Pulumi.** Licence: "Apache License Version 2.0" [from docs, 2026-12-08](https://github.com/pulumi/pulumi/blob/master/LICENSE). State: "The default experience is to use the hosted Pulumi Cloud", and backend options include "object storage in AWS S3, Microsoft Azure Blob Storage, Google Cloud Storage" [from docs, 2026-12-08](https://www.pulumi.com/docs/iac/concepts/state-and-backends/).
- **Preview commands.** OpenTofu documents "Usage: `tofu plan [options]`" [from docs, 2026-12-08](https://opentofu.org/docs/cli/commands/plan/); the CDK documents `cdk diff`, "Perform a diff to see infrastructure changes between AWS CDK stacks" [from docs, 2026-12-08](https://docs.aws.amazon.com/cdk/v2/guide/ref-cli-cmd-diff.html); Pulumi documents `pulumi preview`, "Show a preview of updates to a stack's resources" [from docs, 2026-12-08](https://www.pulumi.com/docs/iac/cli/commands/pulumi_preview/).
- **CDK for Terraform.** HashiCorp's CDKTF, which let you write Terraform in general-purpose languages, "is deprecated as of December 10, 2025" [from docs, 2026-12-08](https://developer.hashicorp.com/terraform/cdktf). Do not start new work on it.

**How to think (my estimate).** Choose CloudFormation or the CDK if you are AWS-only and want AWS to hold the state and support the tool. Choose Terraform or OpenTofu if you manage several providers (AWS plus GitHub plus a DNS provider, say) with one workflow; between them, licence terms, features such as state encryption, and your organisation's support needs decide. Choose Pulumi or the CDK if your team strongly prefers loops and classes in a general-purpose language to HCL. The concepts of this course (desired state, recorded state, plan, apply, drift, graph) carry over to all five.

## 17. The bridge: Git as the control plane for infrastructure

Put the pieces together and Git becomes the place where infrastructure changes are proposed, reviewed, approved and recorded:

1. **Propose.** An engineer edits `.tf` files on a branch and opens a pull request. The diff is the proposed change to the desired state.
2. **Check.** CI runs `terraform fmt -check`, `terraform validate`, `terraform test`, linters and scanners (§13), with no credentials or with read-only credentials.
3. **Plan.** CI assumes a plan-only role through OIDC (§12.2) and posts `terraform plan` output to the pull request. Reviewers read the headlines (§2.3), looking for `must be replaced` and `will be destroyed`.
4. **Approve and merge.** Branch protection requires review; paths such as `environments/prod/` require an extra approver.
5. **Apply.** On merge to `main`, CI assumes an apply role that only `main` can assume (the `sub` condition in §12.3), plans again, and applies.
6. **Record.** The merge commit, the plan output and the state's serial number tie together what was intended, what was approved and what happened. Reverting the commit and running the pipeline again is the undo, within the limits of §15.

Nobody applies from a laptop in this model; laptops run `plan` against sandbox accounts. Drift detection runs on a schedule with `plan -detailed-exitcode` (exit code 2 means drift, §2.5).

[AWS, Terraform and Git for an enterprise](00_aws_terraform_git_enterprise.md) builds this end to end: multiple accounts and an organisation, a state account, plan and apply roles, the pipeline itself, and platform modules that application teams consume, then Bedrock and applications on top. [Git for teams and enterprises](00_git_for_teams_and_enterprises.md) covers branch protection and review rules; [AWS from zero](00_aws_from_zero.md) covers the accounts, IAM and services these configurations create.

**Check yourself 17.** Which step of the control plane would have stopped each of these: (a) an engineer applies an unreviewed change from a laptop; (b) a pull request from a fork tries to assume the apply role; (c) the console change someone made last week?

<details><summary>Solution</summary>

(a) Step 5 and the roles: only CI on `main` can assume the apply role, so laptop credentials cannot apply. (b) The trust policy's `sub` condition (step 5): a pull request workflow does not present the `repo:OWNER/NAME:ref:refs/heads/main` subject that the condition requires. (c) The scheduled drift plan (`-detailed-exitcode` returns 2), which then becomes a pull request either accepting or reverting the change.
</details>

## The researcher's loop for this course

### 🔬 Do: does the teaching model predict real Terraform?

**Question.** §2.8 claims that the Python teaching model predicts the headlines and summary line of every real plan in this course. Is that claim robust, and where does it break?

**Hypothesis.** For plans whose actions depend only on (a) which addresses exist in configuration and state, (b) which arguments changed, and (c) which of those force replacement, the model's headlines and summary match the real CLI exactly, in every repeat, even though random values differ between repeats.

**Prediction.** Before running anything, write in your log: the agreement you expect on the seven recorded comparisons (as a fraction), and one scenario of your own where you expect the model to be **wrong**, with the reason.

**Design.**
- *Variable:* the scenario (seven fixed comparisons, plus one of your own).
- *Metric:* agreement rate, the number of plans whose sorted headlines and `Plan:` line are identical between model and CLI, divided by the number of plans compared.
- *Variance source:* `random_pet` and `random_id` choose new random values every run, and providers may order their own work differently; repeat the recording three times (three independent runs, like three seeds) and report the range across repeats of the agreement rate, and the spread of pet names as a sign that the runs really differed.
- *Control:* the author's recorded transcripts in `runs/terraform_from_zero_20261208/cli/`, which you compare against but do not copy.
- *Baseline:* a trivial predictor that says "every changed resource is updated in place, and `moved` blocks do not exist". Score it on the same seven plans.

**Commands** (needs Terraform and network access the first time):

```bash
for r in 1 2 3; do
  for s in first_run count_vs_for_each lifecycle refactor; do
    OMP_NUM_THREADS=4 .venv/bin/python code/cloud/terraform/tf_record.py --scenario $s --out work/day0/terraform/experiment/r$r
  done
  OMP_NUM_THREADS=4 .venv/bin/python code/cloud/terraform/tf_steps.py --compare work/day0/terraform/experiment/r$r | tee work/day0/terraform/experiment/compare_r$r.txt
done
grep -h 'random_pet.name: Creation complete' work/day0/terraform/experiment/r*/first_run/05_apply.txt
```

**Author's reference output [run here].** Three repeats on 2026-12-08, Terraform v1.17.3 (summary (local/historical artifact omitted)):

```text
== repeat 1
7/7 plans match
random_pet.name: Creation complete after 0s [id=harmless-mullet]
== repeat 2
7/7 plans match
random_pet.name: Creation complete after 0s [id=delicate-dragon]
== repeat 3
7/7 plans match
random_pet.name: Creation complete after 0s [id=wanted-killdeer]
```

Agreement 7/7 in each of three repeats (range 7/7 to 7/7), with three different pet names. The baseline, run as the model with an empty schema (nothing forces replacement) and `moved` blocks ignored, scored 3/7: it got the first plan, the drift plan and the destroy plan right and missed the two replacements, the `count` shift and the move (baseline transcript (local/historical artifact omitted)).

**Run the baseline offline.** From the repository root, run this Python block with `.venv/bin/python` and `OMP_NUM_THREADS=4`. It compares all seven saved plans. It temporarily replaces the model's `plan` function with a wrapper that supplies an empty schema and no moves, then restores it. No Terraform command runs. To score your repeats, change `evidence` to each recorded repeat directory.

```python
import sys
sys.path.insert(0, "code/cloud/terraform")
import tf_steps as tf

evidence = "runs/terraform_from_zero_20261208/cli"
original_plan = tf.plan

def baseline_plan(config, state, schema=None, moved=()):
    return original_plan(config, state, schema={}, moved=())

try:
    tf.plan = baseline_plan
    rows = tf.compare_with_real(evidence)
finally:
    tf.plan = original_plan

for rel, item, model, real, matches in rows:
    print(f"{'MATCH' if matches else 'DIFFER'}  {item}: {rel}")
print(f"{sum(row[4] for row in rows)}/{len(rows)} plans match")
```

**Your own scenario.** Add one case to the model and one matching configuration in your folder: for example, change `terraform_data.tolerant`'s `input` *without* `ignore_changes` (the model has no schema for `terraform_data`, so it predicts an update in place; §7.4's lock transcript shows the real CLI agrees), or add a data source, or put a provisioner in a resource. Record it with the real CLI (copy one of the examples into `work/day0/terraform/my_case/` and run `terraform init`, `apply`, edit, `plan`), and compare by hand.

**Results table** (copy into your log):

| Repeat | Agreement on 7 recorded plans | Baseline agreement | Your scenario: model | Your scenario: real | Pet name |
|---|---|---|---|---|---|
| 1 | | | | | |
| 2 | | | | | |
| 3 | | | | | |

**Analysis questions.** Did any repeat differ from another? If the pet names differ but the headlines do not, what does that tell you about which parts of a plan are deterministic? In your own scenario, which piece of the model (schema, `resolve`, ordering, data sources) was missing or wrong?

**What would change your mind.** A single DIFFER line in any repeat of the seven recorded comparisons would refute the hypothesis as stated, and would mean either the model or the comparison is wrong; find which before trusting the model again. A DIFFER in your own scenario does not refute it if your scenario falls outside conditions (a)–(c); it marks the model's boundary, which is the useful result.

**What this does not show.** Agreement on seven local-provider plans does not show that the model predicts AWS plans: real providers have schemas with hundreds of arguments, computed defaults and API-side validation that the model lacks.

### 🛠 Build: your own tested module

Build a small module of your own, using only the `local`, `random` or built-in `terraform_data` resources, that makes a promise and tests it. Ideas: a module that writes a per-environment configuration file and rejects unknown environments; a module that generates a random suffix and a name that always fits a 63-character limit; a module that writes one file per key of a map with `for_each`. It must have `variables.tf`, `main.tf`, `outputs.tf`, and at least two `run` blocks in `tests/*.tftest.hcl`, one of which uses `expect_failures`.

Save it in `work/day0/terraform/my_module/`. Write your own module: do not copy `examples/08_tests`, whose files the check below rejects.

**Done when** this prints `DONE` from the repository root:

```bash
test -f work/day0/terraform/my_module/main.tf && test -f work/day0/terraform/my_module/variables.tf && test -f work/day0/terraform/my_module/outputs.tf && ls work/day0/terraform/my_module/tests/*.tftest.hcl >/dev/null && grep -q 'expect_failures' work/day0/terraform/my_module/tests/*.tftest.hcl && ! cmp -s work/day0/terraform/my_module/main.tf code/cloud/terraform/examples/08_tests/main.tf && (cd work/day0/terraform/my_module && terraform fmt -check && terraform init -input=false >/dev/null && terraform test) && echo DONE
```

The check fails on a fresh clone (no `work/day0/terraform/my_module/`), fails on a byte copy of the author's example, and passes only if formatting, initialisation and every test pass. Add a line to `work/day0/terraform/README.md` naming the module and its promise.

### 🗣 Speak: explain it out loud

**2-minute explanation.** Record yourself explaining, without notes, how Terraform decides what to do. Use this skeleton:

- *Claim:* Terraform compares desired state (configuration) with recorded state, after refreshing the recorded state from the real world, and proposes the smallest set of create, update, replace and destroy actions, ordered by a dependency graph.
- *Why:* each part of that sentence prevents a specific failure: state lets it tell its objects from others'; refresh catches drift; the graph prevents creating a subnet before its VPC; replacement exists because some arguments cannot change in place.
- *Evidence:* the Python model's plans matched the real CLI's on seven scenarios, 7/7 in each of three repeats; removing the first name planned three destructions with `count` and one with `for_each`, for four across the combined configuration.
- *Caveat:* the evidence is local providers only; real AWS providers add schemas, defaults and API checks the model lacks; and `sensitive` does not keep values out of state.

**Whiteboard task.** From memory, draw the three pictures (configuration, state, real world) with arrows for `plan`, `apply` and `refresh`. Then draw the dependency graph of §12.3's network and write its creation and destruction order.

**Abstract (at most 150 words, paper voice).** Draft yours, then compare with this model abstract: "We built a Python model of about 550 lines of Terraform's planning decisions (existence, changed arguments, forced replacement, dependency order, `moved` blocks and lifecycle rules) and compared its plan headlines with those of Terraform v1.17.3 on seven scenarios using only local providers. The model matched all seven plans in each of three independent repeats, although random values differed between repeats. Removing the first of three list elements planned three destructions with `count` and one with `for_each`, for four in total. The comparison covers decisions, not attribute values: the model has no provider schemas and was not tested against cloud providers."

**Senior-researcher follow-up questions.**
1. *"Why should I trust a model that you wrote to match the tool you are modelling?"* — *Because the comparison is mechanical and could fail: `--compare` extracts headlines from real transcripts, and a negative case (a scenario outside the model's conditions) shows it does report differences. The trust is limited to the seven scenarios and the stated conditions.*
2. *"What breaks first when you point this at AWS?"* — *Schemas: which AWS arguments force replacement is provider knowledge the model does not have, and some replacements depend on values only the API knows. Data sources read during planning, and provider-side validation, are also absent.*
3. *"How would you test whether `for_each` really avoids the shift for maps, not just sets?"* — *Change the example to `for_each = { alpha = "a", beta = "b", gamma = "c" }`, remove `alpha`, and confirm the plan has one destruction; then change a value without changing its key and confirm an in-place change or replacement only for that key.*

### 📓 Act: the researcher's log

Add an entry to `work/day0/terraform/log.md` in the format of [`code/research/research_log_template.md`](../code/research/research_log_template.md):

```text
Date:
Question: Does the teaching model predict real Terraform plans, and where does it break?
Prediction (from the Think block): ____ destructions in the count/for_each plan
Prediction (from the Do block): agreement ____/7; model wrong on: ____
Result: destructions ____; agreement per repeat ____ ____ ____; my scenario: ____
Surprise:
Next:
```

**Score your prediction.** For the 🧠 Think question the real plan proposed four destructions across `count` and `for_each` (§9.2); that change was not applied. Score yourself *hit* if you wrote 4, *near* if you wrote 3 or 5 with reasoning that mentioned the index shift, *miss* otherwise. For the 🔬 Do prediction, score *hit* if you predicted 7/7 and named a scenario that really did differ, *near* if one of the two was right, *miss* otherwise.

**Open questions** this course leaves, with where they continue:
- How do teams split state and roles across many AWS accounts, and who may apply where? Continue in [AWS, Terraform and Git for an enterprise](00_aws_terraform_git_enterprise.md).
- How should provider upgrades be tested before they reach production? Continue in [Chapter 60](60_testing_ml_code.md) for testing practice in general.
- How do you measure whether a plan review actually catches dangerous changes? Continue in [Chapter 63](63_evaluating_research_claims.md) on evaluating claims.

**Submit for critique.** Paste your log entry, your abstract and your results table into Claude or Codex with [`code/research/critique_prompt.md`](../code/research/critique_prompt.md), which asks for a senior-researcher review against [`code/research/rubric.md`](../code/research/rubric.md) (claim precision, design validity, evidence, communication, next step). Save the critique and your three-line response in `work/day0/terraform/critique.md`.

## ✅ Check yourself

1. What are the three pictures Terraform keeps apart, and which command compares which? *(Configuration, state, real world. `plan` refreshes state from the real world, then compares configuration with state; `plan -refresh-only` only does the first part; `apply` changes the real world and records the result in state.)*
2. Say aloud `module.logs.aws_s3_bucket.this` and `local_file.by_key["alpha"]`. *("The S3 bucket resource named this, inside the module called logs." "Local_file by_key, instance alpha.")*
3. Why does `random_pet.name` appear after `local_file.greeting` in the plan but before it in the apply? *(The plan lists addresses alphabetically; the apply follows the dependency graph, and the file refers to the pet.)*
4. What does `~> 6.0` allow, and what does `~> 6.0.0` allow? *(At least 6.0 and below 7.0; at least 6.0.0 and below 6.1.0.)*
5. Which files must never be committed, and which file must be? *(`terraform.tfstate` and its backups, `.terraform/`, and tfvars files with secrets must not; `.terraform.lock.hcl` must.)*
6. What does the S3 backend's documentation say today about DynamoDB locking? *(It is deprecated and will be removed in a future minor version; use `use_lockfile = true`.)*
7. A variable is set in `terraform.tfvars`, in `x.auto.tfvars` and with `TF_VAR_`. Which wins? *(`x.auto.tfvars`.)*
8. Why can a `count` change destroy objects you did not mean to touch? *(Instances are identified by position; removing an element shifts every later element to a new index, changing their arguments.)*
9. What is the difference between `sensitive = true` and `ephemeral`? *(Sensitive hides a value in CLI output but stores it in state and plan files; ephemeral values are never written to state or plan files.)*
10. Name the block that renames an address without destroying the object, and the block that stops managing an object without destroying it. *(`moved`; `removed` with `lifecycle { destroy = false }`.)*
11. Why is a workspace a poor way to separate dev from prod? *(All workspaces in a directory share one backend and the same credentials; the documentation says they are not appropriate for deployments requiring separate credentials.)*
12. What does `-detailed-exitcode` exit with when a plan has changes, and why does a drift job care? *(2; a scheduled plan that exits 2 has found drift or unapplied changes.)*

## Sources

Every page below was opened on 2026-12-08. The sentence on each page that supports each claim is recorded in `sources_checked.md` (local/historical artifact omitted).

### Primary sources (official documentation, licences, release records)

HashiCorp Terraform documentation (publisher: HashiCorp, an IBM company; developer.hashicorp.com, "v1.17.x (latest)" pages):

1. *What is Terraform?* — https://developer.hashicorp.com/terraform/intro — §1, §2.7, Think.
2. *terraform init* — https://developer.hashicorp.com/terraform/cli/commands/init — §5.
3. *terraform fmt* — https://developer.hashicorp.com/terraform/cli/commands/fmt — §5.
4. *terraform validate* — https://developer.hashicorp.com/terraform/cli/commands/validate — §0.1, §5, §13.1.
5. *terraform plan* — https://developer.hashicorp.com/terraform/cli/commands/plan — §2.3, §2.5, §12.4, §15.
6. *terraform apply* — https://developer.hashicorp.com/terraform/cli/commands/apply — §2.4, §5.
7. *terraform destroy* — https://developer.hashicorp.com/terraform/cli/commands/destroy — §2.7, §5.
8. *terraform refresh* — https://developer.hashicorp.com/terraform/cli/commands/refresh — §2.6.
9. *terraform show* (JSON output) — https://developer.hashicorp.com/terraform/cli/commands/show — §2.5, §13.4. *JSON output format* — https://developer.hashicorp.com/terraform/internals/json-format — §13.4 (added in review; its supporting text is recorded in `cloud-fix-a/NOTES.md` (local/historical artifact omitted)).
10. *Resources overview* — https://developer.hashicorp.com/terraform/language/resources — §2.3.
11. *Resource graph* — https://developer.hashicorp.com/terraform/internals/graph — §2.7.
12. *Configuration syntax* — https://developer.hashicorp.com/terraform/language/syntax/configuration — §3.1.
13. *Types and values* — https://developer.hashicorp.com/terraform/language/expressions/types — §3.2.
14. *References to values* — https://developer.hashicorp.com/terraform/language/expressions/references — §3.3, §3.4.
15. *depends_on* — https://developer.hashicorp.com/terraform/language/meta-arguments/depends_on — §3.4, §9.3.
16. *Input variables* (use page and block reference) — https://developer.hashicorp.com/terraform/language/values/variables and https://developer.hashicorp.com/terraform/language/block/variable — §3.3, §8.
17. *output block* — https://developer.hashicorp.com/terraform/language/block/output — §8.5.
18. *Local values* — https://developer.hashicorp.com/terraform/language/values/locals — §3.3.
19. *Data sources* — https://developer.hashicorp.com/terraform/language/data-sources — §3.3.
20. *count*, *for_each*, *lifecycle* — https://developer.hashicorp.com/terraform/language/meta-arguments/count, …/for_each, …/lifecycle — §9.1, §9.2, §9.4.
21. *Conditional expressions*, *for expressions*, *dynamic blocks* — https://developer.hashicorp.com/terraform/language/expressions/conditionals, …/for, …/dynamic-blocks — §9.5.
22. *Functions* — https://developer.hashicorp.com/terraform/language/functions — §9.5.
23. *Module development*, *Standard module structure*, *Use modules* — https://developer.hashicorp.com/terraform/language/modules/develop, …/develop/structure, https://developer.hashicorp.com/terraform/language/modules/configuration — §3.3, §7.6, §10.
24. *moved*, *import*, *removed* blocks; *Generating configuration* — https://developer.hashicorp.com/terraform/language/block/moved, …/block/import, …/block/removed, https://developer.hashicorp.com/terraform/language/import/generating-configuration — §7.6.
25. *terraform import* — https://developer.hashicorp.com/terraform/cli/commands/import — §7.6.
26. *Version constraints* — https://developer.hashicorp.com/terraform/language/expressions/version-constraints — §4.2.
27. *Provider requirements* — https://developer.hashicorp.com/terraform/language/providers/requirements — §3.3, §4.1.
28. *Dependency lock file* — https://developer.hashicorp.com/terraform/language/files/dependency-lock — §4.3.
29. *State* and *Sensitive data in state* — https://developer.hashicorp.com/terraform/language/state, https://developer.hashicorp.com/terraform/language/state/sensitive-data — §2.1, §7.1, §7.2.
30. *Backend block configuration* — https://developer.hashicorp.com/terraform/language/backend — §7.3.
31. *S3 backend* — https://developer.hashicorp.com/terraform/language/backend/s3 — §7.3.
32. *State locking* — https://developer.hashicorp.com/terraform/language/state/locking — §7.4.
33. *terraform state* and *state rm* — https://developer.hashicorp.com/terraform/cli/commands/state, …/state/rm — §7.5.
34. *Workspaces* (language and CLI) — https://developer.hashicorp.com/terraform/language/state/workspaces, https://developer.hashicorp.com/terraform/cli/workspaces — §11.
35. *Style guide* — https://developer.hashicorp.com/terraform/language/style — §3.3, §7.2.
36. *Tests*, *terraform test*, *Mocks* — https://developer.hashicorp.com/terraform/language/tests, https://developer.hashicorp.com/terraform/cli/commands/test, https://developer.hashicorp.com/terraform/language/tests/mocking — §13.2.
37. *Manage sensitive data*, *Ephemeral values in resources*, *Write-only arguments* — https://developer.hashicorp.com/terraform/language/manage-sensitive-data, https://developer.hashicorp.com/terraform/language/resources/ephemeral, https://developer.hashicorp.com/terraform/language/manage-sensitive-data/write-only — §8.4, §14.
38. *Policy enforcement* (HCP Terraform) and *Sentinel for Terraform* — https://developer.hashicorp.com/terraform/cloud-docs/policy-enforcement, https://developer.hashicorp.com/sentinel/docs/terraform — §13.4.
39. *Running Terraform in automation*, *Environment variables*, *Automate Terraform with GitHub Actions* — https://developer.hashicorp.com/terraform/tutorials/automation/automate-terraform, https://developer.hashicorp.com/terraform/cli/config/environment-variables, https://developer.hashicorp.com/terraform/tutorials/automation/github-actions — §13.5.
40. *CDK for Terraform* (deprecation notice) — https://developer.hashicorp.com/terraform/cdktf — §16.

Release records, registry and licences:

41. Terraform releases index — https://releases.hashicorp.com/terraform/ — §6 (1.17.3 newest on 2026-12-08); GitHub releases — https://github.com/hashicorp/terraform/releases.
42. Terraform changelogs v1.10 and v1.11 — https://github.com/hashicorp/terraform/blob/v1.10/CHANGELOG.md, https://github.com/hashicorp/terraform/blob/v1.11/CHANGELOG.md — §7.3.
43. Terraform Registry provider API — https://registry.terraform.io/v1/providers/hashicorp/aws (and /local, /random, /null) — §4.1.
44. Terraform LICENSE (BUSL 1.1) — https://github.com/hashicorp/terraform/blob/main/LICENSE; HashiCorp, *HashiCorp adopts Business Source License* (2023-08-10) — https://www.hashicorp.com/blog/hashicorp-adopts-business-source-license; HashiCorp press page — https://www.hashicorp.com/en/press — §16.

Terraform AWS provider documentation (HashiCorp; source files of the registry pages, which did not render for automated reading):

45. Provider index (authentication order, `default_tags`, `assume_role`) — https://github.com/hashicorp/terraform-provider-aws/blob/main/website/docs/index.html.markdown — §12.1, §12.2.
46. Resources `aws_s3_bucket`, `aws_s3_bucket_versioning`, `aws_s3_bucket_server_side_encryption_configuration`, `aws_s3_bucket_public_access_block`, `aws_iam_role`, `aws_vpc`, `aws_subnet`; data source `aws_iam_policy_document`; version 6 upgrade guide — under https://github.com/hashicorp/terraform-provider-aws/tree/main/website/docs (`r/`, `d/`, `guides/`) — §2.3, §2.5, §4.1, §10.3, §12.3.

AWS documentation (Amazon Web Services):

47. *Blocking public access to your Amazon S3 storage* — https://docs.aws.amazon.com/AmazonS3/latest/userguide/access-control-block-public-access.html — §10.3.
48. *Default encryption FAQ* — https://docs.aws.amazon.com/AmazonS3/latest/userguide/default-encryption-faq.html — §10.3.
49. *General purpose bucket naming rules* — https://docs.aws.amazon.com/AmazonS3/latest/userguide/bucketnamingrules.html — §10.3.
50. *Security best practices in IAM* — https://docs.aws.amazon.com/IAM/latest/UserGuide/best-practices.html — §12.2, §12.3.
51. *Gateway endpoints* — https://docs.aws.amazon.com/vpc/latest/privatelink/gateway-endpoints.html — §12.3.
52. *What is AWS Secrets Manager?* — https://docs.aws.amazon.com/secretsmanager/latest/userguide/intro.html; *Parameter Store* — https://docs.aws.amazon.com/systems-manager/latest/userguide/parameter-store-working-with.html — §14.3.
53. Pricing pages: IAM FAQ https://aws.amazon.com/iam/faqs/, VPC https://aws.amazon.com/vpc/pricing/, S3 https://aws.amazon.com/s3/pricing/, Secrets Manager https://aws.amazon.com/secrets-manager/pricing/ — §7.3, §10.3, §12.3, §14.3 (charge bases only; no prices are quoted).
54. *What is AWS CloudFormation?* and *CloudFormation concepts* — https://docs.aws.amazon.com/AWSCloudFormation/latest/UserGuide/Welcome.html, https://docs.aws.amazon.com/AWSCloudFormation/latest/UserGuide/cfn-whatis-concepts.html — §16.
55. *What is the AWS CDK?* — https://docs.aws.amazon.com/cdk/v2/guide/home.html; CDK LICENSE — https://github.com/aws/aws-cdk/blob/main/LICENSE — §16.

Other official documentation:

56. GitHub Docs, *Configuring OpenID Connect in Amazon Web Services* — https://docs.github.com/en/actions/security-for-github-actions/security-hardening-your-deployments/configuring-openid-connect-in-amazon-web-services — §12.2, §12.3.
57. OpenTofu: *Introduction*, *FAQ*, *State and plan encryption*, LICENSE, *OpenTofu 1.13.0* — https://opentofu.org/docs/intro/, https://opentofu.org/faq/, https://opentofu.org/docs/language/state/encryption/, https://github.com/opentofu/opentofu/blob/main/LICENSE, https://opentofu.org/blog/opentofu-1-13-0/ — §16.
58. Pulumi: LICENSE — https://github.com/pulumi/pulumi/blob/master/LICENSE; *State and backends* — https://www.pulumi.com/docs/iac/concepts/state-and-backends/ — §16.
59. Open Policy Agent, *Terraform* — https://www.openpolicyagent.org/docs/terraform — §13.4.
60. TFLint README — https://github.com/terraform-linters/tflint; Checkov — https://www.checkov.io/; Trivy — https://trivy.dev/; tfsec README — https://github.com/aquasecurity/tfsec — §13.3.

Added by the independent review of 2026-12-08 (each page opened that day):

61. *terraform output* — https://developer.hashicorp.com/terraform/cli/commands/output — §8.5 (sensitive values shown by name, `-json`, `-raw`).
62. *Providers within modules* — https://developer.hashicorp.com/terraform/language/modules/develop/providers — §10.4.
63. *Controlling ownership of objects and disabling ACLs for your bucket* — https://docs.aws.amazon.com/AmazonS3/latest/userguide/about-object-ownership.html — §10.3.
64. *Subnet CIDR blocks* (Amazon VPC User Guide) — https://docs.aws.amazon.com/vpc/latest/userguide/subnet-sizing.html — §12.3 (five reserved addresses per subnet).
65. AWS provider resources `aws_secretsmanager_secret` and `aws_secretsmanager_secret_version` — under https://github.com/hashicorp/terraform-provider-aws/tree/main/website/docs/r — §14.3.
66. OpenTofu *Command: plan* — https://opentofu.org/docs/cli/commands/plan/; AWS CDK *cdk diff* — https://docs.aws.amazon.com/cdk/v2/guide/ref-cli-cmd-diff.html; Pulumi *pulumi preview* — https://www.pulumi.com/docs/iac/cli/commands/pulumi_preview/ — §16.

### Secondary sources to expand with

These add depth and judgment beyond reference documentation. They are not cited for facts in this lesson.

- HashiCorp, *Learn Terraform recommended practices* — https://developer.hashicorp.com/terraform/cloud-docs/recommended-practices — HashiCorp's guide "for enterprise users looking to advance their Terraform usage": workspace design, team workflows, maturity stages.
- AWS Prescriptive Guidance, *Best practices for using the Terraform AWS Provider* — https://docs.aws.amazon.com/prescriptive-guidance/latest/terraform-aws-provider-best-practices/introduction.html — AWS's own guidance for Terraform on AWS (security, backends, code structure), written for Terraform 1.11+ and provider 6.x.
- AWS Well-Architected Framework — https://docs.aws.amazon.com/wellarchitected/latest/framework/welcome.html — how to design "secure, reliable, efficient, cost-effective, and sustainable workloads"; the review questions make good policy-as-code material.
- Kief Morris, *Infrastructure as Code* (O'Reilly; first edition 2016, later editions exist; edition details **(unverified)**: the publisher's page refused automated access) — the patterns and principles behind declarative infrastructure, independent of any tool.
- Yevgeniy Brikman, *Terraform: Up & Running* (O'Reilly; edition and year **(unverified)** for the same reason) — a practitioner's book on Terraform: state, modules, testing and team workflows.
- Scott Chacon and Ben Straub, *Pro Git*, 2nd edition (Apress, 2014) — https://git-scm.com/book/en/v2 — the Git foundation for §17.

### Unverified claims

- The exact error text when applying a saved plan after a change that did not touch state, and the prompts of `terraform init -migrate-state` (§5, §7.3): not run.
- That S3 native locking relies on S3 refusing to create a lock object that already exists (§7.4): the mechanism is not described on the backend page.
- That the VPC itself, subnets and route tables carry no charge (§12.3): the pricing page lists no charge for them but does not say so.
- That `aws_vpc.cidr_block` forces a new resource (Check yourself 12): the provider's page carries no such marker; not planned.
- Pulumi's language list and cloud coverage (§16): not checked against its documentation.
- That `examples/13_s3_backend`, `examples/14_secrets` and `environments/dev` pass `terraform validate` (§7.3, §11, §14.3): the saved transcripts show a provider-download error; the author's online test run is reported in the evidence notes but its output was not saved.
- That the local backend's lock is an operating-system lock on the state file (§7.4): inferred from the error text, not from documentation.
- The cause of the provider-download errors in the saved validate transcripts (§14.3): a shared provider cache is my reading, not a tested explanation.
- The download size of the two providers in §6 is my estimate.
- The edition years of the Morris and Brikman books.

Next: [AWS, Terraform and Git for an enterprise →](00_aws_terraform_git_enterprise.md)
