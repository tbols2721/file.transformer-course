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
# # Notebook 0p-bedrock: Amazon Bedrock from zero, with every call answered on your own machine
#
# Companion to [Day 0 course: Amazon Bedrock from zero](../tutorial/00_bedrock_from_zero.md).
# The functions come from the lesson's own modules in `code/cloud/bedrock/`. Nothing is copied.
# This notebook only feeds them values that you can change.
#
# **This notebook never contacts AWS.** It has no account, no real key and no network use:
# - the second cell installs a **socket guard** that counts and refuses every attempt to open a network connection;
# - the third cell installs **dummy credentials** and empty configuration files *before* `boto3` is imported;
# - every model call is answered by a `botocore` **`Stubber`**: a scripted reply that you can read in the cell;
# - the client itself refuses any call that no stub answers;
# - the last cell prints the guard's count and deletes the scratch folder.
#
# A stub proves that the *program* is right. It says nothing about what a real model would answer, how long it would
# take, or what it would cost today. The lesson's section 12.5 lists what changes against a real account.
#
# **What you can tinker with**
# - the **logits**, **temperature** and **topP** of a three-token example, drawn as bars
# - the token sizes of a **conversation** and how the input grows turn by turn
# - a **Converse request** and a scripted **response**, read field by field
# - a **tool request** checked against its JSON Schema
# - the **retry rule**, the number of clients and the bucket of the throttling simulation
# - the numbers of the **cost worksheet** at the lesson's dated example prices
# - the **question** asked of the toy retrieval index, with a bar of cosine scores
# - an IAM **policy** and a **request**, with every statement's test printed
#
# **Run time:** a few seconds. Most of it is importing `boto3`.

# %% [markdown]
# ## 0. Setup: imports and a scratch folder
#
# The cell puts the lesson's folder on Python's search path and creates one temporary folder, `SCRATCH`.
# Every file this notebook writes goes there.
#
# **Say it aloud:** "`sys.path.insert(0, folder)` tells Python to look in that folder first when I write `import`."
#
# **Predict first:** will `SCRATCH` be inside the repository?

# %%
import json
import os
import random
import shutil
import socket
import sys
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.dont_write_bytecode = True          # do not leave __pycache__ folders in the repository
sys.path.insert(0, ".")
from nbhelpers import CODE              # the repository's code/ folder

# %matplotlib inline

ROOT = CODE.parent
BEDROCK_DIR = CODE / "cloud" / "bedrock"
sys.path.insert(0, str(BEDROCK_DIR))
SCRATCH = Path(tempfile.mkdtemp(prefix="nb00p_bedrock_"))

COLOURS = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00", "#999999"]
print("scratch folder :", SCRATCH)
print("inside the repo:", ROOT in SCRATCH.parents)
print("lesson modules :", sorted(p.name for p in BEDROCK_DIR.glob("*.py") if not p.name.startswith("test_")))

# %% [markdown]
# **What to notice.** The printed check tells you whether the temporary folder is inside the repository.
# Its location follows Python's temporary-directory setting, often controlled by `TMPDIR`. Files stay in that
# disposable folder, and the last cell removes it.

# %% [markdown]
# ## 1. The socket guard: count and refuse every network connection
#
# A program reaches another computer by opening a **socket** and calling `connect`. Before it can connect to a name
# such as `bedrock-runtime.us-east-1.amazonaws.com`, it asks for the name's address with `getaddrinfo`. We replace
# those functions with one that writes down the attempt and raises an error. Then no code in this notebook can reach
# the network, and we can count how often anything tried.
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
# **What to notice.** The self-test was refused before any packet left the machine, and the guard counted it. From
# here on, any line in `ATTEMPTS` would mean that some code tried to use the network. The last cell prints the list.

# %% [markdown]
# ## 2. Dummy credentials before `boto3`, and a client that cannot send
#
# `boto3` is the AWS library for Python. When it starts, it looks for credentials in the environment, then in files
# under `~/.aws`, then (on an AWS machine) at a metadata address. The lesson's `install_dummy_aws_env()` closes each
# door: dummy keys in the environment, empty files for configuration and credentials, metadata off, no profile.
# While it runs, Python's temporary directory is pointed at `SCRATCH`, so the two empty files live in our scratch folder.
#
# `offline_client(service)` then builds a client whose API description comes only from the copy inside `botocore`,
# and which raises `NetworkAttempt` if a call is not answered by a stub.
#
# **Say it aloud:** "Dummy keys first, then import boto3, then a client that refuses to send."
#
# **Predict first:** what access key will `boto3` report? What happens when I call `converse` with no stub?

# %%
assert "boto3" not in sys.modules, "the dummy environment must be installed before boto3 is imported"
import offline

_saved_tempdir = tempfile.tempdir
tempfile.tempdir = str(SCRATCH)
try:
    env = offline.install_dummy_aws_env()
finally:
    tempfile.tempdir = _saved_tempdir

import boto3
from botocore.stub import Stubber

runtime = offline.offline_client("bedrock-runtime")
creds = boto3.Session().get_credentials()
print("access key        :", creds.access_key, "via", creds.method)
print("config file       :", Path(env["AWS_CONFIG_FILE"]).relative_to(SCRATCH.parent))
print("endpoint (unused) :", runtime.meta.endpoint_url)
assert creds.access_key == "testing"

import converse as cv

MODEL_ID = "us.anthropic.claude-haiku-4-5-20251001-v1:0"
try:
    runtime.converse(**cv.build_request(MODEL_ID, [cv.user("hello")], max_tokens=20))
    print("the call was SENT: the offline client is broken")
except offline.NetworkAttempt as err:
    print("call with no stub :", err)
print("network attempts  :", ATTEMPTS)

# %% [markdown]
# **What to notice.** The call was refused by the client itself, before the SDK opened a connection, so the socket
# guard's list is still empty. Two independent layers stand between this notebook and AWS.

# %% [markdown]
# ## 3. Temperature and topP on three tokens
#
# The model's last layer gives one score (a **logit**) per token. Softmax turns scores into probabilities.
# **Temperature** divides the scores first: below 1 sharpens the distribution, above 1 flattens it.
# **topP** then keeps the most likely tokens until their probability mass reaches *p* and renormalises.
#
# The default logits are `ln 0.7`, `ln 0.2`, `ln 0.1`, so at temperature 1 the probabilities are 0.7, 0.2, 0.1.
# Write Z = sum(exp(z)). Then exp(z_i/T) = (Z p_i)^(1/T). The common factor Z^(1/T)
# cancels between numerator and denominator of softmax, leaving p_i^(1/T) / sum(p_j^(1/T)).
# A low topP leaves one token only if that token alone clears the cutoff. With the lab's strict `>` rule,
# its probability must exceed topP; a flat distribution can keep several tokens at a low cutoff.
#
# **Say it aloud:** "Divide the logits by T, softmax, sort, keep until the mass before a token exceeds p, renormalise."
#
# **Predict first:** at temperature 0.5, is the probability of the first token above or below 0.9?
#
# **Change these:** `LOGITS`, `TEMPERATURES`, `TOP_P`.

# %%
import sampling

TOKENS = ["horses", "zebras", "unicorns"]
LOGITS = np.log([0.7, 0.2, 0.1])
TEMPERATURES = [0.5, 1.0, 2.0]
TOP_P = 0.8

fig, axes = plt.subplots(1, 2, figsize=(10, 3.2))
width = 0.8 / len(TEMPERATURES)
for i, t in enumerate(TEMPERATURES):
    p = sampling.softmax(LOGITS, t)
    print(f"T={t}: " + "  ".join(f"{name} {x:.3f}" for name, x in zip(TOKENS, p)),
          f"  entropy {sampling.entropy_bits(p):.3f} bits")
    axes[0].bar(np.arange(len(TOKENS)) + i * width, p, width, label=f"T = {t}", color=COLOURS[i])
axes[0].set_xticks(np.arange(len(TOKENS)) + width, TOKENS)
axes[0].set_ylabel("probability")
axes[0].set_title("temperature")
axes[0].legend(frameon=False)

before = sampling.softmax(LOGITS, 1.0)
after = sampling.top_p_filter(before, TOP_P)
print(f"topP={TOP_P}: " + "  ".join(f"{name} {x:.3f}" for name, x in zip(TOKENS, after)))
axes[1].bar(np.arange(len(TOKENS)) - 0.2, before, 0.4, label="before topP", color=COLOURS[6])
axes[1].bar(np.arange(len(TOKENS)) + 0.2, after, 0.4, label=f"after topP = {TOP_P}", color=COLOURS[0])
axes[1].set_xticks(np.arange(len(TOKENS)), TOKENS)
axes[1].set_title("topP at T = 1")
axes[1].legend(frameon=False)
plt.tight_layout()
plt.show()

# %% [markdown]
# **What to notice.** At T = 0.5 the first token rises above 0.9: squaring the probabilities and renormalising gives
# 0.49 / 0.54. With topP = 0.8 the third token is dropped and the other two are rescaled to sum to 1.

# %% [markdown]
# ## 4. A conversation resends its history
#
# The service keeps no conversation. Every request carries the system prompt and all earlier messages.
# With a system prompt of S tokens, questions of U tokens and answers of A tokens, the input of turn n is
# S + n·U + (n − 1)·A.
# Over n turns, the system prompt appears n times. User-message counts sum to 1 + ... + n = n(n+1)/2;
# earlier-answer counts sum to 0 + ... + (n-1) = n(n-1)/2. Multiply these by S, U and A respectively.
#
# **Predict first:** with S = 400, U = 60, A = 150, how many input tokens does turn 5 send?
#
# **Change these:** `S`, `U`, `A`, `TURNS`.

# %%
S, U, A, TURNS = 400, 60, 150, 30
rows = sampling.history_growth(TURNS, S, U, A)
for row in rows[:5]:
    print(row)
print("by hand, turn 5:", S + 5 * U + 4 * A)

fig, ax = plt.subplots(figsize=(6, 3))
ax.plot([r["turn"] for r in rows], [r["input_tokens"] for r in rows], color=COLOURS[0], label="input tokens of this turn")
ax.plot([r["turn"] for r in rows], [r["cumulative_input"] for r in rows], color=COLOURS[5], label="cumulative input tokens")
ax.set_xlabel("turn")
ax.set_ylabel("tokens")
ax.legend(frameon=False)
plt.tight_layout()
plt.show()

# %% [markdown]
# **What to notice.** The input of one turn grows as a straight line; the total paid over the conversation grows as a
# curve (quadratically). A history cap or a summary is a cost control, not a nicety.
# The lesson assistant drops tool traffic but does not cap its retained plain-text history.

# %% [markdown]
# ## 5. One Converse call against a stub
#
# `build_request` makes the request dictionary. The `Stubber` holds one scripted reply and the request it expects.
# If the program sends anything else, the stub raises an error. That is the test.
# In `runtime.converse(**request)`, `**` expands dictionary entries into named arguments. Here it means
# `runtime.converse(modelId=request["modelId"], messages=request["messages"],
# system=request["system"], inferenceConfig=request["inferenceConfig"])`.
#
# **Say it aloud:** "The text is at output, message, content, item zero, text. I read stopReason first."
#
# **Predict first:** what is `usage.totalTokens`?
#
# **Change these:** the question, `max_tokens`, the scripted text and its `stopReason` (try `max_tokens`).

# %%
request = cv.build_request(MODEL_ID, [cv.user("What is a token?")], system="Answer in one sentence.", max_tokens=120)
scripted = {"output": {"message": {"role": "assistant", "content": [{"text": "A token is a piece of text."}]}},
            "stopReason": "end_turn", "usage": {"inputTokens": 21, "outputTokens": 9, "totalTokens": 30},
            "metrics": {"latencyMs": 412}}

with Stubber(runtime) as stub:
    stub.add_response("converse", scripted, request)
    response = runtime.converse(**request)
    stub.assert_no_pending_responses()

print("\n".join(cv.describe_request(request)))
print("\n".join(cv.describe_response(response)))
print("network attempts:", ATTEMPTS)

# %% [markdown]
# **What to notice.** The reply is exactly the scripted one. The stub checked the request against the service's
# description (field names and types) and against the expected request. No network attempt was made.

# %% [markdown]
# ## 6. A tool request is validated before anything runs
#
# The model does not run a tool. It returns a `toolUse` block with a name and an input, and your program decides.
# The lesson's `validate(schema, value)` checks the input against the tool's JSON Schema first.
#
# **Predict first:** which of the three inputs below is refused, and with what message?
#
# **Change these:** the three inputs; the schema itself.

# %%
import assistant
import tools

schema = assistant.DELIVERY_SCHEMA
print("required:", schema["required"], "| speed must be one of:", schema["properties"]["speed"]["enum"])
for candidate in ({"order_total": 25, "speed": "express"},
                  {"order_total": 25, "speed": "next-day"},
                  {"order_total": -5, "speed": "standard"},
                  {"speed": "standard"}):
    try:
        tools.validate(schema, candidate)
        print("accepted:", candidate)
    except Exception as err:
        print("refused :", candidate, "->", err)

# %% [markdown]
# **What to notice.** A refused request is not a crash. The loop sends the message back to the model as a
# `toolResult` with `status` `error`, and the model can correct itself (lesson section 4.3).
# An unexpected exception inside the tool instead returns the fixed text `Tool execution failed.`.
# The exception detail is not sent to the model or stored in the turn log.

# %% [markdown]
# ## 7. Forty clients refused together: four retry rules
#
# One token bucket holds `CAPACITY` permits and refills at `RATE` per second. `CLIENTS` requests arrive at time zero.
# A refused client waits by its rule and tries again, up to `MAX_ATTEMPTS` attempts. Time is simulated; nothing sleeps.
#
# **Say it aloud:** "Full jitter waits a random time between zero and the exponential ceiling."
#
# **Predict first:** with six attempts, how many of forty clients give up under plain exponential backoff? And under
# full jitter?
#
# **Change these:** `CLIENTS`, `CAPACITY`, `RATE`, `MAX_ATTEMPTS`, `SEEDS`.

# %%
import retry

CLIENTS, CAPACITY, RATE, BASE, CAP, MAX_ATTEMPTS, SEEDS = 40, 5, 5, 0.5, 8.0, 6, 10
summaries = retry.experiment(clients=CLIENTS, capacity=CAPACITY, rate=RATE, base=BASE, cap=CAP,
                             max_attempts=MAX_ATTEMPTS, seeds=SEEDS)
print(retry.table(summaries, CLIENTS))

fig, axes = plt.subplots(1, 2, figsize=(10, 3.2))
names = [s["strategy"] for s in summaries]
for ax, key, title in ((axes[0], "gave_up", "clients that gave up"), (axes[1], "calls", "calls made")):
    means = [s[key]["mean"] for s in summaries]
    lower = [s[key]["mean"] - s[key]["min"] for s in summaries]
    upper = [s[key]["max"] - s[key]["mean"] for s in summaries]
    ax.bar(names, means, yerr=[lower, upper], capsize=4, color=COLOURS[:len(names)])
    ax.set_title(f"{title} (mean; bars: min to max over {SEEDS} seeds)")
plt.tight_layout()
plt.show()

print("worst total wait, base 1 s, cap 20 s, six retries:", retry.worst_total_wait(1.0, 20.0, 6), "s")
print("expected with full jitter                        :", retry.expected_total_wait(1.0, 20.0, 6), "s")

# %% [markdown]
# **What to notice.** Three rules have no randomness, so their range has zero width. Full jitter spreads the returns,
# serves almost everyone and makes the fewest calls. Set `MAX_ATTEMPTS = 4`: the advantage almost disappears, because
# jitter spreads demand and does not create capacity.
# These observations describe the default forty-client run. With eight clients, no-wait still loses three;
# the other rules serve all eight. Jitter then makes more calls on average than fixed or exponential waits.

# %% [markdown]
# ## 8. The cost of one call and of one month
#
# Cost = tokens × price per token, summed over the kinds of token. The prices in the lesson's file are **dated
# examples**, read on the date printed below. They will change. The file records where they were read.
#
# **Predict first:** 6,000 input tokens and 250 output tokens at 1.10 and 5.50 dollars per million. What does one
# call cost? (6,000 × 1.10 + 250 × 5.50, in millionths of a dollar.)
#
# **Change these:** `INPUT_TOKENS`, `OUTPUT_TOKENS`, `CALLS_PER_DAY`.

# %%
import cost

prices = cost.load_prices()
INPUT_TOKENS, OUTPUT_TOKENS, CALLS_PER_DAY = 6000, 250, 2000
print(prices.label, "| read on", prices.looked_up_on)
print("USD per 1M tokens: input", prices.input, "| output", prices.output,
      "| cache read", prices.cache_read, "| cache write", prices.cache_write)
one = cost.call_cost(prices, INPUT_TOKENS, OUTPUT_TOKENS)
month = cost.monthly(prices, CALLS_PER_DAY, INPUT_TOKENS, OUTPUT_TOKENS)
print("one call :", {k: str(v) for k, v in one.items()})
print("30 days  :", {k: cost.money(v) for k, v in month.items() if k != "calls"}, "for", month["calls"], "calls")

fig, ax = plt.subplots(figsize=(5, 2.6))
ax.barh(["30 days"], [float(month["input"])], color=COLOURS[0], label="input")
ax.barh(["30 days"], [float(month["output"])], left=[float(month["input"])], color=COLOURS[1], label="output")
ax.set_xlabel("USD at the dated example prices")
ax.legend(frameon=False)
plt.tight_layout()
plt.show()

# %% [markdown]
# **What to notice.** With a long prompt and a short answer, input dominates the bill although output costs five
# times as much per token. That is why prompt caching (lesson section 6.3) matters for this shape of call.

# %% [markdown]
# ## 9. Retrieval by hand: words, vectors, cosine
#
# The lesson's toy index turns each chunk of the handbook into a vector of word counts and scores a question by the
# **cosine** between vectors: dot product divided by the product of the lengths. A real knowledge base uses learned
# embeddings; the arithmetic of the comparison is the same.
#
# **Predict first:** which page will the top chunk for the default question come from?
#
# **Change these:** `QUESTION`, `K`.

# %%
import rag

index = rag.Index.from_folder()
QUESTION, K = "How many days do I have to return a book?", 3
scores = index.scores(QUESTION)
hits = index.search(QUESTION, k=K)
print("chunks:", len(index.chunks), "| vocabulary size:", len(index.vocab))
for hit in hits:
    print(f"  {hit.chunk.chunk_id:18s} {hit.score:.3f}  {hit.chunk.text[:60]}")

fig, ax = plt.subplots(figsize=(9, 2.8))
top = {h.chunk.chunk_id for h in hits}
labels = [c.chunk_id for c in index.chunks]
ax.bar(labels, scores, color=[COLOURS[0] if name in top else COLOURS[6] for name in labels])
ax.set_ylabel("cosine with the question")
ax.tick_params(axis="x", rotation=70)
plt.tight_layout()
plt.show()

# %% [markdown]
# **What to notice.** Try `QUESTION = "Do you sell coffee?"`: every score is zero, and the right behaviour is to say
# that the handbook does not answer, not to send the best of a bad list to the model.

# %% [markdown]
# ## 10. A least-privilege policy, evaluated request by request
#
# IAM denies by default, allows only by a matching `Allow`, and an explicit `Deny` beats any `Allow`.
# `Converse` is authorised by the action `bedrock:InvokeModel`; `ConverseStream` by
# `bedrock:InvokeModelWithResponseStream`. The lesson's checker is a teaching model of one identity policy.
#
# **Predict first:** is a streaming call allowed by the policy below?
#
# **Change these:** the action and resource of `request`; add a statement to `document`.

# %%
import policy

REGIONS = ["us-east-1", "us-east-2", "us-west-2"]
document = policy.least_privilege_policy(MODEL_ID, "us-east-1", REGIONS)
for req, decision in policy.check_all(document, policy.invoke_requests(MODEL_ID, "us-east-1", REGIONS)):
    print(decision, "|", req.resource.split(":", 3)[3])

profile_arn = policy.inference_profile_arn("us-east-1", policy.ACCOUNT, MODEL_ID)
request = policy.Request("bedrock:InvokeModelWithResponseStream", profile_arn)
decision = policy.evaluate(document, request)
print("\nstreaming ->", decision)
for line in decision.trace:
    print("   ", line)

# %% [markdown]
# **What to notice.** The streaming call is an implicit deny: no statement names that action. The fix is to add the
# one action, never a wildcard.

# %% [markdown]
# ## 11. The whole assistant, one scripted turn
#
# The lesson's assistant joins everything: a Converse loop, two tools with validation, retries, retrieval, usage
# totals and one log line without content. Here it answers one question against two scripted replies.
#
# **Predict first:** how many model calls does a turn with one tool round make?

# %%
bot = assistant.Assistant(runtime, index, sleep=lambda seconds: None, rng=random.Random(0))
question = "What does express delivery cost on a 25 pound order?"
first = {"output": {"message": {"role": "assistant", "content": [{"toolUse": {
             "toolUseId": "tooluse_a", "name": "delivery_cost", "input": {"order_total": 25, "speed": "express"}}}]}},
         "stopReason": "tool_use", "usage": {"inputTokens": 400, "outputTokens": 30, "totalTokens": 430},
         "metrics": {"latencyMs": 400}}
final = {"output": {"message": {"role": "assistant", "content": [{"text": "It costs 7 pounds."}]}},
         "stopReason": "end_turn", "usage": {"inputTokens": 470, "outputTokens": 9, "totalTokens": 479},
         "metrics": {"latencyMs": 400}}

with Stubber(runtime) as stub:
    stub.add_response("converse", first)
    stub.add_response("converse", final)
    answer = bot.ask(question)
    stub.assert_no_pending_responses()

print("answer     :", answer.text)
print("model calls:", answer.model_calls)
print("log line   :", json.dumps(json.loads(assistant.log_line(answer, prices)), indent=1))

# %% [markdown]
# **What to notice.** Two model calls for one question, and the log line holds numbers and names only: no question
# text and no answer text.
# Unknown model-supplied tool names become `unknown_tool` in the log; approved names come from the registry.
# `latency_ms` sums scripted model-response metrics, not elapsed turn time. It excludes tools and retry waits.
# To continue a conversation, check `answer.ok`, set `history = assistant.history_for_next_turn(answer)`,
# and pass that list as `bot.ask(next_question, history)`. The bot stores no conversation itself.

# %% [markdown]
# ## 12. Proof and clean-up
#
# The last cell:
# 1. prints the guard's list of attempts since the self-test (it must be empty);
# 2. checks that the credentials `boto3` holds are still the dummy ones;
# 3. puts the original socket functions back;
# 4. lists every file this notebook wrote (all of them inside the scratch folder), deletes that folder, and proves
#    that it is gone.

# %%
print("network attempts since the self-test:", len(ATTEMPTS), ATTEMPTS)
assert not ATTEMPTS, "something tried to open a network connection"
final_creds = boto3.Session().get_credentials()
print("credentials at the end              :", final_creds.access_key, "via", final_creds.method)
assert final_creds.access_key == "testing"

socket.socket.connect = _ORIGINAL["connect"]
socket.socket.connect_ex = _ORIGINAL["connect_ex"]
socket.create_connection = _ORIGINAL["create_connection"]
socket.getaddrinfo = _ORIGINAL["getaddrinfo"]
print("socket functions restored           :", socket.create_connection is _ORIGINAL["create_connection"])

written = sorted(str(p.relative_to(SCRATCH)) for p in SCRATCH.rglob("*") if p.is_file())
print("files this notebook wrote (all in the scratch folder):", written)
shutil.rmtree(SCRATCH)
print("scratch folder still exists         :", SCRATCH.exists())
assert not SCRATCH.exists()
