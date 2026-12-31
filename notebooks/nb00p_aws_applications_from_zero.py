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
# # Notebook 0p-awsapp: an AI application on AWS, one piece at a time, on your own machine
#
# Companion to [Day 0 course: build and ship an AI application on AWS](../tutorial/00_aws_applications_from_zero.md).
# Every function comes from the lesson's own package in `code/cloud/app/` (`notesqa/`, `harness.py`, `sim_queue.py`).
# This notebook only feeds them values that you can change.
#
# **This notebook never contacts AWS.** It has no account, no real key and no network use:
# - the second cell installs a **socket guard** that counts and refuses every attempt to open a network connection;
# - the third cell runs the lesson's **safety preamble** (dummy keys, empty configuration files, no instance metadata)
#   *before* `boto3` is imported;
# - DynamoDB, SQS and S3 are `moto`'s in-process fakes, and the model is answered by botocore's `Stubber`;
# - the last cell prints the guard's count.
#
# **What you can tinker with**
# - the **timeout chain**: break it and see which link fails
# - the **table**: how many users and notes, and what `Query` and `Scan` read
# - the **question** and the notes: retrieval scores
# - the **script of model failures**: retries, the fallback model, a degraded answer
# - a whole **request through the handler**, and the log line it writes
# - an **IAM question** asked of both execution roles
# - the **queue experiment**: crash probability, seeds, maximum receive count
# - the **cost of 1,000 requests**: tokens, memory, seconds
# - the **limit that bites first**: request rate, quota, reserved concurrency
#
# **Run time:** a few seconds. Most of it is importing `boto3` and `moto`.

# %% [markdown]
# ## 0. Setup: imports and the path to the lesson's code
#
# `CODE` is the repository's `code/` folder. We add `code/cloud/app` to Python's search path so that
# `import notesqa` finds the lesson's package. Nothing is copied.
#
# **Say it aloud:** "`sys.path` is the list of folders Python searches when I write `import`."
#
# **Predict first:** is `boto3` already imported after this cell? (We have imported only the lesson's `offline`
# module, which is written not to import it.)

# %%
import json
import random
import socket
import sys

import matplotlib.pyplot as plt

sys.dont_write_bytecode = True          # do not leave __pycache__ folders in the repository
sys.path.insert(0, ".")
from nbhelpers import CODE              # the repository's code/ folder

# %matplotlib inline

APP = CODE / "cloud" / "app"
sys.path.insert(0, str(APP))
import offline                           # the lesson's safety helpers; importing it changes nothing

COLOURS = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00", "#999999", "#F0E442"]
print("lesson code      :", APP.relative_to(CODE.parent))
print("boto3 imported yet:", "boto3" in sys.modules)

# %% [markdown]
# ## 1. The socket guard: count and refuse every network connection
#
# A program reaches another computer by opening a **socket** and calling `connect`; before that it looks up the
# name's address with `getaddrinfo`. We replace those functions with one that writes down the attempt and raises an
# error. Then nothing in this notebook can reach the network, and we can count how often anything tried.
#
# The cell **tests the guard itself** by trying to connect to `192.0.2.1`, an address reserved for documentation.
# The guard must refuse it. Then the count is reset to zero.
#
# **Say it aloud:** "I replace `socket.socket.connect` with a function that records the call and raises `OSError`."
#
# **Predict first:** how many attempts are on the list after the self-test, and after the reset?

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
# ## 2. The safety preamble, then `boto3`
#
# `offline.make_safe()` sets dummy credentials, a fixed Region, switches off the instance-metadata lookup and points
# the two AWS configuration files at empty temporary files. It refuses to run if `boto3` is already imported, because
# by then `boto3` may have read the real files. Only after it do we import `boto3` and the lesson's `harness`.
#
# **Say it aloud:** "Dummy settings first, `boto3` second. The order is the safety."
#
# **Predict first:** which access key will `boto3` report, and by which method did it find it?

# %%
settings = offline.make_safe()
import boto3                             # noqa: E402  (after the preamble, on purpose)

import harness                           # noqa: E402
import sim_queue                         # noqa: E402
from notesqa import architecture, capacity, cost, model, obs, policy, retrieve, store  # noqa: E402

creds = boto3.Session().get_credentials()
print("access key :", creds.access_key, "via", creds.method)
print("region     :", boto3.Session().region_name)
print("config file is empty:", open(settings["AWS_CONFIG_FILE"]).read() == "")
assert creds.access_key == "testing"

# %% [markdown]
# **What to notice.** The key is the dummy `testing`, found in the environment (`env`). Nothing from a real
# `~/.aws` folder was read.

# %% [markdown]
# ## 3. The timeout chain (lesson section 1.2)
#
# `architecture.timeout_budget` compares each neighbouring pair of settings. The model budget is a scheduling
# target, and the socket read timeout limits gaps between reads. Neither enforces a total model-call deadline.
# A call can exceed the estimate and reach the Lambda timeout before a degraded answer is returned.
#
# **Tinker:** change `lambda_function` to 60 and run again.
#
# **Predict first:** with the function at 60 seconds, which pair fails: the one above it or the one below it?

# %%
timeouts = dict(architecture.TIMEOUTS)
# timeouts["lambda_function"] = 60      # <- remove the leading "#" to break the chain

for row in architecture.timeout_budget(timeouts):
    mark = "ok  " if row["ok"] else "FAIL"
    print(f"{mark} {row['outer']:<26} {row['outer_s']:>5} s  >  {row['inner']:<26} {row['inner_s']:>5} s   margin {row['margin_s']:>5} s")

# %% [markdown]
# **What to notice.** Every line says `ok`. With the function at 60 seconds, the pair "API Gateway > function" fails:
# API Gateway would give up at 30 seconds while the function ran on, billed, for a caller who has gone.

# %% [markdown]
# ## 4. One table, two ways to read it (lesson section 4.1)
#
# We create the lesson's table in `moto`, write notes for several users, and read one user's notes with `Query`
# (goes to that user's partition) and with `Scan` (reads everything, then filters).
#
# **Tinker:** `OTHER_USERS` and `NOTES_EACH`.
#
# **Predict first:** with 30 other users of 4 notes each, and 5 notes for ada, how many items does each call read?

# %%
from moto import mock_aws                # noqa: E402

OTHER_USERS, NOTES_EACH, ADA_NOTES = 30, 4, 5

with mock_aws():
    table = store.create_table(boto3.resource("dynamodb"), "notebook-table")
    for i in range(ADA_NOTES):
        store.put_note(table, "ada", f"2026-12-0{i + 1}T09:00:00Z", f"note {i}", "some text")
    for u in range(OTHER_USERS):
        for i in range(NOTES_EACH):
            store.put_note(table, f"user{u}", f"2026-11-{i + 10}T09:00:00Z", "x", "y")
    query, scan = store.query_notes(table, "ada"), store.scan_notes_of(table, "ada")

print(f"Query: returned {len(query['items'])} items, DynamoDB read {query['scanned']}")
print(f"Scan : returned {len(scan['items'])} items, DynamoDB read {scan['scanned']}")
print("newest first:", [item["title"] for item in query["items"]])

fig, ax = plt.subplots(figsize=(6, 2.2))
ax.barh(["Scan", "Query"], [scan["scanned"], query["scanned"]], color=[COLOURS[5], COLOURS[0]])
ax.set_xlabel("items DynamoDB read (you pay for these)")
ax.set_title("Same answer, different amount of reading")
plt.tight_layout()
plt.show()

# %% [markdown]
# **What to notice.** Both return ada's 5 notes. `Query` read 5 items; `Scan` read all 125. The table's key design
# decided that on the first day. moto does not charge and does not measure capacity; a real table reports and bills
# the items read.

# %% [markdown]
# ## 5. Retrieval: which notes go to the model (lesson section 5.1)
#
# `retrieve.rank` scores every note against the question with TF-IDF cosine similarity and keeps the best.
# A word's weight is its count times IDF. `ln` is the natural logarithm (`math.log`); the walkthrough prints
# its evaluated value before the weighted sum. See [Exponents and logarithms](../tutorial/00_math_foundations_1d_exponents_and_logarithms.md)
# for its base e. The dot product sums matching weight products. Each vector length is the square root of the
# sum of all squared weights. Cosine divides the dot product by both lengths; the output shows every step.
#
# **Tinker:** `QUESTION`, `top_k`, `min_score`.
#
# **Predict first:** for a question about cooking, how many notes pass the threshold?

# %%
QUESTION = "How many warmup steps does the learning rate use?"
notes = harness.sample_note_dicts()

for line in retrieve.explain(QUESTION, notes):
    print(line)
ranked = retrieve.rank(QUESTION, notes, top_k=2, min_score=0.05)
print("\nsent to the model:", [(r["note"]["title"], round(r["score"], 4)) for r in ranked])
print("a question about cooking:", retrieve.rank("How do I cook rice?", notes))

# %% [markdown]
# **What to notice.** One note stands out and the unrelated question retrieves nothing. An empty retrieval is a
# result to handle, not an error: the lesson's prompt then says "(no notes matched)".

# %% [markdown]
# ## 6. The model call with failures you script (lesson section 5.2)
#
# The Bedrock client here is real botocore code whose answers come from a `Stubber`. `SCRIPT` lists what the service
# "does" on each call, in order: an error code (a string) or a successful answer.
#
# **Tinker:** `SCRIPT`. Try four errors in a row. Try `"ValidationException"` first.
#
# **Predict first:** with two throttles then a success, how many attempts are made and which model answers?

# %%
SCRIPT = ["ThrottlingException", "ThrottlingException", harness.converse_ok("4000 steps (note 1).", 812, 14)]

clock = harness.FakeClock()
bedrock, stubber = harness.stubbed_bedrock(SCRIPT, clock)
config = model.ModelConfig(model_id=harness.MODEL_ID, fallback_model_id=harness.FALLBACK_ID)
waits = []
try:
    result = model.answer(bedrock, QUESTION, [r["note"] for r in ranked], config,
                          sleep=lambda s: (waits.append(round(s, 3)), clock.sleep(s)), rng=random.Random(0))
    print("answer     :", result.text)
    print("model      :", result.model_id, "| degraded:", result.degraded, "| stop reason:", result.stop_reason)
    print("attempts   :", result.attempts, "| errors:", result.errors)
    print("waits (s)  :", waits)
    print("tokens     :", result.usage())
except Exception as err:                 # a non-retryable error is raised to the caller at once
    print("raised     :", type(err).__name__, "-", err)

# %% [markdown]
# **What to notice.** Three attempts, two randomised waits, the primary model answers. With four errors the answer
# is `degraded` and costs no tokens. With a `ValidationException` nothing is retried: repeating a wrong request
# cannot help. On a real account the waits are real seconds; here the clock is fake.

# %% [markdown]
# ## 7. A whole request through the handler, and its log line (lesson sections 5.3 and 10)
#
# `harness.world` builds the table, the queue and the stubbed model, and `w.call` sends an HTTP-shaped event through
# the lesson's `api_handler`.
#
# **Tinker:** `BODY`, `USER_ID` (try `None`: no verified identity).
#
# **Predict first:** does the log line contain any word of the question?

# %%
BODY = {"question": QUESTION}
USER_ID = harness.USER

with harness.world([harness.converse_ok("4000 steps (note 1).", 812, 14)]) as w:
    response = w.call("POST", "/ask", BODY, user=USER_ID, request_id="nb-0001")
    lines = list(w.deps.lines)

print("status :", response["statusCode"])
print("body   :", json.dumps(json.loads(response["body"]), indent=2)[:600])
record = json.loads(lines[0])
print("\nlog line fields:", sorted(k for k in record if k != "_aws"))
print("tokens in/out  :", record.get("input_tokens"), record.get("output_tokens"), "| stop reason:", record.get("stop_reason"))
print("question words in the log:", [word for word in ("warmup", "learning") if word in lines[0]])

# %% [markdown]
# **What to notice.** The log line has numbers about the call (tokens, latency, stop reason, model) and the length
# of the question, never its text. With `USER_ID = None` the status is 401 and no model call is made.

# %% [markdown]
# ## 8. Ask the execution roles a question (lesson section 6.1)
#
# `policy.evaluate` is a small teaching evaluator: explicit deny, then allow, else implicit deny. It is not IAM.
#
# **Tinker:** `ACTION` and `RESOURCE`.
#
# **Predict first:** may the API role `Scan` its own table?

# %%
names = policy.Names()
ACTION, RESOURCE = "dynamodb:Scan", names.table_arn

for role, document in (("api", policy.api_role_policy(names)), ("worker", policy.worker_role_policy(names))):
    decision, reason = policy.evaluate(document, ACTION, RESOURCE)
    print(f"{role:<7} {ACTION} -> {decision:<5} ({reason})")
print("lint findings on the API policy:", policy.lint(policy.api_role_policy(names)))

# %% [markdown]
# **What to notice.** Neither role may `Scan`: the code never scans, so the policy never allows it. Try
# `"sqs:SendMessage"` on `names.queue_arn`: the API role may, the worker may not.

# %% [markdown]
# ## 9. The queue experiment (lesson section 14, the Do block)
#
# `sim_queue.run` delivers messages to a worker that crashes after its work with probability `p`.
#
# **Tinker:** `P_VALUES`, `SEEDS`, `MAX_RECEIVE`.
#
# **Predict first:** write down the naive worker's duplicate rate as a function of `p` before you run the cell.

# %%
P_VALUES, SEEDS, MAX_RECEIVE, N_MESSAGES = (0.05, 0.1, 0.2, 0.35, 0.5), range(5), 5, 2000

fig, ax = plt.subplots(figsize=(6, 3.4))
for idempotent, colour, label in ((False, COLOURS[5], "naive worker"), (True, COLOURS[0], "idempotent worker")):
    means, lows, highs = [], [], []
    for p in P_VALUES:
        rates = [sim_queue.run(p, N_MESSAGES, MAX_RECEIVE, idempotent, seed)["duplicate_rate"] for seed in SEEDS]
        means.append(sum(rates) / len(rates)); lows.append(min(rates)); highs.append(max(rates))
        print(f"p={p:<5} {label:<18} mean {means[-1]:.4f}   range across seeds {lows[-1]:.4f} to {highs[-1]:.4f}")
    ax.plot(P_VALUES, means, "o-", color=colour, label=label)
    ax.fill_between(P_VALUES, lows, highs, color=colour, alpha=0.2)
ax.plot(P_VALUES, P_VALUES, "--", color=COLOURS[6], label="prediction: rate = p")
ax.set_xlabel("p: probability of a crash after the work")
ax.set_ylabel("duplicate rate")
ax.set_title("Messages whose work was done more than once")
ax.legend()
plt.tight_layout()
plt.show()

# %% [markdown]
# **What to notice.** The naive worker's rate follows the dashed line `rate = p`, within the band across seeds. The
# idempotent worker stays at zero. The simulator has one failure mode and no time; a real queue can also deliver
# twice with no crash at all.

# %% [markdown]
# ## 10. The cost of 1,000 requests (lesson section 11.1)
#
# `cost.estimate` multiplies what one request uses by dated example prices (us-east-1, read on 2026-12-08).
# Prices change; read them again before any decision.
#
# **Tinker:** the fields of `cost.Workload`.
#
# **Predict first:** which moves the total more: doubling Lambda's memory, or doubling the output tokens?

# %%
prices = cost.load_prices()
variants = {"base": cost.Workload(),
            "memory x2": cost.Workload(lambda_memory_mb=1024),
            "output tokens x2": cost.Workload(output_tokens=500),
            "input tokens x2": cost.Workload(input_tokens=1800)}

print(cost.table(cost.estimate(variants["base"], prices, requests=1000)))
totals = {name: float(cost.total(cost.estimate(w, prices, requests=1000))) for name, w in variants.items()}
for name, usd in totals.items():
    print(f"{name:<18} {usd:.4f} USD per 1,000 requests")

fig, ax = plt.subplots(figsize=(6, 2.6))
ax.barh(list(totals), list(totals.values()), color=COLOURS[:4])
ax.invert_yaxis()
ax.set_xlabel("USD per 1,000 requests (dated example prices)")
plt.tight_layout()
plt.show()

# %% [markdown]
# **What to notice.** Doubling memory moves the second decimal place. Doubling output tokens adds more than half
# again. Tokens are the bill.

# %% [markdown]
# ## 11. Which limit bites first (lesson section 11.2)
#
# **Tinker:** `RPS`, and the fields of `capacity.Limits`. The model quota of 200,000 tokens per minute is a
# placeholder, not a real quota: read your own in Service Quotas. The configured route throttle is 10 requests
# per second; its lower value still applies even if the account quota is higher.
#
# **Predict first:** at 5 requests per second, which limit is over 100%? Then set `RPS = 1` and predict again.

# %%
RPS, SECONDS = 5, 1.8
TOKENS = capacity.quota_tokens(900, 250)     # 900 input + 5 x 250 output: the quota counts output tokens 5 times
limits = capacity.Limits(function_reserved_concurrency=20, api_requests_per_second=10)

for row in capacity.first_limit(RPS, SECONDS, TOKENS, limits):
    flag = "THROTTLED" if row["ratio"] >= 1 else ""
    print(f"{row['limit']:<34} {row['use']:>10,.1f} of {row['cap']:>9,}  {row['ratio']:>7.1%}  {flag}")
rate, name = capacity.max_rps(SECONDS, TOKENS, limits)
print(f"highest steady rate: {rate:.2f} requests per second, set by: {name}")

# %% [markdown]
# **What to notice.** The model's token quota is passed long before Lambda or API Gateway notice anything.
# Capacity is the smallest of the limits once they are written in the same unit.

# %% [markdown]
# ## 12. Proof: nothing reached the network
#
# The last cell prints the guard's list (it must be empty), checks the credentials are still the dummy ones, and
# puts the original socket functions back.

# %%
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
