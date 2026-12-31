"""review.py -- the review checklist for the finished design, with worked answers.

Six groups follow the six pillars of the AWS Well-Architected Framework; a
seventh holds the questions that exist only because a language model is in the
request path. Each entry is (question, worked answer for this application,
where the lesson shows the evidence). ``blank`` returns the same questions with
empty answers, for the reader to fill in for a design of their own.

Importing this module has no side effects.
"""
from __future__ import annotations

CHECKLIST = {
    "Operational excellence": [
        ("Can one request be followed from the client to the model and back?",
         "Yes: every log line carries the API Gateway request ID, and the response returns it in x-request-id.", "10"),
        ("Is every change reviewed, tested offline and applied by a pipeline?",
         "Yes: pull request, offline tests, plan on the pull request, apply on merge with an approval.", "9"),
        ("Is there a written way back?", "Yes: point the live alias at the previous published version.", "9"),
    ],
    "Security": [
        ("Who can call the API, and how is that proved?",
         "Only callers with a valid JWT from one issuer for one audience; API Gateway checks it before the function runs.", "6"),
        ("What can each function do, action by action?",
         "The API role: 3 DynamoDB actions on one table, SendMessage on one queue, InvokeModel on one profile, its own logs. "
         "The worker: no PutItem, no SendMessage.", "6"),
        ("Can one user read another user's notes?",
         "No: every key starts with USER#<sub from the token>; the user ID never comes from the request body.", "4, 5"),
        ("Are there long-lived credentials anywhere?",
         "No: functions use role credentials, the pipeline uses OIDC, no key is in the repository or in GitHub.", "9"),
        ("What personal data reaches the logs?",
         "None by design: lengths, token counts and a hash of the user ID; never the question, the notes or the answer.", "10"),
    ],
    "Reliability": [
        ("What happens when the model is throttled or slow?",
         "Up to 3 attempts with backoff inside a 25-second budget, then a fallback model, then an answer from the notes marked degraded.", "5"),
        ("What happens when a message is delivered twice?",
         "Nothing extra: the worker checks the job's status first and finishes it with a conditional write.", "7"),
        ("Where does a job that can never succeed go?",
         "To the dead-letter queue after 5 receives; an alarm fires when the DLQ is not empty.", "7, 10"),
        ("Does every caller wait longer than the thing it calls?",
         "Yes: client 35 s > API Gateway 30 s > function 29 s > model budget 25 s > one model call 20 s.", "1"),
    ],
    "Performance efficiency": [
        ("Which step dominates latency, and is it measured?",
         "The model call; model_latency_ms is logged next to latency_ms for every request.", "10"),
        ("What is done once per execution environment instead of once per request?",
         "Creating the boto3 clients (deps() builds them on first use and keeps them).", "2"),
        ("Is slow work kept off the request path?",
         "Long questions can go through POST /jobs and the queue; the caller polls GET /jobs/{id}.", "7"),
    ],
    "Cost optimization": [
        ("What does one thousand requests cost, and which line dominates?",
         "About 2.39 USD at the dated example prices; model tokens are 99% of it.", "11"),
        ("What stops a bug or an attacker from running up the bill?",
         "Route throttling at the API, reserved concurrency on the function, a 300-token output cap, a budget alarm.", "8, 11"),
        ("What costs money while idle?",
         "Almost nothing: the table bills per request, the functions per invocation; stored items, log data and alarms remain.", "11, 13"),
    ],
    "Sustainability": [
        ("Does anything run when nobody is asking a question?",
         "No compute runs while idle: Lambda and on-demand DynamoDB scale to zero.", "11"),
        ("Is data kept longer than it is useful?",
         "No: stored answers expire through TTL after 24 hours and log groups have a retention period.", "4, 8"),
    ],
    "Model in the loop": [
        ("Can text inside a note make the model ignore its instructions (prompt injection)?",
         "It can try. The damage is bounded: the model has no tools, no credentials and can only return text to the note's own owner.", "12"),
        ("Is the model's output treated as untrusted text?",
         "Yes: it is returned as a JSON string and never executed, rendered as HTML by the service, or used to build a query.", "12"),
        ("Is there a limit on tokens per request and per user?",
         "Per request yes (input length limits, maxTokens 300); per user only through API throttling: a known gap.", "11, 12"),
        ("Is the answer checked against the notes it cites?",
         "Only by showing the sources and their scores. Automatic grounding checks are left to the Bedrock lesson's guardrails.", "12"),
    ],
}


def blank() -> dict:
    """The questions with empty answers, to fill in for your own design."""
    return {group: [(question, "", "") for question, _, _ in rows] for group, rows in CHECKLIST.items()}


def count() -> int:
    return sum(len(rows) for rows in CHECKLIST.values())
