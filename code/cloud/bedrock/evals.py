"""evals.py -- test an LLM application offline: a golden set run against scripted replies.

A *golden set* is a file of cases. Each case has a question, the model replies
to script (so the run is deterministic and free), and the checks an answer must
pass:

* ``must_contain`` / ``must_not_contain``  facts and forbidden phrases (case-insensitive);
* ``expect_tools``      the tools that must be called, in order, with their status;
* ``expect_sources``    handbook chunks the retrieval must have returned;
* ``expect_stop``       the stop reason;
* ``max_model_calls``, ``max_cost_usd``, ``max_latency_ms``   budgets (latency is
  summed model response metrics, not elapsed turn time);
* ``answer_schema``     for answers that must be JSON: a schema checked with ``tools.validate``.

What a scripted run proves: the PROGRAM (request building, the tool loop,
validation, retrieval, retries, accounting) does the right thing for each
scripted model behaviour. It proves nothing about a real model's answers; for
that the same cases are run against the real model before a release.

    python code/cloud/bedrock/evals.py --golden code/cloud/bedrock/golden_set.json

Importing this module has no side effects.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import assistant as app  # noqa: E402
import cost as costs  # noqa: E402
import rag  # noqa: E402
import tools as tl  # noqa: E402

GOLDEN = HERE / "golden_set.json"
ALLOWED_KEYS = {"id", "question", "model_replies", "must_contain", "must_not_contain", "expect_tools",
                "expect_sources", "expect_stop", "max_model_calls", "max_cost_usd", "max_latency_ms",
                "answer_schema"}


@dataclass
class CaseResult:
    case_id: str
    passed: bool
    failures: list[str]
    answer: app.Answer
    cost_usd: Decimal


def load_golden(path: Path = GOLDEN) -> list[dict]:
    """Read the cases and reject a file with a misspelled key or a duplicate id."""
    cases = json.loads(Path(path).read_text())["cases"]
    seen = set()
    for case in cases:
        unknown = set(case) - ALLOWED_KEYS
        if unknown:
            raise ValueError(f"case {case.get('id')!r}: unknown key(s) {sorted(unknown)}")
        if case["id"] in seen:
            raise ValueError(f"duplicate case id {case['id']!r}")
        seen.add(case["id"])
    return cases


def check_answer(case: dict, answer: app.Answer, cost_usd: Decimal) -> list[str]:
    """Every named check; empty = pass. max_latency_ms checks model metrics only.

    A live runner must also time the whole ask() and check its elapsed-time
    budget separately (lesson 11.2). This checker does not impose a deadline.
    """
    failures = []
    text = answer.text.lower()
    for fact in case.get("must_contain", []):
        if fact.lower() not in text:
            failures.append(f"answer lacks {fact!r}")
    for phrase in case.get("must_not_contain", []):
        if phrase.lower() in text:
            failures.append(f"answer contains forbidden {phrase!r}")
    if "expect_tools" in case:
        got = [f"{c.name}:{c.status}" for c in answer.calls]
        if got != case["expect_tools"]:
            failures.append(f"tools {got} != expected {case['expect_tools']}")
    for source in case.get("expect_sources", []):
        if source not in answer.sources:
            failures.append(f"retrieval did not return {source} (got {answer.sources})")
    expected_stop = case.get("expect_stop", "end_turn")
    if answer.stop_reason != expected_stop:
        failures.append(f"stop reason {answer.stop_reason} != {expected_stop}")
    if "max_model_calls" in case and answer.model_calls > case["max_model_calls"]:
        failures.append(f"{answer.model_calls} model calls > budget {case['max_model_calls']}")
    if "max_cost_usd" in case and cost_usd > Decimal(str(case["max_cost_usd"])):
        failures.append(f"cost ${cost_usd:.6f} > budget ${case['max_cost_usd']}")
    if "max_latency_ms" in case and answer.latency_ms > case["max_latency_ms"]:
        failures.append(f"latency {answer.latency_ms} ms > budget {case['max_latency_ms']} ms")
    if "answer_schema" in case:
        try:
            tl.validate(case["answer_schema"], json.loads(answer.text), path="answer")
        except json.JSONDecodeError as err:
            failures.append(f"answer is not JSON: {err.msg}")
        except tl.SchemaError as err:
            failures.append(f"answer breaks its schema: {err}")
    return failures


def run_case(case: dict, index: rag.Index, prices: costs.Prices) -> CaseResult:
    """Run one case against a fresh Stubber loaded with the case's scripted replies."""
    from botocore.stub import Stubber

    from offline import install_dummy_aws_env, offline_client

    install_dummy_aws_env()
    client = offline_client("bedrock-runtime")
    stubber = Stubber(client)
    app.add_replies(stubber, case["model_replies"])
    with stubber:
        answer = app.Assistant(client, index).ask(case["question"])
    stubber.assert_no_pending_responses()                 # a leftover reply means the script and the program disagree
    cost_usd = costs.usage_cost(prices, answer.usage)
    failures = check_answer(case, answer, cost_usd)
    return CaseResult(case["id"], not failures, failures, answer, cost_usd)


def run_golden(cases: list[dict], prices: costs.Prices | None = None) -> list[CaseResult]:
    prices = prices or costs.load_prices()
    index = rag.Index.from_folder()
    return [run_case(case, index, prices) for case in cases]


def report(results: list[CaseResult]) -> str:
    lines = [f"{'case':<26}{'result':<8}{'calls':>6}{'in':>7}{'out':>6}{'ms':>7}{'USD':>11}  failures"]
    for r in results:
        a = r.answer
        lines.append(f"{r.case_id:<26}{'PASS' if r.passed else 'FAIL':<8}{a.model_calls:>6}"
                     f"{a.usage['inputTokens']:>7}{a.usage['outputTokens']:>6}{a.latency_ms:>7}"
                     f"{r.cost_usd:>11.6f}  {'; '.join(r.failures)}")
    passed = sum(r.passed for r in results)
    lines.append(f"{passed}/{len(results)} cases passed; total scripted cost ${sum(r.cost_usd for r in results):.6f}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--golden", default=str(GOLDEN))
    ap.add_argument("--min-pass", type=int, default=None, help="exit 1 if fewer cases pass (default: all)")
    a = ap.parse_args(argv)
    results = run_golden(load_golden(Path(a.golden)))
    print(report(results))
    need = len(results) if a.min_pass is None else a.min_pass
    return 0 if sum(r.passed for r in results) >= need else 1


if __name__ == "__main__":
    sys.exit(main())
