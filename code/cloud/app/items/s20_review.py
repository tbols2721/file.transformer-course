"""Section 12: the review checklist with worked answers, and the security checks that can be run."""
import sys
import textwrap
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))    # code/cloud/app, where the package lives
import tfparse
from notesqa import architecture, policy, review

print(f"{review.count()} questions in {len(review.CHECKLIST)} groups")
for group, rows in review.CHECKLIST.items():
    print()
    print(group.upper())
    for question, answer, sections in rows:
        print(f"  Q: {question}")
        for i, line in enumerate(textwrap.wrap(answer, 100)):
            print(f"  {'A:' if i == 0 else '  '} {line}")
        print(f"     evidence: section {sections}")

print()
print("checks a machine can make:")
n = policy.Names()
findings = policy.lint(policy.api_role_policy(n)) + policy.lint(policy.worker_role_policy(n))
print("  IAM lint findings on both roles :", len(findings))
results = tfparse.checks(tfparse.load_dir())
print("  Terraform wiring checks passing :", f"{sum(p for _, p, _ in results)} of {len(results)}")
budget = architecture.timeout_budget()
print("  timeout chain in order          :", all(row["ok"] for row in budget), "->",
      " > ".join(f"{architecture.TIMEOUTS[name]} s" for name in architecture.CHAIN))
