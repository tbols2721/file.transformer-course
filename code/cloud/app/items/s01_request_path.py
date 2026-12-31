"""Section 1: the request path, hop by hop, and the timeout budget."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))    # code/cloud/app, where the package lives
from notesqa import architecture as arch

for hop in arch.HOPS:
    print(f"hop {hop['n']}")
    for line in arch.questions(hop):
        print("   " + line)

print()
print("timeout settings: socket waits and model targets are not total call deadlines")
for row in arch.timeout_budget():
    verdict = "ok" if row["ok"] else "WRONG"
    print(f"  {row['outer']:<24}{row['outer_s']:>5.0f} s  >  {row['inner']:<20}{row['inner_s']:>5.0f} s"
          f"   margin {row['margin_s']:>4.0f} s   {verdict}")

print()
print("the same check with the function's timeout raised to 60 s:")
broken = dict(arch.TIMEOUTS, lambda_function=60.0)
for row in arch.timeout_budget(broken):
    if not row["ok"]:
        print(f"  WRONG: {row['outer']} gives up after {row['outer_s']:.0f} s "
              f"but {row['inner']} may run {row['inner_s']:.0f} s")
