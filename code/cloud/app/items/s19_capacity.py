"""Section 11: which limit a load reaches first, and a ramp plan checked against a token bucket."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))    # code/cloud/app, where the package lives
from notesqa import capacity

SECONDS, INPUT, OUTPUT, MAX_TOKENS = 1.8, 900, 250, 300   # per request: duration, tokens in and out, output cap
TOKENS = capacity.quota_tokens(INPUT, OUTPUT)                # what the request takes from the model's quota
limits = capacity.Limits(function_reserved_concurrency=20)

print("tokens per request, two ways of counting")
print(f"   billed                : {INPUT} input + {OUTPUT} output = {INPUT + OUTPUT:,}")
print(f"   held while it runs    : {INPUT} input + {MAX_TOKENS} max_tokens = {INPUT + MAX_TOKENS:,}")
print(f"   quota, once finished  : {INPUT} input + {capacity.OUTPUT_BURNDOWN} x {OUTPUT} output = {TOKENS:,}")
print()

print("concurrency = requests per second x seconds per request")
for rps in (1, 5, 11, 20):
    print(f"   {rps:>3} rps x {SECONDS} s = {capacity.concurrency(rps, SECONDS):>5.1f} concurrent invocations")

for rps in (1, 2):
    print()
    print(f"at {rps} request{'' if rps == 1 else 's'} per second:")
    for row in capacity.first_limit(rps, SECONDS, TOKENS, limits):
        state = "THROTTLED" if row["ratio"] >= 1 else "ok"
        print(f"   {row['limit']:<34}{row['use']:>10,.1f} of {row['cap']:>9,}   {row['ratio']:>6.1%}  {state}")

rate, name = capacity.max_rps(SECONDS, TOKENS, limits)
print()
print(f"highest steady rate under every limit: {rate:.2f} rps, set by: {name}")
rate2, name2 = capacity.max_rps(SECONDS, TOKENS, capacity.Limits(function_reserved_concurrency=20,
                                                                model_tokens_per_minute=2_000_000))
print(f"with a ten times larger token quota  : {rate2:.2f} rps, set by: {name2}")

print()
print("a ramp against the API's route throttle (rate 10 per second, burst 20):")
for row in capacity.ramp([(2, 30), (5, 30), (10, 30), (20, 30), (40, 30)], rate=10, burst=20):
    share = row["throttled"] / row["sent"]
    print(f"   {row['rps']:>3} rps for {row['seconds']} s: sent {row['sent']:>5}, accepted {row['accepted']:>5}, "
          f"throttled {row['throttled']:>5} ({share:.0%})")
