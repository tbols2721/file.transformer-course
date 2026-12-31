"""Section 5: retrieval over the notes in pure Python, with every number shown."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))    # code/cloud/app, where the package lives
import harness
from notesqa import retrieve

notes = harness.sample_note_dicts()
question = "How many warmup steps does the learning rate use?"

for line in retrieve.explain(question, notes):
    print(line)

print()
for row in retrieve.rank(question, notes, top_k=2):
    print(f"kept: {row['note']['title']:<24} score {row['score']:.4f}")

print()
for other in ["What happens to a message after the visibility timeout?", "Why divide attention scores by the square root of d_k?"]:
    kept = [(row["note"]["title"], round(row["score"], 4)) for row in retrieve.rank(other, notes, top_k=2)]
    print(f"{other!r} keeps {kept}")

print()
unrelated = "What is the capital of France?"
print("an unrelated question keeps:", retrieve.rank(unrelated, notes, top_k=2))
