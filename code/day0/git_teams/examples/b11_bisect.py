import sys; sys.path.insert(0, "code/day0/git_teams")  # run from the repository root
from git_sandbox import Sandbox

box = Sandbox.create()
repo = box.init("bisect")
for n in range(1, 17):                       # 16 commits; commit 11 plants the bug
    body = "def mean(xs):\n    return sum(xs) / len(xs)\n"
    if n >= 11:
        body = "def mean(xs):\n    return sum(xs) / (len(xs) + 1)\n"
    repo.write("stats.py", body + f"# revision {n}\n")
    repo.git("add", "stats.py")
    repo.git("commit", "-q", "-m", f"Revision {n}")
culprit = repo.git("rev-parse", "--short", "HEAD~5")

test = box.root / "check_mean.py"            # the test lives OUTSIDE the repository
test.write_text("import os, sys\nsys.path.insert(0, os.getcwd())   # bisect runs us inside the repository\n"
                "from stats import mean\nsys.exit(0 if mean([2, 4]) == 3 else 1)\n")

first = repo.git("rev-list", "--max-parents=0", "HEAD")
repo.git("bisect", "start", "HEAD", first)   # bad = HEAD, good = the first commit
out = repo.git("bisect", "run", sys.executable, "-B", str(test))   # -B: no stale .pyc files
print("\n".join(l for l in out.splitlines() if "first bad commit" in l or l.startswith("[")))
found = repo.git("rev-parse", "--short", "refs/bisect/bad")
print(f"found {found}; planted culprit {culprit}; same: {found == culprit}")
print("\nthe decisions bisect recorded:")
print("\n".join(l for l in repo.git("bisect", "log").splitlines() if not l.startswith("#")))
repo.git("bisect", "reset")
box.remove()
