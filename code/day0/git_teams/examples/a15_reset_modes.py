import sys; sys.path.insert(0, "code/day0/git_teams")  # run from the repository root
from git_sandbox import Sandbox

box = Sandbox.create()
repo = box.init("reset")
repo.commit_file("f.txt", "v1\n", "One")
repo.commit_file("f.txt", "v2\n", "Two")
repo.commit_file("f.txt", "v3\n", "Three")
three = repo.git("rev-parse", "--short", "HEAD")

def pointers(label):
    print(f"{label:28} main -> {repo.git('rev-parse', '--short', 'main')} "
          f"({repo.git('log', '-1', '--format=%s')})")
    repo.areas("f.txt")

pointers("start")
for mode in ("--soft", "--mixed", "--hard"):
    repo.git("reset", "-q", "--hard", three)        # back to the same start each time
    repo.git("reset", "-q", mode, "HEAD~1")
    print()
    pointers(f"after git reset {mode} HEAD~1")
    repo.show("status", "--short")
box.remove()
