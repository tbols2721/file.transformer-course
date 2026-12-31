import sys; sys.path.insert(0, "code/day0/git_teams")  # run from the repository root
from git_sandbox import Sandbox

box = Sandbox.create()
repo = box.init("pick")
repo.commit_file("app.py", "version = 1\n", "Start")
repo.git("switch", "-q", "-c", "experiment")
repo.commit_file("noise.py", "try = 'idea'\n", "Try an idea")
repo.commit_file("fix.py", "safe = True\n", "Fix a crash")
fix = repo.git("rev-parse", "--short", "HEAD")
repo.git("switch", "-q", "main")
repo.commit_file("app.py", "version = 2\n", "Bump version")
print("before:")
repo.graph()
repo.show("cherry-pick", fix)
print("\nafter: main has the fix but not the idea")
repo.graph()
new = repo.git("rev-parse", "--short", "HEAD")

def patch_id(commit):  # a hash of the change itself, ignoring parents and dates
    return repo.git("patch-id", "--stable", stdin=repo.git("show", commit) + "\n")[:12]

print(f"\nIDs differ: {fix} vs {new}; patch-id {patch_id(fix)} vs {patch_id(new)}")
box.remove()
