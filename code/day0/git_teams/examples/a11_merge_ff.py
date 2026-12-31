import sys; sys.path.insert(0, "code/day0/git_teams")  # run from the repository root
from git_sandbox import Sandbox

box = Sandbox.create()
repo = box.init("ff")
repo.commit_file("README", "v1\n", "Start")
repo.git("switch", "-q", "-c", "feature")
repo.commit_file("feature.py", "x = 1\n", "Add feature")
repo.commit_file("feature.py", "x = 2\n", "Tune feature")
repo.git("switch", "-q", "main")
print("before (main has not moved since feature started):")
repo.graph()
repo.show("merge", "feature")
print("\nafter: main simply moved forward; no new commit was made")
repo.graph()
print("\nmain and feature point at the same commit:",
      repo.git("rev-parse", "--short", "main") == repo.git("rev-parse", "--short", "feature"))
box.remove()
