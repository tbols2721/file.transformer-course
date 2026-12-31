import sys; sys.path.insert(0, "code/day0/git_teams")  # run from the repository root
from git_sandbox import Sandbox

box = Sandbox.create()
repo = box.init("threeway")
repo.commit_file("README", "v1\n", "Start")
repo.git("switch", "-q", "-c", "feature")
repo.commit_file("feature.py", "x = 1\n", "Add feature")
repo.git("switch", "-q", "main")
repo.commit_file("docs.md", "usage\n", "Add docs on main")
print("before (both branches moved since they split):")
repo.graph()
print("merge base:", repo.git("merge-base", "main", "feature")[:7])
repo.show("merge", "--no-edit", "feature")
print("\nafter: a new merge commit with two parents")
repo.graph()
repo.show("cat-file", "-p", "HEAD")
box.remove()
