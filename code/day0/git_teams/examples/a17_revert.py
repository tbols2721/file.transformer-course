import sys; sys.path.insert(0, "code/day0/git_teams")  # run from the repository root
from git_sandbox import Sandbox

box = Sandbox.create()
repo = box.init("revert")
repo.commit_file("f.txt", "keep\n", "Keep this")
repo.commit_file("bug.txt", "wrong result\n", "Record a wrong result")
repo.commit_file("g.txt", "later\n", "Later work")
print("before:")
repo.graph()
repo.show("revert", "--no-edit", "HEAD~1")
print("\nafter: history grew; nothing was removed")
repo.graph()
print("\nbug.txt in the working tree?", (repo.path / "bug.txt").exists())
print("still in history?           ", repo.git("show", "HEAD~2:bug.txt"))
box.remove()
