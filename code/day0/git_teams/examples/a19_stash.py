import sys; sys.path.insert(0, "code/day0/git_teams")  # run from the repository root
from git_sandbox import Sandbox, read_ref

box = Sandbox.create()
repo = box.init("stash")
repo.commit_file("f.txt", "base\n", "Base")
repo.write("f.txt", "half-finished idea\n")
repo.show("stash", "push", "-m", "idea in progress")
print("working tree now:", repo.read("f.txt").strip())
print("refs/stash      :", read_ref(repo, "refs/stash")[:7])
print("the stash is made of commits:")
repo.graph()
repo.show("stash", "pop")
print("working tree now:", repo.read("f.txt").strip())
box.remove()
