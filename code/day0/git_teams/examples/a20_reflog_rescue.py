import sys; sys.path.insert(0, "code/day0/git_teams")  # run from the repository root
from git_sandbox import Sandbox

box = Sandbox.create()
repo = box.init("rescue")
repo.commit_file("f.txt", "v1\n", "Safe start")
repo.commit_file("result.txt", "accuracy=0.91\n", "Record the good result")
print("before the accident:")
repo.graph()
repo.show("reset", "--hard", "HEAD~1")
print("\nafter: the result commit is in no branch")
repo.graph()
print("\nthe reflog remembers where HEAD has been:")
repo.show("reflog", "-3")
repo.show("branch", "rescued", "HEAD@{1}")
print("\nrecovered:", repo.git("show", "rescued:result.txt"))
repo.graph()
box.remove()
