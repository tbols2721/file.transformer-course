import sys; sys.path.insert(0, "code/day0/git_teams")  # run from the repository root
from git_sandbox import Sandbox

box = Sandbox.create()
repo = box.init("restore")
repo.commit_file("f.txt", "good\n", "Good version")

repo.write("f.txt", "bad edit\n")
repo.git("add", "f.txt")
repo.write("f.txt", "worse edit\n")
print("start: staged 'bad edit', working 'worse edit'")
repo.areas("f.txt")

repo.show("restore", "--staged", "f.txt")     # index <- HEAD
repo.areas("f.txt")
repo.show("restore", "f.txt")                 # working tree <- index
repo.areas("f.txt")
print("graph unchanged (restore moves no branch):")
repo.graph()
box.remove()
