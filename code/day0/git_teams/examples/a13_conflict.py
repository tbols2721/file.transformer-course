import sys; sys.path.insert(0, "code/day0/git_teams")  # run from the repository root
from git_sandbox import Sandbox

box = Sandbox.create()
repo = box.init("conflict")
repo.commit_file("train.cfg", "epochs=10\nlr=0.1\n", "Add training config")
repo.git("switch", "-q", "-c", "alice")
repo.commit_file("train.cfg", "epochs=10\nlr=0.01\n", "Alice lowers lr")
repo.git("switch", "-q", "main")
repo.commit_file("train.cfg", "epochs=10\nlr=0.3\n", "Main raises lr")

repo.show("merge", "alice", check=False)
repo.show("status", "--short")
print("--- train.cfg now contains ---")
print(repo.read("train.cfg"), end="")
print("--- index stages: 1 = base, 2 = ours (main), 3 = theirs (alice) ---")
print(repo.git("ls-files", "-u"))

print("\nresolve: a person decides lr=0.03, removes every marker, stages, commits")
repo.write("train.cfg", "epochs=10\nlr=0.03\n")
repo.git("add", "train.cfg")
repo.show("commit", "--no-edit")
repo.graph()
box.remove()
