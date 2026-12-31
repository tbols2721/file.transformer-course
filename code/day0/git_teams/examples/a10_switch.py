import sys; sys.path.insert(0, "code/day0/git_teams")  # run from the repository root
from git_sandbox import Sandbox

box = Sandbox.create()
repo = box.init("switch")
repo.commit_file("config.txt", "lr=0.1\n", "Add config")
repo.git("switch", "-q", "-c", "tune")
repo.commit_file("config.txt", "lr=0.01\n", "Lower the learning rate")

repo.show("switch", "main")
print("config.txt on main :", repo.read("config.txt").strip())
repo.show("switch", "tune")
print("config.txt on tune :", repo.read("config.txt").strip())

print("\nan uncommitted edit that would be overwritten blocks the switch:")
repo.write("config.txt", "lr=0.05\n")
repo.show("switch", "main", check=False)
box.remove()
