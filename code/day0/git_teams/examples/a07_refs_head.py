import sys; sys.path.insert(0, "code/day0/git_teams")  # run from the repository root
from git_sandbox import Sandbox, read_ref

box = Sandbox.create()
repo = box.init("refs")
first = repo.commit_file("a.txt", "one\n", "First")
print("HEAD              :", read_ref(repo, "HEAD"))
print("refs/heads/main   :", read_ref(repo, "refs/heads/main"))

repo.git("branch", "experiment")
print("\nafter `git branch experiment`:")
print("refs/heads/experiment:", read_ref(repo, "refs/heads/experiment"))

repo.git("switch", "-q", "experiment")
print("\nafter `git switch experiment`:")
print("HEAD              :", read_ref(repo, "HEAD"))

repo.commit_file("a.txt", "two\n", "Second, on experiment")
print("\nafter one commit on experiment:")
print("refs/heads/experiment:", read_ref(repo, "refs/heads/experiment")[:7])
print("refs/heads/main      :", read_ref(repo, "refs/heads/main")[:7])

repo.git("switch", "-q", "--detach", first)
print(f"\nafter `git switch --detach {first}`:")
print("HEAD              :", read_ref(repo, "HEAD")[:7], "(a raw commit ID: detached)")
repo.show("status")
box.remove()
