import sys; sys.path.insert(0, "code/day0/git_teams")  # run from the repository root
from git_sandbox import Sandbox

box = Sandbox.create()
server = box.bare("server.git")            # plays the role of GitHub: no working tree
seed = box.init("seed")
seed.commit_file("app.py", "v = 1\n", "Start")
seed.git("remote", "add", "origin", str(server.path))
seed.git("push", "-q", "origin", "main")

alice = box.clone(server, "alice")
bob = box.clone(server, "bob")
print("alice's remote and tracking branch:")
alice.show("remote", "-v")
alice.show("branch", "-vv")

print("\n1. alice commits and pushes (a fast-forward for the server)")
alice.commit_file("app.py", "v = 2\n", "Alice: v = 2")
alice.show("push", "origin", "main")

print("\n2. bob commits without fetching, then tries to push")
bob.commit_file("notes.md", "bob's notes\n", "Bob: add notes")
bob.show("push", "origin", "main", check=False)

print("\n3. bob fetches: only refs/remotes/origin/main moves; his main and files do not")
bob.show("fetch", "origin")
bob.show("status", "-sb")
bob.graph()

print("\n4. bob integrates (pull = fetch + merge; here --rebase replays his commit)")
bob.show("pull", "--rebase", "origin", "main")
bob.graph()
bob.show("push", "origin", "main")
print("\nserver now:")
server.graph()
box.remove()
