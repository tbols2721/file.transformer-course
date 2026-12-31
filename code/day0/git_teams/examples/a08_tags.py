import sys; sys.path.insert(0, "code/day0/git_teams")  # run from the repository root
from git_sandbox import Sandbox, read_ref, read_object

box = Sandbox.create()
repo = box.init("tags")
repo.commit_file("model.cfg", "layers=2\n", "Add config")
commit = repo.git("rev-parse", "HEAD")

repo.git("tag", "light-v0")                                   # lightweight
repo.git("tag", "-a", "v0.1.0", "-m", "First tagged result")  # annotated

print("commit ID              :", commit[:7])
print("refs/tags/light-v0     :", read_ref(repo, "refs/tags/light-v0")[:7])
tag_id = read_ref(repo, "refs/tags/v0.1.0")
print("refs/tags/v0.1.0       :", tag_id[:7])
print("type of each           :", repo.git("cat-file", "-t", "light-v0"), "/", repo.git("cat-file", "-t", "v0.1.0"))
kind, size, body = read_object(repo, tag_id)
print("\nannotated tag object read by Python:")
print(body.decode().rstrip())
print("\npeeled to a commit     :", repo.git("rev-parse", "v0.1.0^{commit}")[:7])
box.remove()
