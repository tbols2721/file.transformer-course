import random
import sys; sys.path.insert(0, "code/day0/git_teams")  # run from the repository root
from git_sandbox import Sandbox

box = Sandbox.create()
mono = box.init("monorepo")
rng = random.Random(0)
for team in ("api", "web", "ml"):
    for n in range(20):
        mono.write(f"services/{team}/file{n:02d}.txt", rng.randbytes(2000).hex())
mono.write("README.md", "one repository, many teams\n")
mono.git("add", ".")
mono.git("commit", "-q", "-m", "Three services")
mono.git("config", "uploadpack.allowFilter", "true")   # let clients ask for a filter
url = "file://" + str(mono.path)                       # file:// uses the real transfer protocol

def blobs_present(repo):
    lines = repo.git("cat-file", "--batch-all-objects", "--batch-check=%(objecttype)").split()
    return lines.count("blob")

box.run(["git", "clone", "-q", url, "full"])
full = type(mono)(box, box.root / "full")
box.run(["git", "clone", "-q", "--filter=blob:none", "--sparse", url, "slim"])
slim = type(mono)(box, box.root / "slim")
print("full clone : blobs present =", blobs_present(full))
tags = [line[0] for line in slim.git("ls-files", "-t").splitlines()]
print("slim clone : blobs present =", blobs_present(slim),
      f"| index entries {len(tags)}, marked skip-worktree (S): {tags.count('S')}")
print("slim files :", sorted(p.name for p in slim.path.iterdir() if p.name != ".git"))

slim.show("sparse-checkout", "set", "services/api")
print("after set  : blobs present =", blobs_present(slim))
print("slim files :", sorted(str(p.relative_to(slim.path)) for p in slim.path.glob("services/*")))
print("sparse cone:", slim.git("sparse-checkout", "list"))
box.remove()
