import sys; sys.path.insert(0, "code/day0/git_teams")  # run from the repository root
from git_sandbox import Sandbox

box = Sandbox.create()
box.run(["git", "init", "-b", "main", "demo"])
repo = box.init("demo")          # running init again on the same folder is safe
top = sorted(p.name for p in repo.git_dir.iterdir())
print("inside .git:", top)
print("HEAD file  :", (repo.git_dir / "HEAD").read_text().strip())
objects = [p for p in (repo.git_dir / "objects").rglob("*") if p.is_file()]
print("object files so far:", len(objects))
repo.show("status")
box.remove()
