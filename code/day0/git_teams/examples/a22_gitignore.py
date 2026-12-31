import sys; sys.path.insert(0, "code/day0/git_teams")  # run from the repository root
from git_sandbox import Sandbox

box = Sandbox.create()
repo = box.init("ignore")
# four sources of ignore rules, from lowest to highest precedence
box.global_config.write_text(f"[core]\n\texcludesFile = {box.root / 'global-ignore'}\n")
(box.root / "global-ignore").write_text("*.log\n")                 # your machine (core.excludesFile)
(repo.git_dir / "info" / "exclude").write_text("scratch/\n")      # this clone only, never shared
repo.write(".gitignore", "*.pt\n!tiny.pt\nweights/\n/build\n")    # shared with the team
repo.write("data/.gitignore", "!keep.log\n")                       # closer file beats parent rules

paths = ["train.log", "data/keep.log", "scratch/a.txt", "model.pt", "tiny.pt",
         "weights/tiny.pt", "build/out.o", "src/build/out.o", "src/app.py"]
for path in paths:
    repo.write(path, "x\n")
print(f"{'path':16} {'verdict':8} deciding rule (file:line:pattern)")
for path in paths:
    ignored = box.run(["git", "check-ignore", "-q", "--no-index", path], cwd=repo.path,
                      check=False).returncode == 0
    rule = repo.git("check-ignore", "-v", "--no-index", path, check=False).split("\t")[0]
    print(f"{path:16} {'IGNORED' if ignored else 'kept':8} {rule or '(no rule matches)'}")

print("\nignore rules never touch a file that is already tracked:")
repo.git("add", "-f", "model.pt")
repo.git("commit", "-q", "-m", "Accidentally track a weight")
repo.write("model.pt", "changed\n")
repo.show("status", "--short", "model.pt")
repo.show("rm", "--cached", "-q", "model.pt")
repo.show("status", "--short", "model.pt")
print("file still on disk:", (repo.path / "model.pt").exists())
box.remove()
