import sys; sys.path.insert(0, "code/day0/git_teams")  # run from the repository root
from git_sandbox import Sandbox

def build(box, name):
    repo = box.init(name)
    repo.commit_file("app.py", "v1\n", "Start")
    repo.git("switch", "-q", "-c", "feature")
    repo.commit_file("f1.py", "1\n", "WIP")
    repo.commit_file("f2.py", "2\n", "Fix typo")
    repo.commit_file("f3.py", "3\n", "Add tests")
    repo.git("switch", "-q", "main")
    repo.commit_file("docs.md", "d\n", "Docs")
    return repo

box = Sandbox.create()
for method in ("merge commit", "squash", "rebase"):
    repo = build(box, method.replace(" ", "-"))
    tip = repo.git("rev-parse", "feature")
    if method == "merge commit":
        repo.git("merge", "--no-ff", "--no-edit", "feature")
    elif method == "squash":
        repo.git("merge", "--squash", "feature")
        repo.git("commit", "-q", "-m", "Add feature (#12)")
    else:
        repo.git("rebase", "-q", "main", "feature")
        repo.git("switch", "-q", "main")
        repo.git("merge", "-q", "--ff-only", "feature")
    ancestor = box.run(["git", "merge-base", "--is-ancestor", tip, "main"],
                       cwd=repo.path, check=False).returncode == 0
    print(f"== {method}: original feature tip is an ancestor of main: {ancestor}")
    repo.graph("main")
    print("files on main:", repo.git("ls-files").split(), "\n")
box.remove()
