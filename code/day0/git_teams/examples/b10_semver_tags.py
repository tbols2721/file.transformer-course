import sys; sys.path.insert(0, "code/day0/git_teams")  # run from the repository root
from git_sandbox import Sandbox
from team_rules import version_key

box = Sandbox.create()
repo = box.init("versions")
for n, tag in enumerate(["v0.9.0", "v1.0.0-rc.1", "v1.0.0", "v1.2.0", "v1.10.0"]):
    repo.commit_file("VERSION", tag + "\n", f"Release {tag}")
    repo.git("tag", "-a", tag, "-m", f"Release {tag}")
print("git tag (plain text order)     :", repo.git("tag").split())
print("git tag --sort=v:refname       :", repo.git("tag", "--sort=v:refname").split())
print("with versionsort.suffix=-      :",
      repo.git("-c", "versionsort.suffix=-", "tag", "--sort=v:refname").split())
print("SemVer 2.0.0 precedence (ours) :", sorted(repo.git("tag").split(), key=version_key))
print("\ngit describe on a later commit:")
repo.commit_file("x.py", "1\n", "Work after 1.10.0")
print(repo.git("describe", "--tags"))
box.remove()
