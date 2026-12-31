import sys; sys.path.insert(0, "code/day0/git_teams")  # run from the repository root
from git_sandbox import Sandbox

box = Sandbox.create()
repo = box.init("release")
repo.commit_file("app.py", "version = '1.0.0'\n", "Prepare 1.0.0")
repo.git("tag", "-a", "v1.0.0", "-m", "Release 1.0.0")
repo.git("branch", "release/1.0")                  # cut the release branch at the tag
repo.commit_file("feature.py", "new = True\n", "Start the 1.1 feature")
fix = repo.commit_file("parse.py", "strict = True\n", "Fix a parsing crash")   # fixed on main first

repo.git("switch", "-q", "release/1.0")
repo.show("cherry-pick", "-x", fix)                 # -x records where the fix came from
repo.write("app.py", "version = '1.0.1'\n")
repo.git("commit", "-q", "-am", "Release 1.0.1")
repo.git("tag", "-a", "v1.0.1", "-m", "Release 1.0.1")
repo.graph()
print("\nmessage of the backported fix:")
print(repo.git("log", "-1", "--format=%B", "HEAD~1"))
print("feature.py on release/1.0?", (repo.path / "feature.py").exists())
box.remove()
