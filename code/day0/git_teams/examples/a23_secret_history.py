import sys; sys.path.insert(0, "code/day0/git_teams")  # run from the repository root
from git_sandbox import Sandbox

FAKE = "FAKE-KEY-0000-for-teaching-only"        # not a real credential
box = Sandbox.create()
repo = box.init("leak")
repo.commit_file("app.py", "print('hi')\n", "Start")
repo.commit_file(".env", f"API_KEY={FAKE}\n", "Add local settings")
repo.git("rm", "-q", ".env")
repo.git("commit", "-q", "-m", "Remove .env")
print("today's files:", repo.git("ls-files").split())
print("\nbut every commit is still reachable, and so is the blob:")
repo.graph()
for commit in repo.git("rev-list", "--all").split():
    hit = repo.git("grep", "-l", "API_KEY", commit, check=False)
    print(commit[:7], "contains:", hit.replace(commit + ":", "") or "-")
print("\nanyone with a clone can read it:", repo.git("show", "HEAD~1:.env"))
box.remove()
