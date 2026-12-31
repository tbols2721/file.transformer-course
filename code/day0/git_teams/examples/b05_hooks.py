import os, sys; sys.path.insert(0, "code/day0/git_teams")  # run from the repository root
from git_sandbox import Sandbox

PRE_COMMIT = f"""#!{sys.executable}
# Client-side pre-commit hook: refuse staged lines that look like a secret.
import re, subprocess, sys
staged = subprocess.run(["git", "diff", "--cached", "-U0"], capture_output=True, text=True).stdout
hits = [l for l in staged.splitlines() if l.startswith("+") and re.search(r"FAKE-KEY-", l)]
if hits:
    print("pre-commit: refusing a staged secret:", hits[0][1:])
    sys.exit(1)
"""
PRE_RECEIVE = f"""#!{sys.executable}
# Server-side pre-receive hook: the same rule, applied to every pushed commit.
import subprocess, sys
for line in sys.stdin:                       # one line per updated ref: old new refname
    old, new, ref = line.split()
    span = new if set(old) == {{"0"}} else f"{{old}}..{{new}}"
    commits = subprocess.run(["git", "rev-list", span], capture_output=True, text=True).stdout.split()
    for c in commits:
        diff = subprocess.run(["git", "show", c], capture_output=True, text=True).stdout
        if "FAKE-KEY-" in diff:
            print(f"pre-receive: commit {{c[:7]}} on {{ref}} contains a secret; push refused")
            sys.exit(1)
"""

def install(repo, name, text):
    hook = repo.git_dir / "hooks" / name
    hook.write_text(text)
    os.chmod(hook, 0o755)          # Git runs a hook only if it is executable

box = Sandbox.create()
server = box.bare("server.git")
install(server, "pre-receive", PRE_RECEIVE)
dev = box.init("dev")
install(dev, "pre-commit", PRE_COMMIT)
dev.commit_file("app.py", "print('hi')\n", "Start")
dev.git("remote", "add", "origin", str(server.path))
dev.git("push", "-q", "origin", "main")

print("1. the client hook stops an ordinary commit:")
dev.write("settings.py", "KEY = 'FAKE-KEY-1234'\n")
dev.git("add", "settings.py")
dev.show("commit", "-m", "Add settings", check=False)

print("\n2. anyone can skip client hooks:")
dev.show("commit", "--no-verify", "-q", "-m", "Add settings anyway")

print("\n3. the server hook still refuses the push:")
dev.show("push", "origin", "main", check=False)
print("\nserver main is unchanged:", server.git("log", "--format=%s", "main").splitlines())
box.remove()
