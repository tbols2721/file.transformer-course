import sys; sys.path.insert(0, "code/day0/git_teams")  # run from the repository root
from git_sandbox import Sandbox
from team_rules import parse_commit_message, bump_for, bump

for msg in ["fix(parser): handle empty lines",
            "feat: add a --dry-run flag",
            "feat(api)!: remove the v1 endpoint",
            "Updated stuff"]:
    try:
        print(f"{msg:38} -> {parse_commit_message(msg)}")
    except ValueError as err:
        print(f"{msg:38} -> rejected: {err}")

box = Sandbox.create()
repo = box.init("changelog")
repo.commit_file("a.py", "1\n", "feat: first public version")
repo.git("tag", "-a", "v1.4.2", "-m", "Release 1.4.2")
repo.commit_file("a.py", "2\n", "fix: close the file after reading")
repo.commit_file("b.py", "1\n", "feat(cli): add --quiet")
last = repo.git("describe", "--tags", "--abbrev=0")
raw = repo.git("log", "-z", "--format=%B", f"{last}..HEAD")
messages = [m.strip("\n") for m in raw.split("\0") if m.strip("\n")]
level = bump_for(messages)
print(f"\nsince {last}: {messages}")
print(f"implied bump: {level} -> next version {bump(last.lstrip('v'), level)}")
box.remove()
