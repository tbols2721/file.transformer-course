import sys; sys.path.insert(0, "code/day0/git_teams")  # run from the repository root
from git_sandbox import Sandbox

box = Sandbox.create()
env = box.env()
for name in ("HOME", "GIT_CONFIG_GLOBAL", "GIT_CONFIG_NOSYSTEM", "GIT_AUTHOR_DATE"):
    print(f"{name:20} = {box.clean(env[name])}")
repo = box.init("first")
repo.show("config", "--global", "user.name", "Should Stay In The Sandbox")
repo.show("config", "--show-origin", "--global", "--list")
print("real ~/.gitconfig touched?", "no: the global file is", box.clean(str(box.global_config)))
box.remove()
