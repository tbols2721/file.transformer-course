import sys; sys.path.insert(0, "code/day0/git_teams")  # run from the repository root
from git_sandbox import Sandbox

box = Sandbox.create()
repo = box.init("areas")

print("1. write notes.txt in the editor (working tree only)")
repo.write("notes.txt", "draft one\n")
repo.areas("notes.txt")
repo.show("status", "--short")

print("\n2. git add notes.txt (copy the working version into the index)")
repo.git("add", "notes.txt")
repo.areas("notes.txt")
repo.show("status", "--short")

print("\n3. git commit (save the index as a snapshot; HEAD now has it)")
repo.git("commit", "-q", "-m", "Add notes")
repo.areas("notes.txt")
repo.show("status", "--short")

print("\n4. edit, add, then edit again: three different versions at once")
repo.write("notes.txt", "draft two\n")
repo.git("add", "notes.txt")
repo.write("notes.txt", "draft three\n")
repo.areas("notes.txt")
repo.show("status", "--short")
box.remove()
