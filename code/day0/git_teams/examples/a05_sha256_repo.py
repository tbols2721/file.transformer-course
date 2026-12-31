import hashlib
import sys; sys.path.insert(0, "code/day0/git_teams")  # run from the repository root
from git_sandbox import Sandbox, blob_id

box = Sandbox.create()
repo = box.init("modern", "--object-format=sha256")
print("object format:", repo.git("rev-parse", "--show-object-format"))
repo.write("greeting.txt", "hello\n")
print("git says     :", repo.git("hash-object", "greeting.txt"))
print("by hand      :", blob_id(b"hello\n", "sha256"))
print("hex digits   :", len(blob_id(b"hello\n", "sha256")), "vs", len(blob_id(b"hello\n")), "for sha1")
box.remove()
