import hashlib
import sys; sys.path.insert(0, "code/day0/git_teams")  # run from the repository root
from git_sandbox import Sandbox

content = b"hello\n"                                  # 6 bytes: h e l l o newline
header = b"blob " + str(len(content)).encode() + b"\0"
store = header + content
print("stored bytes :", store)
print("by hand sha1 :", hashlib.sha1(store).hexdigest())

box = Sandbox.create()
repo = box.init("hash")
repo.write("greeting.txt", "hello\n")
print("git says     :", repo.git("hash-object", "greeting.txt"))
print("one byte more:", repo.git("hash-object", "--stdin", stdin="hello!\n"))
box.remove()
