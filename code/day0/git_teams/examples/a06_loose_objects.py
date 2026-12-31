import zlib
import sys; sys.path.insert(0, "code/day0/git_teams")  # run from the repository root
from git_sandbox import Sandbox, loose_path, read_object, parse_tree

box = Sandbox.create()
repo = box.init("objects")
repo.write("greeting.txt", "hello\n")
repo.write("src/app.py", "print('hi')\n")
repo.git("add", ".")
repo.git("commit", "-q", "-m", "First snapshot")

blob = repo.git("rev-parse", "HEAD:greeting.txt")
path = loose_path(repo, blob)
print("blob file    :", path.relative_to(repo.path))
print("on disk      :", len(path.read_bytes()), "compressed bytes")
print("inflated     :", zlib.decompress(path.read_bytes()))

tree = repo.git("rev-parse", "HEAD^{tree}")
kind, size, body = read_object(repo, tree)
print("\ntree", tree[:7], "read by Python:")
for mode, name, oid in parse_tree(body):
    print(f"  {mode:>6} {name:14} {oid[:7]}")
repo.show("cat-file", "-p", "HEAD^{tree}")

kind, size, body = read_object(repo, repo.git("rev-parse", "HEAD"))
print("\ncommit read by Python (", kind, size, "bytes ):")
print(body.decode().rstrip())
repo.show("cat-file", "-p", "HEAD")
box.remove()
