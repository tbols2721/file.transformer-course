import sys; sys.path.insert(0, "code/day0/git_teams")  # run from the repository root
from git_sandbox import Sandbox

box = Sandbox.create()
lib = box.init("tokenizer-lib")
lib.commit_file("tok.py", "def split(s): return s.split()\n", "Tokenizer v1")

app = box.init("app")
app.commit_file("main.py", "import tok\n", "Start app")
# Git refuses local-path submodules by default (protocol.file.allow); allow it for one command.
app.git("-c", "protocol.file.allow=always", "submodule", "add", "-q", "../tokenizer-lib", "vendor/tok")
app.git("commit", "-q", "-m", "Add tokenizer as a submodule")
print(".gitmodules:")
print(app.read(".gitmodules"))
print("the tree stores ONE commit ID for the whole submodule (mode 160000):")
app.show("ls-tree", "-r", "HEAD")
print("lib commit:", lib.git("rev-parse", "HEAD")[:12])

app.git("subtree", "add", "-q", "--prefix=third_party/tok", str(lib.path), "main", "--squash")
print("\nsubtree: the library's files are copied into ordinary trees:")
app.show("ls-tree", "-r", "--name-only", "HEAD", "third_party")
box.remove()
