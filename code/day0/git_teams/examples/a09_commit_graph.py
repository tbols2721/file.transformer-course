import sys; sys.path.insert(0, "code/day0/git_teams")  # run from the repository root
from git_sandbox import Sandbox

box = Sandbox.create()
repo = box.init("graph")
repo.commit_file("data.csv", "x\n1\n", "Add data")
repo.commit_file("data.csv", "x\n1\n2\n", "Add a second row")
print("graph before:")
repo.graph()

repo.write("data.csv", "x\n1\n2\n3\n")
repo.git("add", "data.csv")
repo.show("commit", "-m", "Add a third row")
print("\ngraph after:")
repo.graph()

print("\nfollow the parent pointers by hand:")
oid = repo.git("rev-parse", "HEAD")
while True:
    body = repo.git("cat-file", "-p", oid)
    parents = [line.split()[1] for line in body.splitlines() if line.startswith("parent ")]
    print(oid[:7], body.splitlines()[-1], "-> parents:", [p[:7] for p in parents])
    if not parents:
        break
    oid = parents[0]
box.remove()
