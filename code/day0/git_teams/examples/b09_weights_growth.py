import hashlib, random
import sys; sys.path.insert(0, "code/day0/git_teams")  # run from the repository root
from git_sandbox import Sandbox

def object_bytes(repo):
    return sum(p.stat().st_size for p in (repo.git_dir / "objects").rglob("*") if p.is_file())

box = Sandbox.create()
repo = box.init("weights")
rng = random.Random(0)
pointers = []
print("commit  object store after commit")
for step in range(1, 4):
    weights = rng.randbytes(1_048_576)                 # 1 MiB of "trained" numbers
    (repo.path / "model.bin").write_bytes(weights)
    repo.git("add", "model.bin")
    repo.git("commit", "-q", "-m", f"Checkpoint {step}")
    print(f"  {step}     {object_bytes(repo):>9,} bytes")
    oid = hashlib.sha256(weights).hexdigest()
    pointers.append(f"version https://git-lfs.github.com/spec/v1\noid sha256:{oid}\nsize {len(weights)}\n")

repo.git("gc", "-q")
pack = dict(l.split(": ") for l in repo.git("count-objects", "-v").splitlines())
print("after git gc, size-pack:", pack["size-pack"], "KiB")
print("\nwhat an LFS pointer file for checkpoint 3 would contain instead:")
print(pointers[-1], end="")
print("pointer size:", len(pointers[-1].encode()), "bytes")
box.remove()
