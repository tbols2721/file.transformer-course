import sys; sys.path.insert(0, "code/day0/git_teams")  # run from the repository root
from git_sandbox import Sandbox, read_object

box = Sandbox.create()
keys = box.root / "keys"                       # a throwaway key, never in your ~/.ssh
keys.mkdir()
box.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", "ada@example.invalid",
         "-f", str(keys / "signing")])
public = (keys / "signing.pub").read_text().split()
(keys / "allowed_signers").write_text(f"ada@example.invalid {public[0]} {public[1]}\n")

repo = box.init("signed")
repo.git("config", "gpg.format", "ssh")                         # repository-local settings
repo.git("config", "user.signingKey", str(keys / "signing"))
repo.git("config", "gpg.ssh.allowedSignersFile", str(keys / "allowed_signers"))

repo.write("a.txt", "signed content\n")
repo.git("add", "a.txt")
repo.git("commit", "-q", "-S", "-m", "A signed commit")
repo.commit_file("b.txt", "unsigned\n", "An unsigned commit")

print("%G? = signature status (G good, N none), %GS = signer")
print(repo.git("log", "--format=%G? %GS | %s"))
kind, size, body = read_object(repo, repo.git("rev-parse", "HEAD~1"))
header_lines = body.decode().splitlines()
print("\nthe signature lives inside the commit object:")
print("\n".join(header_lines[:4]))
print("   ... (signature lines) ...")
ok = box.run(["git", "verify-commit", "HEAD~1"], cwd=repo.path, check=False)
print("\ngit verify-commit HEAD~1 -> exit", ok.returncode, "|", ok.stderr.split(" with ")[0])

print("\nrewriting the commit (here: a new message) drops the signature:")
repo.git("switch", "-q", "--detach", "HEAD~1")
repo.git("commit", "-q", "--amend", "-m", "A signed commit, reworded")
print(repo.git("log", "-1", "--format=%G? | %s"))
box.remove()
