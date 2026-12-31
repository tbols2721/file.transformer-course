import sys; sys.path.insert(0, "code/day0/git_teams")  # run from the repository root
from git_sandbox import Sandbox
from team_rules import owners_for

CODEOWNERS = """\
# Lines are read top to bottom; the LAST matching line wins.
*                     @acme/platform
*.py                  @acme/python-reviewers
/infra/               @acme/sre
/infra/modules/iam/   @acme/security @acme/sre
docs/*                @acme/writers
**/migrations         @acme/dba
/models/weights.md
"""
box = Sandbox.create()
repo = box.init("owners")
repo.write(".github/CODEOWNERS", CODEOWNERS)
repo.commit_file("README.md", "hi\n", "Start")
repo.git("add", ".github/CODEOWNERS")
repo.git("commit", "-q", "-m", "Add CODEOWNERS")

text = repo.read(".github/CODEOWNERS")
for path in ["README.md", "train.py", "infra/main.tf", "infra/modules/iam/role.tf",
             "infra/scripts/plan.py", "docs/intro.md", "docs/api/auth.md",
             "app/db/migrations/0001.sql", "models/weights.md"]:
    owners, line = owners_for(path, text)
    print(f"{path:28} line {line}: {' '.join(owners) or '(no owners)'}")

print("\nreviewers a pull request would need, from its changed files:")
repo.git("switch", "-q", "-c", "change-iam")
repo.commit_file("infra/modules/iam/role.tf", "# role\n", "Tighten the role")
repo.commit_file("train.py", "lr = 0.1\n", "Tune lr")
changed = repo.git("diff", "--name-only", "main...change-iam").splitlines()
needed = sorted({o for p in changed for o in owners_for(p, text)[0]})
print(changed, "->", needed)
box.remove()
