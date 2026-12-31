"""Section 9: read the three workflow files as data, and check who may assume the plan and deploy roles."""
import sys
from pathlib import Path

import yaml

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP.parent / "enterprise"))              # the enterprise lesson's trust-policy model
import oidc_trust

ACCOUNT, REPO = "123456789012", "acme/notesqa"

for name in ("ci", "plan", "deploy"):
    text = (APP / "workflows" / f"{name}.yml").read_text()
    wf = yaml.safe_load(text)
    triggers = wf[True] if True in wf else wf["on"]             # YAML reads the bare key `on` as the boolean True
    steps = [s for job in wf["jobs"].values() for s in job["steps"]]
    roles = [s["with"]["role-to-assume"].split("/")[-1] for s in steps if "configure-aws-credentials" in s.get("uses", "")]
    commands = [s["run"].split("terraform")[-1].split()[0] for s in steps if "terraform -chdir" in s.get("run", "")]
    print(f"{name}.yml")
    print(f"   runs on           : {sorted(triggers)}")
    print(f"   id-token          : {wf['permissions'].get('id-token', 'not requested')}")
    print(f"   role assumed      : {roles or 'none (no AWS access)'}")
    print(f"   terraform commands: {commands or 'none'}")
    print(f"   environments      : {[job.get('environment') for job in wf['jobs'].values() if job.get('environment')] or 'none'}")
    print(f"   stored AWS keys   : {'FOUND' if 'AWS_SECRET_ACCESS_KEY' in text or 'aws-secret-access-key' in text else 'none'}")

plan_trust = oidc_trust.github_trust_policy(ACCOUNT, [oidc_trust.subject(REPO, "pull_request")])
deploy_trust = oidc_trust.github_trust_policy(ACCOUNT, [oidc_trust.subject(REPO, "environment:prod")])
provider = oidc_trust.provider_arn(ACCOUNT)
tokens = [
    ("pull request in acme/notesqa", oidc_trust.example_claims(REPO, "pull_request", event_name="pull_request")),
    ("deploy job, environment prod", oidc_trust.example_claims(REPO, "environment:prod")),
    ("push to main, no environment", oidc_trust.example_claims(REPO, "ref:refs/heads/main")),
    ("another repository's prod job", oidc_trust.example_claims("mallory/notesqa", "environment:prod")),
]
print()
print(f"{'token from':<32}{'plan role':<12}{'deploy role'}")
for label, claims in tokens:
    p = oidc_trust.check_claims(plan_trust, claims, provider).allowed
    d = oidc_trust.check_claims(deploy_trust, claims, provider).allowed
    print(f"{label:<32}{'ALLOW' if p else 'refuse':<12}{'ALLOW' if d else 'refuse'}")
print()
print("audit, plan role  :", oidc_trust.audit_trust_policy(plan_trust) or "no findings")
print("audit, deploy role:", oidc_trust.audit_trust_policy(deploy_trust) or "no findings")
wide = oidc_trust.github_trust_policy(ACCOUNT, ["repo:acme/*"], operator="StringLike")
print("audit, a wide role:", oidc_trust.audit_trust_policy(wide))
