#!/usr/bin/env bash
# Safe default: help-only. Live mode requires observed delete_repo scope.
set -euo pipefail
export GH_PROMPT_DISABLED=1 GH_PAGER=cat
# A caller's repository-routing variables must never redirect scratch mutations.
unset GIT_DIR GIT_WORK_TREE GIT_INDEX_FILE GIT_COMMON_DIR GIT_OBJECT_DIRECTORY GIT_ALTERNATE_OBJECT_DIRECTORIES

mode=${1:---help-only}
commands=('auth login' 'auth status' 'auth setup-git' 'repo create' 'repo clone' 'repo view' 'repo edit' 'repo delete' 'repo fork' 'repo deploy-key add' 'label create' 'issue create' 'issue list' 'issue view' 'issue close' 'pr create' 'pr view' 'pr checks' 'pr review' 'pr merge' 'pr ready' 'release create' 'release view' 'gist create' 'gist delete' 'api' 'run list' 'run view' 'secret set' 'secret list' 'secret delete' 'search code' 'extension list' 'extension install' 'ssh-key add')
help_only() {
  for command in "${commands[@]}"; do
    read -r -a argv <<< "$command"
    printf '\n$ gh %s --help\n' "$command"
    gh "${argv[@]}" --help
  done
}
if [[ "$mode" == --help-only ]]; then help_only; exit 0; fi
[[ "$mode" == --live ]] || { echo 'Usage: gh_drill.sh [--help-only|--live]'; exit 2; }
status=$(gh auth status 2>&1)
printf '%s\n' "$status"
if [[ "$status" != *"'delete_repo'"* ]]; then
  echo 'FALLBACK: delete_repo scope not observed; created no remote objects.'
  help_only
  exit 0
fi
account=$(gh api user --jq .login)
[[ "$account" == learner ]] || { echo 'Unexpected account; no remote changes.'; exit 2; }
repo="$account/day0-git-drill-$(date +%F)"
# Prove absence by HTTP 404, not by accepting any connection failure.
preflight=$(gh api "repos/$repo" 2>&1) && { echo 'Name already exists; refusing to reuse or delete it.'; exit 2; }
[[ "$preflight" == *'HTTP 404'* ]] || { echo 'Cannot prove name absent.'; exit 2; }
scratch=$(mktemp -d /tmp/day0-gh-XXXXXX)
created=0
cleanup() {
  original=$?
  trap - EXIT
  if [[ "$created" == 1 ]]; then
    gh repo delete "$repo" --yes || { echo "CLEANUP FAILED: $repo"; exit 1; }
    set +e
    proof=$(gh repo view "$repo" 2>&1); view_status=$?
    api_proof=$(gh api "repos/$repo" 2>&1); api_status=$?
    set -e
    printf '$ gh repo view %s\n%s\nexit=%s\n' "$repo" "$proof" "$view_status"
    if [[ $view_status == 0 || $api_status == 0 || "$api_proof" != *'HTTP 404'* ]]; then
      echo 'DELETION UNPROVEN'; exit 1
    fi
    echo 'PROOF: successful deletion followed by view failure and API HTTP 404.'
  fi
  echo "Local scratch retained: $scratch"
  exit "$original"
}
trap cleanup EXIT
cd "$scratch"
git init -q -b main
git config user.name Day0
git config user.email day0@example.invalid
git config commit.gpgsign false
git config core.hooksPath /dev/null
git config credential.helper ''
git config --add credential.helper '!gh auth git-credential' 
printf 'Disposable research fixture\n' > README.md
git add README.md
git commit -qm 'docs: fixture [work/day0/]'
# Mark cleanup responsibility before request: ambiguous network responses are
# handled by cleanup, not silently abandoned. Preflight proved name absent.
created=1
gh repo create "$repo" --private --source=. --remote=drill --push --disable-wiki
gh repo view "$repo" --json nameWithOwner,isPrivate
gh repo edit "$repo" --description 'Disposable Day 0 CLI rehearsal'
gh repo clone "$repo" "$scratch/clone"
gh label create research --repo "$repo" --color 0075ca
issue=$(gh issue create --repo "$repo" --title 'Record fixture evidence' --body 'Use work/day0/ for reproducible evidence.' --label research)
gh issue list --repo "$repo"
# Explicit fields: the default view requests classic project cards, which the API now rejects.
gh issue view "$issue" --json number,title,state,labels,url
git switch -c evidence
printf 'metric=1\n' > result.txt
git add result.txt
git commit -qm 'research: record fixture [work/day0/]'
git push -u drill evidence
pr=$(gh pr create --repo "$repo" --base main --head evidence --draft --fill)
gh pr view "$pr" --json number,title,state,isDraft,baseRefName,headRefName,url
gh pr checks "$pr" || echo 'No checks configured in this disposable fixture.'
gh pr review "$pr" --comment --body 'Self-review rehearsal: fixture evidence inspected; not an independent approval.'
gh pr ready "$pr"
gh pr merge "$pr" --squash --delete-branch
gh issue close "$issue"
gh api --paginate "repos/$repo/issues?state=all&per_page=100" --jq '.[].number'
gh run list --repo "$repo"
printf 'harmless-fixture\n' | gh secret set DAY0_FIXTURE --repo "$repo"
gh secret list --repo "$repo"
gh secret delete DAY0_FIXTURE --repo "$repo"
git fetch drill main
git tag -a results-v1 drill/main -m 'fixture evidence'
git push drill refs/tags/results-v1
tar -czf "$scratch/results.tar.gz" result.txt
gh release create results-v1 "$scratch/results.tar.gz" --repo "$repo" --verify-tag --title 'Fixture results' --notes 'Disposable fixture; no scientific claim.'
gh release view results-v1 --repo "$repo"
# Gists and forks are outside this repository's lifecycle. Help-only by design.
gh gist create --help
gh repo fork --help
gh search code result --repo "$repo" --limit 5 || echo 'Search not indexed yet.'
