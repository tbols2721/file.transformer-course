#!/usr/bin/env bash
set -Eeuo pipefail
printf '# Bash practice report\n\n'
printf 'Host: %s\n' "$(hostname)"
cat <<'REPORT'
Question: did argument boundaries survive?
Evidence: attach the drill check output.
Limitation: a passing fixture is not a proof for every input.
REPORT
