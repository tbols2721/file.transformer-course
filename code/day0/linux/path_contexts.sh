#!/usr/bin/env bash
set -eu
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)
mkdir -p "${root}/work/day0/linux/tmp"
work=$(mktemp -d "$root/work/day0/linux/path.XXXXXXXX")
cleanup() { tmux -S "$work/socket" kill-server 2>/dev/null || true; rm -rf -- "$work"; }
trap cleanup EXIT
printf 'noninteractive inherited: '; bash --noprofile --norc -c 'printf "%s\n" "$PATH"'
printf 'login: '; bash -lc 'printf "%s\n" "$PATH"'
printf 'interactive nonlogin: '; bash -ic 'printf "%s\n" "$PATH"' 2>/dev/null
printf 'ssh localhost: '; ssh -F /dev/null -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=3 localhost 'printf "%s\n" "$PATH"' || true
# A private server avoids changing an existing tmux environment/session.
tmux -S "$work/socket" -f /dev/null new-session -d "printf '%s\\n' \"\$PATH\" > '$work/path'; sleep 3"
for ((i=0;i<30;i++)); do [[ -s "$work/path" ]] && break; sleep .1; done
printf 'new private tmux: '; cat "$work/path"
printf 'cron-like clean control (not actual cron): '; env -i HOME="$HOME" PATH=/usr/bin:/bin /bin/sh -c 'printf "%s\n" "$PATH"'
printf 'actual user timer: '; cat "$root/work/day0/linux/path-timer.txt"
