#!/usr/bin/env bash
set -eu
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)
mkdir -p "${root}/work/day0/linux/tmp"
work=$(mktemp -d "$root/work/day0/linux/startup.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
for context in login interactive plain; do
 case $context in login) args=(-lc);; interactive) args=(-ic);; plain) args=(--noprofile --norc -c);; esac
 strace -qq -e trace=openat -o "$work/$context" bash "${args[@]}" ':' 2>/dev/null
 printf '%s startup opens:\n' "$context"
 awk '/openat.*(\/etc\/profile|\/etc\/bash.bashrc|\/\.profile"|\/\.bash_profile"|\/\.bashrc")/ {print}' "$work/$context"
done
printf 'printf "BASH_ENV read\\n"\n' > "$work/env"
BASH_ENV="$work/env" bash --noprofile --norc -c ':'
printf 'calling shell tty: '; tty || true
script -q -c 'tty; stty size; locale charmap' /dev/null
