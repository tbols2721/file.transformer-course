#!/usr/bin/env bash
set -eu
base=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)
mkdir -p "${base}/work/day0/linux/tmp"
work=$(mktemp -d "$base/work/day0/linux/demo.XXXXXXXX")
trap 'chmod -R u+rwX "$work"; rm -rf -- "$work"' EXIT
cd "$work"
case ${1:-} in
files)
 printf ABCDEF > original; ln original hard; ln -s original soft
 ls -i original hard soft; stat -c '%n type=%F links=%h bytes=%s' original hard soft
 du -B1 original hard; du -l -B1 original hard
 file original soft; touch .hidden 'two words'; find . -maxdepth 1 -type f -name '*words' -print0 | xargs -0 -r stat -c '%n %s'
 find . -maxdepth 1 -type f -size +0c -printf '%f\n' | sort
 find . -type f -name '.hidden' -print; find . -type f -name '.hidden' -delete
 ;;
perms)
 umask 022; touch a; umask 077; touch b; mkdir private
 ls -l a b; stat -c '%a %n' private
 mkdir traverse; printf visible > traverse/item; chmod 400 traverse
 cat traverse/item 2>&1 || :
 chmod 100 traverse; cat traverse/item; printf '\n'; ls traverse 2>&1 || :
 chmod 700 traverse; chmod 400 traverse/item; rm -f traverse/item; test ! -e traverse/item && printf 'read-only file unlinked\n'
 chmod u=rw,g=r,o= a; chgrp "$(id -gn)" a; stat -c '%a %U %G %n' a
 setfacl -m u:65534:r-- a; getfacl --omit-header a
 ;;
env)
 shell_only=local; export COURSE_EXPORTED=child
 bash --noprofile --norc -c 'printf "shell_only=%s exported=%s\n" "${shell_only-unset}" "$COURSE_EXPORTED"'
 COURSE_EXPORTED=one printenv COURSE_EXPORTED; printenv COURSE_EXPORTED
 printf 'COURSE_DOTENV=fixture\n' > .env; set -a; source .env; set +a; printenv COURSE_DOTENV
 env -i PATH=/usr/bin:/bin COURSE_MARKER=owned bash --noprofile --norc -c 'tr "\0" "\n" < /proc/$$/environ | sort'
 unset COURSE_EXPORTED; printenv COURSE_EXPORTED || printf 'unset\n'
 ;;
trace)
 strace -qq -e trace=openat,read,write -o trace.txt /bin/cat /dev/null
 tail -4 trace.txt
 ;;
storage)
 truncate -s 1048576 sparse; stat -c '%n logical=%s blocks=%b' sparse
 fallocate -l 1048576 allocated; stat -c '%n logical=%s blocks=%b' allocated
 printf 'checkpoint\n' > checkpoint; sha256sum checkpoint > SHA256SUMS; sha256sum -c SHA256SUMS
 mkdir source dest; cp checkpoint source/; rsync -a --itemize-changes source/ dest/; cmp source/checkpoint dest/checkpoint && printf 'copy equal\n'
 tar -cf shard.tar source; tar -tf shard.tar; zstd -q shard.tar; zstd -t shard.tar.zst
 ;;
resolution)
 type -a cd printf; function printf() { builtin printf 'function wins\n'; }; printf
 unset -f printf; command -v printf; type -t if
 mkdir bin; printf '#!/bin/sh\nprintf "owned executable\\n"\n' > bin/coursecmd; chmod 700 bin/coursecmd
 PATH="$work/bin:/usr/bin:/bin"; coursecmd; hash -t coursecmd; hash -r
 ;;
limits)
 timeout 0.1 sleep 2 || printf 'timeout status=%s\n' "$?"
 flock lock bash -c 'flock -n lock true || printf "second lock refused\n"'
 nice -n 5 bash -c 'ps -o ni,comm -p "$$"'   # $$ expands in the niced child shell, which execs ps
 ionice -c 3 bash -c 'ionice -p $$'
 ;;
*) printf 'usage: demo.sh files|perms|env|trace|storage|resolution|limits\n' >&2; exit 2;;
esac
