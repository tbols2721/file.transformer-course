#!/usr/bin/env bash
set -Eeuo pipefail
# Poll a local regular log with a bounded deadline and capped backoff.
(($# == 3)) || { echo 'Usage: watcher.sh FILE FIXED_TEXT SECONDS' >&2; exit 64; }
[[ $3 =~ ^[1-9][0-9]{0,3}$ ]] || exit 64
start=$SECONDS; delay=1
until grep -Fq -- "$2" "$1" 2>/dev/null; do
    remaining=$(( $3 - (SECONDS - start) ))
    ((remaining > 0)) || exit 124
    nap=$delay; ((nap <= remaining)) || nap=$remaining
    sleep "$nap"
    if ((delay < 8)); then delay=$((delay * 2)); fi
done
printf 'matched\n'
