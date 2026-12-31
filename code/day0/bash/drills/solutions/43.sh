#!/usr/bin/env bash
# NUL framing supports newlines in filenames; producer status needs a separate policy.
n=0; while IFS= read -r -d "" p; do n=$((n+1)); done < <(find "$1" -maxdepth 1 -type f -print0); printf "%s\n" "$n"
