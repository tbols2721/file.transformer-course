#!/usr/bin/env bash
# Do not lose the final assigned fragment when read returns EOF status.
n=0; while IFS= read -r line || [[ -n $line ]]; do n=$((n+1)); done; printf "%s\n" "$n"
