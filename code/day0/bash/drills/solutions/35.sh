#!/usr/bin/env bash
# A descriptor is an open connection, independent of its original pathname.
exec 3<"$1"; n=0; while IFS= read -r line <&3 || [[ -n $line ]]; do n=$((n+1)); done; exec 3<&-; printf "%s\n" "$n"
