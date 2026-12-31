#!/usr/bin/env bash
# This validates representation, not calendar validity; declare that limit.
[[ $1 =~ ^[0-9]{8}$ && $2 =~ ^[0-9]{1,6}$ ]] || exit 64; printf -v name "run-%s-seed%s" "$1" "$2"; printf "%s\n" "$name"
