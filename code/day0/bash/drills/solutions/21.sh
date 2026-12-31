#!/usr/bin/env bash
# Anchors require the whole string to match.
[[ $1 =~ ^run-([0-9]+)$ ]] || exit 64; printf "%s\n" "${BASH_REMATCH[1]}"
