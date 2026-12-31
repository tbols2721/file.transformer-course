#!/usr/bin/env bash
# An array represents argv without a second parser.
a=("$@"); a+=(--cpu); printf "%s\n" "${a[@]}"
