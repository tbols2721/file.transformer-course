#!/usr/bin/env bash
# From prereq/linux/assessments/01_bash.md question 5: validate before arithmetic.
[[ $1 =~ ^[0-9]{1,6}$ ]] || exit 64; printf "%s\n" "$((10#$1))"
