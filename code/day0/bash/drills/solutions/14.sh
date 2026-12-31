#!/usr/bin/env bash
# Negative array indices are available on this Bash runtime.
a=("$@"); printf "%s\n" "${a[-1]}"
