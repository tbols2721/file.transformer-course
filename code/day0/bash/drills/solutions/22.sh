#!/usr/bin/env bash
# Control flow observes arithmetic status, not an output string.
for n in "$@"; do if ((n % 2 == 0)); then printf "%s\n" "$n"; fi; done
