#!/usr/bin/env bash
# A substring is an expansion, not a subprocess.
printf "%s\n" "${1:2:3}"
