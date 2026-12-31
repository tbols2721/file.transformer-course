#!/usr/bin/env bash
# Count commands as fenced entries, not physical lines.
awk '/^```bash$/ {n++} END {print n+0}' "$1"
