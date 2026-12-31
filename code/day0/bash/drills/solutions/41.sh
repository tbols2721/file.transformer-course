#!/usr/bin/env bash
# This measures text occurrence, not parsed pipeline operators.
awk '/^```bash$/ {inside=1; has=0; next} /^```$/ && inside {n+=has; inside=0} inside && index($0,"|") {has=1} END {print n+0}' "$1"
