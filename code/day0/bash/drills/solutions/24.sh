#!/usr/bin/env bash
# Check zero arguments because printf with only a format still prints once.
shift 2; if (($#)); then printf "%s\n" "$@"; fi
