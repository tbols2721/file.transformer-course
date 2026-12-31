#!/usr/bin/env bash
# From assessment question 10: capture status at entry to cleanup.
trap 'rc=$?; printf "cleanup\n" >&2; exit "$rc"' EXIT; exit 7
