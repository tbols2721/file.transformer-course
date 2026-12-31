#!/usr/bin/env bash
# The colon makes the default apply to empty as well as unset.
printf "%s\n" "${1:-runs/36}"
