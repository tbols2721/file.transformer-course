#!/usr/bin/env bash
# The final parameter number is itself expanded by indirection.
printf "%s\n" "${!#}"
