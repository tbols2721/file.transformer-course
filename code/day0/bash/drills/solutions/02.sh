#!/usr/bin/env bash
# Quoted at-sign preserves the argument vector, including empty fields.
printf "%s\n" "$@"
