#!/usr/bin/env bash
# The longest slash-terminated prefix is the directory component.
printf "%s\n" "${1##*/}"
