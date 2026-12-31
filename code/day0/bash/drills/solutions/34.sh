#!/usr/bin/env bash
# A command-local IFS does not change later argument splitting.
IFS=: read -r a b c <<< "$1"; printf "%s\n" "$a" "$b" "$c"
