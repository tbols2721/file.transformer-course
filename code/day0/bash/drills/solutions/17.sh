#!/usr/bin/env bash
# Empty IFS and read -r protect distinct data properties.
while IFS= read -r line || [[ -n $line ]]; do printf "<%s>\n" "$line"; done
