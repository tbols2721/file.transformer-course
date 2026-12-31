#!/usr/bin/env bash
# Suffix matching leaves internal .pt text unchanged.
for file in "$@"; do printf "%s\n" "${file%.pt}"; done
