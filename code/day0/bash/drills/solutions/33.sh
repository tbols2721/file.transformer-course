#!/usr/bin/env bash
# mapfile creates one array element per record, not per word.
mapfile -t rows; printf "%s\n" "${#rows[@]}"
