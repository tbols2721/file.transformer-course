#!/usr/bin/env bash
# comm requires the same sort convention on both streams.
comm -12 <(sort -u -- "$1") <(sort -u -- "$2")
