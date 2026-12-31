#!/usr/bin/env bash
# Parameter trimming removes the longest prefix ending in slash.
printf "%s\n" "${REPO##*/}"
