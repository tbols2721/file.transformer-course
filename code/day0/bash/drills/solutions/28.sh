#!/usr/bin/env bash
# From assessment question 7: save the status vector before any command overwrites it.
set +e; (exit 7) | (exit 3) | (exit 0); codes=("${PIPESTATUS[@]}"); printf "%s\n" "${codes[*]}"
