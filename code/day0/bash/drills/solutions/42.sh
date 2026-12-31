#!/usr/bin/env bash
# nullglob turns a missing match into zero words.
shopt -s nullglob; for p in "$1"/*.json; do printf "%s\n" "${p##*/}"; done | sort
