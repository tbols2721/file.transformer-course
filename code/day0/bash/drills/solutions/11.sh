#!/usr/bin/env bash
# The first escaped slash is a literal pattern slash.
v=$1; printf "%s\n" "${v//\//-}"
