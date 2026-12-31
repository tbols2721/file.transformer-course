#!/usr/bin/env bash
# Shared functions; sourcing deliberately does not change caller options.
log() { printf '%(%FT%T%z)T %s\n' -1 "$*" >&2; }
die() { printf 'error: %s\n' "$*" >&2; exit 64; }
require() { command -v "$1" >/dev/null 2>&1 || die "missing command: $1"; }
show() { printf '+ '; printf '%q ' "$@"; printf '\n'; }
small_uint() { [[ $1 =~ ^[0-9]{1,6}$ ]] && ((10#$1 > 0)); }
