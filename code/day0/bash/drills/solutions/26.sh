#!/usr/bin/env bash
# From assessment questions 9/11: data is provisional until producer success.
produce() { printf partial; return 7; }; if value=$(produce); then printf "%s\n" "$value"; else rc=$?; exit "$rc"; fi
