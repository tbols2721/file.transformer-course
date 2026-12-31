#!/usr/bin/env bash
# A local binding shadows the caller variable for this call.
label=outer; f() { local label=inner; printf "%s\n" "$label"; }; f; printf "%s\n" "$label"
