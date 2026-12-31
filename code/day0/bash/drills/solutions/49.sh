#!/usr/bin/env bash
# Provenance: assessment question 1 and mini-shell argv tests; verify the actual child boundary.
forward() { "$REPO/.venv/bin/python" -c 'import json,sys; print(json.dumps(sys.argv[1:]))' "$@"; }; forward "$@"
