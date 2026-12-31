#!/usr/bin/env bash
# Grouping alone does not create a child environment.
label=parent; { label=changed; }; printf "%s\n" "$label"
