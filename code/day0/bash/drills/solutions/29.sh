#!/usr/bin/env bash
# A child state change cannot propagate into the parent shell.
label=parent; (label=child; : "$label"); printf "%s\n" "$label"
