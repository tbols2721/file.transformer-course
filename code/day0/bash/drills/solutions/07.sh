#!/usr/bin/env bash
# Quoting prevents splitting and globbing; -- ends option parsing.
cat -- "$1"
