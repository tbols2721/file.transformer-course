#!/usr/bin/env bash
# Case patterns are globs, not regular expressions.
case $1 in *.json|*.jsonl) echo metrics;; *.log|*.txt) echo text;; *) echo other;; esac
