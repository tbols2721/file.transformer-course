#!/usr/bin/env bash
# Associative keys aggregate records; sorting makes output deterministic.
awk 'NF {n[$1]++} END {for(k in n) print k,n[k]}' | sort
