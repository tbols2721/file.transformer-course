#!/usr/bin/env bash
# The first observation initializes maximum; zero is not an implicit data point.
awk '$1=="step" {n++; s+=$4; if(n==1 || $4>m)m=$4} END {if(n) printf "%.4f %.4f\n",s/n,m; else exit 65}'
