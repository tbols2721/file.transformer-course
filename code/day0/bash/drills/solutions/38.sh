#!/usr/bin/env bash
# Match the unit, then take its preceding field.
awk '{for(i=2;i<=NF;i++) if($i=="tok/s") v=$(i-1)} END {print v}'
