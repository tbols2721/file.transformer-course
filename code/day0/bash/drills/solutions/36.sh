#!/usr/bin/env bash
# Use the declared field schema instead of extracting every number.
awk '$1=="step" {print $2}'
