#!/usr/bin/env bash
# File tests answer a property question at the instant they run.
if [[ -f $1 ]]; then echo yes; else echo no; fi
