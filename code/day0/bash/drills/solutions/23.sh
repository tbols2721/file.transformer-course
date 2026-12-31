#!/usr/bin/env bash
# A leading colon lets the parser handle both error types deliberately.
name=; while getopts ":n:" opt; do case $opt in n) name=$OPTARG;; *) exit 64;; esac; done; shift "$((OPTIND-1))"; [[ -n $name && $# == 0 ]] || exit 64; printf "%s\n" "$name"
