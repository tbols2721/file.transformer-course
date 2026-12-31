#!/usr/bin/env bash
# A successful background launch does not establish successful completion.
(exit 7) & pid=$!; if wait "$pid"; then exit 0; else exit "$?"; fi
