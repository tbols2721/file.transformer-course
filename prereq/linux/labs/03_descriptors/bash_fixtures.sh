#!/usr/bin/env bash
# Invoked with an explicit clean environment in an owned disposable directory.
set -eu
{ printf 'out-A\n'; printf 'err-A\n' >&2; } > combined.txt 2>&1
{ printf 'out-B\n'; printf 'err-B\n' >&2; } 2>&1 > output.txt
printf 'combined='; paste -sd, combined.txt
printf 'stdout-only='; cat output.txt
exec {report_fd}<> report.txt
printf 'alpha\n' >&"$report_fd"
printf 'beta\n' >&"$report_fd"
exec {report_fd}>&-
printf 'allocated='; paste -sd, report.txt
if IFS= read -r -u "$report_fd" row; then
    printf 'closed=no\n'
    exit 1
else
    status=$?
    [[ $status == 1 ]]
    printf 'closed=yes\n'
fi
