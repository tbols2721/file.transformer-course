#!/usr/bin/env bash
# Read-only network overview. Usage: net_check.sh [HOST:PORT ...]
# Exit 2 for invalid input; 0 for a completed report, which may contain unavailable sections.
set -euo pipefail

# Split TARGET at its final colon into $host and $port; return 1 if it is not a safe HOST:PORT.
# A bracket pair is accepted only as a whole ([IPv6]:PORT). A host that starts with "-" would be
# read by nc as an option, so it is rejected here; whitespace and stray brackets are rejected too.
split_target() {
    local target=$1 hostpart
    [[ "$target" == *:* ]] || return 1
    hostpart=${target%:*}; port=${target##*:}
    if [[ "$hostpart" == \[*\] ]]; then host=${hostpart:1:${#hostpart}-2}; else host=$hostpart; fi
    [[ -n "$host" && "$host" != -* && ! "$host" =~ [[:space:]] && "$host" != *[\[\]]* ]] || return 1
    [[ "$port" =~ ^[0-9]{1,5}$ ]] || return 1
    ((10#$port >= 1 && 10#$port <= 65535))
}

# Print at most LIMIT lines of a bounded query. A query that fails with no output is reported as
# unavailable; one that fails after printing rows is labelled partial, never shown as complete.
# The bound covers the query process and its process group. A descendant that detaches from that
# group and keeps the pipe open can still delay the report (not seen with ip, ss or getent).
query() {
    local limit=$1 unavailable=$2 partial=$3 empty=$4 rows status=0
    shift 4
    if ((!have_timeout)); then
        printf 'Not run: timeout (coreutils) is not installed, so this query cannot be bounded.\n'
        return 0
    fi
    # awk consumes the whole stream so truncating the display does not cause upstream SIGPIPE.
    rows=$(timeout --kill-after=1 5 "$@" | awk -v limit="$limit" 'NR <= limit {print}') || status=$?
    if [[ -n "$rows" ]]; then printf '%s\n' "$rows"; fi
    if ((status != 0)); then
        if [[ -n "$rows" ]]; then printf '%s\n' "$partial"; else printf '%s\n' "$unavailable"; fi
    elif [[ -z "$rows" && -n "$empty" ]]; then printf '%s\n' "$empty"
    fi
}

# Validate every target before querying the machine or attempting any TCP probe.
for target in "$@"; do
    if ! split_target "$target"; then
        printf '%s: invalid HOST:PORT\n' "$target" >&2; exit 2
    fi
done
have_timeout=1
command -v timeout >/dev/null || have_timeout=0
machine=$(hostname 2>/dev/null) || machine=
user=$(id -un 2>/dev/null) || user=
printf 'NETWORK CHECK — %s (%s)\n' "${machine:-${HOSTNAME:-unknown-host}}" "${user:-${USER:-unknown-user}}"
printf '\nINTERFACES\n'
query 1000 'Interface details unavailable (ip failed, timed out, or is not installed).' \
    'Partial interface list (ip then failed or timed out).' '' ip -br addr
printf '\nROUTES\n'
query 1000 'Route details unavailable (ip failed, timed out, or is not installed).' \
    'Partial route list (ip then failed or timed out).' '' ip -4 route
printf '\nDNS\n'
# Bound DNS waits; diagnostic failure should not hide the rest of the report.
if ((!have_timeout)); then
    printf 'Not run: timeout (coreutils) is not installed, so this query cannot be bounded.\n'
else
    dns_status=0
    dns=$(timeout --kill-after=1 5 getent ahostsv4 example.com |
          awk '!seen[$1]++ && ++count <= 2 {print $1}') || dns_status=$?
    if [[ -n "$dns" ]]; then printf '%s\n' "$dns"; fi
    if ((dns_status != 0)); then
        if [[ -n "$dns" ]]; then printf 'example.com: partial answer (getent then failed or timed out)\n'
        else printf 'example.com: resolution unavailable\n'; fi
    elif [[ -z "$dns" ]]; then printf 'example.com: resolver returned no IPv4 address\n'
    fi
fi
printf '\nLISTENING PORTS (first 12 rows)\n'
query 13 'Listening-port details unavailable (ss failed, timed out, or is not installed).' \
    'Partial listening-port list (ss then failed or timed out).' '' ss -ltn
printf '\nREACHABILITY\n'
if (($# == 0)); then printf 'Supply HOST:PORT (or [IPv6]:PORT) to probe TCP.\n'; fi
for target in "$@"; do
    split_target "$target"
    if ! command -v nc >/dev/null; then printf '%s: nc unavailable; no probe attempted\n' "$target"
    elif ((!have_timeout)); then printf '%s: timeout unavailable; no probe attempted\n' "$target"
    # "--" ends option parsing in the getopt-based netcats (ncat, OpenBSD nc, traditional nc);
    # the validation above is the guard that does not depend on the netcat variant.
    elif timeout --kill-after=1 4 nc -z -w 3 -- "$host" "$port" >/dev/null 2>&1; then
        printf '%s: TCP reachable\n' "$target"
    else printf '%s: TCP unavailable (refused, timeout, or unresolved)\n' "$target"; fi
done
