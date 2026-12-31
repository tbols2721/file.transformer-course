#!/usr/bin/env bash
# Read-only, no credential values, no GPU access, no service changes.
set -eu
export LC_ALL=C
printf 'LINUX HEALTH %s\n' "$(date -u +%FT%TZ)"
printf 'host=%s kernel=%s arch=%s\n' "$(hostname)" "$(uname -r)" "$(uname -m)"
printf 'identity: '; id
printf 'PID1: '; cat /proc/1/comm
uptime
free -h | head -3
df -h --output=target,size,used,avail,pcent . | head -2
printf 'cgroup: '; cat /proc/self/cgroup
printf 'fd soft/hard: %s/%s\n' "$(ulimit -Sn)" "$(ulimit -Hn)"
printf 'python3: %s\n' "$(command -v python3 || true)"
printf 'nvcc: %s\n' "$(command -v nvcc || printf 'not on PATH')"
for item in cpu memory io; do
 if [[ -r /proc/pressure/$item ]]; then printf '%s PSI: ' "$item"; head -1 "/proc/pressure/$item"; fi
done
printf 'user manager: '
systemctl --user is-system-running 2>/dev/null || true
printf 'listeners: '; ss -Hltn | wc -l
