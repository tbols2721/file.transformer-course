#!/usr/bin/env bash
set -eu
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)
mkdir -p "${root}/work/day0/linux/tmp"
export XDG_RUNTIME_DIR=/run/user/$(id -u)
export DBUS_SESSION_BUS_ADDRESS=unix:path=$XDG_RUNTIME_DIR/bus
unit=day0-linux-demo-$$
timerfile="$root/work/day0/linux/$unit-path.txt"
cleanup() {
 systemctl --user stop "$unit.service" "$unit-oom.service" "$unit-path.timer" "$unit-path.service" >/dev/null 2>&1 || true
 systemctl --user reset-failed "$unit.service" "$unit-oom.service" "$unit-path.service" >/dev/null 2>&1 || true
 rm -f -- "$timerfile"
}
trap cleanup EXIT
systemd-run --user --unit="$unit" --collect --property=RuntimeMaxSec=20 --property=Environment=COURSE_TOY=hello /bin/sleep 15
systemctl --user show "$unit.service" -p ActiveState -p SubState -p Environment -p FragmentPath
systemctl --user stop "$unit.service"
printf 'service stopped\n'
systemd-run --user --unit="$unit-path" --collect --on-active=1s --timer-property=AccuracySec=100ms /bin/sh -c "printf '%s\\n' \"\$PATH\" > '$timerfile'"
for ((i=0;i<40;i++)); do [[ -s "$timerfile" ]] && break; sleep .1; done
cat "$timerfile"
cp -- "$timerfile" "$root/work/day0/linux/path-timer.txt"
systemd-run --user --unit="$unit-oom" --wait --pipe --collect -p MemoryMax=512M -p MemorySwapMax=0 -p RuntimeMaxSec=15 "$root/.venv/bin/python" "$root/code/day0/linux/oom_demo.py" || printf 'bounded OOM command status=%s\n' "$?"
cleanup
systemctl --user list-units --all --no-legend "$unit*"
printf 'cleanup complete; matching loaded units listed above (none required)\n'
