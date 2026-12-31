#!/usr/bin/env bash
# Only remove the specifically owned chapter container. Preserve logs first.
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
CONTAINER=${CONTAINER:-ch57-nemotron}
REPORT_DIR=${REPORT_DIR:-$ROOT/work/chapters/ch57/runs/manual-stop-$(date +%Y%m%dT%H%M%S)}
if ! docker container inspect "$CONTAINER" >/dev/null 2>&1; then echo 'Nemotron already stopped'; exit 0; fi
[[ $(docker inspect -f '{{index .Config.Labels "local.ch57.managed"}}' "$CONTAINER") == nemotron ]] || { echo 'Unrecognized container'; exit 1; }
mkdir -p "$REPORT_DIR"
docker stop --timeout 5 "$CONTAINER"
docker logs --timestamps "$CONTAINER" > "$REPORT_DIR/server.log" 2>&1
docker rm "$CONTAINER"
