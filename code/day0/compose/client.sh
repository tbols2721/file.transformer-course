#!/bin/sh
set -eu
# Alpine's package manager installs curl only in this disposable container.
# No host packages, image modifications, sudo or apt.
apk add --no-cache curl >/dev/null
curl --fail --silent --show-error --retry 5 --retry-connrefused --max-time 5 http://web:8000/
# Keep exec available briefly; compose down removes the container sooner.
sleep 90
