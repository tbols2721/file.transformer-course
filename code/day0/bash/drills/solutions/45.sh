#!/usr/bin/env bash
# The fixture has no backslash/newline; checksum output escaping is a separate protocol.
sha256sum -- "$1" | cut -d " " -f 1
