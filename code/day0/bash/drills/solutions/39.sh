#!/usr/bin/env bash
# JSON is parsed structurally; whitespace in serialization does not matter.
jq -s 'map(.val_loss) | min'
