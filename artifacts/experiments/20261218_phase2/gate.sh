#!/bin/bash
set -eu
d=$(dirname "$0")
for k in $(seq 1 100);do
 test -f "$d/run/enc8.json" && break
 sleep 2
done
test -f "$d/run/enc8.json"
sleep 2
.venv/bin/python -B -u "$d/preflight.py"
.venv/bin/python -B -u "$d/fit.py" --smoke
