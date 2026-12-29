#!/usr/bin/env bash
# Optional successor to 20261227_ap16_mazes. No queue, supervisor or next stage.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
test -f "$here/decision.json" || { echo "AP1.6 camera has no launch decision."; exit 2; }
mkdir -p "$here/run"
exec 8>"$here/run/lock"
flock -n 8 || { echo "The camera learner is already active."; exit 1; }
exec bash "$here/../20261226_query_speed/run.sh" gpu maze ../20261228_ap16_candidate/entry.py train >>"$here/run/world.log" 2>&1
