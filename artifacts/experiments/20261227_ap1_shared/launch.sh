#!/usr/bin/env bash
# Start one supervised process only. No job is chained to it.
set -euo pipefail
z=$(cd "$(dirname "$0")" && pwd)
cd "$z/../../.."
f=artifacts/experiments/20261226_query_speed
test -f "$z/decision.json"
mkdir -p "$z/run"
export PYTHONDONTWRITEBYTECODE=1
exec 8>"$z/run/world.lock"
flock -n 8 || { echo 'This world already has a trainer.'; exit 1; }
exec bash "$f/run.sh" gpu craftax ../20261227_ap1_shared/runner.py >>"$z/run/train.log" 2>&1
