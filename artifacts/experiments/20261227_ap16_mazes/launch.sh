#!/usr/bin/env bash
# AP1.6's training: one process, from the start or from its last checkpoint, and nothing after it. Codex's guard (run.sh) refuses to start beside any other program on the card.
#   systemd-run --user --unit=saccade-ap16 -p MemoryMax=8G -p MemorySwapMax=0 systemd-inhibit --what=idle:sleep --why="AP1.6 trains" bash "$PWD/launch.sh"
# With the word `rehearse`: the same launch, for three updates, into run/rehearsal.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
test -f "$here/decision.json"
unset QS_NO_RELOAD_POPUP                                                  # the desktop's own; run.py refuses any QS_ variable, because Codex's operations had some
mkdir -p "$here/run"
exec 8>"$here/run/lock"
flock -n 8 || { echo "AP1.6 is already training"; exit 1; }
exec bash "$here/../20261226_query_speed/run.sh" gpu maze ../20261227_ap16_mazes/fast.py "${1:-train}" >>"$here/run/${1:-train}.log" 2>&1
