#!/usr/bin/env bash
# AW1.6, from its beginning or from where it stopped: it watches for some updates, plays a round of its own games, watches on, and so to the end; then its exam and the game's score. One program at a time on the card
# (Codex's guard refuses to start beside another), and nothing after them. Every number: aw16.yaml.
#   systemd-run --user --unit=saccade-aw16 -p MemoryMax=12G -p MemorySwapMax=0 systemd-inhibit --what=idle:sleep --why="AW1.6 trains" bash "$PWD/launch.sh"
# With the word `rehearse`: all of it in small, into run/rehearsal.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p run
if [ "${1:-}" = rehearse ]; then export AW16_REHEARSE=1; rm -rf run/rehearsal; else grep -q '"ready": true' decision.json || { echo "AW1.6 has no go"; exit 2; }; fi
exec 8>run/lock
flock -n 8 || { echo "AW1.6 is already running"; exit 1; }
exec >>"run/${1:-train}.log" 2>&1
go() { bash ../20261226_query_speed/run.sh gpu maze "../20261228_aw16_motor/$@"; }
read -r rounds every total < <(../../../.venv/bin/python - <<'EOP'
import os, yaml
s = yaml.safe_load(open("aw16.yaml"))
if os.environ.get("AW16_REHEARSE"):
    s = {k: {**v, **s["rehearsal"].get(k, {})} for k, v in s.items()}
print(s["own_games"]["rounds"], s["own_games"]["every"], s["motor"]["frames"] // 1024)
EOP
)
for k in $(seq "$rounds"); do
    go train.py $((k * every))
    go play.py round "$k"
done
go train.py "$total"
go examine.py
go play.py official
