#!/bin/bash
# on.sh: the mazes' agent goes on, unchanged, for another fifth of a training (updates 5,000 to 10,000; the user's decision, 26 December), then the readings (PLAN.md, Another fifth).
# Safe to start again: the training goes on from its last checkpoint, and what is done is skipped.
#   systemd-run --user --unit=saccade-asking -p MemoryMax=12G -p MemorySwapMax=0 -p Restart=on-failure -p RestartSec=60 -p StartLimitBurst=5 -p StartLimitIntervalSec=12h \
#       systemd-inhibit --what=idle:sleep --why="the mazes go on" bash "$PWD/on.sh"
cd "$(dirname "$0")"; A=$PWD/../..; O=$HOME/.cache/saccade_runs/20261225_grown_together; R=$A/saccade_asking_maze/p1_world1 T=$A/saccade_ap1_maze/p1_world1
say() { echo "$(date '+%F %T')  $*" | tee -a "$O/on.log"; }
judged() {                                      # judged NAME COMMAND...: a reading that fails is noted, and stops nothing
    local n=$1; shift
    [ -e "$O/$n.done" ] && return
    say "$n"; "$@" > "$O/$n.txt" 2>&1 && touch "$O/$n.done" || say "$n FAILED: $(tail -1 "$O/$n.txt" | cut -c1-200)"
}
m() { env NEW=1 ./run.sh maze "$@"; }
if ! [ -e "$O/maze-on.done" ]; then
    say "maze: goes on"
    m -m saccade.train p1 1 --updates 10000 >> "$O/maze-train.txt" 2>&1 || { say "maze: training stopped: $(tail -1 "$O/maze-train.txt" | cut -c1-300)"; exit 1; }
    touch "$O/maze-on.done"; say "maze: trained"
fi
for k in 04 03; do judged maze-$k-motor m exam.py take "$R/ckpt_$k.pt" "$O/maze-$k-motor.npz" 48; done            # first what the run is for: does its recall decide what it does?
for k in 04 03 02; do judged maze-$k-pairs m pairs.py "$R/ckpt_$k.pt" "$O/maze-$k-pairs.npz" 48; done             # and does it do as it is told, on the same walk under two instructions?
judged maze-04-how-motor m anatomy.py motor "$R/ckpt_04.pt" "$O/maze-04-how-motor.npz" 48
for k in 04 03; do
    n=$O/maze-$k
    judged maze-$k-places        m judge.py read "$R/ckpt_$k.pt" "$n-places.npz"
    judged maze-$k-places-today  env ./run.sh maze judge.py read "$T/ckpt_$k.pt" "$n-places-today.npz"
    judged maze-$k-claim1        m judge.py compare "$n-places.npz" "$n-places-today.npz"
done
judged maze-04-how-denoiser m anatomy.py denoiser "$R/ckpt_04.pt" "$O/maze-04-how-denoiser.npz" 48
judged maze-04-how-mamba m anatomy.py mamba "$R/ckpt_04.pt" "$O/maze-04-how-mamba.npz" 24
judged maze-04-rewards m judge.py foresee "$R/ckpt_04.pt" "$O/maze-04-rewards.npz"
judged maze-04-claim4 m exam.py friction "$R/log.jsonl"
say "all read"
# (added while the readings ran: its lessons had improved faster than its exam, 54 to 64% against 48 to 54%) does it learn its walks by heart?
for k in 04 02; do judged maze-$k-heart m by_heart.py "$R/ckpt_$k.pt" "$O/maze-$k-heart.npz" 48; done
say "by heart read"
