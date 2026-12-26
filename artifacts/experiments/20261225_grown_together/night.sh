#!/bin/bash
# night.sh: the two pilots, one after the other, each judged when it ends. Safe to start again: a training goes on from its last checkpoint, and what is done is skipped.
#   systemd-run --user --unit=saccade-asking -p MemoryMax=12G -p MemorySwapMax=0 -p Restart=on-failure -p RestartSec=60 -p StartLimitBurst=5 -p StartLimitIntervalSec=12h \
#       systemd-inhibit --what=idle:sleep --why="the two pilots" bash "$PWD/night.sh"
cd "$(dirname "$0")"; A=$PWD/../..; O=$HOME/.cache/saccade_runs/20261225_grown_together; mkdir -p "$O"
say() { echo "$(date '+%F %T')  $*" | tee -a "$O/night.log"; }
judged() {                                      # judged NAME COMMAND...: a reading that fails is noted, and stops nothing
    local n=$1; shift
    [ -e "$O/$n.done" ] && return
    say "$n"; "$@" > "$O/$n.txt" 2>&1 && touch "$O/$n.done" || say "$n FAILED: $(tail -1 "$O/$n.txt" | cut -c1-200)"
}
pilot() {                                       # pilot WORLD: 5,000 updates, a fifth of a training
    local out=$A/saccade_asking_$1/p1_world1
    [ -e "$out/ckpt_02.pt" ] && [ -e "$O/$1.done" ] && return
    say "$1: training"
    NEW=1 ./run.sh $1 -m saccade.train p1 1 --updates 5000 >> "$O/$1-train.txt" 2>&1 || { say "$1: training stopped: $(tail -1 "$O/$1-train.txt" | cut -c1-300)"; exit 1; }
    touch "$O/$1.done"; say "$1: trained"
}
read_at() {                                     # read_at WORLD 01|02 TODAY WORLDS: claims 1, 2, 3 and 5 at a checkpoint, the new agent beside today's of the same age
    local w=$1 k=$2 new=$A/saccade_asking_$1/p1_world1/ckpt_$2.pt old=$3/ckpt_$2.pt n=$O/$1-$2
    [ -e "$new" ] || { say "$w: no checkpoint $k"; return; }
    judged $w-$k-places        env NEW=1 ./run.sh $w judge.py read "$new" "$n-places.npz"
    judged $w-$k-places-today  env ./run.sh $w judge.py read "$old" "$n-places-today.npz"
    judged $w-$k-claim1        env NEW=1 ./run.sh $w judge.py compare "$n-places.npz" "$n-places-today.npz"
    judged $w-$k-rewards       env NEW=1 ./run.sh $w judge.py foresee "$new" "$n-rewards.npz"
    judged $w-$k-rewards-today env ./run.sh $w judge.py foresee "$old" "$n-rewards-today.npz"
    judged $w-$k-claim5        env NEW=1 ./run.sh $w judge.py rules "$n-rewards.npz" "$n-rewards-today.npz"
    judged $w-$k-motor         env NEW=1 ./run.sh $w exam.py take "$new" "$n-motor.npz" $4
}
TODAY_C=$A/saccade_ap15/p1_world1 TODAY_M=$A/saccade_ap1_maze/p1_world1
pilot craftax
read_at craftax 02 "$TODAY_C" 96
judged craftax-claim4 env NEW=1 ./run.sh craftax exam.py friction "$A/saccade_asking_craftax/p1_world1/log.jsonl"
pilot maze
read_at maze 02 "$TODAY_M" 48
judged maze-claim4 env NEW=1 ./run.sh maze exam.py friction "$A/saccade_asking_maze/p1_world1/log.jsonl"
read_at craftax 01 "$TODAY_C" 96
read_at maze 01 "$TODAY_M" 48
for w in craftax maze; do for a in world motor; do                          # one process each: together they broke through the cap on memory (26 December, 15:00)
    judged $w-02-search-$a env NEW=1 ./run.sh $w exam.py search "$A/saccade_asking_$w/p1_world1/ckpt_02.pt" $a
done; done
say "all done"
judged craftax-02-blank env NEW=1 ./run.sh craftax blank.py "$A/saccade_asking_craftax/p1_world1/ckpt_02.pt" "$O/craftax-02-blank.npz" 72
say "claim 3 for Mamba: done"
