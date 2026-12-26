#!/bin/bash
# anatomy.sh: how each asker asks, after a fifth (anatomy.py), the three side by side, one world after the other. One cap on memory for all:
#   systemd-run --user --unit=saccade-anatomy -p MemoryMax=12G -p MemorySwapMax=0 bash "$PWD/anatomy.sh"
cd "$(dirname "$0")"; O=$HOME/.cache/saccade_runs/20261225_grown_together
for w in craftax maze; do
    for job in "denoiser 48" "mamba $([ $w = craftax ] && echo 72 || echo 24)" "motor 48"; do
        set -- $job
        [ -e "$O/$w-02-how-$1.done" ] || { NEW=1 ./run.sh $w anatomy.py $1 $PWD/../../saccade_asking_$w/p1_world1/ckpt_02.pt "$O/$w-02-how-$1.npz" $2 > "$O/$w-02-how-$1.txt" 2>&1 && touch "$O/$w-02-how-$1.done"; } &
    done; wait
done
