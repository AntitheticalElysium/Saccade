#!/bin/bash
# The two memory fine-tunes, one after the other (the user, 11-28: "launch both; since they'll run overnight"):
# World-T3 (this directory), then Vector-HaSH (../20261128_hash_finetune). One GPU job at a time. Launch as
#   systemd-run --user --unit=memory-overnight -p MemoryMax=10G --working-directory=$REPO /bin/bash $REPO/artifacts/experiments/20261128_t3_finetune/overnight.sh
# A failure in the first does not stop the second (each writes its own logs and run/done on success).
REPO=/home/antithetical/EPITA/PERSO/DynamicHorizons-Mamba-JEPA
bash $REPO/artifacts/experiments/20261128_t3_finetune/run.sh || echo "T3 run failed: see its run/logs" >&2
bash $REPO/artifacts/experiments/20261128_hash_finetune/run.sh || echo "HaSH run failed: see its run/logs" >&2
