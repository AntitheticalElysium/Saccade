#!/bin/bash
# AP1-P's cost before the run (PLAN.md "Benchmarks"): the checkpoint path with its monitor, then seconds per update at
# 64- and 256-step chunks with the self-consistency rows on (the run's later phase), and the fovea without checkpointing.
# Each stage checks the GPU is otherwise idle. Resume from a stage: bench.sh <tag>.
set -euo pipefail
umask 027
ulimit -c 0
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd -- "$here/../../.." && pwd)
cd "$repo"
mkdir -p "$here/run/bench"
exec 9> "$here/run/gpu.lock"
flock -n 9
export MAMBA_DETERMINISTIC=1 JAX_PLATFORMS=cpu OMP_NUM_THREADS=4 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export PYTHONPATH=$repo PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
py="$repo/.venv/bin/python -m artifacts.experiments.20261203_ap1_pacman.train"
out="$here/run/bench"
idle() { (( $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits) <= 1350 )); }
from=${1:-checkpoint}
run() { local tag=$1; shift; [[ $tag == "$from" ]] && from=; [[ -z $from ]] || return 0
        idle; rm -rf "$out/$tag"; echo "$tag $(date +%T)" >> "$out/stages"
        $py "$out/$tag" "$@" > "$out/$tag.log" 2>&1 & local pid=$! peak=0 r
        while kill -0 $pid 2>/dev/null; do                             # the host's peak resident memory (KiB)
          r=$(ps -o rss= -p $pid 2>/dev/null || echo 0); (( ${r:-0} > peak )) && peak=$r; sleep 2; done
        wait $pid && echo "$tag ok $(date +%T) peak_rss_kib $peak" >> "$out/stages" || echo "$tag failed $? $(date +%T)" >> "$out/stages"; }

run checkpoint --steps 64 --updates 3 --frames 25600         # checkpoint 1 after update 3: save, diagnostics, monitor
run speed64 --steps 64 --updates 50 --no-checkpoints --bootstrap-now
run stored64 --steps 64 --updates 25 --no-checkpoints --bootstrap-now --no-fovea-checkpoint
run speed256 --steps 256 --updates 26 --no-checkpoints --bootstrap-now
echo "done $(date +%T)" >> "$out/stages"
