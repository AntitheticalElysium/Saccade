#!/bin/bash
set -euo pipefail
D=artifacts/experiments/20261221_memory_runtime
F=scan+pack+eye+all+nofill+norm+inject+poly+compact+mirror
for stage in short shadow long;do
    n=39
    size=64
    micro=2
    if [[ "$stage" == long ]];then n=10;size=256;micro=8;fi
    tag=repeat-mixed-$stage-41849
    test -s "$D/run/$tag.ok" || bash "$D/job.sh" "$tag" mix.py "$tag" 41849 mixed "$size" "$F" "$stage" "$micro" "$n"
done
echo 'done' >"$D/run/quiet.ok"
