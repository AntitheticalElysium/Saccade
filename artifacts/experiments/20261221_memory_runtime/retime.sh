#!/bin/bash
set -euo pipefail
D=artifacts/experiments/20261221_memory_runtime
F=scan+pack+eye+all+nofill+norm+inject+poly+compact+mirror
for seed in 41849 781206;do
 for regime in mixed persistent;do
    for stage in short shadow long;do
        n=39
        size=64
        micro=2
        if [[ "$stage" == long ]];then n=10;size=256;micro=8;fi
        tag=fast-$regime-$stage-$seed
        if ! test -s "$D/run/$tag.ok";then
            bash "$D/job.sh" "$tag" mix.py "$tag" "$seed" "$regime" "$size" "$F" "$stage" "$micro" "$n"
        fi
    done
 done
done
echo "done" >"$D/run/retime.ok"
