#!/bin/bash
set -euo pipefail
D=artifacts/experiments/20261221_memory_runtime
F=scan+pack+eye+all+nofill+norm+inject+poly
function run_stage() {
    local label="$1"
    shift
    if ! test -s "$D/run/$label.ok";then bash "$D/job.sh" "$label" "$@";fi
}
run_stage refgrads bench.py nativecheck --n 6 --flags all --examine
run_stage reduced bench.py reduced --flags "$F+compact" --n 6 --examine
run_stage mirrored bench.py mirror --flags "$F+compact+mirror" --n 6 --examine
run_stage compact-heavy mix.py compact-heavy 781206 mixed 64 "$F+compact" short 2 39
run_stage compact-long mix.py compact-long 781206 mixed 256 "$F+compact" long 8 10
echo "done" >"$D/run/tune.ok"
