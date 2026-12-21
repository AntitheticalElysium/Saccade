#!/bin/bash
set -euo pipefail
D=artifacts/experiments/20261221_memory_runtime
F=scan+pack+eye+all+nofill+norm+inject+poly+compact+mirror
function run_stage() {
    local label="$1"
    shift
    if ! test -s "$D/run/$label.ok";then bash "$D/job.sh" "$label" "$@";fi
}
run_stage packed-algebra kernel_test.py poly
run_stage qa-base qa.py all+spill qa_base
run_stage qa-fused qa.py "$F" qa_fused
run_stage qa-compare qa.py grade
run_stage monitor-time monitor_cost.py "$F"
run_stage isolated-check short_writer.py
run_stage isolated bench.py isolated --n 9 --mode reference --flags "$F+trim"
echo done >"$D/run/confirm.ok"
