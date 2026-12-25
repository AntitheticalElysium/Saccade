#!/bin/bash
set -euo pipefail
D=artifacts/experiments/20261221_memory_runtime
base=scan+spill+eye+all+nofill+norm+inject
bash "$D/job.sh" deep bench.py deep --flags "$base" --n 10 --l 256
bash "$D/job.sh" polynomial bench.py polynomial --flags "$base+poly" --n 10 --l 256
bash "$D/job.sh" short-stack bench.py short-stack --flags "$base+poly" --n 39
bash "$D/job.sh" shadow bench.py shadow --early --shadow --flags "$base+poly" --n 39
