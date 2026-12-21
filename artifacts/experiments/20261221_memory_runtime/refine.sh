#!/bin/bash
set -euo pipefail
D=artifacts/experiments/20261221_memory_runtime
bash "$D/job.sh" warm1 bench.py warm1 --n 9 --flags scan+spill+eye+all+nofill
bash "$D/job.sh" warm2 bench.py warm2 --n 9 --flags scan+spill+eye+all+nofill+mirror
bash "$D/job.sh" warmed bench.py warmed --n 9 --flags scan+spill+eye+all+nofill --early
bash "$D/job.sh" warm-long bench.py warm-long --n 10 --l 256 --flags scan+spill+eye+all+nofill
