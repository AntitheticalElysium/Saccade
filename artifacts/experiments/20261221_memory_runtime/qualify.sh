#!/bin/bash
set -eu
D=artifacts/experiments/20261221_memory_runtime
# One foreground process per bounded GPU job.
bash "$D/job.sh" layers2 layer_tests.py
bash "$D/job.sh" check-poly kernel_test.py poly
bash "$D/job.sh" clean bench.py clean --n 6 --flags scan+spill+eye+all --examine
bash "$D/job.sh" guard bench.py guard --n 6 --flags scan+spill+eye+all+nofill --examine
bash "$D/job.sh" fused bench.py fused --n 6 --flags scan+spill+eye+all+nofill+norm+inject --examine
bash "$D/job.sh" poly bench.py poly --n 6 --flags scan+spill+eye+all+nofill+norm+inject+poly --examine
