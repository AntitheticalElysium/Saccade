#!/bin/bash
set -euo pipefail
D=artifacts/experiments/20261221_memory_runtime
bash "$D/job.sh" perf perf.py
bash "$D/job.sh" live2 bench.py live2 --n 6 --flags scan+spill+eye+all
bash "$D/job.sh" live-empty bench.py empty --n 6 --flags scan+spill+eye+all --mode empty
bash "$D/job.sh" live-long bench.py live-long --n 10 --l 256 --flags scan+spill+eye+all
