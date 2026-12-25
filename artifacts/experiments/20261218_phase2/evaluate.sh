#!/bin/bash
set -eu
d=$(dirname "$0")
for wait_i in $(seq 1 72); do
  test -s "$d/train_1813.json" && test -s "$d/run/final1813.pt" && break
  sleep 5
done
test -s "$d/run/final1812.pt"
test -s "$d/run/final1813.pt"
sleep 2
.venv/bin/python -u -B "$d/score.py" --smoke
.venv/bin/python -u -B "$d/score.py" --validate
.venv/bin/python -u -B "$d/score.py"
