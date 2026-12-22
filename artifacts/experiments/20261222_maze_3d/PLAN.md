# The maze arm

Design, cost and judging: [EMBODIED.md](../../../saccade/design/EMBODIED.md). Reviewed by Codex: `20261222_launch_review`.

- `build.py` + `edits.py`: the package, from `saccade/` by exact replacements. Do not rerun while the maze run is unfinished.
- `parity.py`: Craftax addresses. `test_arm.py`, `miniature.py`: correctness, resume. `bench.py`: cost.
- `collect.py`, `convert.py`: the corpus, whole or nothing. `coverage.py`, `order.py`: what stored points cover, and which comes first.
- `recall.py`: the judge and its decision; `test_recall.py`: the judge on planted results and against Codex's census.
- `launch.sh`: the maze run, started by hand once the design is settled, with its holds.
