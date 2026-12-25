# The maze arm

Principles, order and what is settled: [PROPOSAL.md](../20261222_shift_audit/PROPOSAL.md). Design and cost: [EMBODIED.md](../../../saccade/design/EMBODIED.md).

- `build.py` + `edits.py`: the package, from `saccade/` by exact replacements; `saccade/space.py` is written by hand. Do not rerun while a maze run is unfinished.
- **Correctness:** `parity.py` (Craftax addresses), `test_arm.py` (the read, its gradients, streaming), `test_pairs.py` (real mazes: the sightings and terms measured in `20261223_maze_memory_facts`), `test_felt.py` (motion and instruction), `miniature.py` (training, resume). `bench.py`: cost.
- **Corpus:** collected by `20261223_maze_judge/collect.py`; `convert.py` turns it into the loader's store, whole or nothing. `collect.py` here made the first, retired one.
- **Judging:** `answers.py` lets a checkpoint answer the frozen judge's questions; `20261223_maze_judge/judge.py` grades them.
- **The pilot:** `pilot.sh` trains to the first checkpoint, reads it (`summary.py`) and stops; `pilot.sh check` rehearses every reading on an untrained network. `eye_test.py`: do looks differ in what they teach? There is no launcher for a full run.
