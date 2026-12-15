# AP1 world 1 launch (12-15)

The canonical recipe: `saccade/m0.yaml` at the launching commit. AGENT.md decision 3 item 7 describes it, spatial
RoPE included. Output: `artifacts/saccade_ap1/p1_world1/`.

```bash
artifacts/experiments/20261215_ap1_launch/launch.sh 1              # training unit saccade-ap1-world1
.venv/bin/python -m artifacts.experiments.20261215_ap1_launch.install_s1_hook 1   # S1 on its successful exit
```

- **Guards.** `launch.sh` refuses a running unit, a busy GPU, or uncommitted changes in `saccade/`. The run's
  provenance pins the sources, kernels, corpus manifest, location code and sensor tables; a resume refuses any change.
- **Recovery.** A fresh run writes `latest.pt` before its first gaze-trace row. `Restart=on-failure` resumes from it
  or from the last 10% checkpoint (at most 5 restarts in 12 h). Runtime units do not survive a reboot: relaunch with
  the same command, which resumes.
- **S1.** `install_s1_hook.py` binds S1 to the unit's current invocation and the evaluator digest
  (`after_p1 --digest`). A restart starts a new invocation, so after a restart the automatic S1 refuses and is run by
  hand: `.venv/bin/python -m saccade.eval.after_p1 --completed artifacts/saccade_ap1/p1_world1 1`
  (saccade/design/AP1_S1.md).
- **Expected cost.** About 16 h 10 min of training on the RTX 3060, including about 200 s for each of ten releases
  and about 170 s for each of ten monitors. The full S1 run's time and memory are unmeasured (Codex 12-15).
- **Readings during the run.** `log.jsonl` (losses, sec_per_update, eye_release_seconds, monitors) and
  `predictive_gaze.jsonl` (labels, learned share, each release's readings and verdict). The first release is at
  2.56 M frames, about 1.5 h in.

## Launched

12-15 15:22, unit `saccade-ap1-world1`, invocation b4eccac60c7d4d099b9ce556d32da84a, S1 hook attached. The run's
provenance records commit dd6d1c72. Before the first push that history was rewritten to drop third-party paper copies
and `sites/`. The equivalent commit, with the same `saccade/` tree, is 110ce3cd (tag `ap1-world1`). Resume and S1 check
content hashes, not commits.
