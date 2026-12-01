# Matched integrated T3 at 3,000 updates

The run completed all 3,000 updates and saved the final checkpoint
at 18:43 AEDT. The paired DEV and self-fed queue finished at 18:56.
The final checkpoint records update 3,000 and includes all 96 bank
parameter tensors. Training took 2 h 36 min including 10 min 26 s to
compile 47 route shards. Warm updates averaged 2.916 s. Total time
per update, including compilation and logging, averaged 3.131 s
against 3.378 s in the original T3 run. This saves about 12 minutes
across the actual 3,000-update schedules. The CUDA allocator logged
recoverable mapping warnings. Peak CUDA allocation was 3.824 GiB,
and the service exited successfully.

## Quality at matched training counts

Percent changes in denoising loss over the identical 2,080 requests
in 34 DEV episodes. At 3,000 updates the original T3 comparison uses
the aligned reader on both models to measure progress beyond the
inference-time alignment effect.

| Integrated 3,000 vs | Full | Archived | Exact archive | Shifted archive | New |
|---|---:|---:|---:|---:|---:|
| Own empty read | −4.61% | −49.38% | −53.52% | −46.33% | +14.97% |
| Original T3 with alignment | −0.40% [−0.92, +0.14] | −22.95% [−27.19, −19.04] | −25.22% | −21.43% | +9.90% [7.68, 12.32] |
| Original T3 native read | −2.38% | −39.75% | −25.25% | −46.38% | +9.83% |
| HaSH 3,000 | −3.82% | −46.35% | −50.67% | −43.18% | +12.14% |
| P1.5 start | −3.30% | −48.04% | — | — | +15.82% |

At update 2,000, integrated full loss is 2.96% below the hybrid
at its last paired checkpoint, with 42.88% lower archive loss
and 13.22% higher new-cell loss. The archived improvement from
the integrated route is already present at 500, and increases
through the schedule.

| Integrated vs own empty read | 500 | 1,000 | 2,000 | 3,000 |
|---|---:|---:|---:|---:|
| Archived | −30.92% | −41.94% | −46.90% | −49.38% |
| New | +11.44% | +16.00% | +16.04% | +14.97% |

The first-sighting penalty persists at matched length. On the final
weights, changing from native pose reading to compiled alignment
changes new-cell loss by only +0.41% [−0.06, +0.89], while it reduces
archive loss 38.12%. With the episodic memory empty, new-cell loss
versus original T3 empty is −0.56% [−1.47, +0.31] and full loss is
effectively equal (+0.001% [−0.180, +0.215]). This points to active
memory interference, while leaving the particular source of the
interference open. Against aligned original T3, archived cells
remove 1.37 percentage points of full loss, and new cells return
0.91 points. Those changes account for most of the aggregate trade.

The noisy writer at update 3,000 still reduces archival loss by
40.54% versus its own empty read, with a new-cell cost of +8.72%.
Switching to noisy writes from the high-signal writer increases
archive loss by 17.45%, reduces new-cell loss by 5.43%, and moves
full loss by +0.29% [−0.15, +0.66]. Both writers support recall,
with different archive and first-sighting trade-offs.

[Paired checkpoint comparisons](run/eval/comparison.json) · [Clean writer rows](run/eval/eval_clean_3000.npz) · [Noisy writer rows](run/eval/eval_noisy_3000.npz)

## Controlled self-fed replay

Same 16 archive-enriched starts and eight generated frames with
recorded motion, actions and fixation. Against original aligned T3,
archive loss falls 47.19% [−66.46, −26.93], shifted archive loss
falls 30.38% [−60.60, −11.09], and full loss changes −5.24%
[−18.74, +9.34]. New-cell change is +11.77% [−13.91, +54.60].
Against its own empty memory, the integrated model cuts full loss
46.52% and archive loss 76.27% on the same starts. The dream gain
at archived places is clear in this conditional panel. Broader
rollout quality and performance under predicted motion remain open.

Episode 9's full loss with active memory drops from 7,990 in the
128-update adaptation to 561 in the matched run, against 717 for
original T3. Empty memory at 3,000 gives 7,988 on this episode. This
shows a rescue by active memory at this start, without resolving
the broader tail-risk question or the cause of the previous spike.

[Matched self-fed comparison](run/eval/dream_comparison.json) · [Training timing](run/timing.json)
