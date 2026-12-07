# Eye release at 1,000 updates

The 500- and 1,000-update release gates ran successfully and kept rung zero. The failing condition was the pre-glimpse forecast of a factual game over. The common-history visual and changed-reward bounds and the acquired-history ordinary reward, changed reward and still-alive bounds clear their configured margins.

| Live acquired-game-over forecast, learned 20% minus uniform | 500 updates | 1,000 updates |
|---|---:|---:|
| Mean log-score change, nats | −0.097019 | −0.006891 |
| One-sided 95% lower bound | −0.171599 | −0.072774 |
| Independent games | 6 | 6 |
| Required lower bound | ≥ −0.010050 | ≥ −0.010050 |

The exact 16-chunk release tape selected six intentional phase-4 game overs. This is a small subset of the 32 monitor games that reach game over. The 1,000-update point estimate is within the margin, while the interval remains wide. The code implements the specified comparison. The result leaves the non-inferiority claim unresolved.

The shadow controller was learning. Exact stream and teaching-seed reconstruction found 4,000 selected sites through update 1,000, including 2,108 nonzero rewards, three exact terminal targets and 83 sites in the final 24 frames of their episode. The three terminal sites all have zero reward. The current counterfactual credit predicts next reward and future visual evidence. It has no direct score on observed continuation. Fitting improvement on those targets can coexist with weak game-over forecasts.

The CPU diagnostic freezes each checkpoint, uses a 96-frame shared factual prefix and 24 looks acquired separately by each arm, and scores the exact terminal observation before that observation is presented. Two seeds are averaged within each independent parent game. The regular production gate instead grades full streamed histories on CUDA, so these are independent diagnostic replays rather than a replacement release decision. The wider test includes all 32 monitor games and 40 separate DEV games.

For the pairing comparison, inverse-CDF coupling feeds the same uniform variate into two flattened categorical distributions. A 20% change in mixture weight can shift many window boundaries. Shared-coin coupling uses the same uniform window for both arms on the uniform branch, with a separate draw from the learned policy on the 20% branch. Both samplers implement the same policy distribution at each frame under their own acquired history. They differ in how many irrelevant crop changes enter the paired comparison.

[Live gate log](../20261207_ap1p4_finetune/run/full/eye_qualification.jsonl) · [Teaching sites](training_sites.json) · [Replay code](terminal.py).

## Wider terminal replay and pairing

| CPU replay at 1,000 updates | Games | Mean terminal log-score change | 95% lower bound | Different windows per 24 paired looks |
|---|---:|---:|---:|---:|
| Monitor, inverse-CDF pairing | 32 | +0.002683 | −0.018179 | 20.30 |
| Monitor, shared-coin pairing | 32 | +0.015535 | −0.005036 | 5.05 |
| First 40 separate DEV games, inverse-CDF pairing | 40 | −0.034162 | −0.059569 | 19.79 |
| All 100 separate DEV game-overs, shared-coin pairing | 100 | −0.003659 | −0.012442 | 4.83 |
| Both splits, shared-coin pairing | 132 | +0.000994 | −0.007453 | 4.89 |

At 500 updates the inverse-CDF replay of the same 32 monitor roots had mean −0.018395 and lower bound −0.055844. The common-history reward read also improves between the two training checkpoints. The independent DEV half of the revised audit remains just outside the −0.010050 margin. The average DEV effect is small. Pooling with monitor passes, but the independent result leaves the release decision unresolved. The first 40 of those 100 cleared the bound on their own (−0.008800). All 100 are included in the table.

A grader-only repair can resume from the next durable full-run checkpoint, relative update 1,500 (`ckpt_28.pt`). Preserve weights, both optimizers, stream cursors, caches, spatial records, RNG and eye trace position. The grader file's hash is currently part of resume identity. A versioned evaluator-only migration must explicitly record the change and retain validation history. It may re-score the same saved candidate once with the new grader, while preventing a second promotion for the same checkpoint. The current process has its evaluator loaded already. No live detach, restart or promotion was performed in this audit.

[Summary and paired intervals](summary.json) · [Shared-coin replay](step1000_mixture.json).

## Versioned 1,500-update handoff

`run_regraded.sh` waits for the atomic checkpoint and the matching latest save, checks the two archives, stops the old trainer, and takes the same GPU lock. The new run lives in `run/regraded`. `resume_regraded.py` copies the checkpoint's exact trace prefixes, retains the original artifacts by hard link, and checks the parent recipe and source hashes before changing its provenance. The world, both optimizers, candidate eye, carry, records, stream cursors and RNGs were verified on a CPU round-trip of the actual 1,000-update checkpoint. A short real-model CPU fixture also held uniform crop choices exactly when neither arm selected its learned branch.

The new evaluator uses shared mixture draws for acquired-history scores. It additionally tests separate banks of all 32 monitor and all 100 DEV game-overs with two paired draws per root. Each terminal bank must clear the existing margin independently. Historical promotion at the migration boundary, if any, is rechecked from the policy of the preceding checkpoint so the same candidate cannot advance twice at that boundary.

[Migration code](resume_regraded.py) · [Evaluator](grader_v2.py) · [Checkpoint round-trip](staging_test/verify.log).

The live handoff loaded absolute update 9313 and frame 14,338,048 from the durable save. The old and new acquisition traces each contain the same 1,000 chunks at the boundary. The revised GPU qualification completed for candidate 376. The 100-game DEV terminal bank clears the unchanged −0.010050 margin, with mean +0.011727 and lower bound +0.003448. The 32-game monitor bank has mean −0.004047 and lower bound −0.015374. The monitor bank is the sole failing condition, and the resumed policy stays at rung zero.

[Revised GPU qualification](../20261207_ap1p4_finetune/run/regraded/eye_qualification.jsonl) · [Regraded training log](../20261207_ap1p4_finetune/run/regraded/train.log).
