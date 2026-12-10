# Correct baseline centering and prediction coordinates before the valid pilot

2026-10-19. Followthrough remains a finite exploratory SIMPLE-versus-REGRET
comparison under the user's standing authorization. An implementation/calibration
defect surfaced in its initial production trace. Preserve that attempt under
`followthrough/`; do not call it an objective verdict or modify its pinned source.
Only its own Python process was interrupted, preserving50-update optimizer/RNG
checkpoints and logs. Original parents and all previous experiments are unchanged.

## Measured defect, distinct from the old failed history gate

The action-only ridge baseline penalized its intercept and all four one-hot
blocks. Therefore it shrinks unconditional nonzero RFF offsets and can assign
apparent history-predictive skill to beating that offset bias. This is contrary
to the intended history-blind baseline as an estimate of achievable action-only
prediction. No new learned reference is needed to correct the algebra.

In actual CAL data, repeatedly selected function7773 (localH4,cell80,feature45)
has original skill .00014567, baseline MSE .00023030 and reference MSE .00008689;
the unconditional FIT mean has MSE .00007884, **better than the reference**.
Function3872 has original skill .00026431 but only .00004561 improvement over
that mean. Thus part of the protected skill is not incremental historical/state
information. This is a demonstrated calibration artifact on real data, not a
synthetic principle proof. It does not explain the old full-versus-latest history
gate, which does not use this baseline.

The raw future head also has to fit large per-function offsets before matching
tiny conditional skill. REGRET's preclip norms reached7197–44651 while SIMPLE's
were order1–4. A standard shared coordinate preconditioning avoids interpreting
unfitted unconditional offsets as a representation-retention deficit. This is an
optimization/parameterization concern; large norms alone do not prove its cause.

## One correction, no new reference search

Keep the exact full/latest learned head weights and all their FIT-OOF/CAL
predictions. Do not add training updates, head families, future functions, roots,
semantic labels or thresholds. Recompute only the action-only ridge algebra with
an unpenalized intercept: center X and Y within each original FIT fold, ridge .01
per query on centered coefficients, and add the FIT mean back. Same three folds
and all-FIT CAL prediction. Reapply the original fixed500-bootstrap simultaneous
guard, both CAL-half positivity and .05V threshold once. No tuning or alternative
baseline selection. Old calibration file is immutable; save a new corrected file.

For both student arms define physical predictions as

    g_j(b,U) = mu_j + sqrt(V_j) * h_j(b,U),

where mu is the original FIT-only per-function target mean and V is the existing
frozen scale, unchanged. This is fixed coordinate centering/scaling, no learned
capacity, new architecture, state-dependent bypass or Raw-input shortcut. The
proper physical-risk objective remains mean R_j/V_j versus worst excess R_j/s_j.
Both heads get the identical map and initialization. This is explicitly a
corrected parameterization recipe, not a claim to reproduce the raw-head optimizer
trajectory. Do not reuse biased/uncentered optimizer trajectories as valid arms.

Start valid arms from original parents with the same shared200 head-only warmup,
then1000updates/arm×2seeds, same random tapes, Mamba/heads/optimizer/clip and
evaluation endpoints as FOLLOWTHROUGH_PROTOCOL.md. No increase of the valid-arm
budget. Invalid partial updates are counted separately as debugging cost. Save
new outputs under `corrected_followthrough/` and use distinct source files. Resume
this corrected recipe only from its own complete optimizer/RNG snapshots.

The old average reference-history gate stays failed and its limitation remains.
Its status is not a veto on this prospectively defined exploratory comparison,
and no positive calibration claim replaces a common-readout retention result.
No further reference expansion follows automatically from any outcome.

Use FOLLOWTHROUGH_EVAL_DETAILS.md with this override: jointly trained head scores
must apply the exact stored mu/sqrt(V) map, whereas common readers retain their
own identical FIT-only standardization. Native labels and common readers never
train the world. Original reference/data hashes and invalid-run evidence are
verified before launch. Positive controls, paired episode metrics, costs and all
original no-world-improvement interpretation limits are retained.
