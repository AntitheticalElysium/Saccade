# Reliable exposure moves ranks without repairing hard retrieval

The update-1,000 Gumbel patch checkpoint was tested with fixed candidate
pools. Across the TRAIN replay, 208 distinct requests from 49 episodes
supplied 1,036 witness offers over 793 request/noise rows. The exposed DEV
stratum had 189 offers over 153 rows from 39 requests and 20 episodes.
The full unassisted read used the original 781 poolable requests from
25 episodes. TRAIN and DEV came from separate corpus splits.

Only the memory projections updated. The exposure and no-exposure G1 arms
used the same starting checkpoint, requests, noise and 768-step optimizer
schedule. Their two read pools differed only in the last candidate of
intervened groups. The target-aware rank control was allowed to see witness
identities. No witness identity was given to the G1 optimizer or scorer.

| Arm, 768 updates | DEV witness in hard top five | Unassisted verifiable archive groups served | Archived loss vs start | Full loss vs start |
|---|---:|---:|---:|---:|
| Start | 0 / 189 | 1,879 / 2,140 | reference | reference |
| G1 without exposure | 1 / 189 | 1,858 / 2,140 | +0.48% [−1.97, +3.57] | +0.43% [−0.17, +1.01] |
| G1 with exposure, seed 281132 | 31 / 189 | 1,899 / 2,140 | +2.46% [−1.58, +7.03] | +0.95% [+0.39, +1.60] |
| G1 with exposure, seed 281133 | 31 / 189 | 1,910 / 2,140 | +1.96% [−2.13, +6.80] | +1.84% [+1.05, +2.76] |
| Supervised rank control | 185 / 189 | 199 / 2,140 | +1003.91% | +1865.08% |

The matched exposure arm kept 30 more offers [12, 50] than the control.
Under the normal archive read, exposure changed archived loss by +1.97%
[−2.71, +7.55] and full loss by +0.52% [+0.08, +1.00] relative to that
matched control. The deliberately supervised control proves the scorer can
order these offered candidates. Its shared reader projections and full
archive behavior deteriorated. That model is a control for rank, with no
claim to predictive utility.

At 192 updates the first exposure seed kept 13 offers. Its full-panel
archived loss change was −0.21% [−1.34, +0.82]. The 768-step result
establishes small rank transfer without a useful quality gain in this
frozen-world setup. The second seed improved fully noisy archived loss
by 5.19% [1.23, 9.63] in isolation. The first seed and the paired comparison
were unresolved at that level, and ramp-weighted losses failed the gate.

The original-model coverage audit initially overlapped an evaluation and
ran out of GPU memory before saving a score. The serial rerun supplied the
base counts. All complete unassisted arms passed streaming, future-payload,
and glimpse-cascade checks.

Reproduce with `experiment.py capture dev 6`, `capture train 28`, and
`capture train 28 --without-exposure`, then `fit` and `deploy` as shown in
the plan. Machine-readable paired results are in `run/summary_768.json`.
