# Is it the snapshot, or continued learning?

[Initial failed test](recovery_rapid.json) · [Probe](diagnose_run.py) · [Cold trials](raw1-raw2.json)

- All 15 state groups and both logs loaded exactly. On the first subsequent 256-step update the three reported objectives were identical, and gradient norm differed by 0.00268%. The next step already failed to reproduce the learned eye's complete tape.
- Two independent cold loads of the **same** 587 MiB file in new processes agree on all forward groups including the tape and all location history. The optimizer and weights first diverged in backward. An initial probe inadvertently observed the eye optimizer's clip too. By that time every world parameter had been scaled by the different norm. The corrected probe saves the first, unclipped gradients. Of 396 groups 145 then differ, predominantly in the earlier belief layers.
- The diagnostic entry point initially tripped the recorded identity of the camera implementation when imported under another module name. I restored the original entry point with its original provenance unchanged. No source, state or orientation mismatch was waived.

Inspect the terminal derivative of a carried key in Mamba-3, which combines contributions from multiple heads with unordered additions. Compare a fixed-order evaluation of these same derivatives against the implementation on small examples and the actual update. Require a direct reference check, an update time and weight check, and an uninterrupted versus resumed comparison before relying on it. Look for independent residual variation in the sensing and denoising paths too.

## Mechanism

Mamba-3 SISO in this environment returns a key from the last token of each sequence. A later segment can depend on it. In its backward pass, four head contributions for a shared key used unordered additions to bfloat16, with an additional sum across sequences for a bias. Pinning launch shapes does not order these additions. [The new implementation](ordered.py) writes each key location once, accumulating its contributions in float32, and reduces the sequence terms for each bias separately. It changes no forward equation. [Autodiff check](derivatives.py) · [Raw comparison](terminal.json). Eight cases, two precisions, regular and packed streams and one or two key groups, were each repeated twelve times. All eight fixed-order cases reproduced. None of the original eight repeated exactly in all trials. Maximum relative discrepancy from independent double-precision differentiation was 0.000557 in bfloat16 and 0.000000118 in float32.

- Unmodified independent loads had 145 parameter tensors with different raw gradients. [Before clipping](raw1-raw2.json)
- Ordering the terminal contribution reduced that to four. The forward tensors and gradient norms agreed. The remaining differences were three range-convolution gradients and the cell-embedding gradient for predicting the glimpse. [Order only](sort1-sort2.json)
- Selected deterministic convolution and a fixed-order sum for the two small 81-position tables got all 396 gradients, both optimizers, histories and traces exactly equal between cold restarts. A global deterministic setting also worked in warning mode on these cases, but slowed the first measured update and warned about the image sampler. No global switch is required in the selected trial. [Targeted version](stable.py) · [Cold comparison](stable1-stable2.json) · [Broad flag](exact1-exact2.json)
- In this specific run the norm of the difference of the whole raw gradient, divided by its reference norm, was 0.0424% between unmodified calls and 0.0569% between the first ordered call and the first unmodified call. The relevant assertion is reproducibility with the new rule. There can be no single identical answer for all original interleavings.

## Restart with the selected implementation

[Full evidence](stable_recovery_rapid.json) · [Guarded entry point](lockstep.py) · [Snapshot and restoration code](continuity.py)

I then repeated the uninterrupted-versus-restarted comparison from the beginning of the short schedule with these three changes. This was a new diagnostic state, with the implementation and dependency sources in its identity. No production checkpoint was edited. A live 80% eye with its own teacher advanced on 16 real streams. At the interruption there had been 16 short training updates and **32 world starts**, including a reset inside the last short update. The new process read its state, built its own graphs and continued through two 256-step updates. At the first of these, the memory also discarded obsolete world rows. The live width changed from 1,032 rows before the update to 279 afterward.

All 15 state groups and the two logs matched after loading and at the end. The main losses and gradient norms matched exactly in both new updates. The test compared the actual weights, optimizer, eye, movement summaries, forecast and belief history, stored moments, camera history, RNGs, stream positions and the rest of the state. This checks this device, release mode, precision and trajectory. It is not a guarantee for a different GPU, compilation, an interrupted file write or all possible datasets.

To reproduce after the camera evidence and calibration are available, use the isolated trial runner in [GUIDE.md](GUIDE.md) with `derivatives check`, `lockstep replay first rapid` and then `lockstep replay resume rapid`. The earlier failure remains in the folder for comparison. The original and guarded checkpoint folders are separate.
