# Native forecast test — completed 2026-11-06

**Fine evidence is acquired and has a connected numerical route through belief
to future latents, but it does not improve the tested physical forecasts.
F3 also fails the predeclared coarse-clear capability criterion. This does not
identify a uniquely broken mixer, Mamba, or denoiser.**

```
Fine source distinction readable: yes
                |
                v
Mixer / Mamba / memory change: yes (isolated fine-content change)
                |
                v
Future physical latents change: yes
                |
                v
Correct local creature forecast changes: no detected event flips

Separate control: coarse-clear forecasts are themselves unreliable.
```

## Run and controls

F3's complete evaluation queue had finished before GPU use. No training,
architecture repair or source expansion. Frozen F2/F3 checkpoint10 and own
S1 readers, same16-step Euler/churn cascade on both worlds. Full real prefixes,
common seeded uniform fixation histories, real past actions/outcomes, fixed
future query. The removed scene is a local observation-response intervention
sharing the factual prefix, not a guaranteed feasible alternative past.

Two fixed F3-qualified cases, four independently rendered source keys each,
six observation conditions,64 samples per condition/key/world. Eight fixed
coarse-clear reference cases, two conditions,32 samples per branch/world.
Total7,168 generated next frames in141.9 seconds. Raw latents retained.
No follow-up training or experiment queued.

Fresh source confirmation used32 new render keys, all retained. The first four
were selected prospectively for native generation. Fine reconstruction correctly
distinguishes BOTH alternatives for ALL four selected keys on both worlds;
native forecast failure cannot be explained by a failed fine-source readout on
those actual inputs. The fine readout is two-template pixel contrast through
the native decoder, not a semantic classifier or proof of ideal coarse-history
insufficiency.

Smoke: exact single-prefix repeat; sham fine change gives identical memory and
samples; isolated fine pairs have identical p/v/fix and physical context K/V.
The fine cache therefore cannot directly change the future physical stream;
the observed physical output differences travel through memory conditioning.
All14 pinned implementation/source files remain unchanged after the run.

## 1. Source information survives independent confirmation

| F3 current source | Coarse kind-reader present recall | Pre-crop TSP present template choice | Fine reconstruction present template choice |
|---|---:|---:|---:|
| Skeleton ep17/t821 |5/32 (15.6%)|14/32 (43.8%)|30/32 (93.8%)|
| Zombie ep29/t197 |14/32 (43.8%)|12/32 (37.5%)|25/32 (78.1%)|

All removed alternatives are correct for all three instruments. TSP uses full
real history and current coarse, not the current fine crop. Coarse and fine
columns are different readout tasks; they are not an equal-task accuracy
comparison. Native TSP vs fine uses the same pixel contrast readout. A stronger
coarse/history observer might still recover the fact.

## 2. The native forecasts still fail on these sources

Event: the selected kind in the visible one-step reachable region. Means over
the four fixed source keys,256 generated draws per condition. The real-world
and real-frame reader values come from the paired32 simulator futures.

| Source | Real world event | Reader on real futures | F2 generated, focused | F3 generated, focused |
|---|---:|---:|---:|---:|
| Skeleton |100%|F2/F3:81.25%|4/256 (1.56%)|5/256 (1.95%)|
| Zombie |96.875%|F2/F3:96.875%|2/256 (0.78%)|1/256 (0.39%)|

F3 removed-scene rates are1/256 for skeleton and0/256 for zombie. Across both
worlds, every source/key has exactly the same detected-event sequence when:

- focus is replaced by a disjoint look;
- the factual fine tokens alone are replaced by removed-scene fine tokens;
- present fine tokens are inserted into the removed scene.

Each isolated fine comparison has0/256 paired event flips. A zero-width
empirical bootstrap interval is not evidence of a mathematically zero effect:
conditional on these four source images, the independent-draw zero-flip bound
is approximately1.17% for the mean flip probability at one-sided95% confidence.
This is not an interval over unseen episodes, training seeds or architectures.
The direct fine-token swaps are partly counterfactual; the natural-gaze
comparison has the same bounded event null.

Underlying reader probabilities change very slightly, not exactly zero. F3
present-fine effects on mean max kind probability are -0.0000573 (skeleton) and
-0.0000165 (zombie); paired MC intervals include zero. These do not amount to a
useful corrected forecast. Per-key results remain visible inNATIVE_SUMMARY.json.

## 3. The failure is not confined to fine-dependent inputs

| Four coarse-clear sources per kind | F2 generated present | F3 generated present | Same reader on real present futures |
|---|---:|---:|---:|
| Zombies |34.38%|45.31%|92.19%|
| Skeletons |40.63%|54.69%|92.97%|

Removed specificity is100% in both worlds. F3's observed improvements here
do not reach the declared75% capability criterion; only four episodes per kind
and one world seed were tested. Case-bootstrap95% intervals for F3 present
rates are[16.41%,75.78%] and[21.88%,87.50%], respectively.

Do not hide variation: F3 zombie references are90.63%,3.13%,31.25%,56.25%;
skeletons90.63%,84.38%,3.13%,40.63%. One skeleton reference legitimately leaves
view on9/32 simulator draws (event rate71.88%). These are conditional forecasts,
not a requirement that every branch contain the object.

Thus the model can produce readable creatures in some clear cases, but cannot
reliably express known creature evidence across this bounded reference bank.
The prerequisite for attributing a fine-use null to one particular integration
component is still not satisfied.

## 4. Where the perturbation goes

Isolated fine changes produce nonzero frame embeddings, Mamba states, emitted
memory and future physical-latent differences. F3 memory RMS deltas are
0.00415–0.00543 for skeleton and0.00423–0.00504 for zombie. These coordinate
values prove connectivity only; they do not establish semantic retention,
adequate magnitude, or which layer loses useful accessibility.

A post-result descriptive audit re-read the SAVED generated latents, without
resampling or model fitting. CPU re-reading exactly reproduces all original
primary event decisions (zero discrepancies). Under focused factual F3 inputs:

- skeleton is detected in the target region1.95%, anywhere in the map18.36%;
  any creature is in the target region15.23%;
- zombie is detected in the target region0.39%, anywhere in the map49.22%;
  any creature is in the target region3.13%.

Creatures elsewhere need not be the selected identity: other mobs can exist.
These readings show that the outputs are not simply universally entity-free;
they do not turn the missing local forecast into successful tracking. Frozen
reader error on generated out-of-distribution tokens remains unknown.

## Conclusion and boundary

The native fine encoder/decoder can resolve the selected current distinction.
Its influence reaches belief and generated latents. The required physical fact
still fails to appear, and this forecast stack also struggles when coarse
evidence is clear. We have NOT proved that the global projection destroys the
fact, that Mamba ignores it, or that the denoiser alone is responsible. We also
have not proved unique information absent from every coarse/history reader,
fine-use benefit for an actor, or anything about unseen candidate families.

This bounded test ends here. It does not justify another local mixer repair
on its own, nor another automatic candidate/probe search. Review the broader
F3 forecast competence before choosing a new architecture intervention.

## Reproduction / instrument corrections

NATIVE_PLAN.md, NATIVE_PINS.json, native.py, NATIVE_STATUS.json,
native_results.json, native_confirmation.json, NATIVE_SUMMARY.json,
native_output_audit.json and native_latents/*.pt contain the full record.
analyse_native.py summarizes the predeclared comparisons.

First smoke found BF16 prefix chunk-layout differences (RMS.00457,max.04155).
Rather than loosening tolerance, the final script uses S1's single-call prefix
and checks exact repeatability. A subsequent logging error serialized the
sampler's unchanged infinite s_tmax; metadata now writes that value as"inf".
Both failed smokes and their exact sources are preserved in their named
subdirectories. Neither changed a scientific parameter or selected a forecast.
