# Independent M0.5 results review — 2026-10-30

**Verdict:** the combined guided joint fine-tune makes genuine progress on generating new resource icons. It has
not demonstrated accurate quantities, coherent paired percepts, or usable recursive imagination. It also has not
isolated fixation's contribution from continued joint training. Those are different conclusions; the partial gain
is valuable without being a solution to the original problem.

## Evidence and scope

Reviewed the committed G results at `2b8d935f`, PLAN, evaluator, readers, raw per-context arrays, training log and
the relevant STEP_SPEC/TEST_SPEC contracts. `analyse.py` reconstructs the label-only context lists, verifies 22
source/checkpoint/reader hashes and independently reproduces 256 saved summary means. Its complete numerical output
is `analysis.json`. No world-model weights, recipe or canonical files were changed; no control arm was launched.

Additional read-only GPU checks regenerate drink/wood/table samples at base and final checkpoints, decode their
glimpses through the existing pixel head, and qualify that alternate readout on real absent AND present counters.
Scripts/results: `pixel_check.py/json`, `pixel_qualification.py/json`, `pixels_*.npz`, `qualified_pixels_*.npz`.
`pixel_qualification.json` supersedes the preliminary successor-only screen in `pixel_check.json`.

The regeneration is **not bit-identical** to the original evaluator: input eligibility and real-token readings
match, but 29–49 of 2,000 drink/wood value predictions differ (1.45–2.45%); the final table reading differs on one
sample. The cause was not identified. The new readout check is therefore reported separately, rather than silently
substituting these readings for the committed paired experiment. Its exact-value rates remain close: drink
appearance 6.37→20.59%, wood 12.28→37.72%, table 0.104→0.938%. Main rates below use the original saved arrays.

## 1. The question the experiment actually addresses

The original problem was that imagination often omits or misrepresents the consequences of actions. A useful world
must carry enough information to generate consequences and return consistent evidence to the actor's belief, then
support useful decisions. Lower average reconstruction loss is insufficient.

G uses every eligible hand-guided attempt, trains the full P1 objective jointly, and covers 95.18% of target-event
frames. Only about 13% of all frames are guided because the selected attempts are sparse. Encoder, Mamba,
denoiser and grounding/outcome heads train; the earlier frozen-component limitation has been removed.

However, G combines placement, further joint training, and learning-rate restoration. R is still missing. G-base
shows that this combined recipe can change the learned model; it does not identify which change caused the gain.
The label-based fixation rule is not the proposed learned learning-progress chooser, and can itself act as a
predictive context cue. R would isolate placement's incremental training effect, not remove that latter cue issue.

## 2. Exact consequence generation: partial and nonuniform progress

Primary readout: the generated glimpse at the consequence cell. Percentages mean that the qualified token reader
accepts the generated token and reads the exact intended end value, divided by the input-defined population.
Unreadable samples stay in the denominator.

| Consequence | Base | 300 | 750 | Final 1500 | Recorded end reached |
|---|---:|---:|---:|---:|---:|
| Drink absent→1 | 6.37% | 17.16% | 42.16% | 19.12% | 100% |
| Wood absent→1 | 12.28% | 23.46% | 42.98% | 37.28% | 100% |
| Existing drink amount +1 | 3.79% | 2.78% | 3.29% | 4.36% | 100% |
| Existing wood amount +1 | 8.26% | 8.72% | 10.44% | 10.11% | 100% |
| Table placement | 0.10% | 0.16% | 0.21% | 0.89% | 98.96% |

Appearance improvements are not just a few repeated episodes. Drink has 102 contexts from 80 episodes (204 draws),
wood 228 contexts from 204 episodes (456 draws). Final-base episode-level net successes improve in 25/80 drink
episodes, with none worse; wood improves in 95/204, with 3 worse. These describe this one training run.

At final, drink increments copy the old value in 65.80% of samples, wood increments in 75.83%; table copies the
pre-placement state in 99.11%. The tiny table gain is statistically detectable without being a practically adequate
transition model. The protocol's POSITIVE/DETECTED labels describe effect sizes relative to a declared improvement
threshold, not world correctness or policy success.

There is no uniform learned increment rule: for wood, 1→2 worsens from 13.57% to 7.36%, while 2→3 improves from
6.65% to 16.54%; 3→4 remains at 2.11%. The aggregate +1.85 percentage points hides that redistribution.

## 3. Leaving copy does not imply generating the right amount

Drink appearance's final 204 samples split into 39 exact-target readings, 52 copies, 85 other values, and 28
unreadable. Base was 13, 116, 53, 22. Thus 64 samples leave copy, but the exact-success increase is only 26.

Wood's final 456 samples split into 170 exact-target readings, 110 copies, 51 other values, 125 unreadable. Base
was 56, 286, 27, 87. A substantial gain coexists with greater rejection.

The support-only success ranges at final are [19.12%,32.84%] drink and [37.28%,64.69%] wood; base ranges are
[6.37%,17.16%] and [12.28%,31.36%]. Even assigning every base unknown to success and every final unknown to
failure leaves positive point differences of 1.96 and 5.92 percentage points. These are sensitivity bounds for
rejected samples only. They are **not** bounds on physical correctness if accepted generated tokens are misread.

The observed far digit readings cannot safely be described as literal rendered digits. An instrument accurate on
real encodings need not remain accurate on generated encodings. The next check makes that limitation concrete.

## 4. New cross-check: icon presence improves; the pixel decoder cannot verify amounts

The alternate route is the model's existing glimpse-reconstruction adapter and pixel head, followed by nearest
actual-renderer HUD templates. Its qualification includes absent prior frames, successful successor frames, and
the other real counter values; checking only the successful 0→1 targets would be a misleading constant-one test.

On real glimpses:

- Reconstructed zero counters are correctly read as absent: 102/102 drink and 228/228 wood at both checkpoints.
- Real nonzero counters are reconstructed as present.
- **Every evaluated real increment successor is decoded as value 1**, despite its true value being >=2: exact
  accuracy is 0/1,582 drink and 0/1,514 wood, at both checkpoints.

Thus this alternate route qualifies for **binary icon presence**, not exact quantity. It must not be used to
"correct" the token reader's exact-value rates upward.

On newly regenerated appearance samples, decoded icon presence changes:

| Binary presence through existing pixel decoder | Base | Final |
|---|---:|---:|
| Drink icon | 42.16% | 74.02% |
| Wood icon | 32.46% | 73.46% |

The accepted token reader also shows increased binary presence: drink 32.35→60.29%, wood 18.20→48.90% on these
regenerated samples. Its stricter exact-one readout is lower. These quantities answer different questions.
Both readout paths support increased icon generation; neither supplies independent confirmation of the alleged
far numerical jumps. This is useful progress on presence, with numerical meaning still inadequately validated.

It also narrows "perception improved": real-token numerical readers were already qualified before fine-tuning,
whereas the model's own decoder still fails to display quantity. Lower reconstruction NLL establishes a better
joint encoder/decoder likelihood, not newly retained numerical information. Even mean-pixel fidelity need not
improve with NLL: wood appearance reconstruction MSE rises 184.87→218.53 (8-bit pixel units squared), while its
NLL falls 1.150→1.118. This comparison does not identify the cause of that likelihood/MSE difference.

## 5. Same generated scene, two inconsistent readouts

Unlike comparing the separately selected guided and periphery routes, this calculation reads both outputs for
the **same samples** under guided histories, using `coherent`/`coherence_ok` in the saved arrays.

For final table-placement samples, all 1,918 paired outputs are readable:

| Generated table readings | Samples | Share |
|---|---:|---:|
| Both views say table | 17 | 0.89% |
| Periphery says table; glimpse says absent | 497 | 25.91% |
| Glimpse says table; periphery says absent | 0 | 0% |
| Both say absent | 1,404 | 73.20% |

This is an operational coherence failure between qualified readers, not proof of what an imagination-trained
actor would infer. Sensor views can legitimately differ; the concern here is the scale of disagreement alongside
near-perfect real-token qualification and the frequent jointly missing deterministic event. Merely improving
agreement is insufficient: the 750 checkpoint has more agreement largely because both views miss the table.

For increments, both views are readable on 1,414 drink and 1,303 wood samples. They agree on the intended increment
in only 4 and 14 respectively. That is 0.25% and 0.92% of the complete eligible populations. The target amount is
readable in the recorded data; jointly generated consequences remain poorly verified.

This does not impose transfer to the periphery as an extra success gate. A large, reliable gain confined to the
glimpse could still be worthwhile. The present exact-value gain is limited, with paired consistency unestablished.

## 6. The midpoint gain was not maintained

Paired 750→1500 comparison on the same saved contexts/draws:

- Drink appearance: -23.04 percentage points; episode-bootstrap 95% interval [-28.47,-17.61]. Across the 80
  episodes, 37 have net lost successes, none improve, 43 tie.
- Wood appearance: -5.70 points; interval [-9.70,-1.70].

Those intervals describe evaluation sampling, not training uncertainty. The decline is measured; its cause is not.
It cannot be assigned to the learning rate, bulk-loss interference, overfitting or stochastic optimization from
this experiment. The final checkpoint remains the declared endpoint; choosing 750 post hoc would not establish
a reliable training recipe.

## 7. Broader world behavior is not repaired

- Sapling increment: 0% generated against 9.17% recorded at both endpoints.
- Adjacent-zombie damage: 7.16→3.47% generated against 22.16% recorded; final-base interval [-5.12,-2.27] points.
- Risky low-health damage: 0→0.09% against 20.50% recorded. Some far positive-health readings shift toward copy,
  which is a reduction of one implausible behavior, not correct damage modeling.
- Failed drinking at a full counter: false-change readings 65.96→67.02%, with no detectable improvement.
- Movement stays strong: 0.910→0.915.
- One-step generated/real entity counts: zombies .23→.27 versus .43; cows .25→.27 versus .47; skeletons
  .14→.12 versus .16; arrows .13→.17 versus .09. This is not the S2 population, so do not apply S2's blocker mechanically.
- Belief probes show no broad retention change: HUD exact mean .767→.768, departed-entity AP within .005. One
  probe seed and a few rare-achievement exceptions do not identify memory as improved or as the cause of failure.
- Real-successor reward NLL improves .02514→.02381. It does not measure rewards on free-running generated
  successors or coherence between sampled rewards and sampled visible consequences.

The present report is one-step. It contains neither a new 16-step free-running evaluation nor an actor comparison.
No conclusion about decision benefit follows automatically from either the gains or these proxy failures.

## 8. What follows for the research direction

The defensible chain is:

1. The current architecture can improve resource-icon generation under this combined recipe.
2. More looking and lower grounded losses do not by themselves establish correct quantities or coherent outcomes.
3. The strongest unresolved measured interface is generation/readout of consequences, not a demonstrated lack of
   representable HUD information. The immediate-counter tests provide no basis for adding long-range spatial memory.
4. Learned progress-directed fixation, useful extra evidence from looking, recursive robustness and actor benefit
   remain untested here. These HUD targets are already readable in the periphery.
5. R is informative for attributing the improvement to placement versus continued joint training. It does not,
   on its own, validate numerical generated-token semantics or solve the remaining dynamics failures. It remains
   a manual decision; this review has not launched it.

The appropriate interpretation is **partial success of the combined training recipe, with stronger evidence for
presence than precision**. Neither declaring the fovea idea solved nor discarding it is supported. The point of the
next comparison should be attribution and ultimately decision value, not a growing list of proxy gates or a new
architecture inferred from one failed readout.

## Source check

Re-read [JEDI](https://arxiv.org/html/2605.13013v1), especially method equations 6–9 and its limitations. It trains
reward/termination on encoded real observations and generates latents through a sampler for imagination. It does
not establish that a good real-latent outcome head or denoising objective guarantees correct generated consequence
tokens. That separation is also explicit in this repository's `train.p1_losses` and TEST_SPEC.

![Saved primary outcome decomposition](outcomes.png)

The scripts and arrays in this directory preserve the checks, including exact-regeneration discrepancies and
the rejected exact-value pixel instrument. Further files in Claude's actively developing `dissect/` directory
are separate work; uncompleted results from them were not promoted into this review.
