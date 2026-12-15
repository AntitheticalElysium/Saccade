# What the newer dissection explains — and what it does not

Read-only follow-up, 2026-10-30. Reviewed the pasted response and the newer DISSECTION addendum at `6ff3e0e8`,
`glimpse_field.py/json`, `glimpse_variance.py/json`, updated `token_geometry.py/json`, the action-routing helper,
the production objective and pixel density, and Seitzer et al. No additional training or intervention was run.

## Conclusion

The broad assessment is negative for repairing the original failure list. There is a plausible partial mechanism
for poor glimpse quantity learning, and stronger localization of some failures. Most failures still lack an
identified causal explanation of why M0.5 did not improve them. Observations, candidate mechanisms and necessary
causes should not be conflated.

## Supported measurements

- Glimpse value increments are small in the target metric: at the dominant guided centres, consecutive-class mean
  distances are about 0.30 (drink) and 0.23 (wood) times the class's 99th-percentile radius. Appearance distances
  are 2.28 and 2.67 times that radius. Checked the actual evaluation populations: all 204 drink appearance samples
  and 1,580/1,582 increments use centre (7,2); 452/456 wood appearances and 1,496/1,514 increments use (7,5).
- Numerical value explains about 16.6%/4.9% of within-positive glimpse-token variance, versus 96.8%/96.4% for
  periphery tokens. These are between-class geometric variance statistics, not fractions of recoverable information
  or unique causal contributions of correlated factors. Real-token neural readers remain highly accurate.
- The existing pixel reconstruction head fails to display quantities correctly even from real encodings; its
  learned scale is much broader at HUD positions than on average map pixels. Both remain poor after M0.5.
- At sigma 6.67, the directly measured clean-estimate direction score changes as follows (base→1500): drink
  appearance .4090→.6968, wood appearance .3559→.6534, drink increment .3531→.3373, wood increment .3393→.4658.
  These are projections, **not event probabilities**. Real-token increment references are .937→.944 (drink) and
  .905→.901 (wood). At sigma 20 the drink increment score is essentially flat, .3535→.3494; not literally identical.
- The sapling's initial appearance is geometrically substantial despite its failure to generate. Periphery digit
  and health changes are also well separated despite failed predictions. Those counterexamples prevent assigning
  every failure to small glimpse digit directions.

## A plausible mechanism, with limited scope

Fixation increases exposure to a crop. It does not ensure that the resulting losses put most of their effective
training pressure on the consequential change. A small quantity direction may matter little to aggregate latent
squared error, while pixel likelihood can partly accommodate a poor mean with a broad scale. More crop supervision
can therefore improve appearance/background fitting without establishing a precise action-conditioned update.

This is a plausible explanation of the pattern, not a proof that these effects caused the stalled increments.
Low geometric prominence is not lost information: the real-token readers already recover the values. Neither
does it make learning an increment impossible. The periphery's good digit geometry and bad dynamics show that
this cannot be the complete explanation.

The two objective routes must also remain distinct. `train.p1_losses` computes the pixel reconstruction/TSP on
real percepts. Those losses train perception, the grounding heads and relevant belief paths; they do not directly
score decoded pixels of the denoiser's generated samples. The denoiser is trained by G1 in latent space. A bad
pixel decoder is therefore a grounding/readout defect, not a directly demonstrated cause of generated latents.

## Corrections to causal claims

1. **"Action never used" is not established.** `evaluate.py:268` deliberately restores the real action in the
   denoiser's direct input while replacing the latest action in the belief route. Equal success under that hybrid
   conditioning cannot establish that the whole model ignores the action. Nor are the distributions identical:
   final drink increment rerun/NOOP-belief counts are up 148/148, copy 1,182/1,240, down 302/267, far 159/131,
   with 1,791/1,786 readable samples. The justified statement is that this route change does not increase the
   measured correct-increment count; it does alter other outcomes. Counts are conditional on readability and
   remain subject to the generated-token numerical-reader limitation.

2. **"The pixel loss asks nothing of the digit" is too strong.** It still penalizes wrong digit pixels. Broad
   scale can weaken that penalty's gradient. Seitzer et al. analyze such a feedback mechanism for Gaussian NLL;
   this model uses a discretized logistic likelihood. The conceptual concern is relevant, but Gaussian inverse-
   variance formulas and a causal diagnosis do not transfer unchanged. The reported approximately 20x scale
   ratio is exp(mean HUD log-scale minus mean map log-scale), not a measurement of the actual digit-gradient
   ratio. An underfit mean can cause broad scale as well as broad scale hindering further mean fitting.

3. **Fixed sampler code does not imply fixed suppression.** The sampled distribution depends on the learned
   denoiser as well as the sampling algorithm. Updated weights can improve or worsen rare-event sampling without
   any algorithm change. Historical P1 sampling diagnostics localize a prior failure; the contribution remaining
   after M0.5 was not re-isolated. Similarly, an unchanged likelihood form does not make a poor decoder inevitable.

4. **"The barrier is 10% chance" is not a causal diagnosis.** The substantial sapling appearance geometry weakens
   the digit-invisibility explanation. Its rarity is a relevant condition, but a correct model should still learn
   and sample approximately 10% in the appropriate contexts. Why this model fails to learn/preserve that rate is
   the outstanding question. More attention could in principle improve the conditional field; it did not do so
   adequately here. That is evidence about this recipe, not an impossibility result.

5. **"The world places the table but fails to render it" overstates what was observed.** M0 directly generates
   the joint percept; there is no separately validated hidden physical scene and renderer at this stage. The
   evidence is that its two output views disagree under the readers, often with periphery positive and glimpse
   negative. That localizes a consistency problem. It does not establish correct underlying world dynamics or
   identify why the glimpse output fails. Entity-count and arrow regressions likewise lack a separated cause.

6. **More gradient norm is not guaranteed progress.** A larger gradient share for a crop/class is not necessarily
   larger pressure on the quantity direction, nor an optimizer step that reduces its semantic error. Shared
   objectives and Adam's preconditioning matter. The earlier initial gradient accounting is not a measurement
   of useful digit-directed updates throughout the subsequent joint fine-tune.

## What this means for the proposed full P1

Starting guided training from initialization is a different question from repairing checkpoint 10. It could form
different representations; current evidence cannot establish its outcome. Conversely, the observed mechanisms
do not establish that guided-from-start training cannot fix the other failures. Parameter-displacement norms
cannot settle this either: they do not measure functional change or learning opportunity.

A matched guided-from-start run can use historical P1 as its control if source, data, initialization, stochastic
stream and training recipe actually match. It would address total-recipe benefit from the start. It would not
retroactively attribute M0.5's fine-tuning gains. A second random seed alone also does not estimate variability of
the guided-minus-random effect; that requires guided replication too. The nine-hour run is an empirical test,
not a fix established by the present diagnosis.

For the learning-progress gaze idea, a key question is whether progress in the selected loss tracks progress in
useful consequences. A chooser optimizing a loss that tolerates imprecise quantities could prioritize improvements
that do not repair the world. This is a research implication to test, not a demonstrated failure of the unbuilt
chooser.

Source: [Seitzer et al., ICLR 2022](https://arxiv.org/html/2203.09168), especially sections 2–3.2. Their analysis
establishes a possible Gaussian-likelihood optimization failure; applying that causal explanation to this learned
logistic pixel model requires evidence beyond a broad-scale statistic and a poor decoder.
