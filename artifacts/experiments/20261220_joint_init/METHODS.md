# Three live consumers, one starting convention

## Timings and paths

For arrival j, x is the view including its separate chosen crop, p is the coarse grid, l denotes lighting, a the executed action, b⁻ the belief after the action and b⁺ the corrected belief after seeing its consequence. The experience fields are snapshots. The predicted belief has 256 channels. The full periphery has 81 × 16 channels and lighting has eight. The command alphabet is the 17 actions already in AP1.

```text
p[j−1], l[j−1], a[j−1], b⁻[j]             committed experiences i < j
             │                                      │
             ├──── common fields for Q                └── K and observations
             │
             ├── world    registered earlier views + learned local score
             │              → physical prediction, no same-frame glimpse input
             ├── eye      current periphery + 49 window features + prior
             │              → one scene request → modulate each window → choose crop
             └── Mamba    current percept including the chosen crop + current outcome
                            → request after mixer 3 → add to percept stream
                            → mixers 4–6 → b⁺[j] → a[j] → b⁻[j+1]

Commit j with its own sensory evidence and the context known before observing it.
```

The shared part of each request was chosen to be knowable *even by the physical predictor*. Each consumer still has its own more informed query. For example the eye has current peripheral features and Mamba has the actual crop. The new term has access only to the last executed action. That action can be an excellent cue for predicting its immediate consequence, yet a useless cue for a memory needed to choose it. The earlier [explicit-question test](../20261220_retrieval/CONTENT.md) supplied the relevant cue. Here there is no such assistance.

In [access.py](access.py) each map has three matrices, with 128 outputs grouped into four heads of width 32. For one head, let u mean unit Euclidean normalization.

```text
C[j] = √32 u( u(Ws [p[j−1],l[j−1]]) + u(Wa[a[j−1]]) + u(Wb b⁻[j]) )
logit_r[j,i] = ordinary_logit_r[j,i] + ⟨C_Qr[j], C_K[i]⟩ / √32
```

This gives a self-match of √32 at initialization for a repeated identical complete cue in the copy arm. Self-reads are illegal. A new life's first incoming cue is zero. Repeated actions receive no explicit bonus. Like any useful cue, repeated commands can produce high similarity through the geometry. There is no class label, task flag, priority rule or forced match. One trainable K plus three trainable Q maps add 807,424 parameters (4 × 128 × 1,577), counting only the added maps. Both controls allocate them too.

* **copy** draws K once and copies its tensors to separate Q parameters. They can diverge on the next optimizer step.
* **independent** draws Q independently and rescales each parameter row to K's corresponding norm. Same sizes, input fields, null options and normalization.
* **absent** starts as copy with the new score multiplied by zero. It retains the readers. This isolates whether adding this score helps given the other changes. It is not AP1 with memory removed.

The world and belief can train the write code. The eye has a stop on K and a separate optimizer for its own request and read. Historical observations and states are detached. Where the world and belief have shared K gradients, the pilot tests their combination. It cannot assign the overall effect to one recipient's training.

## What was exercised

* [Live acquisition](live.py) runs the eye from the model's own current periphery and prior before extracting each real crop. v3521 scores the windows with a learned memory modulation. The gaze read modifies the 48-wide window features, keeping the pooled scene feature intact. Both the gaze and Mamba readers use two softmax heads with a null and two ordered heads with a remainder. Existing query terms include normalized content and a learned function of relative time. The additional cue enters before the head-specific normalization of attention. The two-step raw value includes periphery, chosen glimpse, gaze coordinates, lighting, action, reward and termination.
* The Mamba query includes the percept token and its processing through three mixers. The residual is applied to that token before mixer 4. Mamba's world losses and read are differentiable through a training chunk. The sensory archive stays detached. This allows current queries and answers to learn without backpropagating across lives.
* [Spatial retrieval](spatial.py) uses Phase 3's trained reader for each of four physical banks and the frozen calibrated location matcher. The score enters only among legal views of the requested world cell. Eye and Mamba retrieval have no such spatial filter. The reader and denoiser train together. A separate observation pass extracts four projected values under 7/8 context noise without earlier context. The experimental writer's noise code uses step index 3 for this signal (the old Phase 2 helper used 2). Its output maps are frozen, but the denoiser producing the features continues to learn. Earlier projected values remain snapshots. Direct injection into the nine fine tokens is zeroed equally in all arms. Previous fine features can influence future predictions.
* Life changes reset record, recurrent state and temporal history. The same world's earlier encounters remain eligible. Same-life entries must be at least five frames old. Global storage skips initial observations with no completed transition. Spatial storage can retain initial views. Positions are measured. Calibration and archive indexing come from the [earlier layout](../20261218_phase2/layout.py). This study uses current experience in its own frame, without data from the actor's future.
* There is no AW1 motor or AL1 value consumer trained in AP1. Recorded gameplay supplies actions. This is a from-checkpoint integration test for the predictive stage. The same external actions make the environment outcomes independent of the policies' gaze. Neither return as an actor nor imagined rollouts are tested.

## Training

See [initial plan](PLAN.md), [controls](LOCK.md) and [fixed budget](SCHEDULE.md). We used groups 21–27 from the same persistent-world generator with 520 commanded transitions per world. The comparison uses the first 512 observed positions including terminal and starting states. [Acquisition](acquisition.json) contains IDs and map hashes. All 168 maps differ from each other and from the 504 earlier maps. Each of the three arms has 72 TRAIN worlds, presented once in nine cohorts of eight, microbatch four, truncation 32, 16 updates per cohort. No selection by test result.

The weights and original optimizer state come from AP1 world 1, checkpoint 10 at update 15,625. The spatial reader starts at Phase 3 update 1,800. The world, Mamba, prediction and outcome heads, TSP and pixel decoder continue under AP1 losses. The sensory encoder, initial gaze scoring network and original place-value maps are frozen. The effective gaze policy changes through its trained read. World learning rate 1e−5 with original scales, spatial reader 2e−5, new world parameters 1.5e−4. Gaze learning rate 2e−4, two updates on each batch of teaching sites. Gradient clipping at 1.0. World training uses one bootstrap lane per four; held-out flow uses none.

The actual policy samples at 80% learned and 20% uniform in training and 100% learned for evaluation except the standard initial uniform look after reset. The simplified teacher uses the penultimate frame of each chunk where a ten-frame window fits within the life. Four distinct looks are sampled uniformly at a site. A private branch takes each candidate crop and reruns the percept, belief update, next prior and spatially conditioned next prediction. They share the action, noise and a uniformly sampled next visual probe. Credit targets are centered joint outcome and visual log scores standardized by the trained controller's scale. We optimize both equally. This pilot does not reproduce the full AP1 rehearsal, site sampler, qualification or publication process.

The streamed state enters the next chunk. The replay used for gradients is chunked, with real observed history and no gradient into past snapshots. Its numerics can differ from the contiguous streaming path. Training logs preserve the mismatch. The teacher, masks, timed command, read gradients and restore checks are in [check.py](check.py) and [checks.json](checks.json). The preflight caught an import collision and a missing import. Both were repaired before the comparisons. Reversing the order of crops changed their scores by at most 4.77e−7. The streamed fixation tape, next state and G1 reproduced exactly for the single checked restart. This does not guarantee deterministic retraining. Fit checkpoints support continuation between complete groups of worlds.

## Judging

[Evaluation](evaluate_live.py) runs each final model from fresh resets with common generated noise, uniforms and external action tapes. The primary coarse MSE uses every eligible cell on a registered return after a gap longer than eight steps. Outcome log probability is the reward log probability plus conditional survival log probability of the observed result, computed from the streamed prior, skipping resets. All-frame flow is the original per-element ramped AP1 G1, including fine perception and light. Fine targets depend on the selected crop, so fixed-probe gaze results matter. The periphery and outcomes have common physical targets.

[Analysis](report.py) resamples the 96 whole test worlds in pairs 10,000 times, preserving each metric's own numerator and denominator. Compare the copy to both controls at 97.5% confidence on each primary. Secondary and intervention intervals are 95% descriptive. One training seed, common map split and initialization of every unrelated component. Intervals cover sampled worlds only.

The nested tests keep each run's own prior tape, existing attention scores, values, current evidence and noise. The **drop** switch removes the extra score for one consumer. The **rotate** switch permutes only that score among entries older than eight steps, per query and within the legal address for the spatial reader. Belief replay additionally disables its entire read within a 32-step block. The tests retain earlier state and incoming snapshots. They measure conditional reliance rather than a second closed loop. The place intervention and four actual gaze alternatives are scored in every fourth chunk. Score differences can be exactly zero when a cue changes probabilities without changing the sampled crop. Identical outcomes under the two added-score switches in the absent control are required. Cross-life opportunity counts use [simulator replay](exposure.py), after collection for grading only.

Separate [cue ranking](address.py) uses the fixed long archive from earlier experiments and isolates the new term. It takes the mean score across heads to rank all earlier eligible transitions. Any earlier life's unambiguous example of the same interaction counts. The exact reference percentile is also reported within prior interactions with the same command. Averaging probabilities within heads is reported separately. The inputs come from a fixed AP1 tape. The spatial column in that test deliberately omits location filtering to compare the code itself. The actual spatial consumer cannot retrieve arbitrary places. Neither ranking nor a supplied source is a measure of prediction. See also [value projection follow-up](PAYLOAD.md) and [innovation](INNOVATION.md).

## Reproduction

Use the repository environment with PYTHONPATH set to the absolute repository root, MAMBA_DETERMINISTIC=1 and JAX_PLATFORMS=cpu. The original checkpoint, earlier experiment caches, 13 archived groups, map hashes of groups 13–20 and Phase 3 reader snapshot are needed. Work from a clean experiment run directory. Generated RGB, lane caches, intermediate predictions and snapshots stay in ignored run/. Run these commands from that experiment directory with the root still on PYTHONPATH. The supplied-score address output of the disabled control is only an initialization check.

```sh
python collect.py
python evidence.py
python decode.py
python extra.py
python nonlinear.py
python expected.py
python projection.py
python motion.py
python exposure.py
python check.py
python fit.py copy independent absent
python evaluate_live.py smoke
python evaluate_live.py copy independent absent
python gaze_control.py absent copy independent
python report.py
python behavior.py
python offset.py
python split.py
python lineage.py
python address.py init copy independent absent
python payload_audit.py copy independent absent
python chart.py
```

The initial evaluation batched the later eye intervention with a longer set of already masked rows, recomputing projected keys in a different shape than live acquisition. The disabled control failed its exact-choice check at 5 of 375 sites. The three policy comparisons and all their streamed probabilities were already computed live. [gaze_control.py](gaze_control.py) replays all of those histories, captures the original online inputs at the decision, and evaluates both switches from exactly those inputs. It checks exact probability and choice equality and retains both sets of outputs. The revised score files use these exact-context interventions only for the secondary eye switches. No primary was recomputed or moved. The two alternative switches changed a total of 11, 9 and 10 sampled choices respectively in copy, independent, absent (two choices per site). Maximum replay differences and maximum changes in live and uniform control scores were zero in all three. The same script also runs the [separate response control](EYE.md). An initial attempt at the latter caught a singleton time dimension in the output hook before scoring. The current version indexes the one time point explicitly. A preliminary unseeded standalone initial family in the address audit has been replaced by an RNG replay checked against all the disabled-arm matrix rows. The absent-family address file measures the underlying code if enabled, not an applied score.

The committed JSON and compressed arrays allow inspection of the evidence without rerunning training.
