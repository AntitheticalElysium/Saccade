# PI failure localization — 2026-10-19

```mermaid
flowchart LR
  H["Real history, 15 observations"] --> B["PI belief: health information accessible; resource timing weak"]
  B --> E["Hard emission: discards some graded information"]
  E --> F["Recursive input: wrong present state and scene"]
  F --> B
  O["Replace latest input with real frame"] --> F
  L["Older history: clock phase / previously seen entities"] -. "next controlled test" .-> B
  G["Stochastic support: swaps cannot change HUD or mob counts"] --> E
```

**The two requested diagnostics are complete. They do not support a single-bottleneck account.** Some consequence
information is accessible before emission, current-state errors matter during recursion, and the short observation window
leaves resource clocks ambiguous. None demonstrates a repaired world or readiness for actor training. PI_ENTER is excluded.

The fixed protocol uses D and both plain PI u3000 seeds, 3,200 local transitions from 200 distinct DEV episodes, and 4,000
episode bootstrap draws. Probe FIT/CAL/AUDIT episodes are disjoint; CAL unused; no DEV fitting or calibration. Existing
TRAIN targets, weights and checkpoints are reused. There are 83 health, 89 food, 127 drink and 73 energy decrements.

## 1. Belief versus emitted consequences

Fixed anchored ridge heads predict actual successor HUD tokens from local belief + action belief, or the emitted HUD.
The same current-token/action anchors and fixed regularization are used. No LN is applied to an expected token. The
primary PCA-192 belief comparison matches nominal emission-probe width; the predeclared full 512-dimensional sensitivity
guards against PCA discarding a consequential direction. The latter has more inputs and is an accessibility test, not a
capacity-matched causal isolation of the output head.

| One-step event AUROC | D full belief / native state reader | PI s1 | PI s2 |
|---|---:|---:|---:|
| Health decrement | .850 / .935 | .915 / .800 | .904 / .861 |
| Food decrement | .565 / .649 | .542 / .579 | .576 / .575 |
| Drink decrement | .577 / .661 | .635 / .546 | .645 / .561 |
| Inventory gain | .920 / .979 | .970 / .960 | .979 / .961 |

PI's full-belief drink advantage over the native reader is resolved: +.088 [.022,.155] / +.084 [.021,.145]. AP improves
.047 [.020,.085] / +.026 [.002,.054], but remains only .097/.079 at .040 prevalence. Health AUROC improves +.115
[.051,.178] / +.043 [−.014,.103]; its AP advantage is not resolved. These pooled on-policy scores are **not** within-root
counterfactual action discrimination.

Two qualifications change the interpretation:

- **PCA hides useful information.** PI health AUROC is .744/.835 with PCA versus .915/.904 uncompressed. A negative probe
  cannot establish that the belief lacks the information. The same applies to nonlinear accessibility claims.
- **Discrimination is not calibrated consequence prediction.** Full belief does not beat the fitted emission probe on
  overall squared error for health, food or drink at both seeds. Fitting a reader on emitted states also improves their
  use. The real-successor positive control reaches AUROC/AP 1.0 for all four decrements, so those labels are readable.

**Established:** some graded consequence information survives in PI's belief and is less accessible through native
emission/readout. **Not established:** that all resource failures are a hard-gate defect, or that a different readout alone
would repair imagined consequences.

## 2. Latest-frame intervention

Each intervention retains the original native older prefix and replaces only its last input frame. Outputs are never fed
into later interventions. Noise/actions/batch shapes match. Native FP16 forecasts match the historical trajectories at
**every depth**; all-real semantics match the prior fresh-history execution. H1 arms are identical, future-dummy effect is
zero, world BN count is zero, and parameter/checkpoint digests are unchanged.

| Local forecast at rollout depth 16 | D | PI s1 | PI s2 |
|---|---:|---:|---:|
| Health MAE: native → latest-real → all-real | 1.146 → .292 → .264 | .942 → .234 → .230 | .922 → .223 → .219 |
| Drink MAE: native → latest-real → all-real | .732 → .247 → .252 | .907 → .267 → .261 | .874 → .263 → .258 |
| Mob occupancy ES, bank: native → latest-real → all-real | .0693 → .0608 → .0630 | .0642 → .0444 → .0458 | .0631 → .0443 → .0462 |

PI bank-mob ES improves −.0198 [−.0258,−.0135] / −.0187 [−.0248,−.0122]. Latest-real is not resolved worse than all-real
on that score. This is a factual local prediction intervention, not a coherent corrected H16 rollout or a comparison with
the later states of a different simulator branch.

**The counter-offset control matters.** Supplying the real current HUD mechanically corrects inherited counter offsets.
After subtracting each arm's own last-input counters, PI health increment MSE improves .140/.145 → .092/.103, but drink
remains .065/.066 → .066/.061. All-real drink increment MSE is .063/.060 versus .0528 for zero change; its excess is
resolved at both seeds. Endpoint recovery therefore does not imply recovered resource dynamics. MAE alone favors the
zero-change median for these rare events; squared error is also reported.

**Established:** the latest input contributes substantially to factual scene/health error. **Not established:** that
self-fed training alone fixes it, or that older-than-15 memory is unnecessary. The intervention supplies new information
and can create a synthetic mixed history. Earlier self-fed negative results remain relevant, with their different models.

## 3. Two additional falsification findings

**Clock timing:** a source-checked phase tracker, initialized with all legal phases, retains the true phase without repairs.
Even with privileged annotations of past resets, none of 70 ordinary awake food decrements or 91 drink decrements has
uniquely determined next-step timing from the native 15-observation counter history. Across all actions the corresponding
counts are 0/89 and 0/127. This establishes ambiguity in that counter-history summary, not an information-theoretic ceiling
over every RGB correlation. It supports testing older history before blaming the output mechanism alone.

**Arrivals are not synonymous with fresh spawning.** On the single factual path, count first visibility of each entity
absent from the root view, restricted to types absent from the root (the earlier arrival stratum):

| Provenance | Zombies, 41 events / 36 episodes | Cows, 68 / 54 | Skeletons, 34 / 30 |
|---|---:|---:|---:|
| Already active at root; seen within its 15-frame context | 2 | 16 | 10 |
| Already active at root; unseen in that context | 24 | 34 | 18 |
| Activated after root | 15 | 18 | 6 |
| Of those activations: fresh spawn / DO reactivation | 7 / 8 | 18 / 0 | 2 / 4 |

All reconstructed slot visibility matches exact panel labels. Potential same-step slot-reuse cases are tracked; none
contaminates these counted events. These are factual event counts, not the 32-key fan's conditional probabilities. Most
arrivals here cannot be supplied by merely recalling an entity visible in the native window. Conversely, memory is relevant
to a nonzero subset. Neither “all memory” nor “all fresh innovation” is supported.

**Confirmed simulator behavior, not a new PI bug:** `do_action` replaces every mob mask by `health > 0` on DO, reviving
positive-health inactive slots before movement. In a CPU paired control with fresh spawning disabled, NOOP leaves a nearby
inactive zombie absent and health at 9; DO reactivates it and health becomes 7. In the recorded 16-step futures there are
37/34/53 such slot reactivations for zombies/cows/skeletons. This changes the taxonomy of some arrivals; it does not
invalidate evaluation against the simulator actually used. The simulator is not modified and no special repair is proposed.

## 4. Implications for the WHITEBOARD

1. **Separate unpredictability:** resource-clock uncertainty, unobserved active entities, fresh spawning, and action-driven
   reactivation need different explanations. A single generic “stochasticity” label is inadequate.
2. **Chance granularity:** existing evidence that PI's swap channel conserves counts/HUD remains a support restriction.
   Memory cannot expand that stochastic support; a general generator must eventually represent appearance and consequences.
3. **Reconstruction-free retention:** graded consequences are partly accessible, but accessible information and calibrated
   emitted transitions remain distinct. No encoder change follows from this audit.
4. **Memory addressing:** within-15-frame feedback results do not answer longer history or off-screen recall. The completed
   frozen 31-observation control below finds no accessible drink gain; trained longer history remains a separate question.
5. **Decisions/cost:** no actor result is claimed. Native resource increments and stochastic support remain inadequate
   grounds for an imagination-learning pilot. The priority remains faithful consequential imagination.

Source/measurements: [protocol](PROTOCOL.md), [scores](../../eda/pi_failure_localization_v1/scores.json),
[paired rank intervals](../../eda/pi_failure_localization_v1/rank_intervals.json),
[increment control](../../eda/pi_failure_localization_v1/increments.json),
[clock audit](../../eda/pi_failure_localization_v1/phase_identifiability.json),
[arrival provenance](../../eda/pi_failure_localization_v1/arrival_provenance.json),
[simulator control](../../eda/pi_failure_localization_v1/simulator_mask.json).

Execution caveat: rejected combined-autocast attempts and their logs are retained. The accepted separate feature stage
passes exact TRAIN/cache and all-depth rollout parity; the cause of that numerical execution sensitivity remains open.
It is not attributed to BN. Subsequent longer-history extrapolation must pass its own native-interface check.

## 5. Completed separating followups

**Longer input alone did not help.** Fresh matched FP32 extraction, FIT-only full-belief ridge, identical targets/episode
splits and length covariates compare short15, older-real histories up to 31 observations, and repeated-prefix controls.
Native interfaces, repeated calls, causality and unchanged weights pass. PI drink AUROC short→long is .635→.626 and
.646→.622; paired changes −.0097 [−.0287,.0078] and −.0245 [−.0449,−.0056]. Against the same-length repeated-prefix control,
long is worse at both seeds: −.0178 [−.0360,−.0015] / −.0318 [−.0521,−.0128]. AP does not improve. Yet a legal-phase tracker
with the extra counter history identifies timing for 56/91 ordinary drink drops and 17/70 food drops, versus 0 for each
with 15 observations. Available historical evidence and this checkpoint's linear accessibility are different. This
negative does not refute longer-context training, nonlinear accessibility, or a different time representation.

**Belief exposes mob motion, not a general arrival solution.** Fixed supervised diagnostic occupancy heads use exact TRAIN
labels from 3,669 FIT draws /2,549 episodes; no world is optimized. On 3,200 real-history DEV forecasts, current-patch/action
anchor AP versus PI belief AP: zombie .290→.509/.490; cow .204→.370/.375; skeleton .109→.219/.219. Proper Brier also improves
over the anchor. For currently empty zombie cells, AP .004→.237/.225; this includes movement/camera effects. These are
marginal probabilities, not coherent sampled dynamics. Reader choice matters: zombie Brier from belief .00389/.00396
does not beat native samples decoded with the stronger real-fit reader (.00370/.00379), although it beats the bank reader.

When the entire type is currently absent, zombie AP remains .00066/.00077 at .00033 cell prevalence; cow .00126/.00112,
skeleton .0148/.0303. This fails to expose a strong location predictor for new zombies/cows. It does not establish loss
of arrival propensity or an information ceiling. A registered attempt to sum clipped cell marginals is **inconclusive**:
it overpredicts counts badly even with true-successor features (e.g. predicted .566 versus .0206 actual zombies in the
absent-type stratum). Do not interpret that failed aggregation as evidence that belief lacks presence information.

The native PI chance operator's exact per-type count/HUD conservation remains a separate, confirmed support restriction.
Neither marginal readout gains nor longer history can demonstrate coherent innovation through that operator. The matched
memory-training control is registered separately in `20261019_pi_memory/`; no encoder replacement follows from these tests.

**Direct support verification:** in both freshFP32 native caches, eight samples at each of3,200 fixed real histories have
exactly identical zombie/cow/skeleton counts under both readers (maximum count span0). The opened32-key simulator forks
already have H1 count variation at19/200 zombie roots,87/200 cow roots and14/200 skeleton roots. H16 fan count variation is
161/193/94 roots respectively. The H1 comparison establishes a real conditional-support mismatch. The later numbers
describe simulator variability; they are not compared to teacher-conditioned local forecasts, and do not imply that PI's
entire recursively generated count distribution has zero variance (`count_support.json`).

A single registered frame-level presence ridge, prompted by the failed count aggregation, is also inconclusive as a
calibrated arrival predictor. For absent-type zombies, belief AUROC .617/.654 and AP .034/.035 versus anchor .618/.030,
but mean predicted probability .190/.202 versus .0206 observed. Even real-successor pooled features give AP only .092
and probability .196, showing that this pooling/readout control is inadequate for an information-absence claim. It is
retained rather than tuned on DEV (`stochastic_presence.json`).

Followup artifacts: [long scores](../../eda/pi_failure_localization_v1/long_scores.json),
[paired intervals](../../eda/pi_failure_localization_v1/long_rank_intervals.json),
[phase evidence](../../eda/pi_failure_localization_v1/long_phase.json),
[mob accessibility](../../eda/pi_failure_localization_v1/stochastic_access.json),
[inconclusive count aggregation](../../eda/pi_failure_localization_v1/stochastic_counts.json),
[17-artifact source verification](../../eda/pi_failure_localization_v1/followup_integrity.json).
