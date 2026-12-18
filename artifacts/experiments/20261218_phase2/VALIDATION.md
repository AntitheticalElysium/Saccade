# Frozen sensitivity check on the validation worlds

Small validation probes suggest a gap between genuine cue use and what can be decoded from an available record. Test whether the representation, competition among observations, or the training pressure on the shared match term helps explain this. This is a diagnostic after seeing validation examples. No effect on the locked test, no optimization, no new fit and no evaluation-driven selection.

Run both final unrestricted heads in FP32 on CPU, only the 24 validation worlds. Use the natural sampled teaching distribution for validation (one 96-query pass per world per seed, same proportions), then the independently defined matched recall pairs and witnessed changes. Use the exact training objective, first prediction from noise. At fixed weights measure the derivative of the loss with respect to a multiplier of the learned antecedent contribution, also by role. Compare unit multiplier to 0, 2, 4 and 16 on that objective. Average over frames after taking the mean at eligible sites as in training.

On cases sampled expressly to test revisions and retention, assess top rank and actual attention of the true trace. Run the complete physical sampler at the learned strength and after multiplying the cue by 4 or 16. Include the same tests after preserving the peak logit of the match term per location to separate selectivity from the change in absolute level vs null. These amplify features globally, use no class information and have no right to know which task is being asked. Report both tasks together, no best setting selection. A favorable result only with a verbatim key would localize a bottleneck, without establishing autonomous adaptive access.
## Results

[Raw sensitivity](sensitivity.npz) · [Estimates](sensitivity.json) · [Code](sensitivity.py) · [Summaries](summarize_validation.py)

Two frozen fits. One paired sampling draw each on 144 current changes and 72 paired encounters across 24 validation worlds. Separately, 2,304 frames per fit in the teaching proportions. Read percentages below average the last step's four reads.

| Antecedent match | Current answer | Weight on updated evidence | Both historical answers | Weight on requested event |
|---|---:|---:|---:|---:|
| As learned | 68.75% | 53.79% | 4.17% | 1.82% |
| ×4 | 63.19% | 48.80% | 7.64% | 6.76% |
| ×16 | 53.13% | 43.09% | 17.36% | 25.48% |
| ×4, keep peak | 63.19% | 48.61% | 6.94% | 6.67% |
| ×16, keep peak | 53.13% | 42.82% | 17.36% | 24.50% |

At ×16 the paired effects are −15.63 points [−21.88, −9.72] on current estimates and +13.19 [+4.86, +23.61] on joint recall. Both fits move in the same direction. Preserving the peak of the cue score per address leaves a similar tradeoff. The failure persists well below the supplied-evidence level even after amplification.

For the first physical prediction, a positive derivative means that a small increase in the shared cue weight would make the error worse.

| Teaching role | No match | As learned | ×2 | ×4 | ×16 | Derivative at 1 with 95% interval |
|---|---:|---:|---:|---:|---:|---:|
| Present, recent context intact | .02110 | .02146 | .02218 | .02341 | .02797 | +.00107 [+.00036, +.00208] |
| Present, fast state removed | .16227 | .04997 | .05045 | .05335 | .06313 | −.00187 [−.00315, −.00038] |
| Rehearsal, fast state removed | .17540 | .04947 | .04863 | .04868 | .04728 | −.00237 [−.00383, −.00122] |
| Training mixture | .09497 | .03559 | .03586 | .03721 | .04159 | −.00053 [−.00115, +.00018] |

Two facts constrain the explanation. First, the shared cue is useful even on the current question when the preceding periphery is its only recent visual context. Second, the actual physical training gradients on the global strength go in opposite directions for ordinary forecasts and rehearsal. These are local derivatives on frozen weights. They do not establish the effect of jointly adapting other weights. Multiplying this coefficient is a stress test, outside its training range.

## Where precision is lost

An additional [margin check](margins.py), run after looking at the validation results, examines only the normalized match term. [All 288 query/fit rows](margins.json). The supplied query is a verbatim copy and the correct source ranks first every time in FP32. That is expected with shared projections, and gives no evidence of generalization to noisy cues.

- The median score gap to the next event is only 0.0334. Its unnormalized weight is about 97% of the winner's.
- There are a median 70 competing events within one logit of the winner, including 29.5 with a visibly different terrain answer. With the cue term alone, softmax gives the correct event just 2.31% of the mass on average, or 54.62% if all observations with the correct terrain count. The full model gives the particular event 1.82%.
- Thus even a correct top match can have little influence. The two-candidate and forced-value checks on the separate test set are important. They distinguish competition among observations from the later use of evidence. A globally steeper cue is insufficient.

All validation intervals are exploratory, from 10,000 paired resamples of the 24 worlds. No altered multiplier was tested or selected on held-out games.
