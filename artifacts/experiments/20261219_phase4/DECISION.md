# Phase 4 design I would carry forward

## What stays

One real look per tick. Serve the predictive eye that has qualified. The training mix stays at 80% learned and 20% exploration after qualification. Inference uses the learned distribution. Keep credit evenly divided between visual prediction and the joint likelihood of reward and continuation. Continue refreshing the teacher as the world learns. No actor reward, creature labels, terrain tags, unseen helpful destinations or commands arriving after the look enter the selector.

```text
completed real encounters ───→ world and Mamba retrieval
                                      │
prior belief + position + past action + periphery + record
                                      ↓
                        pre-look world computation
                                      ↓
                     one distribution over 49 windows
                                      ↓
                       one observed sharp window
                             ↙                 ↘
                update belief once         record the observation
                             ↘                 ↙
                       later real predictions
```

**Keep the access paths distinct.** The published v3521 computation currently runs the eight blocks for the current frame with the prior belief and record. It does not itself receive a direct place response or temporal attention history. Mamba can carry effects from completed reads into that prior. The integrated reader experiment gives the head the richer computation including aligned memory and the temporal context. It does not establish a reason to replace the qualified head. Where the world has already computed a relevant pre-look feature, a future look token should be able to consume it. Building a second search engine solely for gaze has not earned its cost. Neither the published head nor the integrated features are a demonstration that a future working Phase 3 read carries everything the eye needs.

This follows a timing principle. [Kragel et al.](https://pubmed.ncbi.nlm.nih.gov/32167468/) found different hippocampal timing before memory-guided looks and following fixations during encoding. [Najemnik & Geisler](https://www.nature.com/articles/nature03390) modelled the benefit of choosing one fixation over alternatives given evidence so far. Those results support examining both directions separately. They do not specify a mandatory anatomical route, a reward weighting or a separate search module in an artificial agent.

**The teacher and the decoder have different jobs.** TSP can forecast expected detail or decode a representation. The eye needs the difference in later prediction quality between two ways of spending the same look. A correct reconstruction of a chosen crop alone cannot attribute a later improvement to acquiring it. Conversely a later coarse-memory gain can come from the extra spatial write even when blurring the original crop preserves the effect. Do not train curiosity from raw reconstruction error or credit a highly weighted write on the basis of attention mass.

**One recipient change is worth testing on new worlds.** Feed the spatial estimate to the physical scene. The nine fine tokens can read that scene through attention. Avoid copying the exact same residual into them in the first reference. Continue to store fine evidence with its provenance. The [post hoc intervention](RESULTS.md#generating-the-entire-next-percept) preserved the physical draws and improved the generated glimpse on the frozen fixture. Treat this as a reference for a future test of learned recipient-specific projections. It does not justify removing fine perception or suppressing sensory updates to the belief.

## What remains conditional

- Keep one optional request as an experimental possibility. Its cue comes from pre-look world features, including the current scene and whatever past retrieval has already informed the prior. A null response declines information. Computing all scores and then returning a null does not skip lookup cost. Require a content-specific gain against a matched learner and a constant-response control on genuinely informative histories before promoting the added branch.
- If a working Phase 3 can use information that only a previous crop supplied, rerun the binding and feedback tests on its new checkpoint, with its own acquisitions. Validate history dependence with an informative intervention and a matched irrelevant one. Prioritize situations where a mistaken forecast is visible beyond one step. A case in which the entire answer can already be read from the periphery is a poor positive control.
- If the future usefulness of a crop is predictable at selection, the clean addition is a **paired difference in later real prediction loss** under two feasible looks. Apply it sparsely on factual streams with matched noise. Use earlier state only to allocate the look. Allow the teacher to see what happened subsequently, with held-out tests for selection bias. Keep the immediate objective and the outcome guards. Weighting short, long and cross-life delays remains a design choice until the gain replicates. Stop value/return at death. Allow physical predictions to use persistent evidence across lives.
- In a dream, the periphery must be generated before the eye chooses. Any generated patch belongs to the branch's own store. All original factual writes stay isolated. A later AP1 run should not silently include an unqualified sight policy, a new retrieval head and a new rollout curriculum in one comparison.

This is a recommendation for the next recipe discussion. The experiment does not change the canonical implementation.
