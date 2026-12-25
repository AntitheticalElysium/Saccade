# Independent audit of the request-context experiment

18 December 2026 · frozen world 1 · no changes to the running recipe

**Keep mixed attention as a candidate. Hold promotion.** The new reader substantially improves the world’s treatment of changed places. Its learned output projections also interfere with a change in how the current view should look. The stored belief has yet to earn its place. A different consumer should test it under an objective that benefits from using it.

![Revision and sleep controls](findings.png)

[Protocol](PLAN.md) · [Methods](METHODS.md) · [Original results](../20261218_request_context/RESULTS.md) · [Independent statistics](audit.json)

## What was actually trained

AP1 world 1 and its sensory encoder, decoder, eye, Mamba and record were frozen. One learned access module makes four requests from the physical denoiser, with 2 softmax and 2 ordered stick-breaking heads. The comparison reader has 4 softmax heads. Every matching observation is kept. Candidates come from the learned location filter. The payload for this test is a fixed encoding of the acquired observation, produced with no earlier reads. The trained weights include the matrices turning each head's answer into evidence for the decoder.

The optional context is **the prior belief just before the stored observation**, after the preceding action. The current belief reaches the denoiser as usual. In the new design, the denoiser's hidden state generates a sensory query and a separate query against that prior. Removing stored belief from the key preserves Mamba's normal pathway. No reader writes into Mamba or changes future looks here.

Both seeds trained for 1,152 updates. The main arms used 8 live and 4 cold questions per update. The rehearsal arms added 4 cold historical questions with the prior belief reinstated through the usual denoiser input. They had more total targets. The objective in every case is first-step physical prediction from pure noise at returning sites. The four-step evaluation reconstructs a fixed recent history before the question. No live self-feeding, agent learning, policy, sensor-weight update or full-world training was involved.

## Which conclusions replicate

I checked every committed file against the per-world outputs, replayed the selection hashes and reconstructed primary contrasts from the hard predictions. The three adjusted intervals and both fits reproduce. Four-draw paired bootstraps keep each world intact.

- Stored-context mixed reader 79.47% on 576 changed returns vs 68.45% Phase 2, 53.04% four-store blend and 39.02% empty. The +11.02 point win over Phase 2 has an adjusted interval of [7.90, 14.32]. The bundle works. Its gain cannot be credited to adding the belief.
- Without stored belief 79.69%. The change difference of −0.22 points for adding belief has an exact one-sided bootstrap lower bound of −0.99826 points. That is a pass under the declared −1 point margin. Exact convolution of all 96 world draws agrees with the finite resampling result. The two fit differences have opposite signs. Removing this term at evaluation still gains 1.54 points. These are different questions about retraining and intervention.
- Mixed vs softmax, both without stored belief, gives +4.82 points [3.43, 6.23] on changes (fits +1.74 and +7.90). **One correction to the acceptance argument.** On the 192 obstructions the point difference is −0.39, but the one-sided lower bound is −1.43 points. The mixed reader would not pass that specific comparison if the same noninferiority rule were applied. This is an exploratory application of a rule locked for the belief comparison. It is neither a disproof of the effect nor a retrospective change of the registered decision.
- Dropping rehearsal in the same-run pairs gives +7.60 points with belief and +2.13 without. The cited +2.97 uses the *previous* no-belief run, which had a different rehearsal input. Check the [training code](../20261218_request_context/train.py) before attributing all of this difference to just one variable.
- The fraction of updated evidence matters. In the low-share group (83 cases with <5% clear updated observations) both mixed readers score 63.55%, newest 69.88%. Ordinary frame averages remain unresolved, and deleting an inconvenient world is unjustified.

## World 273 is a real state-transition failure

Step 3474 has no motion and no newly re-entering map cells. The agent fell asleep. Classic changes the player sprite and applies a dim grayscale transformation to the map when this flag switches. Errors across most of the frame can coexist with correct terrain. Reproduction matched all 13 archived per-arm MSE vectors exactly. The original included just 3 onsets among 192 ordinary frames.

[Actual training exposure](exposure.json) explains a blind spot. The training histories had 440,696 eligible live moments before imposing the return requirement. Of these, 246,281 were stationary, including 4,113 sleep onsets. The reader training selector requires a previously visible cell absent for >8 steps. Among its 156,645 eligible frames there were **zero stationary frames, zero sleep commands and zero sleeping frames**. Both training tapes confirm that exclusion. The original AP1 world had a different training distribution. The new projection operates on all supported cells at inference, including those seen a moment ago.

### Independent events and interventions

[Forecasts](events.npz) · [Paired results](events.json) · [Renderer replay](render.py) · [Physical interventions](replay.py)

The 95 remaining evaluation worlds supply 380 other sleep onsets (two bright and two dim per world), 355 unsuccessful sleep commands, and 190 each of maintaining sleep, waking and remaining awake. These are new events drawn from previously evaluated worlds. No onset overlaps the original scored panel. All 1,306 factual renders including the anchor reproduced exactly. The same underlying frame rendered with only the sleep flag reversed provides a second reference. Measure which rendering the predicted map more closely resembles. No such pixels or labels enter retrieval.

| Treatment on the 380 onsets | Full periphery MSE ↓ | Closer to awake ↓ |
|---|---:|---:|
| No read | .00976 | 0.92% |
| Earlier Phase 2 | .01771 | 4.11% |
| New reader | .05211 | 13.13% |
| Mixed, trained without stored belief | .04542 | 10.33% |
| All softmax, no stored belief | .03757 | 9.87% |
| New reader only at sampler step 1 | .01537 | 2.50% |
| New reader only at sampler steps 2–4 | .03602 | 9.41% |
| Learned retrieval, neutral output matrices | .00956 | 0.86% |
| Newest sighting, native output | .00956 | 0.86% |
| Newest sighting, learned output matrices | .05388 | 14.18% |

Onsets are over-represented here on purpose. The gap to empty is +12.20 points [10.16, 14.34] for looking awake. At least one wrong-state draw appeared in 74 of 95 worlds. Both lighting regimes suffer (18.68% dim, 7.57% bright for the new reader). About 93% of the excess map MSE vs empty lies along the difference between the two appearances. The corresponding clear-terrain accuracy difference is −0.43 points [−1.03, +0.23]. Waking was difficult independently, 7.89% opposite appearance both with and without the reader. There were zero opposite-appearance outcomes on the unsuccessful commands and ordinary awake no-ops.

The output intervention removes the excess even with learned attention. Transferring the matrices onto a static newest read raises the error by 13.32 points [11.28, 15.43]. This identifies a causal contribution of the learned output path in the frozen system. It does not establish that rescaling alone would repair it, or that the training selection is solely responsible. Retraining on representative targets would test the latter.

### What the fix would cost

[Matched transfer](transfer.json) · [Per-case predictions](transfer.npz) · [Interventions](transfer.py)

We returned to the original 96 evaluation worlds with matched noise and prefix. Intact-arm checks matched all saved labels and errors at worlds 216, 239 and 273. These are post hoc controls. No new fitting.

| Output path | Changed | Obstructed | Stable | Ordinary terrain | Ordinary MSE |
|---|---:|---:|---:|---:|---:|
| Request context as trained | 79.47% | 98.63% | 98.63% | 97.19% | .01748 |
| Restore initial projections | 76.02% | 98.37% | 98.05% | 97.13% | .01613 |
| Restrict injection to returning locations | 80.19% | 98.96% | 98.76% | 96.71% | .01663 |
| Mixed without stored belief | 79.69% | 98.37% | 98.57% | 97.13% | .01759 |
| Same, restore initial projections | 74.74% | 97.98% | 98.05% | 97.08% | .01610 |

Restoring neutral projections preserves a gain of 7.57 points [4.93, 10.16] over the Phase 2 reader but costs 3.45 [2.28, 4.64] against the trained candidate on changes. With no historical belief the same intervention costs 4.95 points [3.73, 6.21]. The learned projections are doing useful work as well as causing interference.

As a diagnostic, keeping the learned access but restricting it to the same returning locations on which it was supervised yields +0.72 points [+0.26, +1.19] on changes and −0.48 [−0.80, −0.20] on ordinary terrain. The restriction gives the empty read on the entire stationary panel by construction. This does not justify a hand-coded visibility mask. It establishes that much of the loss is avoidable. Test learning on the full operating distribution with matched revision coverage before changing the permanent architecture.

## What the recall failure establishes

The controls measure reinstatement of two particular observations, with identical command and camera, from the same archive using only a change in the prior belief. The trained context arm got both right in **5 of 2,288 paired outcomes** across four distinct pairs. The no-key control got 3, the empty reinstated read got 8. Forcing the correct encounter through the learned values got 1,616 (70.63%). Readout worked when supplied. Learned access did not.

[FP32 query audit](cue.json) · [Code](cue.py). Across 286 pairs and two fits, direct copying of the prior identifies the two target rows in every case, as does direct comparison through the same projected key space. This is an identity check only. On an extra paired first sampler pass, the learned request's actual attention favors the correct one of the two over the other **for both cues** in 2.27%, 1.57%, 2.62% and 0.70% of pairs at the four depths. This check considers only which member wins inside a pair, even if some third candidate received most attention. The reinstated cue exists. The learned world-to-key comparison rarely switches appropriately. The test is negative for this access path and training recipe. It cannot tell us whether a belief consumer would learn to request relevant experience in another task.

## What Phase 3 should ask

[Eight-step replay](laws.json) · [Longer follow-up](delayed.json) · [Periphery check](hud.json) · [Spatial reach](reach.json)

The previous [opportunity rule](../20261217_memory_design_review/RESULTS.md) asks for an earlier, different life and location revealing the resource yield, and a new interaction for which experience in the current life alone still permits different increments. The simulator supplies these facts for evaluation only.

| Variable-law worlds | Drink | Cow | Ripe plant | Total |
|---|---:|---:|---:|---:|
| Fit, 48 worlds | 365 | 298 | 31 | 694 |
| Fresh, 48 worlds | 384 | 320 | 48 | 752 |

I replayed the same commands and random numbers from each exact pre-action state with another compatible yield just at that event. In all 1,446 comparisons the counter changed. Across the available first eight actions, **zero reward or survival differences**. 1,423 have the full eight. Extending the replay gave:

| Horizon | Reward differed by then | Survival differed by then | Entire horizon available |
|---|---:|---:|---:|
| 16 | 0 | 0 | 1,386 |
| 32 | 7 | 0 | 1,281 |
| 64 | 32 | 1 | 1,113 |
| 128 | 128 | 23 | 824 |

Count each branch once per column, ending at the first death or tape boundary. This is conditional on the real actions. It does not bound a policy's ability to exploit the information. A sparse future loss can also give a recurrent state credit for earlier inputs. These readings show why relying on the usual 1–8 step reward forecasts alone would make a poor test of learning this fact.

A simple nearest-example readout on the **one periphery token** for the relevant counter decoded all four quantities (before and after both interactions) for all 752 fresh cases. It was given the slot, times and event type. The published eye covered the counter just 4 times immediately after the older event. Gaze-dependent acquisition is not necessary for this particular signal. Requiring eye gains here would be misleading.

Only 132 of 752 cases had any overlap of the current map with the designated latest decisive different-site transition under the actual scope rule. Allowing any individually decisive earlier-life observation, including same-site, raises coverage to 443. The remaining 309 have no such direct overlap at query time. This is generous to spatial access because food and drink counters are outside the 62 map slots. Other indirect evidence or earlier reads could still help. A three-yield world is also solvable by a small persistent summary. It is a valid test of cross-life information, insufficient on its own to establish event-specific recall.

## Before the next AP1

1. **One narrow qualification of the world read.** Keep an independent history and a mixed reader with no mandatory historical belief as the baseline. Train and judge with real forecast and recent history, including starts, static actions, hard transitions, already visible terrain, new cells and revisits. Retain matched revision exposure so any lost gain is visible. Compare learned versus neutral projections and the existing streaming baseline on a split that no longer serves for diagnosis. Exercise real prefix reads, terminal flushes, actual long histories and short self-fed branches. Preserve the original thresholds and declare state-transition tolerances beforehand. No rule for when the game is sleeping.
2. **Phase 3, one causal recall into Mamba.** Use a learned request over transition evidence including the actual peripheral and HUD observations, stored outcomes and prior state if tested. Permit a null response. Test an identifiable earlier encounter against an unrelated exchange, no memory and a small persistent world summary, then deny later retrieval to isolate carry through belief. Separate sensory consequences from reward. For the world-constant tasks, success against empty does not establish specific encounter retrieval. If the summary suffices, first measure support for naturally different local consequences or ambiguous associations before claiming or teaching a richer faculty. No artificial historical reconstruction objective for the physical world.
3. **Phase 4, ask whether memory should influence a look and whether that look improves later evidence.** Keep the current predictive objective as the default. Compare two actual sharp looks on the same history using the same future trajectory and noise, writing only the selected evidence into each private archive. First keep subsequent looks fixed. Then let them change. Test the self-selected eye and check threat and outcome competence. Use a cohort with a measurable information difference such as [the earlier selected return test](../20261217_memory_design_review/RESULTS.md), and an independently sampled panel. Add delayed credit only if a useful, predictable gap exists. Unchanged performance where the periphery suffices is not a failure.
4. **Integration and preflight.** Build the production path only after these choices. Distinguish world and life boundaries in collection, state, evaluator and resumable checkpoints. Verify a one-step causal implementation and gradient flow before optimizing. Resolve the motion-head schedule in [AGENT.md](../../../saccade/design/AGENT.md), the eye's replay/calibration refresh, actual data mix, unseen layouts and S1. Smoke-test from scratch, compare straight-through vs resumed updates, train/evaluate at both 64 and 256, and time the full combination before quoting a budget. AW1 and AL1 are downstream.

[Workload](workload.json) across 454,318 live forecast opportunities on the 96 fresh worlds averaged 15,714 candidate observations across all map cells, median 6,200, p99 148,477. Counting only returning cells reduces the mean to 406 before heads, depths and noise passes. This is a count of possible comparisons, not a speedup. The exact experiment uses a precomputed perceptual archive and frozen world, so neither a canonical runtime nor end-to-end training cost follows from it.

[Reproduction, scope and file formats](METHODS.md)
