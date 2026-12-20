# One eye through AP1, AW1 and AL1

Proposal for approval · 20 December 2026 · No canonical change or launch.

## The causal contract

```text
belief predicted from the previous step      current periphery + lighting
past actions, sensory record, position                   │
              └──────────────────┬───────────────────────┘
                     pre-look physical features
                                 │
                   one-way look token over 49 windows
                                 │
                    one sampled 3×3 sharp crop
                                 │
         world and belief receive actual sensory evidence
                ┌────────────────┴────────────────┐
        commit the encounter             corrected belief and
          once, causally                 post-look world features
                                                    │
                                  recorded action in AP1
                                  motor policy in AW1 / AL1
                                                    │
                            consequences and next predicted belief
```

**What integrated means here.** Keep the [existing one-way look token](../../../saccade/gaze_rollout.py). The current-view physical computation uses the world's eight blocks, spatial rotations, previous action, predicted belief, coarse view, light and record. One learned query pools 49 candidate-window representations and scores each against that summary. It operates at the end of that computation. It cannot see the candidate crop. The current selector has no direct place response and its temporal attention has no earlier frames. The teacher does have history. Sharing the weights and sharing an identical forward pass are different claims.

The gaze policy has no separate episodic request, special novelty criterion or rule for what to fixate. The consequences of an earlier retrieval can reach it through the next prior. This is a path available to a working belief reader. Its benefit depends on what that reader learns. A token propagated through every layer, or changing the input to a full temporal and place-conditioned state, requires separate justification. Retain the same input contract in dreams, starting from generated periphery. Alternate crops use private copies. Neither the future action nor its outcome can help choose today's look.

## What changes with experience

| Stage | Training signal for the eye | What changes elsewhere |
|---|---|---|
| AP1, prediction | Equal standardized credit for next-step visual and joint reward/continuation prediction. | The world and belief keep learning. Actions are recorded. |
| AW1, watching | Continue AP1 exactly. Record action-related credit at zero training weight. | Post-look motor tokens learn imitation on demonstrated actions. The crop can immediately affect the action. |
| AL1, acting | Keep predictive credit on real experience. Test additional task-return advantage for looking. | The body chooses an action after seeing the crop. A baseline before the crop values what was already known. |

### AP1

Trade one feasible sharp look against other feasible sharp looks, within the same scene and with common noise. The [teacher](../../../saccade/gaze_credit.py) recomputes the percept update for each option. It conditions on the same logged command. Its visual score is the log likelihood per RGB value of an independently chosen next crop, conditional on a noisy future periphery. Its outcome score is log p(reward) + log p(continuation given reward). Each is centered across alternatives and scaled separately. Combine them equally. The [selector](../../../saccade/predictive_eye.py) learns both targets. No raw reward bonus, belief-distance objective, gaze demonstration, privileged object label or auxiliary recall loss.

Use the existing timing as the default. Start uniformly. Begin collecting labels after 786,432 frames, 16 sites per 4,096 frames, half uniform and half stratified by next outcome. The latter changes exposure. It is not an unbiased estimate of natural frequencies. Bootstrap with 608 sites and all 49 choices, then use four per site. Keep the 0.0002 learning rate and 0.125 temperature. Teach continually. Test candidate and incumbent against uniform and each other on their own histories every 10% of training. Run the existing six draws in three reciprocal pairs per window. On qualification use 80% learned and 20% uniform acquisition in training. Keep the last qualified eye on inconclusive results unless it itself fails the withdrawal rule. Use 100% learned sampling at inference with a qualified policy and the normal initial uniform look at resets. No forced ramp.

The [design note](../../../saccade/design/EYE_AND_MEMORY.md) proposes coherent rehearsal and calibration. The shipped implementation anchors half the later examples to the original bootstrap representation. The checkpoint-7 test did not establish that refreshing or quartering the rate beats the incumbent. Preserve that distinction when planning the next run. Keep the measured default for a comparable run and require an explicit decision before changing it. Carry a single coherent bundle of scorer, input scaling, output scaling, publication version and rehearsal metadata through checkpoint and resume.

**Required sign-off after the memory decision.** Exercise streaming acquisition, independent teacher branches, qualification, real evaluation and imagination on the same memory contract. Assert no future leakage, no same-frame sharp crop in selection, no private writes escaping, a single committed update, correct death versus world reset, and reproducible restart. The existing qualification code uses a limited history and does not exercise the full persistent-memory pipeline. Preserve a common comparison with world 1. Also report complete persistent histories, ordinary versus enriched events and earlier-life coverage. Validate any cost-saving reimplementation against this causal reference.

### AW1

After the look, expose the sharp evidence to motor tokens. In evaluation replay the same history, including all memory reads and the action-independent random draws. Recompute the corrected belief and the post-look motor prediction for each alternative. The factual expert command is a grading target. Mask injected random commands. Report separately how much is gained by sharp detail at the same window and by the chosen window versus another feasible sharp window. Compare both to an independent judge and to actual independent play. Do not pay the eye simply for making a particular action easier to imitate.

### AL1

The recommended policy factorization is p(look | pre-look state) × p(action | pre-look state, look, acquired evidence). A task or current intention available before looking can condition both. A future motor sample cannot. First allow gradients for relevance only through evidence of better returns under different looks. Use a baseline V_pre of what was known before looking and compare return with that baseline. For a paired test, hold environment noise and the initial state fixed and let subsequent actions respond to the acquired information. Test the complementary condition with actions clamped. If the camera has no physical effect, changing only perception must not let a dreaming policy manufacture rewards. Any physical camera motion or time cost belongs in the transition model.

Measure on real decisions before using imagined advantage. Separate return estimation, predictive loss and policy improvement. No permanent coefficient or automatic schedule is established. Do not let a return continue across death. A persistent environment can preserve information the agent observed.

## Reopening a direct gaze query or a delayed objective

Require evidence that the selector can anticipate which information matters from its legal inputs. Compare against a matched policy with identical observation budget and real predictive evaluation. A correct response should beat a constant, a wrong-world response and no response. For delayed teaching, test actual gains beyond the one-step teacher with two sharp alternatives, a same-location acuity control and full causal histories. Distinguish capability under forced useful observations from spontaneous selection. Existing diagnostics have not passed those tests.

## Biological grounding

People allocate gaze toward information useful for an ongoing task, and plans for the hand and eyes can separate or reinforce one another. [Walking under task and uncertainty changes](https://pubmed.ncbi.nlm.nih.gov/28114501/) and [coordinated pointing and saccades](https://pubmed.ncbi.nlm.nih.gov/21270450/) support a common purpose with distinct selections. [Hippocampal recordings during eye movements](https://pubmed.ncbi.nlm.nih.gov/32167468/) distinguish activity preceding memory-guided looks from activity following observation. These findings motivate the timing and information flow. They do not specify software interfaces, weights or a training curriculum.
