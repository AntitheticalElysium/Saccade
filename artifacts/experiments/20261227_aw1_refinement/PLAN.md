# Can one intention survive fixation?

This is a bounded AW1 continuation on a **finished, motor-free** parent. Its only permitted production parent is the [new Craftax AP1](../20261227_ap1_shared/PLAN.md) at 25.6M observations. An intermediate snapshot or tiny model can be used to check shapes and causal controls. Neither can stand in for a trained parent. Stop if the actual parent has failed or cannot be verified. Keep the AP1 directory, canonical package, maze continuation and prior studies read-only.

## What is being compared

The question concerns the 25 December experiment's eight-token, shared-key motor. Compare its next-command objective, with identical history, visibility, demonstrations, number of trainable parameters, and starting weights. This deliberately differs from the earlier one-token, eight-horizon proposal in AGENT.md. A command is supervised only when demonstrator-controlled, awake and followed by an actual transition. Keep every other step as ordinary history. The executed action always enters the world in its original temporal order. No label, outcome of the current choice or unseen crop enters a provisional decision.

| Name | Before the crop | After the crop | Classifier input |
|---|---|---|---|
| Packed | 8 blocks | Fresh state in the same 8 blocks | Prior plus learned correction |
| Carry | 8 blocks | Update that state, reuse the same 8 blocks | Prior plus learned correction |
| Split | Blocks 1–4 | Update that state in blocks 5–8 | Final plus its own correction |
| Late | No proposal | Blocks 1–8 | Final plus its own correction |

The update adds the change in the situation and belief embeddings. It keeps the eight provisional vectors, without duplicating the periphery or task. The correction matrix starts at zero in every learner. The 8-layer blocks and query modules have the same shapes. Packed versus carry isolates feeding the provisional state through the second pass under a matched readout. Split versus late tests dividing a fixed processing budget around fixation under a matched direct readout. Split versus packed is a system comparison with *both* a readout and a compute change. Execution equivalence of packed and two separate calls was tested [before training](../20261226_motor_and_eye/ARCHITECTURE.md).

## One shared stream, four private learners

Resume the physical world with the original AdamW groups, final learning rates, streams, full prehistory, place store, belief, record and eye. Training continues in chunks of 64, using the full 16 streams, the normal world losses, the predictive eye's ordinary teaching, and its qualified acquisition. The short run is below a 2.56M-observation publication interval. Copy its previous eye state into a private log with offset zero. No publication override, actor-to-world gradient, paired command lessons, extra simulator labels in the loss or changes to the world by one particular policy.

The motor watches half the streams, with both corpora represented, on the context pass of the updated system's actual training observations. It can use the world's features at all eight layers. The current 9 fine tokens and corrected belief stay masked to the first decision. Share the same 5,120 offered past cells at each step among all actors, reprojecting values with their own weights. All four start with empty private temporal caches. Nothing else resets. Use the experimental motor's AdamW settings, mean per valid command, clipping at 1, and a short warm-up and cosine schedule for the chosen pilot length. The warm-up terminates after 5 percent. The common world has no loss on the choice of the expert. The actor always gets its own gradient and optimizer.

Match the parents and steps before interpreting any data. Check the first forward, actual masks, informative gradients, full private saved state, actor restore and absence of actor changes to the world's gradient or optimizer in the rehearsal. Test a second label tape without changing sensory input. Compare the past of different worlds and check that the current command cannot answer its own question. Full integration and the disk budget are constraints on the study.

## How long

Make the decision on **time only** before looking at any held-out actor scores. Reserve time to evaluate AP1 and to evaluate the pilot. Use the rehearsal clock to choose a complete common budget among 128, 192, 256, 384, 512, 768, 1024, 1250 updates, with a timing margin. If not enough time remains, deliver the verified implementation, describe the rehearsal and stop. If hardware limits interfere, reduce microbatch size or do fewer complete matched updates, recording any deviation. A short single-seed fit can establish feasibility and reveal large effects. A null result on it is insufficient to pick an architecture.

## Judgement

Evaluate disjoint DEV worlds, from reset, using the correction to the training mask above. Use common real histories and draws. Keep recent and earlier-memory cases distinct using the older teacher's separate labels where present. Report paired demonstration NLL and accuracy, how often the provisional and final command disagree, and a direct intervention on memory. Aggregate whole worlds for intervals. Report controls even when the useful cases are rare. The two primary contrasts are carry minus packed and split minus late, with lower NLL better. Multiple alternative differences and subgroups are descriptive. Include actual cost and peak memory. Do not infer actual reward, a mature AW1 or an adoption decision from command imitation.

If there is time, also run a direct test of motor → gaze → motor on this learner. Compare causal crop distributions given the periphery alone, the prior belief, or the prior motor state. Keep the learned predictive eye as a separate reference and never change its serving. Compute the posterior and post-crop motor again after each tested crop. Keep any training of the selectors separate from the test episodes. Control for address effects by degrading a crop at the same location. A control signal with no useful consequence for the final choice does not justify coupling. This last experiment is explicitly conditional on fitting the actors, and distinct from both a lamp test of the wiring and joint training of an active gaze loop. The [completed active test on mazes](../20261226_motor_and_eye/GUIDED.md) is separate.
