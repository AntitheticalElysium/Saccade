# Which way does memory communicate in Saccade?

December 10, 2026. Frozen four-store P1.5 continuation, CPU. The learned archive demonstrably carries information forward into a picture of a remembered place. The recurrent belief demonstrably affects what is stored. Those findings establish two directions of influence through the denoiser. The observed-frame Mamba update and pre-look head both read the present percept and recent record directly. The archive has no direct input to either computation. The experiments below distinguish that missing edge from a broken archive reader.

```text
Real history → Mamba belief ───────────────────┐
Learned location → per-cell aligned archive ───┼→ denoiser → generated coarse view → gaze
Recent record + context + action ──────────────┘                   │
                                                                  ↓
                                                       simulated next Mamba belief

On a real observation:
real coarse view + recent record + prior belief + action → gaze → real fine glimpse
real coarse view + real glimpse + spatial record + outcome/action → next Mamba belief
current belief + observations + denoiser hidden states → place-store values/strengths
sensed motion → learned location code → place-store keys
```

The encoder projects the spatial percept, fixation mask and record into the observed-frame belief update. The gaze head reads the current coarse percept, previous record, command and predicted belief. The archive injects retrieved content into each pair of denoiser layers. At commit time the first layer of each pair supplies the features for its corresponding store. The pose-derived key and content-dependent write strength are separate quantities. Across optimizer updates the denoising loss can change Mamba through its attached belief conditioning path. That gradient co-adaptation does not deliver a specific recalled episode into the factual Mamba state during a forward pass. During ordinary training the gaze teacher can evaluate visual improvements using place memory even though the deployment head receives no archive token. [Belief and store](../../../saccade/model.py) · [Factual training order](../../../saccade/train.py) · [Pre-look inputs](../../../saccade/gaze_rollout.py) · [Gaze credit](../../../saccade/gaze_credit.py)

## Paired interventions on a trained world

We selected 24 distinct DEV episodes with one clear, unchanged terrain cell returning after an absence, independently of any model prediction, from the earlier 48-episode panel. The original panel permits gaps of eight through 64 steps. The trained temporal window has four frames; the alignment rule compares archived matches with sightings in the past eight frames. We held real observations, crop, action, source cell, target cell, recent record, populated temporal cache, checkpoint and diffusion draws fixed. Immediately before the four-step sample we independently changed the entering belief to its value 16 steps earlier, and the archive read to the learned initial readout at the correct pose. Only the **current** archive read changes. Its earlier contributions to the populated context are shared by both arms. Two diffusion draws were averaged within each episode. Brackets are 95% paired bootstrap intervals across episodes.

| Inputs to the sampler | Target-cell latent MSE | Whole-map latent MSE |
|---|---:|---:|
| Current belief, actual read | 0.000164 | 0.02508 |
| Current belief, empty prior | 0.271764 | 0.04489 |
| Earlier belief, actual read | 0.000162 | 0.02546 |
| Earlier belief, empty prior | 0.258165 | 0.05783 |

Removing the actual read raises target-cell MSE by **0.27160 [0.12287, 0.44231]** with current belief, and by **0.25800 [0.10976, 0.42899]** with the earlier belief. The absolute effect of substituting earlier belief at the focal cell is two millionths with the archive intact. This tests static place content. An earlier real belief still contains correlates of current history, so the comparison cannot measure the entire contribution of Mamba. On this checkpoint an earlier independent test held the latest observation fixed and obtained next-reward NLL of 0.0713 with full history, 0.4102 with the eight preceding observations and the current one, and 0.8498 with the current observation alone. Reward forecasting and terrain reconstruction use different information. [Current results](run/memory_dialogue_20261210.json) · [Earlier test](../20261203_fine_memory_danger/RESULTS.md)

We fed each generated frame into the same entering Mamba carry and record, with the same true action, reward and continuation used for both branches. Changing the archive read moved the **next Mamba vector** by RMS 0.02050 [0.01562, 0.02609] and the gaze distribution on the **generated coarse frame** by total variation 0.04668 [0.02304, 0.07524] at 40% learned fixation share. On the same **factual** coarse observation, changing only the entering belief moved gaze by TV 0.00530 [0.00335, 0.00760]. These measure causal sensitivity. Neither changed gaze accuracy nor an improvement in a downstream decision was scored. The sampled observation provides a return path in imagination. That mediation is absent when the real observation is held fixed. [Intervention code](memory_dialogue_20261210.py)

We then clamped the actual current frame and context noise and inspected the **next writes** on eight held-out episodes. Entries below give mean per-case RMS change for the four stores in depth order.

| Intervention on current context pass | Keys | Values | Learned write strengths |
|---|---|---|---|
| Earlier belief | 0 / 0 / 0 / 0 | 0.015 / 0.072 / 0.201 / 0.376 | 0.002 / 0.016 / 0.026 / 0.074 |
| Empty current archive read, same belief | 0 / 0 / 0 / 0 | 0 / 0.101 / 0.786 / 1.670 | 0 / 0.010 / 0.224 / 0.116 |

An entering belief changes the encoded experience under an identical real observation. The first store captures its features before the first archive injection, explaining exactly why modifying archive content leaves only this store's subsequent write unchanged. These are absolute deltas, not comparable measures of each layer's importance. [Write results](run/memory_write_20261210.json)

## Does aligned recall add information beyond belief and the previous coarse observation?

We selected 40 TRAIN and 24 disjoint DEV games of at least 80 frames. We took every clear, unchanged terrain cell returning after at least nine steps away in those first 80 frames, including 1,592 TRAIN and 969 DEV examples. Twenty-three DEV episodes contained eligible returns. Each target is a simulator **terrain type**. All model inputs predate the target observation, except the sensed motion into the prediction location. We fitted 64-hidden-unit probes on TRAIN only with identical optimizers, minibatches, fitting budgets and fixed seeds. The control includes the 256-channel prior belief, target screen position, immediate record at that screen cell, prior periphery features from the nine nearest cells under the sensed motion, lighting token and displacement.

| Held-out readout | Accuracy, equal weight per eligible episode |
|---|---:|
| Prior belief and destination screen cell | 51.9% |
| Add local sensory and record controls | 69.6% |
| Add aligned 64-channel archive read, four stores × 16 channels | **97.0%** |
| Same-width probe, trained and evaluated with wrong-episode reads | 70.3% |
| Accurate probe, substitute wrong-episode archive only at evaluation | 40.1% |
| Accurate probe, substitute learned empty prior only at evaluation | 29.6% |

The paired lift from adding the archive to sensory and recurrent controls is **+27.4 percentage points [22.4, 32.3]**. All donor substitutions match screen position and entering displacement; mean DEV lighting mismatch is 0.0027, and the substituted class happens to match the truth in 40.1% of examples. The recipient’s history and current pose stay fixed. The same-width, wrong-input training control separates content from capacity. The largest terrain class accounts for 598 of 969 cells and several classes have six or fewer observations; the result establishes incremental information for common static terrain. A finite shallow probe places a lower bound on decodable information, so the baseline cannot prove that Mamba contains literally no terrain detail. [Probe](archive_decoder_20261210.py) · [Scores and class counts](run/archive_decoder_20261210.json)

## Does what the world recalls change which real crop is worth taking?

On the frame **before** an archived reentry we evaluated twelve uniformly sampled distinct candidate crops using the native counterfactual gaze teacher. Their sharp pixels come from the true current observation. We used identical observation history, recurrent carry, initial temporal cache, candidate set, percept noise, action, outcome labels and future target within every comparison. We independently tried two future 3×3 scoring windows: the objective's uniform draw and a window centered as closely as possible on the actual returning cell. We crossed an intact archive with (i) emptying only the current read and (ii) emptying both the current and next reads. Recent inputs stay intact in every arm. We repeated on two independent noise draws. To estimate achievable selection benefit we selected the best of twelve on one draw, evaluated its future score on the other, then reversed the roles. Choosing and scoring on the same noise necessarily favors that arm's oracle. The joint teacher equally weights next visual pixel log likelihood and true reward-plus-continuation log likelihood, each divided by its stored training scale.

We tested 18 distinct DEV episodes. A positive number in the table is how much **better the intact world scores the crop chosen with true memory**, compared with choosing under the indicated empty-read intervention. All values are cross-draw, using the intact world on the evaluation draw.

| Future target | Reads emptied during selection | Visual gain, nats/pixel [95% episode CI] | Joint normalized gain [95% CI] |
|---|---|---:|---:|
| Uniform | Current | +0.00022 [−0.00009, +0.00064] | +0.0077 [−0.0031, +0.0219] |
| Uniform | Current and next | +0.00083 [−0.00007, +0.00202] | +0.0277 [−0.0032, +0.0683] |
| Returning cell's window | Current | +0.00074 [+0.00009, +0.00158] | +0.0246 [+0.0026, +0.0531] |
| Returning cell's window | Current and next | +0.00067 [−0.00008, +0.00149] | +0.0227 [−0.0030, +0.0508] |

The full teacher's choice vs a random candidate improved visual score by 0.01451 nats/pixel (uniform target) and 0.01587 (return target). There is room to learn a better eye independently of the added memory cue. For the ordinary uniform target, emptying both reads changed the **joint** teacher’s top crop on 10 of 36 paired episode/draws. Switching noise while keeping the archive intact also changed the winner on 6 of 18 episodes. All candidate outcome scores were bit-identical between archive interventions. Outcome differences across crops are possible, but the archive can only alter the current teacher's ranking through its **visual** score.

The native teacher does use retrieved content when valuing real fixations. The targeted current-read result resolves a small effect on this preselected panel; intervals are nominal across related contrasts. The normal target's held-draw benefit remains uncertain. Even a reliably different oracle preference would not guarantee an extra deployable input helps: the current head may infer part of that preference from the coarse frame, belief or recent record. This experiment is limited to stable terrain returns, two noise draws, and twelve of 49 legal crop locations. It does not integrate over unknown future windows, or evaluate a newly trained memory-aware policy. [Code](place_eye_teacher_20261210.py) · [All teacher scores per root, crop, draw and intervention](run/place_eye_teacher_20261210.json)

## Biological comparison

- Complementary learning systems theory distinguishes rapid storage of specific episodes from slower, interleaved changes in shared cortical representations. McClelland's extension explains how an existing schema can support rapid integration of compatible information. Tse and colleagues demonstrated rapid flavour–place learning in rats already proficient in the relevant schema. An episode-dependent fast state and prediction-trained shared parameters are the relevant functional comparison. A Mamba activation moving after one observation does not establish lasting changes to model weights or cross-episode generalization. [Original computational account](https://stanford.edu/~jlmcc/papers/McCMcNaughtonOReilly95.pdf) · [Fast schema-consistent learning](https://pubmed.ncbi.nlm.nih.gov/23978185/) · [Experimental schema learning](https://pubmed.ncbi.nlm.nih.gov/17412951/)
- The Tolman–Eichenbaum Machine learns reusable transition structure across environments and binds sensory observations to structure in rapidly changing associative weights within an environment. Relational structure can retrieve sensation, and sensory evidence can constrain structural inference. Saccade has a demonstrated route from place to reconstructed sensation. Its present sensed-displacement path and lack of an observed-frame return to Mamba leave different questions about retrieval-driven inference. [Whittington et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC7707106/)
- Human experiments link hippocampal activity to reinstated sensory content and to relationally guided eye movements. Rodent recordings found task-dependent changes in directed statistical coupling between prefrontal cortex and hippocampus. These establish plausible *functions* for a return signal. They do not specify how to wire a neural world model, or that every fixation needs an archive read. [Visual reinstatement](https://pubmed.ncbi.nlm.nih.gov/24872554/) · [Memory-guided gaze](https://pubmed.ncbi.nlm.nih.gov/19755103/) · [Task-dependent coupling](https://pubmed.ncbi.nlm.nih.gov/27322417/)
- Ji and Wilson found replay of coordinated visual–hippocampal activity during sleep after real experience. Selective suppression of post-training hippocampal ripples impaired spatial memory in Girardeau and colleagues' task. The former measures coordination, the latter perturbs an event class. Neither demonstrates that a world model should train on its own imagined futures. Saccade's design trains the world on real experience and uses forked imagination for choice, gaze and value. Replay of **recorded** real experience and self-generated counterfactual trajectories have distinct learning implications. [Replay recordings](https://pubmed.ncbi.nlm.nih.gov/17173043/) · [Ripple perturbation](https://pubmed.ncbi.nlm.nih.gov/19749750/) · [Agent design](../../../saccade/design/AGENT.md)

## What would justify a direct return to Mamba or gaze?

The decisive downstream test needs repeated experiences with comparable current sensory evidence whose remembered differences predict an upcoming outcome or different useful fixation. During observed play, compare prior belief + current sensory evidence with the same inputs plus a learned readout of a strictly historical retrieved value, keeping parameters and compute matched against a wrong-episode input. Prove a benefit on new episodes, validate that the donor substitution removes it, and then check the consequence for fixation or subsequent action under the same starting conditions. Control for the record, recent context, actual action, time and current coarse image. For moving entities, validation must include information becoming stale or changing since the stored observation. The trained denoiser already recovers terrain; terrain only establishes availability of spatial content. The new branch would need to improve behavior or predictive state where the missing information matters. Nothing here establishes schedule savings or an eighteen-hour AP1 run.
