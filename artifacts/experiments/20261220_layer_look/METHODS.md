# The causal architecture under test

[Initial scope](PLAN.md) · [Locked comparisons](LOCK.md) · [Motor training contract](MOTOR.md) · [Readout follow-up](POOL.md) · [Acuity](ACUITY.md) · [Endpoint control](ENDPOINT.md)

## What implementation qualifies as a layerwise token?

[AP1's published eye](../../../saccade/gaze_rollout.py) first computes all eight physical blocks on the coarse observation, previous spatial record, light, sensed position, prior belief and incoming action. Its learned query pools a representation of the 49 locations at the end. That query has no evolving hidden state inside the blocks. In this experiment the new look state z advances during each block. At depth l, the physical stream produces four heads of 64-channel rotated keys and values on 81 peripheral, one lighting and four belief tokens. With an independent query projection of the 48-channel z, read

```text
a_l = SDPA(RMSNorm(Wq_l LayerNorm(z_l)), K_l, V_l)
r_l = z_l + Wo_l a_l / 4
z_next = r_l + MLP_l(LayerNorm(r_l)) / 4
```

Repeated for layers 1 through 8. Each layer has its own parameters. There is no private key or value for the extra token. The residual carries its state. The physical rows cannot read any policy token. The attention reference literally appended the extra query and masked the extra column. It used all physical rows at their own coordinates. The world and its [pre-crop causal computations](tape.py) are unchanged. [tokens.py](tokens.py) is the trained side stream.

The frozen backbone makes computing a side stream on stored K/V mathematically equivalent to interleaving it. We verified both paths in [check.py](check.py), [source_check.py](source_check.py) and [integration.py](integration.py). At the reference check the maximum difference on active logits was 8.94e−8 before cache rounding and 7.30e−5 after a half-precision cache round trip. Every query layer received gradient. The mask left the physical output exactly unchanged. Perturbing the current crop and its position did not change pre-look physical output. World gradients and gradients back into an action proposal through gaze are stopped. Pre-look features agree with the archived features to mean cosine 0.9993 under a different context draw. This does not mean the whole trajectory would be bitwise identical.

**Integration alternatives.** The main treatment adds a zero-start projection of the final state to the pooled scene. The baseline is the current readout. A matched-size late-only control repeats the eighth block's K/V for all eight state updates. Each read uses its own parameters in both. The follow-up instead adds the projection to the query that pools the 49 window representations. Only evidence already in the window features can enter the pooled scene in that case. Both contain the ordinary readout at initialization. The label “layerwise” here means an evolving one-way attention reader. The look stream is narrower than the world. This does not test a bidirectional world update, unrestricted self-attention to the motor decision, a full 256-wide motor expert, or predicting the current frame with information from a later decision.

The current-frame eye pass uses the temporal blocks' spatial rotations. It has the prior and record, and no previous-frame K/V or direct place lookup. These features match the deployed pre-crop contract. It would be a different test to add contextual history or a place response. The [preceding matched study](../20261220_eye_decision/RESULTS.md) tested those changes. The world teacher still has its actual stored history.

## Communication and timing

```text
real history, previous action, current coarse view
             ↓
eight physical blocks → provisional motor state → π_pre over 17 actions
             │                                      │ detached
             └── eight sets of K/V → look state ←───┘
                                        ↓
                               one sharp observation
                                 ↙              ↘
                         corrected belief     nine fine tokens at each depth
                                 ↘              ↙
                        refine the provisional motor state
                                        ↓
                          π_post and later action logits
```

The provisional state sees all eight levels by the time it makes a proposal. The eye consumes this completed proposal before it advances through the same physical K/V. Only the side tokens require those ordered traversals. The post-look motor state uses the shared motor block weights again on nine foveal K/V at each level. Those tokens have attended to the current physical evidence. The corrected belief after the percept and before the action also enters this refinement. There is no direct look-logit shortcut. It is the fixation and resulting evidence that feed back. The physical dynamics cannot see a planned command until it is executed.

[Motor code](motor.py) uses two complementary 900-game halves of TRAIN for each of three seeds. One half trains a provisional and refined policy together, the other receives its predictions, then the roles swap. DEV uses the mean probabilities of each seed's two independently fitted policies. Both passes predict the next eight demonstrated actions with separately masked imitation. The masks remove injected random targets and targets past termination. The first horizon has 4,046 demonstrations among 8,185 sites. This is offline, so all valid targets within eight are used, without an additional artificial chunk boundary. Separate linear adapters map the predicted and corrected beliefs to motor width. The post-look input includes the provisional hidden state, not just its argmax. The same classifier and recurrent projections are used in both motor traversals. Ten passes per half, 64 sites per batch. No checkpoint was selected by decision results.

The experimental communication link adds a linear projection of the detached pre-action probabilities to the starting look token. Compare the realized proposal to a separately trained constant-mean control, and to the same fitted model given the mean or a proposal from a different game. For the [endpoint sensitivity check](endpoint.py) the same input goes to a zero-initialized linear projection into the original pooling query. There is no imitation target in the gaze optimizer. Wrong-world and leave-one-game-out controls are audits only. The real policy uses only its own history.

## Acquired evidence

In training the motor sees the factual sharp observation and actual corrected belief of that taped history. For scoring, each candidate crop is re-extracted and run through the foveal encoder. [Fine pass](fovea.py) uses nine real keys and values at each world block, with the same paired 7/8 context perturbation for every alternative. We checked the final prediction against the canonical glimpse step. During preflight this caught the reversed order of shift and scale in the diagnostic's final verification calculation. After correction the maximum absolute error was 9.54e−7 on the training check. The recovered branch fixture was regenerated before motor fitting.

[Belief replay](posterior.py) computes the Mamba-3 recurrence on CPU. For reference, in the state at t an earlier outer product at i gets weight exp(sum of log-decays from i+1 through t) times the sum of its own input coefficient and the trapezoid term from i+1. At i=t the latter is absent. In a branch the history ends at t−1, the last trapezoid coefficient uses the new token, and each candidate has its own query, key, decay and rotation. This avoids serially replaying every prefix for every crop. A sequential independent CPU reference gave RMS ≤0.00029 on the measured prefixes of 18, 70 and 510 tokens. Changing the whole excluded suffix including the current action left the corrected branch bit-identical. At 4,579 factual sites mean per-example RMS was 0.000019 against the same CPU sequence and 0.00400 against archived GPU corrected beliefs, maximum 0.01440 against GPU. Replayed belief and original GPU results are approximate numerical matches. The supplementary [degraded control](ACUITY.md) keeps the original scene and fixation, pools each 7×7 cell to peripheral acuity, then re-expands it. It recomputes both belief and fine paths.

## Scoring

The archive is from [December 17](../20261217_active_recollection/RESULTS.md), previously examined. All regular probes are within 256 steps of reset. Train on 8,176 sites of 8,185 via 608 dense 49-way examples, 700 bootstrap updates, then four eligible alternatives per site for 473 batches of 16 sites, four updates per packet. Training masks and order are checked against the earlier AP1 head audit. All models use 2,592 eye updates. The two standardized credit channels have equal weight. Teacher and world are frozen, crop histories are factual, and gaze is evaluated at 100% learned probabilities over all 49 locations. Training packet size, rehearsal, sampling, learning rate and temperature are matched across fits. The archive is enriched and does not replay a moving world or a release schedule.

For each seed and state we integrate over all crops. The motor distributions are conditional on actual acquired crops. Average the log probability of the observed non-random action, and separately integrate the expected reward over the body policy using the prior simulator forks for all 17 actions, each scored with 16 matched random draws. There are 1,009 ordinary states from distinct games and 549 ordinary demonstrations. Outcome-sensitive panels have additional, deliberately enriched, potentially overlapping states. Earlier frozen-actor scores in gaze.json and feedback.json should be distinguished from the new motor's decisions in body.json. A look-dependent change in the body logits does not establish higher return.

The analysis uses 10,000 paired game resamples after averaging the three fits. Each primary eye endpoint uses a 97.5% interval, all supporting readings use descriptive 95% intervals. These cover variation across held-out games conditional on the trained models. No adjustment for exploratory follow-up selection. This does not establish a causal test of independently assigned goals, a full AW1 run, AL1, long-run return, autonomous state visitation, persistent-law transfer or the effect of unfreezing the backbone.

## Reproduction

Use the repository environment with the world 1 checkpoint, the original factual history tape and the archived experiment caches present. Set D to artifacts/experiments/20261220_layer_look. Run from the repository root with PYTHONPATH=. and CUDA_VISIBLE_DEVICES empty. Use a fresh run directory. Commands are listed in dependency order, regardless of which low-priority jobs overlapped.

```sh
export CUDA_VISIBLE_DEVICES="" PYTHONPATH=. OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
D=artifacts/experiments/20261220_layer_look
.venv/bin/python "$D/tape.py" train dev
.venv/bin/python "$D/check.py"
.venv/bin/python "$D/fit.py" layer plain last
.venv/bin/python "$D/judge.py"
.venv/bin/python "$D/fovea.py"
.venv/bin/python "$D/motor.py"
.venv/bin/python "$D/fit.py" intent control
.venv/bin/python "$D/judge.py" feedback
.venv/bin/python "$D/pool.py"
.venv/bin/python "$D/pooled.py"
.venv/bin/python "$D/endpoint.py"
.venv/bin/python "$D/endpoint_grade.py"
.venv/bin/python "$D/intent_info.py"
.venv/bin/python "$D/posterior.py" smoke
.venv/bin/python "$D/posterior.py"
.venv/bin/python "$D/integration.py"
.venv/bin/python "$D/source_check.py" layer pool intent
.venv/bin/python "$D/decisions.py"
.venv/bin/python "$D/body.py"
.venv/bin/python "$D/posterior.py" degraded
.venv/bin/python "$D/blur.py"
.venv/bin/python "$D/blur.py" score
.venv/bin/python "$D/calibrate.py"
.venv/bin/python "$D/verify.py"
```

All estimators, branch controls and summaries here are experimental. Nothing patches the canonical model.

Recreate the large replay arrays with tape.py, fovea.py and posterior.py before re-running code that reads them. Nine regenerated arrays were released after verification to return about 10 GiB to the shared disk. The scores, model snapshots and small inputs remain local. The first replay used CPU-generated context noise independent from the archived teacher's original noise. In the [supplementary calibration check](CALIBRATION.md), the scalar coefficients were fitted to excluded TRAIN games of each of the two provisional motor models. The two predictions on DEV were then averaged at the probability level within seed. All one-step reward scores measure the policy's expected reward over candidate actions with 16 paired simulator draws per action. The after-versus-before contrast changes more than acuity. No formal independent model qualification follows from the study.
