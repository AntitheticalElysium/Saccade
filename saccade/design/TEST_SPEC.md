# Saccade · Evaluation

What each reading must show, and how to read the results. The code is in [saccade/eval/](../eval/). Checkpoint selection is in
[WORLD.md](WORLD.md#training); how the agent as a whole is judged is in [AGENT.md](AGENT.md#the-judge).

**What it must show:** the belief, the memory and the denoiser keep entities and coupled events, places and resources,
uncertainty, and the information decisions need. A failure downstream doesn't name its cause; the probes locate it.

## Rules

- **Fixed before the run:** readings, budgets and probe definitions. Simulator state is for evaluation only. Readings use the
  DEV split; the FINAL split stays untouched until the end.
- **A gate rejects** when the difference exceeds three joint episode-bootstrap standard errors. It must first reject broken
  predictions: shuffled histories, wrong actions, duplicated or missing entities, misplaced consequences, frozen time. A gate
  that cannot is not used.
- **No exposure means unmeasured,** never passed.
- **Absolute numbers with uncertainty,** not ratios to a floor. References are printed beside them.
- **One frozen reader** reads real and generated percepts alike. It is fitted on real percepts for the selected checkpoint and
  bound to it. Its errors on real percepts don't bound its errors on generated ones.
- **A failure is kept as a result.** Bugs are fixed and documented; nothing is tuned until a gate passes.

## The harness (S0)

Built and checked without a model (`20261027_s0_harness`): exact simulator labels, one-step event gates, revisit references,
a full-state simulator oracle for 16-step windows, the per-cell probe with its pixel reference, and the outcome evaluator.
The oracle's scores are a floor, since it sees the hidden state. The energy score is reported, never passed or failed.

## One step (S1)

Runs once on the selected checkpoint: probes fitted on 400 TRAIN episodes (17 of them from the monitor's share), readings on all
1,009 DEV games. The eye is the published one, with its own scale and temperature, sampled as in use. An unreleased eye stays
uniform and its benefit is unmeasured.

```text
episode start → real history with the published eye → belief, record, recent frames, experience store
                                                          │
                             command → forecast reward and continuation
                                                          │
                      sensed displacement → read the store → draw periphery and lighting
                                                          │
                                 the eye chooses on that draw → draw the glimpse
```

A drawn frame is never written into the real history. The real displacement enters the test, as it would awake. The current
image, look, reward and termination do not.

1. **What the percept keeps** (`s1_1`). Presence, kind and terrain per cell, by light and distance, beside an untrained copy of
   the encoder and a pixel probe at the periphery's acuity. Two probe seeds.
   - **The perception blocker,** per kind on the two nearest rings, day and night: recall or precision more than 0.10 below
     the pixel reference, or more than 0.02 and three standard errors below the untrained copy.
2. **What the belief keeps** (`s1_2`). Achievements so far, the displayed quantities, and creatures seen 1–64 steps ago and
   now out of view. Two controls with the same probe: the current percept, and the last eight steps without Mamba. What Mamba
   adds is the belief minus the second. A gap measures what a probe can read, not all the information there is.
3. **What the world draws** (`s1_3`). 30,000 DEV transitions, with history intact from the episode's start.
   - A classifier tries to tell drawn from real frames given the same history, action and motion. Its accuracy means something
     only if it catches the three corruptions.
   - Creature counts through the frozen reader.
   - Reward and continuation calibration on the real next percept, beside frequency references.
4. **The glimpse prediction** (`s1_4`), beside copying the last frame and the average picture.
5. **The eye** (`eye`). Forecast likelihood under its own history against a uniform history on the same games. This isn't the
   release test, which has its own windows and budget.
6. **The store** (`s1_ap1.place`). On the first 4,096 draws, the same draw with the store's read present and empty. An empty
   store reads zero. Reported by how long ago and from where a place was last seen, and for places that changed.
   - `archive_changed`: the ground differs from the last clear sighting. The new value may have been unknowable.
   - `archive_after_seen_change`: the change was seen, and the place is revisited later. It is too rare in the random draws, so
     every DEV case (65 returns in 58 games) is collected apart as `different_on_return_census`, outside every average.
   - A second control empties the record's read for the current frame.
7. **Motion and consequences** (`engine_forks`). From 192 real states, the simulator's outcome of six commands against the
   world's, with the address held at the last position or given the true displacement. Holding the address can itself say
   "you didn't move". The first 128 states are ordinary; the other 64 were chosen for interactions, so never pool their event
   rates.

## The memory over several lives (S1, a second program)

`saccade/eval/memory.py`, on the persistent corpus's 144 DEV worlds, uniform looks. It reads what the single-life panel cannot:

1. **What Mamba asks** (`belief`). Forecasts of reward and continuation when it asks its own world's moments, only those of the present life,
   another world's of the same age, and none. Its own against another world's says whether it recalls *this* world. By
   life, on changed rewards, and in worlds where each law is changed or standard. Each time the world is lived again, since what it files
   depends on what it recalled.
2. **What the denoiser asks** (`world`). One-step error of each cell with the store intact, cut to the present life, empty, and with its
   own places holding another world's contents. By when the cell was *last* seen, over every earlier frame: never, in the last eight,
   earlier in this life, or only in an earlier one; unchanged or changed since. Four panels, never averaged together: ordinary frames;
   frames showing at least five cells last seen in an earlier life; all 94 frames showing one of those changed; sleep onsets.
3. **The movement head** (`movement`). How surely it tells a step that works from a blocked one, beside each command's own
   frequency.

```sh
MAMBA_DETERMINISTIC=1 .venv/bin/python -m saccade.eval.memory CHECKPOINT NEW_RESULTS.json
```

About 45 minutes. Every cell's error is saved beside the results. Its intervals resample whole worlds. The movement head under six commands from one state (the forks) is still unread.

Matched effects use 2,000 resamples of whole games; with fewer than two exposed games there is no interval. Every world is
reported alone.

**Running it.** The service form runs it once after a clean training exit; the manual form is:

```sh
MAMBA_DETERMINISTIC=1 JAX_PLATFORMS=cpu OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  .venv/bin/python -m saccade.eval.after_p1 --completed artifacts/saccade_ap1/p1_world1 1
```

It checks the ten monitor readings, the checkpoint's identity and the eye, applies the selection rule, and writes `s1/` in the
run's folder: the selection, the results, the reader and the samples. An existing result is never overwritten. For a service,
set `SACCADE_S1_SHA256` to the output of `after_p1 --digest`. A smoke run is
`python -m saccade.eval.s1 CHECKPOINT NEW_RESULTS.json 12 10`; it can never pass the blocker.

## Imagination (S2)

A sensed displacement can reveal that a move worked, so S1 says nothing about dreams. S2 lets the world run on its own frames.
It last ran on P1.5 (`20261119_s2`); its form for a world with memory and a movement head is still to be written, from these
requirements (the user, 11-07: "a coherent world").

| Requirement | What fails without it |
|---|---|
| **Actions matter:** futures differ across actions where real ones do | No signal for the choice |
| **Consequences are calibrated, in time:** misses and false events both count | A miss hides an advantage; a false event creates one to exploit |
| **Each dream is coherent:** entities persist and move legally, bookkeeping holds, health and death agree | Joint futures are wrong although each average is right |
| **Chance stays chance:** risk appears as sampled outcomes | No danger in dreams |
| **The belief survives:** after dreamed steps it still holds what that dream determined | The choice reads a blurred state |

- **Truth is a distribution.** At depth one, the simulator replayed from the same state is the truth. Beyond it, compare
  distributions of trajectories from a shared start, and each dream against its own rules. One recorded path is not the truth of
  a stochastic future.
- **Windows must admit early deaths.** Requiring complete windows selects games that survived.
- **Every dream starts from state carried from the episode's start** (AGENT.md decision 2).
- **The bookkeeping blocker,** per kind, through the frozen reader: the mean visible count off by more than 30% and three
  standard errors, or four-step persistence more than 0.10 below the recorded one.
- **The closest proxy for use:** the real return of a policy that picks its action by imagination, against the same policy without.

No static test proves a world is good enough. The agent's own test does.
