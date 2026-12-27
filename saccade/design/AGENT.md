# The agent

This note is the design of agentic Saccade: what it is, what each part does, each decision with its reason, and what is
open. It states the current design only; earlier forms, withdrawn proposals and the discussions behind them are in the
git history.

Beside it: the world model as built ([WORLD.md](WORLD.md)), the eye, memory and belief ([EYE_AND_MEMORY.md](EYE_AND_MEMORY.md)),
evaluation ([TEST_SPEC.md](TEST_SPEC.md)), literature ([READING.md](READING.md)), and measurements in their experiment
folders' RESULTS.md.

**Built, canonical in `saccade/`:** the world, the experience store with its two readers, the movement head and the predictive
eye with its look head (decision 3 item 7). **Not built:** motor tokens, watching, dreams and the life cycle. AP1 world 1
(12-15) used an earlier memory and runs from its own commit, 2f5c69b1.

## What Saccade is (the user, 11-22)

"There is no actor: the entire system is the agent." The world model is the agent's imagination and its understanding of
the world's rules. The belief is what matters for its goals. The agent improves through a loop:
- **living:** learning about the world from expensive, limited real experience, looking where it matters;
- **dreaming:** practising cheaply what it has learnt.

**The end goal:** "something you can pretrain for a bit and then let it learn in the real world like an actual
biological system". It should adapt to new situations about as fast as a person, with no retraining or new code, and
keep improving over its life, carrying what it learns into new tasks.

**Principles that bind every decision:**
- **Progress is judged by the agent, not by the world's fidelity.** World measurements locate failures. The world must
  be accurate where the agent goes, never optimistic, and consistent under any sequence of looks.
- **The world learns from real experience.** It never learns from its own dreams as if they were real. Imagined
  returns train the choice, the look and the value, never the world.
- **The eye is part of the agent,** not a separate entity with its own claim.
- **Minimal means complete** (the user, 11-23). The architecture has what it needs and is extended when a measured
  problem appears. There are no stripped-down variants (frozen world, uniform gaze). If a change touches the world, P1
  is rerun.
- **Design the whole, build on a measured trigger** (the user, 10-26). Components that aren't needed yet are designed in
  (their interfaces) and built when a measurement calls for them.
- **General, emergent, no Craftax facts in the agent.** Signals come from the system's own quantities. What is
  Craftax-specific lives in perception and action: the fixed 9 x 9 grid, 49 windows, 17 actions, episode resets.
- **Every faculty keeps learning in both modes.** Freezing a part is something an experiment does to measure.

## Faculties

| Faculty | In Saccade | What teaches it |
|---|---|---|
| Senses | Periphery and lighting, always on; the eye, a 3x3-cell full-resolution crop where the agent looks | Prediction and reconstruction. The gaze teacher equally weights future visual credit and the joint outcome of reward and continuation |
| Imagination and understanding | Denoiser and record, with an 8-frame window | Predicting everything perceived, from real experience |
| What matters | The belief (Mamba) | Reward and continuation, now and forecast |
| Place memory | Every real frame stored at a learned location code, read by the world (decision 6) | The world's prediction, through its read |
| Choice | Agent tokens inside the world, with two outputs: where to look next, and the motor action (decision 1) | Imitation, dreams, real advantages (decision 3) |
| Practice | Dreams branched from real states (decision 2) | — |
| Experience | Replay: the corpus plus its own life (decision 4) | — |

**The two modes:**
- **Awake:** act in the real world; store full frames and looks; update the record, belief and memory.
- **Dreaming:** imagine from real states and practise. The world draws the coarse frame, commits the outcome, then
  draws the crop where the eye looks.

## Decision 1: the choice faculty (agreed 11-22)

- **Agent tokens inside the world (Dreamer 4, section 3.3).** They attend to every modality, and nothing attends back,
  which avoids "causal confusion of the world model". The choice is a readout of the same computation the world uses to
  imagine.
- **Why not the belief alone.** The choice must see what the world computes, and the belief reads the screen through one
  256-number projection.
  - The hidden clocks are drawn from the record (swap effect 0.99), and Mamba doesn't carry them (0.000).
  - A mob's cell is 0.99 from the frame against 0.116 from the belief.
  - Perceiving and imagining share one substrate in the brain (Dijkstra et al. 2019).
- **Look, then act, inside one split pass.**
  - Physical tokens never read their own frame's glimpse. In the temporal layers they read the earlier frames' glimpses
    (the user, 12-03), so past fine evidence can reach the coarse prediction directly and the physical draw still never
    depends on the current look. Added to a trained world, this route went unused (`20261203_past_glimpse_route`); AP1
    trains it from scratch.
  - Look tokens sit in the pass's physical half, before the crop. Motor tokens come after it, so the glimpse informs
    the action.
- **The full eye stays.** The user, 11-23: no cut without proven equivalence. The whole system is optimised instead.
- **Build checks.**
  - Swapping the current crop, with the pre-look inputs held, leaves the look's logits identical.
  - Swapping the recorded motor label leaves the logits predicting that action identical.
  - The world's outputs are unchanged when the agent tokens change.
- **Open, once it works.** Two readings:
  - agent tokens reading the denoiser's inputs only, against its activations, with the same weights (Codex: what the
    computation adds). A weaker form (`20261216_aw1_readouts`, frozen world 1, imitation only, one layer) found nothing
    beyond the inputs, with fits differing more than arms;
  - the decision gain against the awake cost.

## Decision 2: dreaming (agreed 11-22 and 11-23)

**What it is for:** practice for the choice, the look and the value, branched from real moments, so scarce real
experience goes further. Dreams are designed for a good-enough world. P1.5's deficits locate the separate world-quality
track; they don't shape this design (the user, 11-22).

1. **What a dreamed step commits to.** In life an action's consequences exist before the agent looks; looking only
   reveals them. So a dreamed step:
   - draws the coarse view and lighting;
   - draws the previous action's outcome (reward, termination) from what is committed, never from the look;
   - chooses the look;
   - draws the glimpse given everything committed.

   The outcome's distribution then can't depend on the look. The outcome heads read the committed state.
2. **The glimpse reads nothing new, and there is no event code** (decided 11-23).
   - Craftax's committed coarse view holds the outcome: the health token is exact on all 43,115 DEV frames.
   - Remaining contradictions are model error, the world-quality track.
   - **The trigger, for other bodies:** an outcome that shows only below peripheral acuity. It is never the task's
     score.
3. **Incoherence: noise is tolerable, exploitable bias isn't.** Dreams in the brain are fragments and still teach
   (Wamsley et al. 2010). Two readings in the run:
   - dreamed against real returns from the same starts;
   - whether later outcomes depend on the look schedule.
4. **Settings** (precedent defaults, declared in the yaml):

   | Setting | Default | Source |
   |---|---|---|
   | Starts | Real moments, uniform over replay, one rollout per start, each a coherent snapshot | Dreamer 4; DreamerV3 |
   | Horizon | 15 steps; a committed termination stops the return; the value bootstraps at the cutoff | DreamerV3; DayDreamer 16; IRIS 20 |
   | Returns | λ 0.95, γ 0.997, scaled by their 5th-95th percentile range | DreamerV3 |
   | Value | Dreamed and real-replay λ-returns, through its own weights | DreamerV3's replay value (it can carry dream optimism back, Codex) |
   | What learns | The choice, the look and the value. The world learns from real experience | Point 5 |
5. **The world learns from real experience, not from dreams.**
   - Training on its own dreams as if they were real makes the distribution's tails vanish (Shumailov et al. 2024).
     Our world's errors already sit in the tails: deaths and hits are under-drawn.
   - Self-fed rollouts scored against what really followed (P2) are a possible later stage, on a measured failure,
     under their own contract.
   - The hypothesis (ours and the field's): a world good enough at P1, on its own outputs included, avoids P2. The
     sampling world models (Dreamer 1-4, DIAMOND, IRIS) don't train on their rollouts.
   - **Reopened with AL1, not before (the user, 12-21).** Sword-style training (arXiv 2605.07288: the model's own
     predictions gradually replace real history as context, real targets kept) stays out of the next AP1: its pilot
     didn't slow compounding and lost creatures (`20261219_phase4_sword`), and bundling it would hide what the memory
     and the persistent worlds change. Dreams will matter in AL1, where they first carry learning. Then design learning
     from imagined and replayed experience from neuroscience, not only from Sword: reverse replay, which grows with
     reward (Ambrose, Pfeiffer & Foster 2016); replay reordered by learned structure (Liu et al. 2019); consolidation
     during offline periods. Measure the next AP1's drift on the 32-step panel as the starting point.
6. **Isolation and fresh starts.**
   - A dream runs on copies of the belief, the record, the context and the place memory (an overlay). It writes back
     only learning.
   - A start is a coherent snapshot, computed by the weights that roll the branch forward.
   - **Everything is carried from the episode's start, never rebuilt from a recent window** (12-16, required of every
     dream evaluation as well). Codex's AP1 dreams warmed up on the last 96 real frames and forgot achievements already
     paid for: carrying Mamba's state from the start cut 15-step return error by 35% (0.295 to 0.193) and optimism
     from +0.20 to +0.07 (`20261216_ap1_stability`). Mamba holds which actions already paid, hundreds of steps on
     (`MEMORY.md` there).
7. **Replay and dreaming are different jobs.** A dream can't teach the world what it doesn't already predict. An
   offline period replays real experience for the world and dreams for the choice.
8. **The eye in dreams is targeted.** It practises as in REM sleep, and trains on dream returns once look schedules
   can't change later outcomes.
9. **Practice first.** Thinking at decision time is parked (below).
10. **General.** The design depends only on a foveated sensor, a reward and a termination. A physical camera move,
    which takes time or changes the body's pose, belongs in the action and transition model (Codex).

## Decision 3: how each part learns, watching, living and dreaming (agreed 11-23)

1. **The world** learns by the P1 losses on real experience: the corpus while watching, its own transitions while
   living. No outcome-selected data reaches its loss (Dreamer 4: "to avoid optimistic generations").
2. **The motor choice.**
   - **Watching:** imitation of expert-flagged actions with multi-token prediction of length 8. Exogenous actions are
     masked per target (only 35.7% of eight-action windows are all expert). The crop-swap and label-swap checks
     apply.
   - **Dreams:** PMPO, α 0.5, plus a reverse KL at β 0.3 to a frozen reference policy (Dreamer 4).
     - The trade-off's solution is π ∝ π_ref exp(A / β). The policy moves freely within what the reference does, and
       barely toward what it never does, however good a dream says it is. That caps dream exploitation.
   - **The reference's life cycle:**
     - it is snapshotted when imitation is competent;
     - it is replaced only by a policy that beats it on real return and loses no skill on the retained-skill panel
       (each achievement's rate). This is TR-DPO's replacement, gated by reality;
     - it is re-checked on fixed histories after world updates, distilled back on drift, with distillation and the
       check on separate history sets.
     - A moving average was withdrawn: it would follow small, mistaken dream updates.
   - **Real experience:** PMPO on signed real advantages from recent segments, both signs. Positive-only
     self-imitation credits lucky actions (14.45% at 15 steps; Codex).
   - **Demonstrations and corrections** that arrive later go to plain imitation.
   - **Who can be watched (the user, 12-16).** In Classic, the corpus's expert. Beyond it, any competent demonstrator:
     a scripted or human-driven one, or an earlier generation of Saccade itself. An agent trained in one mission or body
     becomes the watched expert for the next, so competence passes between generations as well as within a life. Its
     mistakes are inherited with its skill, so the reference's life cycle above applies to it as to any expert.
3. **The value:** dreamed and real-replay λ-returns, through its own weights, with DreamerV3's slow regulariser and a
   held-out check against real continuations.
4. **The look: two drives from the system's own signals.** Gaze has no demonstrations, and nothing imitates a formula.
   1. **Relevance.** The look shares the future task return, against a pre-look baseline: return minus V_pre, with
      V_pre read before the crop. In dreams this is PMPO once look schedules can't change later outcomes; in life,
      real advantages.
   2. **Information.**
      - The drive is the belief change from the crop actually acquired, against the same window at periphery acuity,
        on real glimpses only.
      - It separates creatures from entity-free cells 2.4x by day and 2.2x at night, where pixel surprise fails (1.20
        against 1.21).
      - Its scale: a bounded auxiliary reward, minus a running baseline, divided by its running 5th-95th percentile
        range and clipped.
      - **Predictive gain is the principled target:** whether the crop improves the prediction of later real evidence.
        It becomes the drive's definition once memory demonstrably carries glimpse content forward. Decision 6 now
        stores fine tokens and where the eye looked.
   - **While watching:** the information drive, plus the information the glimpse adds to the demonstrated action.
     (AW1, 12-17: AP1's predictive teacher continues; the action credit is measured at weight zero, item 8.)
   - **The rest:**
     - a 0.2 / 49 uniform floor;
     - one dimensionless weight between the drives, judged by what it does to gaze and real decisions at the same
       sensing budget.
   - **Not used:** counterfactual decision value over all 49 windows. It is an evaluation reading only.
   - **Trigger:** if the eye still misses night creatures, try content-aware precision or predictive gain. The 10-31
     pitfall applies: learned content-dependent variance made the decoder digit-blind.
5. **The glimpse's routes.**
   - What fine detail is learned is privileged: the crop losses train only at fixation.
   - The current decision reads the glimpse directly: the act tokens read it.
   - Memory carries it through the place memory's stored fine tokens (decision 6).
6. **The stages (the user, 11-23).**
   1. **Pretraining:** the world and the eye, by its predictive teacher (item 7), which needs no motor choice.
   2. **Watching:** the act tokens and imitation join, and the world's losses continue (Dreamer 4's phase 2).
   3. **Life:** decision 4.
   - **Why the motor waits (the user, 12-27).** It learns by copying an expert, and an expert's play is rare; ordinary play is
     abundant, on the rover as in robotics at large. So the world and the eye learn first, from recorded play with its commands,
     its sensed motion and its rewards, whoever was playing. A command that was given is a condition of what follows, never a
     lesson: nothing in stage 1 says what should have been done. The motor joins at stage 2, where there is someone to copy.
     *Not meant:* video without commands. The belief has no code for a missing one (`20261226_query_speed/commands.py`).
   - **What one pretraining update does.** A no-gradient look pass chooses each frame's window, then the training pass
     runs.
   - **The look pass is sequential.** The eye reads the belief, which holds the last glimpse, so it can't batch the
     chunk. Measured: +44-122% per update.
   - **The eye starts near-uniform.** Its drives are untrained at first, which gives the world coverage while it knows
     least.
7. **AP1, the pretraining run (agreed 12-10, the user).** Stage 1 above, from scratch, in `saccade/m0.yaml`.
   - **The world:** [WORLD.md](WORLD.md), with the memory of decision 6 and the movement head from the first update.
   - **Spatial RoPE (the user, 12-15).** In the two temporal attention layers, the 16 slowest of the 32 frame rotary bands turn
     by only 0.0005-0.04 rad across the window's four-frame lag, so they carry little time. They carry instead the last 16
     phases of the learned location code at the frame's position, plus each cell's learned camera offset (zero off the world
     cells). Glimpse tokens take their cells' phases; lighting and memory tokens take zero. Awake, the position is the sensed
     one; in a dream, the sampled one. The look pass applies the same rotations.
     - Added to a trained world it didn't improve motion or rollouts (`20261214_spatial_motion`,
       `20261214_shared_motion_variable`). Its benefit from scratch is untested; S1 reports the address-held control.
     - The record stays screen-relative: aligning it to the next viewpoint raised error 11-12x on a frozen world
       (`20261215_record_read`).
   - **The eye's teacher:** two normalised credits with equal weight. One is the future visual likelihood. The other is the
     joint next outcome: the log-probability of the observed reward, and of continuation given that reward. Both use the
     belief after the hypothetical crop and before the target frame, with the recorded action held. It is item 4's predictive
     gain on two one-step targets. Relevance (item 4.1) waits for the motor choice.
     - The scale is set once, at the eye's first fit. By 23 M frames both credits had grown 5.5-fold together, so the equal
       weight held, and refitting at the current scale gained nothing (`20261222_saccade_audit`).
   - **The look head.** A learned look token pools the 49 windows' current-frame physical features (eight blocks over
     the coarse view, lighting, the record's read, the predicted belief and the previous action, before the crop) and
     scores each window's two credits. Nothing reads it back. This is decision 1's look token as a readout at the
     physical boundary; tokens inside the world's pass remain the design.
   - **The teacher's sites:** half uniform over eligible frames, half stratified by the next reward bin and
     continuation (domain-general; 12 → 557 terminal sites on the same budget, `20261207_eye_outcome_credit`). All
     49 alternatives at bootstrap, four afterwards. Teaching never stops, in shadow too.
   - **Acquisition in training:** uniform while the eye learns in shadow; from its first qualified release, 80% learned
     and 20% uniform (item 4's 0.2 floor). In use, 100% learned and sampled: the pure eye still spread 32 looks over
     about 19 windows. Against an independent uniform tape, large losses stay flat from 40% to 100% (48, 50, 48 of 4,384)
     while large gains rise (57, 65, 78).
   - **Releases** at each 10% checkpoint, the first at 2.56 M frames, on held-out monitor windows.
     - **Against uniform:** the candidate runs at the inference share, with its own looks. Each pair of independent tapes is
       scored in both assignments, so a neutral eye cancels exactly. One-sided 95% episode-clustered lower bounds per cohort:
       ordinary visual credit, ordinary and changed reward, continued play and termination. The outcome guards allow at
       most a 1% geometric likelihood loss, the visual guard 0.0002 nats per RGB value.
     - **Against the served head,** on the candidate's tapes: no cohort may be credibly worse, its one-sided 95% upper bound
       below minus its margin. World 1's last candidate passed uniform and was worse than the served head on terminations.
     - **Otherwise the served head and share stay,** unless the served head is itself credibly worse than uniform, which
       returns acquisition to uniform. An inconclusive candidate changes nothing.
     - **No arm reads memory.** The releases run with an empty store and Mamba's read limited to the test window, so they
       judge the eye on what the recent window shows.
     - Most of the visual bound's width is sampling within games (72-93%, `20261216_ap1_stability/precision.json`), so more
       draws would narrow it. A predeclared extension for inconclusive cases is worth studying; until then, none is taken.
   - **Speed:** fused CUDA kernels for the training pass and the look pass (Liger-style operator fusion, FlashAttention's
     memory traffic). Native code stays as the reference; the two agree within bf16 rounding, not bitwise. 1.93 s per update at
     64 steps and 7.5 s at 256 with the eye live, 3.7 GB (`20261222_memory_canonical`). Mamba-3's kernels run at pinned
     launch settings, recorded in the run's provenance.
   - **Outside AP1:** motor tokens and imitation (watching), dreams, the relevance drive. A direct memory read for the eye
     has a measured case only where two similar views need different actions.
8. **AW1, the watching run (the user, 12-17; deferred until the next AP1 is read).** It measures acuity and allocation as
   [EYE_AND_MEMORY.md](EYE_AND_MEMORY.md#how-we-decide) describes.
   - **What continues unchanged:** the world's P1 losses on the corpus streams from AP1's last saved state; its optimizer, with
     its groups, moments and final rates; the movement head; the eye, its teacher, its acquisition and its release rule.
   - **Added: motor tokens inside the world's pass** (decision 1).
     - **Count:** one per frame. Dreamer 4 does not state its count; both public reimplementations default to one
       (nicklashansen/dreamer4 `n_agent`, edwhu/dreamer4-jax).
     - **Their own weights, layer for layer with the world's eight blocks:** the world's block design at width 256 and
       four heads, so they attend to the world's keys and values. MLP hidden 172, a quarter of the world's. About 6.3 M
       parameters (the world: 17.0 M). This is π0's action expert (arXiv 2410.24164): "a separate set of weights for
       the robotics-specific (action and state) tokens led to an improvement in performance"; the two sets interact
       only through attention.
     - **What they attend to:** at every layer, every token of their frame, the glimpse included (spatial layers), and
       every token of the window's earlier frames (temporal layers). Nothing attends to them, so the world's outputs
       don't depend on them (Dreamer 4 3.3: "crucial for avoiding causal confusion").
     - **No gradient into the world.** The world's keys and values reach the motor stream detached, and so does the
       belief it reads, so the motor's losses train only its own weights. This is the goal-shaping default on hold
       since 11-22 (Parked). Dreamer 4 instead finetunes the world with the cloning loss, and the JAX reimplementation
       does too, "to prevent collapse". Whether imitation may shape the world is the user's call when goal shaping
       resumes; lifting it removes the detach.
     - **Input:** a learned embedding plus a linear read of the corrected belief, Mamba's state after the frame's
       percept and before its action. **Conditioning:** the glimpse group's, signal level and previous action.
     - **Imitation:** Dreamer 4's Eq. 9 policy term, multi-token prediction of length 8: a small MLP with one output
       layer per distance, the sum over n = 0..7 of −log p(a_{t+n} | h_t). Each target is masked separately by the
       collector's exogenous flag (regenerated from the seed tree, `saccade/eval/labels.py`; 29% of TRAIN transitions
       are exogenous), by the episode's end and by the chunk's end. The flag is the corpus's annotation of which
       actions are the expert's; no simulator state is read.
     - **Where they train:** where Dreamer 4 trains them, in the training pass on the frames' noisy representations,
       while the video loss continues. **Acting:** the context pass on each finished frame; Mamba takes the frame's percept
       first, so the motor stream reads the corrected belief, then the chosen action enters Mamba.
     - **Why inside rather than a readout** (the user, 12-17):
       - The frozen-readout test read one layer, the one nearest the output, judged by imitation alone. Diffusion networks
         keep their most readable features in middle layers (Xiang et al. 2023).
       - Dreamer 4: cloning from the world model's representations beat cloning from scratch and from Gemma 3, the gap
         growing with the milestone's difficulty.
       - The motor stream's first layer sees the same inputs a readout would use, so the readout is a special case.
   - **The new modules' rate:** their own group at 15× the backbone's final rate (1.5e-4), warm-up, then cosine to 0.1 over
     the run (World-T3 App. C.3).
   - **Off:** the eye's action credit (item 4's watching drive) stays at weight zero and is measured: the demonstrated
     action's log-probability with the real glimpse against the same window at periphery acuity. No dreams, value or
     reference policy yet (stage 3).
   - **Budget:** 2.56 M frames, 625 updates. Imitation monitored at each quarter; the eye's release at the end. The values go
     in a `watching` block of `saccade/m0.yaml`, each with its source.
   - **Build checks before launch:**
     - the world's outputs bit-identical with and without the motor stream;
     - the motor logits identical when the predicted action, every later action and every later frame change;
     - no world parameter receives a gradient from the motor losses;
     - swapping the current crop leaves the look's logits identical (decision 1);
     - the training pass and the streamed context pass give the same motor logits at matched inputs and level;
     - the exogenous flags line up with the corpus: the label file's actions equal the corpus's on every TRAIN
       transition;
     - the update's cost, profiled.
   - **The judge** (readings after the run; decisions with the user):
     - held-out imitation on DEV, next action and all eight distances, by action type;
     - live play from fresh resets with the published eye, against the demonstrations at 10% and 25% random actions and
       Codex's best frozen policy (`20261217_memory_in_action`: 13.26, 10.64 and 10.72 over 256 steps);
     - per-achievement success, the retained-skill panel the reference inherits at handover;
     - memory in use on visited states: return with the store emptied, or another game's;
     - the world after AW1 against the AP1 it continues, on S1, for drift;
     - the movement head on the simulator forks and in dreams;
     - the eye's action-credit reading.
   - **Open, for Codex's review:** the motor stream's size (one token, MLP 172: working values).

## Decision 4: the life cycle (agreed 11-23; the numbers provisional until measured)

1. **One learner. Dreams run on the current weights, the awake agent on a copy.**
   - Dreams start from states computed in the same update, as DreamerV3 imagines from its training batch.
   - The awake agent acts with a frozen copy for a segment of S real steps, then adopts the learner's weights and
     rebuilds the episode's state from its stored frames. The reason is R2D2's staleness: our drift is the encoder's,
     and a constant learning rate keeps it moving.
   - Each segment logs its weights and the look and motor probabilities it used.
2. **The stages.**
   - Pretraining and watching run for P1's 25.6 M frames.
   - **At handover:**
     - the reference is snapshotted;
     - corpus imitation stops. It resumes at a small weight if the retained-skill panel shows a corpus skill fading
       (Codex).
   - **Life:** segments of S steps, each followed by the offline updates it buys. The one knob is the replay ratio r.
   - **Optional:** a dream-only period between handover and the first real step; Dreamer 4 shows offline dreaming
     works. The order can change on the fly.
3. **Replay.**
   - Everything is kept.
   - World batches are uniform over all real experience, corpus included (Kessler et al. 2023: uniform beats 50:50 for
     a world model), plus an online queue that trains on each new segment right after it.
   - The corpus's share falls by itself.
   - New segments enter P1's streams from states stored at acting time (DreamerV3's `replay_context`).
4. **The world keeps learning.**
   - A constant learning rate after warm-up (1e-4): a life has no length for cosine.
   - One AdamW for the whole life.
   - No default resets: in model-based RL, resetting the agent hurts (Qiao et al. 2023).
   - **Plasticity:** the reading is how much the online-queue update lowers the loss on a new segment. The trigger is
     that gain falling while the loss on arrival stays high; then shrink-and-perturb or continual backprop.
5. **Episodes inside one life.**
   - A Classic reset restarts the belief, the record, the context and the place memory.
   - The weights, the replay, the optimizer and the reference persist.
   - Segments count real steps, so a robot without resets runs the same schedule.
6. **Checks, every 10% of the life:**
   - promotion against the reference;
   - the reference's drift;
   - dreamed against real action differences at steps 1, 4 and 15;
   - eye coverage by category, day and night;
   - plasticity;
   - forgetting, on the corpus monitor set;
   - adoption staleness.
7. **How much to dream:** a fixed share of offline time per awake time, like sleep (the user, 11-23). It is not "while
   the dream objective improves", which can mean the policy is exploiting the world. It is judged by real improvement at
   a matched interaction budget.
8. **Provisional numbers:**

   | Setting | Working value | What decides it |
   |---|---|---|
   | Segment S | 256 real steps | The logit change between carried and rebuilt states at adoption |
   | Dream horizon | 15 | Decision 2 |
   | Dream starts | One per replayed context (Dreamer 4) | Every frame would cost about 210 h per million real steps at r 16 |
   | Replay ratio r | Open | The measured step costs and the time given to a life: about 0.6 h of world training per unit r per million real steps |
   | Dream share | Half of the offline GPU time | Its reading |
   | Where watching starts | The last 10% of P1 | The act tokens' held-out imitation loss flattening |
   | Life length | 100 k real steps first | That reading, then toward 1 M |
   | Environments | 16 together, like a fleet | One stream costs about 10 h awake per million steps; 16, about 0.6 h |

## Decision 5: knowing what it doesn't know (closed for now 11-23, the user: nothing is built)

- **Its jobs:**
  - trusting a dream (model-based RL's central problem);
  - curiosity;
  - noticing that a rule or a place changed.
- **Already covered by the design's guards:** online correction, short dreams with a value beyond them, the reference's
  KL, a world that learns only from real data, signed real advantages, and the dreamed-against-real checks.
- **Readings, from the start:**
  - surprise on arrival and learning progress per segment, by context;
  - the world's own flow instability and inter-seed variance, each divided by scene motion (Hansen & Wang 2026).
  - No ensemble by default; ensembles are an evaluation tool.
- **Validated** (`20261123_dream_trust`): a decision's confidence across several dreams, meaning the dreamed gap over
  its own sampling error. It flags wrong DO/NOOP orderings at AUROC 0.85 at depth 4 and 0.76 at depth 15, where raw
  spread fails (0.48).
- **Uses, each on its trigger:**
  - **Dream trust:** MOPO or STEVE, when dreamed and real action differences disagree.
  - **Curiosity:** learning progress, when coverage stalls.
  - **Change:** replay a changed context more, when surprise stays above its expectation while learning progress is
    high (Yu & Dayan's unexpected uncertainty). Learning faster when uncertain is an extension on the same trigger.
- **Never:** raw prediction error (the noisy TV: our pixel surprise fell for night static), Mamba's Δ, or the decoder's
  scale.

## Decision 6: memory beyond the frame and the episode (agreed 11-23; this form 12-22)

**Its jobs:**
- **Places beyond the frame.** The world redraws what it has seen, in life and in dreams. Without a memory P1.5 recalled
  nothing: revisits 0.347 against first sightings 0.341.
- **What the eye saw:** the glimpse's memory route.
- **One fact from one experience:** this overlaps decision 7.
- **Across lives:** in a persistent world the store outlives a death. A robot never resets.

**The principle.** The agent learns how its observations line up. Where it is, is a learned code, not coordinates: TEM's
form (Whittington et al. 2020) in its attention version, TEM-t. Nothing in it is a grid, an integer address or a
Craftax fact.

**The form** (the user 12-21 / 12-22; [design and evidence](EYE_AND_MEMORY.md);
Codex's readers and writer, `20261218_capability_reader`, `20261221_phase5`, `20261221_memory_runtime`; canonical in
`saccade/model.py` since 12-22). The memory keeps, binds, orders and serves; each reader decides what is relevant and how
much age matters. No write strength, no forget gate.
1. **Location:** stage A's learned code, frozen (`20261125_place_memory`). A frame's phases are W x, where x is the integrated sensed
   motion since the episode's start; the camera is a learned offset per screen cell. At start-up the trainer reads the
   code's own matches into one address per sighting (`Location.calibrate`, which fails if the code doesn't give one), so a
   cell finds its earlier sightings by equality. The learned code still decides what is the same place; the address only
   makes the search cheap. The score separating a match from none was fitted without labels.
2. **The store:** one row per frame, append-only, one store per world.
   - It holds, for each world cell, the denoiser's key and four values, one per pair of layers. It also holds the
     frame's position, life and world, the signal level its values were computed at, and its time (the row's order).
   - A death keeps the store. A new world starts empty.
   - Mamba's rows (item 5) are kept as their sum, which is all its reader needs.
   - It holds only what a reader uses. The corpus keeps the raw frames; a new reader adds the field it needs.
3. **The write: one pass.**
   - **In training,** the scored pass writes its own hidden states, each frame at its own noise level. That level is
     stored as a fact about the row, and the reader adds its log to the score. **In life and dreams** the context pass
     writes, always at the same level.
   - Codex's matched fine-tunes against a separate clean writer: changed places 82.94% against 82.38% (+0.56 [−0.35,
     1.56]), behind obstructions 98.96% in both, 16% less time. Ordinary error +2.3% [0.1, 5.5] on the first 192 frames
     and −0.18% [−0.39, 0.03] on 3,072 more. Sleep onsets +4.2% [−0.4, 10.5], unresolved.
   - **Known cost:** a value carries what the pass had just recalled. Removing recall while writing gains 1.09 points
     [0.65, 1.61] on changed places and costs 0.16% on ordinary frames.
4. **The denoiser's reader** (eight layers, four reads).
   - Each world cell asks its own sightings: every row of its world at that address that is at least 5 frames old, or
     from an earlier life.
   - A sighting's key is made of what was sensed: its coarse token, whether the glimpse covered it, the lighting, the
     motion, the command and the cell. A learned clock on log age and match quality is added to it.
   - Two softmax heads with a learned empty answer, and two stick-breaking heads, newest first
     ([Tan et al. 2024](https://arxiv.org/abs/2410.17980)).
   - Both layers of a pair add the same read through their own read-in and a gate started at zero.
   - The kernel interpolates the clock from 22 points; every monitor reports the error (`clock_error`).
5. **Mamba's reader:** before its fourth layer, the current percept asks what followed earlier situations like it.
   - The key is Mamba's state after the command, the value its view of the next step, compared through a positive
     kernel of eight channels.
   - It has no age term: Codex's refits of four time codes all stayed under 0.03% of the forecast loss, and the learned
     exponent ended at 0.0037. So the whole past reduces exactly to an 8 × 256 table and a five-step queue.
   - On death everything becomes readable; a new world clears it.
6. **Dreams:** the same read. A dream's rows go into a copy, never the real store.
7. **Learning:**
   - **From scratch (AP1):** the memory trains at the shared rate, as every module new to a recipe has (the user, 12-03).
   - **A fine-tune** gives the memory its own group at 15x the backbone rate, with warm-up and cosine to 0.1 (World-T3
     App. C.3), and the rest continues its optimizer. That 15x is World-T3's memory stage: new modules added to a
     trained backbone running at its fine-tuning rate.
8. **Motion in dreams: the movement head** (12-21). It predicts the sensed displacement from the world's own frame and the
   command, trained on the scored pass. A dream reads memory at the position it gives. Untested in dreams with this
   memory.

**Checked** (`20261222_memory_canonical`): on Codex's trained weights and 768 steps of two persistent worlds, the
canonical code gives the same addresses, matches and keys, reads and outputs within 0.3%, and the full gradient within
0.5% (bf16 rounding). The evidence above comes from continuations of world 1; AP1.5 then learned this memory from scratch
(`20261222_persistent_corpus/AP15_READINGS.md`). **Untested:** dreams.

**What earlier forms taught** (each in its experiment folder):
- **One fetch shared by the whole frame drifts to recent frames,** whatever trains it, because most cells need the last few
  frames and only a few need an old one. Each cell choosing for itself beat every shared set (`20261127_gumbel_fetch`).
- **Which of several earlier views is read must be learned with its age.** Matching alone read a view from before the change in
  135 of 568 changed cells (`20261217_memory_in_action`).
- **A read's output side learns first,** so a read that starts illegible closes (EYE_AND_MEMORY.md, principle 5).

**Shelved for when drift is real (a robot).** Designed 11-24; the code is in `20261124_learned_location` at commit
3616cd54.
- **Tracking by consecutive views:** visual odometry, combined with the motion model by Bayes.
- **Recognition:** a whole-view key proposes candidates; an arrangement under one displacement verifies them; "none of
  these" is an answer.
- **Trust from independent, consistent evidence:** supports from distinct viewpoints, and a learned commit gate at
  0.95.
- **The trail graph and repair:** ORB-SLAM's spread-back of corrections, and a fresh local trail when lost.
- **The replacement (the user, 27 December): a learned belief of the place,** judged by Mamba, which asks the memory at every
  step, and taught by the next picture. Old memories stay where they were filed. In review: [PLACE.md](PLACE.md).

**Deferred:**
- **When storage has to scale:** compress or drop entries by how much the readers used them (EYE_AND_MEMORY.md). A new entry
  only where the stored one predicts badly: 97.3% of cell writes re-sight a stored place, but only 7.6% repeat its token.

**One way of asking** (agreed 12-25, the user; an arm until a whole agent has learned to live with it). A memory, a question and an answer are the same kind of
thing: an experience, some of whose parts are filled. A part is a field, and a field is whatever one of the agent's organs delivers, so nobody chooses the parts. Every
asker (the denoiser, Mamba since 12-26, the motor, later the eye and the value) compares like with like in one shared key, sets how much each part counts, and keeps its own contents. A goal is
an experience with blanks, so there is no goal query. The form and its reasons: [EYE_AND_MEMORY.md](EYE_AND_MEMORY.md#one-way-of-asking-agreed-25-december-the-user); the
test: `20261225_grown_together/PLAN.md`. A first motor on a frozen maze world (`20261224_maze_motor`) used its memory to find what was asked for and lost its games by not
keeping to a decision.

## Decision 7: the fast channel, adapting in context (undecided)

**Its job.** Within a context, evidence about something hidden that varies changes what the world predicts and what the
agent does, with no weight change. This is the selling point ("adapts to a new situation").

**Its measure.** The world's prediction after the evidence, with the current inputs held and only the earlier evidence
varied (matched histories); in life, the return after a few observations against a fresh agent.

**Three ways to learn a changed rule; each test must say which one it tests:**
- **revision:** the rule changed for good;
- **differentiation:** a new rule tied to a visible context;
- **inference:** a hidden cause, inferred from a few observations.

Only inference tests the fast channel. A rule tied to a visible context (night, sleep) is a fixed function of what is
seen, which the slow channel learns.

**Measured:**
- **Hidden states that varied in training are inferred in context:** the clock phases and cooldowns, drawn from the
  record.
- **A rule that never varied is not.** After 8 or more sightings of water giving +2 in an episode, the world still draws
  +1 in 70% of draws (`20261122_rule_change`).
- **The slow channel doesn't absorb a permanent change** (`20261123_water_revision`). Under decision 4's schedule, after
  1,554 lived +2 drinks, the world draws +2 on 1.3% of fresh-history drinks. Dilution and lost plasticity aren't
  separated yet.
- **Varying a rule isn't enough by itself.** A thirst period varied per episode, through the record, was drawn at the due time
  on 0.018-0.097 of events (`20261123_thirst_period`). Laws varied per world, supplied or inferred, didn't change the
  world's clock timing either (`20261220_law_demand`).
- **Fast weights learned from natural play fail** (`20261126_plastic_layer`). A small plastic layer before the output head,
  gated by Mamba, drew the changed rule on 0.013 of draws for water and 0.027 for food, against a bar of 0.50. Two drinks
  ask the world's features for unrelated changes, and dense writes erase the one that would transfer. The recipe that works
  elsewhere learns the starting weights through the updates (TTT-E2E), at 3.4 times the training cost, too much for P1.

**What comes next.** Persistent worlds with independently varied laws (EYE_AND_MEMORY.md, Experience) give the need. The store,
the belief and its read of earlier lives give the route. Whether they are enough is read on the next AP1 before any new
mechanism.

## Parked

- **Thinking when it's worth it** (the user, 11-23; explore after the first proof). The agent imagines before acting
  only when the decision is worth the compute: easy situations get a habit, hard ones get thought (Daw, Niv & Dayan
  2005; Hamrick et al. 2017; PonderNet).
  - Its knobs exist already: whether the agent tokens read the denoiser at all, how far and how many candidate actions
    to imagine, denoising steps per frame, and where and whether to look.
  - Open: how the agent estimates that thinking will change its decision, and what it pays.
- **Task specification and retasking** (deferred 11-25). Keep "what happened" apart from how a goal scores it. The
  channels are rewards, demonstrations, corrections, language and preferences. In Classic the task is the reward.
- **Goal shaping: whether goal losses reach the shared world modules** (on hold, the user 11-22).
  - **The default while on hold:** the reward and continuation heads train Mamba, the choice's and value's losses stay
    in their own weights, and the denoiser learns by prediction on real experience.
  - **Two principles for when it resumes, with Codex's corrections:**
    - grounded prediction trains the denoiser, and imagined returns train only the choice and its value;
    - a goal may set how much the world learns from a moment only through information the predictor conditions on. A
      weight that depends on the outcome makes the world optimistic by construction.

## The judge

- **The first proof** (settled 11-25): the same continuing agent with and without dream practice, at the same real-step
  budget, with compute and wall time reported.
- **Over a lifetime, later:**
  - speed to competence in a new situation;
  - that speed falling over the life (learning to learn);
  - retention;
  - continued improvement;
  - computation per real step.

  Codex's protocol: the trained rule, then a changed rule, an unannounced return, and a held-out variant. The references
  are a fresh copy started on the later variant, and the agent without dreams.
- **New situations:** new rules inside Classic first. Full Craftax later, which is also the eye's real test, since
  Classic at 3x3 acuity gives the eye little information work.

## The rover (the user, 12-16)

After Craftax, Saccade lives as a simulated rover: AP1, AW1 and AL1 on Earth, then missions to other worlds. Each world
changes what a learner must adapt to: light for charging, gravity, terrain, weather. The body changes a little between
missions. It is the lifetime judge's protocol with natural changes instead of edited rules.

- **Agreed:**
  - **Worlds:** Earth, then the Moon, Mars and Titan. The order of the Moon and Mars is open:
    - from Earth, Mars is the gentler step: air that fills shadows, a 24 h 40 min day, 0.38 g;
    - the Moon brings a black sky, hard shadows, 1/6 g and two-week nights.
  - **Fixed across worlds:** the task family (stay powered, reach places, gather samples, avoid traps) and the
    sensors, so competence stays comparable.
  - **The body:** JPL's Open Source Rover, in simulation (22 December; [EMBODIED.md](EMBODIED.md#the-rover)). No arms or legs until a real platform supports them. Each mission adds a
    few changes its environment justifies, for example:
    - headlights on the Moon (VIPER);
    - a radioisotope source instead of solar on Titan, and possibly flight (Dragonfly);
    - a radiation vault and an arm on Europa (the Europa Lander study).

    Each change tests continual learning.
  - **Visuals:** no photorealism. The priorities are scale (worlds large enough that memory matters) and real features
    and events: day and night, dust storms and dust devils, soft sand, sharp rocks and wheel wear, methane rain.
  - **The eye's computational advantage** is measured if compute allows: a periphery plus a steerable fovea against
    full resolution. Real rovers pair wide navigation cameras with a zoom mast camera.
  - **Data:** AP1 on general driving (the rover moving around, not task-specific); AW1 watches an expert, possibly an
    earlier Saccade generation (decision 3, motor choice).
- **Open:**
  - the fast channel (decision 7). Its premise failed in Classic, which gives it little to adapt to; a persistent world
    with a wearing body and changing conditions gives it a job;
  - where AL1's first proof and its lifetime judge run (Classic or the rover);
  - the continuous-pose form of the place memory and spatial RoPE that a rover needs.

## Status

| Decision | Status | Built |
|---|---|---|
| 1. The choice faculty | Agreed 11-22; motor tokens' form 12-17; how they ask memory 12-25 (decision 6) | The look token as a readout; a first motor in an arm, trained once on a frozen maze world |
| 2. Dreaming | Agreed 11-22 / 11-23; reopened with AL1 for learning from dreams | No |
| 3. How each part learns | Agreed 11-23; AP1's recipe (item 7); AW1 written and deferred (item 8) | AP1: the world and the eye |
| 4. The life cycle | Agreed 11-23; numbers provisional | No |
| 5. Knowing what it doesn't know | Closed for now 11-23 | Readings validated on P1.5 |
| 6. Memory | This form 12-22; one way of asking agreed 12-25 | The form of 12-22: trained from scratch in Craftax (AP1.5) and, in 3D, on the mazes. One way of asking: in arms (Craftax AP1 of 12-27; AP1.6 planned) |
| 7. The fast channel | Undecided | No |
| Thinking, retasking, goal shaping | Parked, deferred, on hold | No |
| The first proof's judge | Settled 11-25 | No |

**A separate track: a good enough world.** The day coin, mobs fading on the world's own history and zombie cooldowns at
depth are world quality, not agent design.
