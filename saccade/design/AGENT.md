# The agent (living design note, opened 2026-11-22; trimmed 2026-11-26)

This note is the design of agentic Saccade: what it is, what each part does, each decision with its reason, and what is
open. One-line decisions are in DECISIONS.md, literature in READING.md, and measurements in their experiment folders'
RESULTS.md.

The discussion behind each decision, the precedents read, the withdrawn proposals and the superseded forms were cut on
11-26. They are in this file at commit eeb9e723.

Where this note conflicts with STEP_SPEC.md (a world frozen during imagination, offline only), this note is the newer
intent.

**Built so far:** decision 6's experience store with its two readers (12-22), the movement head, the past-glimpse route
and AP1's predictive eye with its look head, canonical in `saccade/` (decision 3 item 7). AP1 world 1 (12-15) used the
four place stores before it and runs from commit b9046ff5. Motor tokens, watching, dreams and the life cycle are not
built.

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
  - Physical tokens never read the current frame's glimpse keys. In the temporal layers they read the earlier frames'
    glimpse keys (the user, 12-03; config `denoiser.past_glimpses`).
    - This is TEACHING 10a's strictly-past route. 10a kept the cut as a bet: past fine evidence would reach physical
      prediction through the belief.
    - Its standing reading came back negative (`20261203_predictive_eye`, Codex): on stationary night creatures the
      gain through the belief was −0.00122 nats [−0.00313, +0.00047]; reading the crop directly gave +0.00244
      [+0.00165, +0.00333].
    - The physical marginal still never depends on the current look. The cost is a mask change: the keys are already
      in the window.
    - Fine-tuned into P1.5 for 3,000 updates (`20261203_past_glimpse_route`, 12-03): unused. The route alone moved the
      coarse forecast and TSP's drawing by under ±0.2%, with no trend over training, the same as untrained. The world
      loss matched the route-off arm. Open: whether the coarse target holds fine evidence to use (a direct coarse
      reader), and a from-scratch run.
  - Look tokens sit in the pass's physical half, before the crop. Motor tokens come after it, so the glimpse informs
    the action.
  - The predictive-eye teacher gives equal weight to its two normalized targets, future visual likelihood and
    joint next-outcome likelihood. It adds the log-probabilities of the observed reward and of continuation
    conditioned on that reward. Both use the belief after the hypothetical crop, before the target observation.
- **What retires.** The separate chooser and the P1.6 world-eye.
- **The full eye stays.** The user, 11-23: no cut without proven equivalence. The whole system is optimised instead:
  - a fused record kernel and temporal FlexAttention, measured: with them the watching run projects to about 17.5 h;
  - next, a physical pass shared by the eye and the crop.
- **Build checks.**
  - Swapping the current crop, with the pre-look inputs held, leaves the look's logits identical.
  - Swapping the recorded motor label leaves the logits predicting that action identical.
  - The world's outputs are unchanged when the agent tokens change.
- **Open, once it works.** Two readings:
  - agent tokens reading the denoiser's inputs only, against its activations, with the same weights (Codex: what the
    computation adds). A first, weaker form (`20261216_aw1_readouts`, frozen world 1, imitation only): a readout of the
    last block added nothing over the inputs, with fits differing more than arms. It read one layer and couldn't adapt,
    so the full reading waits for the motor tokens themselves (decision 3 item 8);
  - the decision gain against the awake cost.
- **AW1's motor tokens** (decision 3 item 8): one per frame, with their own weights layer for layer (π0's action
  expert), reading the world's keys and values without gradient while the goal-shaping default holds.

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
   - **Retired:** the chooser's formula, contingency (covered by relevance and information), and counterfactual
     decision value over all 49 windows (an evaluation reading only).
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
   - **What one pretraining update does.** A no-gradient look pass chooses each frame's window, then the training pass
     runs.
   - **The look pass is sequential.** The eye reads the belief, which holds the last glimpse, so it can't batch the
     chunk. Measured: +44-122% per update.
   - **The eye starts near-uniform.** Its drives are untrained at first, which gives the world coverage while it knows
     least.
   - **It is a new world run:** P1.5 can't be reused.
7. **AP1, the pretraining run (agreed 12-10, the user, on Codex's 12-08..12-10 measurements in
   `20261208_ap1_handoff_speed`; locked).** Stage 1 above, from scratch, in `saccade/m0.yaml`.
   - **The world:** P1.5's recipe (Mamba-3, the coarse record, the forecasts, route by role), the past-glimpse route
     (decision 1) and the memory (decision 6), all from initialisation. World 1 had the four place stores; the next AP1
     has the experience store with its two readers, and the movement head.
   - **Spatial RoPE (the user, 12-15).** In the two temporal attention layers the 16 slowest of the 32 frame
     rotary bands turn by only 0.0005-0.04 rad across the window's four-frame lag (the fastest by 4 rad), so they
     carry little time. (12-15 Codex's review: this first said all 16 turn by under 1e-3 rad; only the slowest three
     do.) They carry instead the last 16 phases of the place memory's learned location code at the frame's position, plus each cell's
     learned camera offset (zero off the world cells). Glimpse tokens take their cells' phases; lighting and memory
     tokens take zero. The rotation between two sightings then depends on their places, as the memory's address does.
     Awake, the position is the sensed one; in a dream, the sampled one. The look pass applies the same rotations.
     - Codex's measurements (`20261214_spatial_motion`, `20261214_shared_motion_variable`, continuations of a time-only
       world): alone, it neither steered the scene by motion nor improved scene/address agreement, and rollout error
       rose. With a paired-viewpoint conditioning layer (not part of AP1) the rotations added +1.8 points of paired
       motion control at fixed weights. Cost: none measurable. Its own benefit from scratch is untested; AP1's S1
       reports the address-held control (`saccade/design/AP1_S1.md`).
     - The record stays screen-relative: aligning it to the next viewpoint raised error 11-12x on a frozen world
       (`20261215_record_read`).
   - **The eye's drive is the predictive teacher** (decision 1): future visual credit and the joint outcome, equally
     weighted. It is item 4's predictive gain on two one-step targets, with the recorded action held. Relevance (item 4.1)
     waits for the motor choice.
   - **The look head.** A learned look token pools the 49 windows' current-frame physical features (eight blocks over
     the coarse view, lighting, the record's read, the predicted belief and the previous action, before the crop) and
     scores each window's two credits. Nothing reads it back. This is decision 1's look token as a readout at the
     physical boundary; tokens inside the world's pass remain the design.
   - **The teacher's sites:** half uniform over eligible frames, half stratified by the next reward bin and
     continuation (domain-general; 12 → 557 terminal sites on the same budget, `20261207_eye_outcome_credit`). All
     49 alternatives at bootstrap, four afterwards. Teaching never stops, in shadow too.
   - **Acquisition in training:** uniform while the eye learns in shadow; from its first qualified release, 80% learned
     and 20% uniform (item 4's 0.2 floor). In use, 100% learned and sampled: the pure eye still spread 32 looks over
     about 19 windows.
   - **Releases** at each 10% checkpoint, the first at 2.56 M frames. The current candidate runs at the inference
     share on held-out monitor windows, with its own looks, against uniform looks. Each pair of independent tapes is
     scored in both assignments (reciprocal pairs, Codex's review 12-11: a neutral eye cancels exactly). One-sided 95%
     episode-clustered lower bounds per cohort: ordinary visual credit (interior windows), ordinary and changed reward,
     continued play and termination. The outcome guards allow at most a 1% geometric likelihood loss, the visual guard 0.0002 nats per RGB
     value.
     - **The served head is tested too (12-16, Codex's audit `20261216_ap1_integration` / `_stability`).** It runs on
       the candidate's tapes, so the two heads differ only by their weights. The candidate is served when it passes
       every guard against uniform and is not credibly worse than the served head: no cohort's one-sided 95% upper
       bound below minus its margin. AP1 world 1's final candidate passed every outcome guard against uniform yet was
       worse than the served head on terminations: −0.038, upper bound −0.019 (this procedure; Codex's separate DEV
       panel: −0.081 [−0.151, −0.028]). Replayed at checkpoints 2–10 (`20261216_eye_finetune`), it reproduces every
       logged candidate reading exactly and changes one decision: checkpoint 4's v2271 would have been refused,
       visual −0.0021 (upper −0.00029) against v1021. The served head was never credibly worse than uniform.
     - **Otherwise the served head and share stay,** unless the served head is itself credibly worse than uniform the
       same way, which returns acquisition to uniform. Before 12-16 the served head was never retested as the world
       moved on.
     - **An inconclusive candidate** (a lower bound short of its margin, no harm shown) keeps the served head.
       - The visual SE (about 0.00065 against the 0.0002 margin) comes mostly from sampling within games: an
         estimated 72–93% across four heads, from only three reciprocal pairs (Codex, `20261216_ap1_stability/
         precision.json`). More draws would narrow it: v6021's lower bound rose from −0.00145 to −0.00042 to −0.00029
         at two, four and six draws.
       - A predeclared extension of the draws for inconclusive cases is worth studying (Codex, 12-16). Until then,
         no further draws are taken. (12-16 correction: this item first said most of the variance lay between
         games, which inverted Codex's decomposition.)
     - Why 80, not 40: the earlier tail counts paired the arms' uniform draws. Against an independent uniform tape,
       large losses stay flat from 40% to 100% (48, 50, 48 of 4,384) while large gains rise (57, 65, 78).
   - **Speed:** fused CUDA kernels for the training pass and the look pass (Liger-style operator fusion, FlashAttention's
     memory traffic). Native code stays as the CPU reference. The two aren't bitwise equal (bf16 rounding sites).
     Measured on populated stores, two seeds: 34% faster, archived-cell error +1.6% / +2.2% in each model's own latent
     coordinates, the memory's benefit kept (−55.6% / −55.1% against empty). The 12-22 kernels (the memory's read, the
     record, norm with modulation, the look pass; most of them Codex's, `20261221_memory_runtime`) bring the canonical
     trainer with the experience store to 1.93 s per update at 64 steps and 7.5 s at 256 with the eye live, 3.7 GB
     (`20261222_memory_canonical`). Mamba-3's kernels run at pinned launch settings, recorded in the run's provenance.
   - **Outside AP1:** motor tokens and imitation (watching), dreams, the relevance drive. A direct place-memory read for
     the eye has a measured case only where two similar views need different actions (`MEMORY_DIALOGUE_20261210.md`).
8. **AW1, the watching run (the user, 12-17; written for Codex's review before any code).** *Deferred 12-17: AW1
   runs from the next AP1 checkpoint after the [eye and memory phases](EYE_AND_MEMORY.md#how-we-decide).
   The motor-token form below stands. AW1 measures acuity and allocation as described there.*
   Decision 4 put watching in P1's last 10%. AP1 ran without motor tokens, so AW1 follows the next AP1
   for the same length. The settings below are the world 1 reference for that continuation.
   - **What continues unchanged:**
     - the world's P1 losses on the corpus streams, from checkpoint 10's saved state (streams, Mamba carry, record,
       stores), 16 streams of 256 steps as in AP1's second half;
     - its optimizer: groups, moments and the rates its schedule ended at (the world 1e-5, the encoder 3e-6; the
       fine-tune rule, 11-19);
     - the eye: its teacher, the 80/20 acquisition and the corrected release rule (item 7). v3521 stays served until a
       candidate passes (Codex's 24 draws: the slow and refreshed variants were credibly worse, `20261216_eye_finetune`).
   - **Added 1: motor tokens inside the world's pass** (decision 1).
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
       percept and before its action (Codex's motor readouts read the same; it never contains the action being
       predicted). **Conditioning:** the glimpse group's, signal level and previous action, as the glimpse tokens get.
     - **Imitation:** Dreamer 4's Eq. 9 policy term, multi-token prediction of length 8: a small MLP with one output
       layer per distance, the sum over n = 0..7 of −log p(a_{t+n} | h_t). Each target is masked separately by the
       collector's exogenous flag (regenerated from the seed tree, `saccade/eval/labels.py`; 29% of TRAIN transitions
       are exogenous), by the episode's end and by the chunk's end. The flag is the corpus's annotation of which
       actions are the expert's; no simulator state is read.
     - **Where they train:** where Dreamer 4 trains them, in the training pass on the frames' noisy representations,
       while the video loss continues ("the representations are noisy and we continue to apply the video prediction
       loss"). **Acting:** the context pass on each finished frame; Mamba takes the frame's percept first, so the motor
       stream reads the corrected belief, then the chosen action enters Mamba.
     - **Why inside rather than a readout** (12-17, the user; Claude had proposed a readout):
       - Codex's frozen readouts of the world's last block added nothing to imitation over its inputs
         (`20261216_aw1_readouts`). That test read one layer, the one nearest the output, on frozen weights, judged by
         imitation alone. Diffusion networks keep their most readable features in middle layers (Xiang et al. 2023).
         Split by action type its readouts show no consistent pattern, and fits differ more than arms.
       - Dreamer 4: cloning from the world model's representations beat cloning from scratch and from Gemma 3, the gap
         growing with the milestone's difficulty.
       - AP1's look head reads the world's computation too: the frame through all eight blocks (`gaze_rollout.py`).
       - The motor stream's first layer sees the same inputs the readout used, so the readout is a special case.
   - **Added 2: the movement head** (decision 6 item 8). Canonical for the next AP1 (12-21, `heads.movement`): from
     scratch it reads the scored pass's last-block tokens, detached, each frame weighted by its physical loss ramp, as
     the place store's one-pass writer does (the user: reuse the pass); +1.5% per update in an 80-update smoke, the
     world's losses unchanged. Codex's form (`20261216_aw1_readouts`):
     - a query made from the command attends over the frame's 95 tokens at the last block and gives a categorical over
       the sensed displacements of the training data (Classic: five); 0.42 M parameters; no gradient into the world;
     - warm-started from Codex's fit on world 1 (mixed early and late exposure: 1,023 of 1,024 simulator forks; dreams'
       position after 15 steps 60.2% → 68.5%);
     - trained on every transition's sensed displacement, blocked moves and exogenous actions included;
     - observed awake. AW1 doesn't dream, so here it is only trained and measured; AL1 samples it.
     - It trains in the training pass like the motor stream. Build check: on Codex's 1,024 forks at the context signal
       it must match its warm start; otherwise it trains on the context pass's tokens, as Codex's did.
   - **Added 3: the learned place read** (`20261217_learned_place_read`; S1 and dream panels passed 12-17). Each aligned
     cell reads the blend of every earlier view that passes the null, weighted by a · match + b · log age. The two
     numbers start at world 1's fit (+0.84, −1.68: a view's weight falls as about age^−1.7) and keep learning from G1.
   - **The new modules' rate:** decision 6 item 7's fine-tune rule, extended from the memory to every new module: their
     own group at 15× the backbone's final rate (1.5e-4), warm-up, then cosine to 0.1 over the run (World-T3 App. C.3).
   - **Off:** the eye's action credit (item 4's watching drive) stays at weight zero and is measured: the demonstrated
     action's log-probability with the real glimpse against the same window at periphery acuity. No dreams, value or
     reference policy yet (stage 3).
   - **Budget:** 2.56 M frames, 625 updates. Imitation monitored at each quarter; the eye's release at the end. AP1's
     last updates took 8.3 s, so about 1.5 h before the added costs. The values go in a `watching` block of
     `saccade/m0.yaml`, each with its source.
   - **Build checks before launch:**
     - the world's outputs bit-identical with and without the motor stream;
     - the motor logits identical when the predicted action, every later action and every later frame change;
     - no world parameter receives a gradient from the motor or movement losses;
     - swapping the current crop leaves the look's logits identical (decision 1);
     - the training pass and the streamed context pass give the same motor logits at matched inputs and level;
     - the exogenous flags line up with the corpus: the label file's actions equal the corpus's on every TRAIN
       transition;
     - the update's cost against AP1's 8.3 s, profiled.
   - **The judge** (readings after the run; decisions with the user):
     - held-out imitation on DEV, next action and all eight distances, by action type, on Codex's 96-game panel (its
       frozen readouts: 1.429 nats from inputs, 1.439 from the world);
     - live play from 320 fresh resets for 256 steps, discount 0.997, with the published eye (Codex's harness,
       `20261217_memory_in_action`), against the demonstrations at 10% and 25% random actions (13.26 and 10.64 over
       the same horizon on DEV) and Codex's best frozen policy (10.72);
     - per-achievement success, the retained-skill panel the reference inherits at handover;
     - memory in use on visited states: return with the place memory emptied, or another game's;
     - the world after AW1 against world 1 on S1, for drift;
     - the movement head on the forks and the dream panel;
     - the eye's action-credit reading.
   - **Open, for Codex's review:** the motor stream's size (one token, MLP 172: working values); whether the movement
     head trains on noisy or context tokens (the build check decides).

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

## Decision 6: memory beyond the frame and the episode (agreed 11-23; locked 11-24; simplified 11-25; read revised 11-26; current form 12-22)

**Its jobs:**
- **Places beyond the frame.** The world redraws what it has seen, in life and in dreams. P1.5 recalls nothing: revisits
  0.347 against first sightings 0.341.
- **What the eye saw:** the glimpse's memory route.
- **One fact from one experience:** this overlaps decision 7.
- **Across episodes:** Classic makes a new world every episode, so places can't carry over. A robot never resets.

**The principle.** The agent learns how its observations line up. Where it is, is a learned code, not coordinates: TEM's
form (Whittington et al. 2020) in its attention version, TEM-t. Nothing in it is a grid, an integer address or a
Craftax fact.

**The current form: what the next AP1 builds** (the user 12-21 / 12-22; [design and evidence](EYE_AND_MEMORY.md);
Codex's readers and writer, `20261218_capability_reader`, `20261221_phase5`, `20261221_memory_runtime`; canonical in
`saccade/model.py` since 12-22). The memory keeps, binds, orders and serves; each reader decides what is relevant and how
much age matters. No write strength, no forget gate.
1. **Location:** stage A's learned code, frozen, as in world 1's form below. At start-up the trainer reads the code's own
   matches into one address per sighting (`Location.calibrate`, which fails if the code doesn't give one), so a cell
   finds its earlier sightings by equality. The learned code still decides what is the same place; the address only
   makes the search cheap.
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
0.5% (bf16 rounding). **Untested:** learning from scratch, dreams, and quality over the full run. All the evidence above
comes from continuations of world 1.

**AP1 world 1's form (12-03; superseded 12-22; runs from commit b9046ff5)** (the user: T3 with the learned correspondence
12-02, four stores 12-03; Codex's line 11-29..12-02, `20261202_t3_shared_stores` four-store arm). It superseded the frame
read below (11-26).
1. **Location:** stage A's learned code (`20261125_place_memory`), frozen.
   - A frame's phases are W x, where x is the integrated sensed motion since the episode's start.
   - The camera is a learned offset psi per screen cell, plus the calibration's world cells.
   - Two sightings match by the mean cosine of their phase differences. The null score separating matches from
     non-matches (0.705) was fitted without labels (`20261129_t3_associative_read`).
2. **Stores: World-T3's test-time-training memory** (arXiv 2610.17434 Sec. 3.2.2, Eq. 2-6).
   - **The write:** a frame leaving the temporal window (4 frames) is written as one key-value pair.
     - Key: gelu(W1 phi_K(phases)).
     - Value: phi_V of the frame's hidden state at the store's layer, laid out by screen cell (16 channels per cell
       plus lighting; the glimpse's values added at its cells).
     - A learned write weight.
   - **The read:** the weighted ridge regression over every write so far, evaluated at a key. It is solved exactly,
     in one factorisation per chunk.
     During streaming, the four stores carry their full readouts and apply one batched rank-one RLS update
     per eligible write. The covariance update runs in FP64. If the slow prior changes between reads, the
     stream rebases the readout using its carried covariance. The chunked trainer keeps the split-prior
     checkpoint representation. [Integration and parity checks](../../artifacts/experiments/20261211_orthogonal_place/INTEGRATION.md)
   - **Episodes:** a store starts empty with its episode. A stream that starts mid-episode starts empty too.
3. **Four shared stores, eight readers** (12-03; DeepSeek CSA2-like sharing).
   - Consecutive layers pair up; each pair's first layer writes the store.
   - Both layers read the same value through their own read-in and per-channel gate: h <- h + gamma * W_out m, after
     the layer's attention (Eq. 6).
   - **Against eight stores trained the same way, at 3,000 updates:** archived cells +3.6% [+2.1, +5.2], full loss
     +0.55%; 2.83 s against 2.89 s per update at 64 steps.
   - **Against its own emptied memory:** archived −59.8%, full −8.0%.
4. **The read, cell by cell (the learned correspondence and the support rule):**
   - **Aligned:** each world cell of the drawn view takes its best match among earlier sightings. The candidates are
     every pose first seen at least window + 1 frames earlier, and each of that pose's world cells. If the best score
     passes the null and is at least as good as every sighting of the last 8 frames, the cell reads the store at that
     pose, in that cell's slot. A recent sighting that matches strictly better wins: the temporal attention holds it.
     **Ties route** (the user, 12-03, `20261203_tie_rule`): on the four-store weights, routing exact ties lowered the
     error at those cells by 2.0% [1.4, 2.7] and on the whole frame by 0.86%. The gain is about 4x larger when the
     recent sighting is 5–8 frames back, reachable only through both temporal layers.
     - **Which earlier pose (12-17).** Many poses see the same cell. Their scores differ only by the learned camera
       offsets' residuals (median gap between the best and the second 0.0013 in the normalised score), so time plays
       no part in which view is read: 135 of 568 changed cells were read from a view that never saw the change (Codex,
       `20261217_memory_in_action`). Under test (`20261217_learned_place_read`, the user: learned, not a recency
       rule): the blend of every earlier view passing the null, weighted by a · match + b · log age, both trained by
       G1. On frozen world 1 it learned +0.84, −1.68 (graded recency); on all 1,009 DEV games replayed from reset it
       lowers G1 by 1.2% [1.05, 1.34] (Codex, `20261217_active_recollection`; my 1.6% was in-sample), an even blend 0.8%. Both panels passed (`RESULTS.md` there): S1's changed returns 67.1% -> 82.6%, archived places
       94.5% -> 96.4%, nothing else moved; in dreams changed returns 71.6% -> 89.3%. Replay about 20% slower.
   - **Native:** at the frame's own pose, only where that pose was first seen at least window + 1 frames earlier.
   - **Otherwise empty:** the store's prior W2^(0) at the frame's pose, which is what an empty store reads.
   - **Cells that aren't world cells** (the status rows, lighting) always take the native read.
5. **Writes:**
   - **In training:** from the scored pass, each frame's hidden state at its own noise level, with the write weight
     scaled by the loss ramp at that level (Codex's one-pass writer, `20261130_t3_one_pass`).
   - **In life and dreams:** from the context pass the sampler already runs on each finished frame, unscaled.
6. **Dreams:** the same read. Dreamed frames write into a copy of the stream's store, never the real one.
7. **Learning:** as in the current form.
8. **Open** (then):
   - motion in dreams (every result so far uses recorded motion). AP1 world 1's denoiser takes all visible self-motion
     from the displacement its spatial RoPE is given (Codex's 12-16 localisation: 59/64 moves with the displacement in
     RoPE alone, 2/64 in the memory alone). So a dream needs the displacement drawn before the view. **If it is
     added, it is part of the world, one component awake and dreaming (the user, 12-16):** the world predicts its next
     motion sense as it predicts its next frame, observed awake and sampled in a dream. AW1 adds it in Codex's form
     (decision 3 item 8); the next AP1 trains it from the start;
   - an FP32 value solve (kept FP64);
   - the cost of the aligned read as poses accumulate (it scores every earlier pose of the episode).

**History: the loop P1 was to build (simplified 11-25; superseded by the current form above).** In Classic the motion sense is exact and always present.
1. **Move:** the location code takes the step of the sensed motion.
2. **Recall:** the world's read fetches earlier frames.
3. **Imagine:** the world draws the frame, told the command and the committed motion.
4. **Remember:** the frame is stored.

Dreams run the same loop with the motion model's sample, prior only, into an overlay.

1. **Self-motion.**
   - **Awake:** the command and the sensed motion. In Classic the sensor reports the displacement; a blocked command
     still turns the player, so the two are distinct facts.
   - **In dreams:** the motion model predicts it.
     - It is learned prototype moves with an offset and a spread (BeT's form). The prototypes come from clustering the
       agent's own sensed motion: in Classic, its five moves.
     - It is chosen by what dreams use, never by continuous likelihood: calibrated outcome probabilities and the
       position after 16 sampled steps.
   - **The world is told the committed motion,** beside the command (Navigation World Models). Kept 11-26: on the
     repaired stage B world, the drawing follows a conflicting told motion on 0.62 of steps when told it stayed, and
     0.39 when told it moved.
2. **Location: a learned position code, the only location state.**
   - Phases with a learned commuting transition (Gao et al. 2019).
   - The camera is a learned code offset per screen cell.
   - A code change is read back through the transition as the motion that would produce it. That is the code's own
     metric for "same place" and for tolerances.
3. **Entries.**
   - Every real frame is stored whole: its code, coarse tokens, fine tokens where the eye looked (with the crop
     position), view key, lighting, time and write confidence.
   - A cell's location is its frame's code composed with the cell's offset.
4. **The world's read** (revised 11-26, `20261126_frame_read`).
   - **The fetch.** Each stored frame gets one score for the frame being drawn, from frame-level facts:
     - the share of the drawn view it shows;
     - the share it shows that the previous frame doesn't (P1.5's 8-frame window gives no revisit gain, so it isn't a
       place memory);
     - the same for its glimpse;
     - view-key similarity, age and lighting;
     - write confidence and provenance;
     - the belief, with no gradient into it.
   - The top 4 are fetched once per drawn frame. The score starts as its prior, which is exactly the greedy cover's first
     pick (0.993 of revisit cells with one frame).
   - **The read.** Each drawn cell attends over the fetched frames' cells plus a null.
     - Keys and values come from each stored cell's content only, so they can be computed once per frame.
     - A rotary place part depends only on the code difference. A content part is added.
     - The frame's score is added to the logits of all its cells: Landmark Attention's two-level form. The frame's
       share is the score together with how well its cells match, because the score is per frame, not per cell.
   - **Training.** The world's loss trains the score through that addition, with no distillation loss (Atlas: no
     systematic difference between retriever objectives). Training reads 8 frames (the top 4 plus 4 sampled by score);
     drawing reads 4.
   - **The score's two jobs learn from different cells** (revised 11-26, the user; `20261126_frame_read` diagnoses
     2-4).
     - **Its level** is the mean over the fetched frames. It is the gate against the null, deciding whether to read at
       all, and every cell trains it.
     - **Its ranking** is each frame's score minus that level. It decides which frames hold memory, and only memory
       cells train it: places the learned code says are stored but the previous frame doesn't show.
     - The forward is unchanged.
     - **Why:**
       - Trained by every cell, the ranking became frame age in every fine-tune. Even continuing P1.5's optimizer,
         0.49 of memory cells were shown at update 2000. The previous frame's cells, 30 times as many, carried most of
         the pull.
       - A memory-ranked fetch costs +1.8% on shown cells of moved frames and gains 35% beyond the window.
       - The trained level is what protects never-seen places: +4.6% without it.
   - **Fine-tunes continue the checkpoint's optimizer** (the 11-19 rule). Stage B's fresh optimizer at P1.5's peak rate
     caused most of the hand-over of the previous frame's content from the record to the read: the denoiser's own route
     was +31% without the read, against +7% when continuing.
   - **The null and a fetch price are separate decisions** (the user, 11-26).
     - The null makes a useless read harmless; a price makes it costly. The world's loss is indifferent to compute, so a
       scalable memory needs both.
     - Content-only values leave the null as the only way to read nothing. The old read could mute a wrong place by
       its value (its null took about 2% even where nothing helped).
     - The price is deferred until fetch size can change cost: a learned "fetch nothing" option and a target count held
       by a self-adjusting multiplier.
5. **The teacher is the world's own prediction, causally.**
   - Frame t is predicted from what is known before it.
   - The estimator's code stays as stage A learned it, because every stored code was integrated with it.
6. **Embodiment is learned, not declared.** There is no mask. The player's cell, the status rows and the night static
   are learned as carrying no evidence of place (Blakemore, Frith & Wolpert 1999).
7. **Dreams** use the same read, through a copy-on-write overlay. Real entries are never overwritten.

**Shelved for when drift is real (a robot).** Designed 11-24; the code is in `20261124_learned_location` at commit
3616cd54.
- **Tracking by consecutive views:** visual odometry, combined with the motion model by Bayes.
- **Recognition:** a whole-view key proposes candidates; an arrangement under one displacement verifies them; "none of
  these" is an answer.
- **Trust from independent, consistent evidence:** supports from distinct viewpoints, and a learned commit gate at
  0.95.
- **The trail graph and repair:** ORB-SLAM's spread-back of corrections, and a fresh local trail when lost.
- **The replacement when needed is open.** One candidate is a learned location belief: TEM-t's gated correction, with
  Backprop KF's structure. The user: it must also handle historical corrections.

**Deferred, each with its rule:**
- **When memory has to scale, writes reuse the read.**
  - A small prediction error refreshes the stored entry; a large one writes a new entry. TEM-t adds a memory only when
    none matches; a memory is updated only when retrieval brings a prediction error (Sevenster, Beckers & Kindt 2013).
  - "Already known" needs that judgement: 97.3% of cell writes re-sight a stored place, but only 7.6% repeat its token.
- **The fetch price** (above).
- **The agent's own read of memory,** off-screen places included, so that "where was water" can be retrieved. It was
  agreed 11-23 and isn't specified for the frame read.

**Status.**
- The 11-25 read passes reading 1 on the repaired training path: +0.535 / +0.513 against a bar of +0.470 / +0.469.
- The frame read's stage B fails reading 1 (+0.325 / −0.011). Its retrieval is the culprit (above).
- The split (`20261126_score_split`, 11-27) halves the drift toward recent frames but fails its bars.
  - Memory cells shown: 0.862 / 0.773 at updates 1000 / 2000, against 0.95.
  - Reading 1: +0.449 / +0.313. Its guards pass.
- Without the shock, the drift goes against the loss: the memory ranking has the lower summed error. The fetch chooses
  frames with no gradient, so the score learns only to weigh the frames it already fetched.
- Where the pull comes from (`drift_source.py`, run 11-27; Adam's predicted change matches the observed one at 0.995):
  - half is the level, trained by every cell, reaching the ranking through the shared MLP;
  - half is the contrast between the top 4 and the sampled frames, which are mostly old and useless;
  - the ranking within the sampled frames, the only part that could find a useful old frame, gets almost no gradient.
  - The drift raises frames by how much of the view they show, not by what the previous frame doesn't show.
- A separately trained fetch score (`20261127_learned_selector`, Codex, 11-27) is credited by counterfactual
  prediction error (three frames held, five alternatives for the fourth). On its small panel, used for all four
  slots, it shows the place for 0.98 of memory cells and keeps long-gap recall.
- Gumbel Reranking's relaxed mask (`20261127_gumbel_fetch`, 11-27) trains a separate fetch score into recency too.
  - Shown 0.699 against 0.95. Reading 1 +0.482 / +0.291.
  - The world's own G1 prefers the entering-share fetch (−1.5%, memory cells −24%, certain), but the first-order
    selection gradient points the other way, whatever the scale.
  - **The untrained starting rule fetches as well as Codex's counterfactual selector:** shown 0.990, +0.496 / +0.462
    / +0.372 / +0.317, against +0.524 / +0.462 / +0.393 / +0.355.
- **Why learning the fetch drifts (11-27, `20261127_gumbel_fetch` sections 4-5):**
  - **The best set is a mix.** One fresh frame (the freshest not already chosen, median age 2) plus entering frames
    beats both 4 entering (−1.2% to −1.4%) and 4 recent (+5.9%, memory cells +46%).
  - The fresh frame's value is set-dependent: −1.44% when the set has no fresh frame, −0.28% when it has one.
  - The read does two jobs, the place-aligned fresh view after motion and memory places, and they compete for 4
    slots.
  - A per-frame score with a top-k fetch can't represent the set dependence, so training raises all recent frames
    together.
  - First-order credit overstates strongly attended frames 10–30× (Gumbel), which speeds the overshoot.
  - CLaRa's straight-through credit is blind here (correlation 0.03). Codex's exact-read estimate tracks the truth
    best (0.87).
- **The cause, tested 11-27 (sections 6-7):**
  - The same frame's value depends on the set. A 4th entering frame is +0.18% after three entering frames and −6.1%
    (memory cells −82%) after three fresh ones.
  - First-order credit is right in direction from both kinds of set.
  - A per-frame score trained on-policy by EXACT swaps doesn't run away, but serves only the job its credit weighs:
    - all-cell credit loses memory recall (17–64 +0.365 / +0.406);
    - memory-cell credit keeps it (+0.450) and is 1.55% worse on all cells.
  - A better fourth frame exists per request (1.8–3.3%). Mixed sets serve both jobs: −0.66% on all cells.
- **The solved form, adopted for a rapid test 11-27: CovRAG's coverage-maximizing retrieval** (Joo et al. 2026).
  - Greedy residual coverage of the drawn view on the learned location code, the previous frame as context, ties to
    the newest frame. No training.
  - Panel: shown 1.000, +0.496 / +0.481 / +0.393 / +0.333. It passes the 17–64 bar.
  - World loss vs the entering top 4: −0.76% on all cells, +1.3% on memory cells.
  - No measurable cost.
- **The missing element, 11-27 (sections 9-10):**
  - The temporal cache carries 11% of the loss (previous cells, HUD); recent frames through the read don't replace it
    without training.
  - Reserving recent slots doesn't stop a learned per-frame fetch drifting (view corr 0.92).
  - Letting each cell choose among a 16-frame pool beats every shared set on all cells (−0.76%) and memory cells
    (−3.45%) at once. Panel +0.517 / +0.480 / +0.402 / +0.346.
  - The drift was a shared fetch's majority vote. The literature routes per query (Mixture of Contexts, DecMem).
- The grid localizer (`20261123_located_memory`) is a measured Classic baseline, not the design.

## Decision 7: the fast channel, adapting in context (undecided; a premise test agreed 11-26)

**Its job.** Within a context, evidence about something hidden that varies changes what the world predicts and what the
agent does, with no weight change. This is the selling point ("adapts to a new situation").

**Its measure.** The world's prediction after the evidence, with the current inputs held and only the earlier evidence
varied (matched histories); in life, the return after a few observations against a fresh agent.

**Measured:**
- **Hidden states that varied in training are inferred in context:** the clock phases and cooldowns, drawn from the
  record.
- **A rule that never varied is not.** After 8 or more sightings of water giving +2 in an episode, the world still draws
  +1 in 70% of draws (`20261122_rule_change`).
- **The slow channel doesn't absorb a permanent change** (`20261123_water_revision`). Under decision 4's schedule, after
  1,554 lived +2 drinks, the world draws +2 on 1.3% of fresh-history drinks. Dilution and lost plasticity aren't
  separated yet.
- **History isn't read even after training on variation** (`20261123_thirst_period`). A thirst period varied per
  episode, through the record route: the world draws the drop at the due lag on 0.018-0.097 of events, held-out and
  trained periods alike, against a bar of 0.50. It learned the mix of periods, not to read the interval.

**Three ways to learn a changed rule; each test must say which one it tests:**
- **revision:** the rule changed for good;
- **differentiation:** a new rule tied to a visible context;
- **inference:** a hidden cause, inferred from a few observations.

Only inference tests the fast channel. A rule tied to a visible context (night, sleep) is a fixed function of what is
seen, which the slow channel learns.

**Agreed 11-26 for a premise test (the user): fast weights in the world, with Mamba gating the plasticity.**
- **The idea.** Mamba's selective state supplies when and where to be plastic, the way Backpropamine lets a network
  "determine how plastic connections should be at any given time" (Miconi et al. 2019). The fast state is the current
  belief of the world in the strongest sense: it changes the world's prediction directly.
- **Why a dedicated plastic layer** (`20261126_surprise_evidence`):
  - The world's whole-denoiser gradient copy fails. At safe rates it never draws water's +2.
  - Two occurrences of the same changed event ask P1.5's weights for nearly orthogonal changes (0.04 corrected for
    noise; self-agreement 0.78).
  - Even the shared direction across episodes costs more elsewhere than it gains.
  - Where the quantity varied in training, it does better: food's change transfers eight times more than water's.
  - Meta-learning's mechanism is the missing inner product: Reptile and MAML's second term "maximizes the inner product
    between the gradients on different minibatches from the same task" (Nichol et al. 2018).
- **The layer.**
  - A small fast-weight matrix per stream on the world's last hidden state of the drawn cells, just before the output
    head. Its read is added through a small output map. Its starting state is learned (TTT: learning it "significantly
    improves training stability").
  - **Writes:** after each real frame, one gradient step on the world's own loss on that frame, through the head only.
    Surprise is a gradient (Titans), and adaptation at the head alone matches MAML (ANIL, Raghu et al. 2020).
  - **Gates:** the step size per cell (TTT's learned η, Backpropamine's modulator) and the forgetting per frame
    (Titans' and Gated DeltaNet's data-dependent decay) are learned functions of the belief ("when") and the cell's
    features ("where"). No hand-built surprise signal.
  - **Training:** the world's loss on natural streams with the writes running (an outer loop through the inner one).
    Only the layer and its gates learn. P1.5 is frozen for the premise test.
- **What the test decides.** Whether a plastic layer learned from natural play alone carries water's and food's
  changed rules to the next occurrence. If not, the world itself must learn with the layer active (P1 integration), or
  training must vary along the changed quantity (proposal 2 below), which conflicts with learning only from natural
  data.
- **Result 11-27: the premise fails** (`20261126_plastic_layer`).
  - The changed rule is drawn at 2+ confirmations on 0.013 of draws for water and 0.027 for food, against a bar of
    0.50. Without the layer: 0.015 and 0.009.
  - The layer learned a correction memory of about 5 frames (α 0.88), with no step-size ramp at events. It improves
    natural play slightly (map −0.6%, HUD −3.6%, every episode) and changes 0.3–1.5% of drawn counters.
  - Food was never tested on content: every repeat comes 65+ frames later, past the memory.
  - **Why (measured 11-27, `water_step.py`).** The write always lowers its own frame's error, and the keys half match.
    - Water: what one drink writes is unrelated to what the next needs (cosine −0.03). P1.5's features carry no shared
      "water added".
    - Food: with forgetting removed, an eat's write helps the next eat 161+ frames later (cosine +0.25). At 16 times
      its size it draws the changed +7 on 0.18 of draws (slow world 0.004).
    - Natural play asked for the rest: a 5-frame memory and a step about a sixteenth of the size needed.
    - This is Sun et al. 2020's condition: a test-time step helps the next case only when the gradients correlate.
    - With forgetting off along the real episode, the dense writes in between erase the eat (direction −0.08, +7
      drawn 0.018). The state is too small for dense writes: ATLAS Proposition 1.
  - **The literature's recipe** (read 11-27; see `20261126_plastic_layer/RESULTS.md`):
    - TTT-E2E keeps our inner loss, the main prediction loss, and finds it beats a learned key–value loss.
    - It meta-learns the initialization end to end; "TTT-naive" is "only slightly better than the toy baseline".
    - It updates the last quarter's own MLPs, with mini-batched steps.
    - Its cost: training "3.4× slower" than full attention at 8K context, too much for P1 (the user, 11-27).

**Proposed earlier (undecided):**
1. **No new module.** The record carries short spans, the belief long ones, plus the place memory and the context. The
   world's prediction teaches.
2. **Variation in the training world teaches it.** A family of hidden rules:
   - constant within an episode, varied across episodes;
   - continuous ranges, several rules varied together, so diversity clears the threshold beyond which a model infers
     rather than recognises (Raventós et al. 2023);
   - the native rules most frequent (Chan et al. 2022);
   - the earliest and most frequent evidence first: the clock periods, then creature rules, then yields and day length;
   - water yield held out as the transfer test.
   - The data is the corpus's recorded actions re-simulated under sampled rules. Exact replay is verified.
3. **Resets stay as they are.** Rules that persist across episodes are the weights' job.
4. **The long-span risk.** The belief keeps what its readers ask for, and today that is the reward heads.

**The open question before any mechanism.** Is the interval in the record at all? If it is, would a loss that prices the
event teach the world to read it?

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
  - **The body:** a simple rover we design. No arms or legs until a real platform supports them. Each mission adds a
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
| 1. The choice faculty | Agreed 11-22; physical tokens read earlier frames' glimpses 12-03; motor tokens' form for AW1 12-17 | The past-glimpse route; the look token as a readout (AP1, 12-10). Motor tokens designed (decision 3 item 8), not built |
| 2. Dreaming | Agreed 11-22 / 11-23 | No |
| 3. How each part learns | Agreed 11-23; AP1's recipe locked 12-10 (item 7); releases revised 12-16; AW1 written 12-17 (item 8), deferred 12-17 until after the next AP1; the eye's delayed credit converged 12-17 ([eye and learning](EYE_AND_MEMORY.md#eye-and-learning)) | AP1 pretraining (world and eye) canonical 12-10; AP1 world 1 ran 12-15..16 (S1 done) |
| 4. The life cycle | Agreed 11-23; numbers provisional | No |
| 5. Knowing what it doesn't know | Closed for now 11-23 | Readings validated on P1.5 |
| 6. Place memory | Locked 11-24; simplified 11-25; current form 12-03: World-T3 stores with the learned correspondence and the support rule, four shared stores; current form 12-22: one append-only experience store, read by the denoiser and Mamba ([design](EYE_AND_MEMORY.md)) | Canonical in `saccade/model.py` 12-22, not trained from scratch yet; the four stores ran AP1 world 1 |
| 7. The fast channel | Premise test agreed 11-26 (Mamba-gated plastic layer) | Premise fails 11-27: water has no shared direction; food transfers only isolated (dense writes erase it: capacity) |
| Thinking, retasking, goal shaping | Parked, deferred, on hold | No |
| The first proof's judge | Settled 11-25 | No |

**A separate track: a good enough world.** The day coin, mobs fading on the world's own history and zombie cooldowns at
depth are world quality, not agent design.
