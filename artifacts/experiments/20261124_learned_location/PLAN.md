# Decision 6's locked design, tested on the world's side (2026-11-24; plan for review, nothing built or run)

**Amended 11-24 after Codex's review (each point checked) and the camera-model check (`eda_camera.py`).** The
changes:
- commuting rotations for the code;
- a camera model learned from the agent's own data, as an option for the user's decision;
- diversified shortlists;
- reading 3's arms isolated;
- a recall bar;
- paired dreams;
- pilot gates before the GPU fine-tune.

**Why.** Decision 6's design was locked 11-24 (`saccade/design/AGENT.md`, "The design, locked 11-24"). This plan tests
that design. Where it has to choose something the design leaves open, the choice is listed with its reason, so the
review can change it. The grid localizer (`20261123_located_memory/`) is the Classic baseline, not the design.

**What has to be shown.** The chain the design exists for, measured on one return:
1. With its motion sense, the agent's own position code finds the right remembered entries, and the world uses them
   (stage 1's gain, with the agent's codes instead of the simulator's).
2. When the motion sense is missing for a stretch, the code drifts. An old view is then recognised, under changed
   light and among lookalikes, and corrects the code.
3. The correction repairs the entries written during the drift. That repair improves a later, unseen view beyond what
   correcting the current code alone achieves (Codex, 11-24).
4. The repaired memory makes later dreams of that place more faithful.

**Nothing the agent uses touches simulator labels, except the declared motion sensor** (below). Simulator positions and
terrain otherwise only score.

## Why the motion sense needs outages (the user's question, 11-24)

With an exact motion sensor, Classic's awake code never needs correcting, so recognition and repair would get nothing
to learn from. Three conditions keep them necessary:
- **Dreams have no motion sense.** The motion is predicted there.
- **The learned code can drift** even when the motion is exact (Codex). Its transition is learned, and TEM-t notes
  that "recurrently generated positional encodings accumulate noise and drift".
- **Real motion senses fail and drift.**
  - IMU biases are modelled as random walks: "assumed to evolve according to a Brownian motion" (ORB-SLAM3).
  - Odometry alone turns the world into an "infinite corridor" (Cadena et al. 2016).

The choice here: **the motion sense is withheld in stretches ("outages")** during training and in the readings. During
an outage the agent integrates its own predicted motion, as it does in dreams.
- So the drift comes from the agent's own motion errors (blocked moves, darkness), not from an invented noise model.
- The withheld sense is still logged, so it can be the target that teaches the estimator to recover. That is
  self-supervision by masking an input the agent owns.
- Removing the sense entirely, as the grid baseline did, is the camera-only case. It is kept as an evaluation
  condition, not a training regime, because it leaves recognition without a teacher.

## The design as built (each part, its source; choices marked)

**Inputs.**
- P1.5 checkpoint 10's frozen perception:
  - coarse tokens of all 81 screen cells (16 each);
  - glimpse tokens;
  - the lighting latent (8).
- The command.
- **The motion sensor (declared):** the displacement since the last frame, as a vector δ_t (in Classic, (Δrow, Δcol)
  from simulator positions), or "withheld". A robot's equivalent is odometry; an animal's, its vestibular and
  proprioceptive senses. Its values are numbers, not classes, so the same interface takes a robot's continuous
  odometry.

**The motion model (learning how movement works).**
- It predicts δ_t from the view tokens, the lighting and the command, before the frame.
- **The form:** a mixture density network over δ (Bishop 1994). **Choice:** 4 components. Classic needs at least two
  (moved or blocked), and the extra components leave room. Dreams sample one δ: one coherent motion for the view.
- **Its teacher is the motion sense:** negative log likelihood whenever the sense is present. That is GTM-SM's "the
  agent feels its movement" (displacements as a regression target, never an input), with our own sensor as the
  target.

**The position code.**
- g ∈ C^(D/2): D/2 phases. It is path-integrated as g_t = g_{t-1} M(δ_t), where M(δ) multiplies phase j by
  exp(i ω_j · δ), with learned frequency vectors ω_j ∈ R². These are commuting rotations with learned frequencies
  (amended 11-24, Codex).
  - Codex checked the first form, two general skew-symmetric generators. With it, "east then north" and "north then
    east" reach different codes, and even a closed four-step loop doesn't return. That is because exp(A)exp(B) ≠
    exp(B)exp(A) unless A and B commute.
  - Classic's motion is translation, whose group commutes. So its representation must commute: then closed loops
    return exactly and any order gives the same code.
  - This is Gao et al.'s earlier block-diagonal form, and a learned grid-cell-like code.
  - A robot that turns needs a representation of SE(2), which does not commute. That is outside this test.
  - That is Gao et al. 2019's "vector representation of self-position coupled with matrix representation of
    self-motion", which they report "capable of error correction, path integral". It is also TEM's learned
    action-dependent transition.
  - M is unitary, so codes don't grow or shrink.
  - **A correction is itself a displacement δ̂, applied through the same M,** so the corrected code stays one the
    motion can reach. Spreading it back along the trail spreads a displacement.
  - **Smoke tests before any training run:** closed paths return; equivalent paths in different orders agree; cell
    offsets compose with motion; retrieval is unchanged when the arbitrary origin moves.
- δ_t is the sensed motion, or the predicted one during outages and in dreams.
- **Choice: D = 64 (32 phases).**
  - TEM's location code totals 120 units over 5 modules, for worlds of at most 127 states.
  - Ours span up to Classic's 64 × 64 world and must stay distinct across an episode.
  - The reading on codes (reading 2a) checks that 64 suffices. Codex agrees it is a reasonable start.
- **How the code's geometry is taught** (the agent's own motion, in place of Gao et al.'s true positions):
  - their adjacency kernel: code similarity between two frames tracks the distance of their integrated sensed
    displacement;
  - loop consistency: frames that the integrated motion says are at the same place get the same code (Codex).
- **A cell's code:** c_k = g_t M(o_k). o_k is screen cell k's offset in motion units, from the camera model.
- **The camera model: a running calibration from the agent's own experience** (decided 11-24, the user's option 3,
  with Codex's safeguard).
  - **Each entry keeps the offset it was written with.** A later recalibration changes new writes, never where old
    observations sit (Codex: otherwise lighting or scene content could move stored memories).
  - **The fit, with no renderer layout anywhere:**
    - reciprocal best matches between all 81 cells under each sensed displacement;
    - a robust L1 fit of o_k - o_k' = δ over those links;
    - cells in the consistent component show the world, and the rest have no world projection.
    - Codex's independent rerun this way linked all 62 terrain slots and none of the 19 sprite and status slots,
      admitted 4 inconsistent links, and recovered all 62 offsets exactly, up to a common origin.
  - **It updates as experience accrues:** refitted every 50 episodes in stage A and every 100 updates in stage B. It
    is held during the readings, with its versions logged.
  - Its agreement with the renderer is scored, never used.
  - In Classic the sensor never changes, so the calibration should converge and stay put. That it does is reported.
  - **How it was derived (the 11-24 check):**
    - At stage A's start, each screen cell's offset o_k and a world-anchored weight a_k are estimated from token
      correspondences under sensed motion on TRAIN episodes. That is Pierce & Kuipers' (1997) problem of learning an
      uninterpreted sensor's geometry.
    - A cell whose best match shifts with the move shows the world: its o_k is solved by least squares, and a_k = 1.
    - A cell whose best match doesn't shift is fixed to the sensor (the status rows, the player's sprite): a_k = 0,
      and it has no world projection.
    - The check (`eda_camera.py`, panel episodes 0-22):
      - every map cell matched one move back (212 of 212 pairs, by day and in the dark);
      - the offset table recovered exactly;
      - all 18 sensor-fixed cells flagged. Blank cell 80 ties its blank neighbour 79, which doesn't shift either.
  - **Not chosen:** declaring Classic's projection (ORB-SLAM3 and DROID-SLAM take calibration as given), or learning
    it once and freezing it (Codex's call). Both stay possible as references.
  - **Either way, there is no mask.** Every token is still written, kept in the source record, and read by the world
    and the belief. Tokens with no world projection carry no evidence of place, and get no same-place supervision
    (Codex: under the first plan, 34.0% of genuine first sightings found an earlier status-row token at their
    assigned address).

**Entries (anchored).**
- Every frame writes every screen cell, all 81. There is no mask. A cell with no world projection (a_k = 0) is
  written to the frame's source record, not to a place.
- **The coarse entry:** token, time, context (lighting, screen cell, crop position), write confidence, replay pointer,
  source frame id, and offset o_k.
- **The fine entry, where the eye looked:** the glimpse token, with its own time and crop position.
- **An entry's code is computed from its source frame's current code,** c = g_frame M(o_k), so repairing a frame moves
  all its entries.
- **Choice: write every frame.** The design writes whenever an entry adds evidence; writing everything is the
  generous end of that (ORB-SLAM: "generous in the spawning"). A Classic panel episode averages 411 steps, so about
  33,000 entries, which fits. Keyframe selection and pruning wait for a capacity trigger, as decision 6 already says.

**The trail, recognition, correction, repair.**
- *(Superseded by the 11-24 recognition amendment below.)* **Recognition key.** A learned key κ(token, context) per cell.
  - **Its teacher (direct, Codex):** a contrastive loss over memory.
  - Positives: world-anchored entries that the integrated sensed motion places at the same world position as the
    current cell, at any age or light. Returns across lighting changes are included (Codex: 81% of daylight revisits
    at 17-64 steps cross a change of at least 0.02).
  - Negatives: other entries, including hard negatives with the most similar raw tokens at other places (the
    lookalikes).
  - NetVLAD trains place recognition the same way, from views of a place "taken at different times", with only
    approximate GPS as supervision.
- *(Superseded by the 11-24 recognition amendment below.)* **Candidates.**
  - After frame t arrives, each world-anchored cell retrieves its top 8 entries by κ (**choice**). There is at most
    one per source frame and one per proposed place (amended, Codex).
  - Entries from the last 16 frames are excluded (**choice**), as ORB-SLAM excludes keyframes already connected to
    the current one.
  - Each match implies a code for the agent: the matched entry's code transported back by the current cell's offset,
    c_entry M(-o_k).
  - The consensus is the code most cells agree on: one mean-shift step from the best-supported candidate.
- **Everything is done in displacement form** (amended, Codex: the earlier text mixed code-space interpolation with the
  rotation representation).
  - **What each frame keeps:** its path-integrated displacement x, the argument of its code: φ = Ω x mod 2π.
  - **A proposal** is a displacement Δ = x̂ - x_path, where x̂ is the consensus place.
  - **Disclosed plainly:** with commuting rotations, the code is a learned embedding of the integrated displacement,
    the way grid-cell phases encode position. The agent keeps an odometry-like estimate in its own frame.
  - **What is learned:** the similarity geometry (Ω), the camera model, the motion model, recognition and the gate.
  - **Memory is read by code similarity,** never by an integer address.
- *(Superseded by the 11-24 recognition amendment below.)* **Correction:** x_t ← x_path + γ Δ, TEM-t's gated form, as a displacement.
  - The gate γ is learned. It sees the agreement (how many cells support x̂, and how strongly), the second-best
    place's support (lookalikes), |Δ|, the lighting, whether the sense is present, and the motion uncertainty since
    the last anchor.
- **Acceptance over frames.** A correction larger than the read's similarity width is applied only after 3
  consecutive frames support the same correction once their own motion is accounted for. ORB-SLAM3 verifies in three
  covisible keyframes, and FAB-MAP needs "two or three".
- **Repair.** The applied correction γΔ is spread over the frames since the last anchor (the last accepted correction,
  or the trail's start).
  - Each frame gets the share s_τ: the cumulative variance of the steps up to it, over the cumulative variance up to
    t. A sensed step has variance near zero, a predicted one the motion model's variance.
  - That is the closed-form least-squares solution for a chain with both ends fixed: the anchor, and the corrected
    x_t.
  - So the current code is exactly the current-only arm's, and only earlier frames move.
  - This is SLAM's back end on our codes: Cadena et al. describe it as "a nonlinear least squares problem" over
    factors, and ORB-SLAM's pose graph "distributes the loop closing error along the graph". With orthogonal M it is
    linear, a chain solvable in one pass.
  - Entries move with their frames.
- **Lost:**
  - The agent is lost when the predicted-motion uncertainty accumulated in an outage exceeds the read's similarity
    width.
  - From then on, it writes into a fresh trail with no link to the old one.
  - A recognition later joins the two, and the repair re-places the fresh trail (ORB-SLAM3's Atlas).
- *(Superseded by the 11-24 recognition amendment below.)* **Choice: the gate is trained on outages,** with the withheld sense's displacement as the target: a Huber loss on
  the error of x_path + γΔ.
  - It is trained in two rounds: proposals are collected without corrections, then with the first gate.
  - The causal check is reading 3.

**The world's read.**
- Each drawn cell's token queries entries at its code before the frame, c_k = g_t M(o_k), with g_t predicted by the
  sense (or the motion model).
- **Retrieval: 25 candidates** (**choice**: the agreed read reached within two cells, 5 × 5 = 25), diversified.
  - Codex counted that with write-every-frame, 51.3% of revisit queries already have at least 25 earlier sightings of
    the very cell queried, so a plain top 25 can be all duplicates. Checked on all 120 episodes.
  - So candidates are grouped by proposed place at the read's similarity width. The 5 best places each give their 5
    newest distinct source frames.
  - Then attention over them, plus a learned null slot.
- **The keys:** an MLP of the whole entry plus relative-position features. Per phase, the query's conjugate times the
  entry gives the cosine and sine of their phase difference, so the read sees relative position exactly. (Raw
  elementwise products don't, Codex.)
- 4 heads at width 64, output zero-initialised: located_memory's read.

**Dreams.** Copy-on-write overlay. The motion is sampled from the motion model, one per step for the whole view. Real
entries are never overwritten.

## Training

**Stage A, location (label-free but for the declared sensor):**
- The data: located_memory's 300 TRAIN episodes, tokens cached, plus their S0 positions for the motion sense.
- Trained together: the motion model, the generators, the recognition key, the gate.
- Outages: in each 64-step window, with probability 0.5, the sense is withheld for 8-48 steps (**choice**: revisits'
  median gap is 20 steps, OPTION3_NOTES, so outages must span typical returns).
- 4 passes, Adam 1e-3, as the localizers trained.

**Stage B, the read:** stage 1's recipe.
- The location modules are frozen.
- P1.5's denoiser plus the read are trained; everything else is frozen; G1 only.
- AdamW 1e-4, 100 warm-up updates, clip 1, 64-step chunks of P1.5's streams.
- The memory is built online from the agent's own codes, with the same outages.
- 2,000 updates (stage 1's ceiling is read at 2,000), about 3 h of GPU.

## Readings, fixed before results

Panel: stage 1's 120 DEV episodes and starts, 4 draws, S2's readers, episode-bootstrap 95% intervals. One seed.

| Reading | What it measures | Bar | Competing explanation and its control |
|---|---|---|---|
| **1. Revisits, sense present** | Stage 1's class-matched revisit-minus-first gain in the surprising context, with the agent's codes. Also, per read: whether the read's confidence predicts which reads help, above all when the correct candidate is absent (Codex) | Within 0.10 of stage 1's +0.570 (2-16) and +0.569 (17-64) | More training, not memory: first sightings; the empty-memory swap |
| **2a. Codes, sense present** | Right entry among the read's 25 candidates on revisits | ≥ 0.95 | — (a component check) |
| **2b. Recognition** | On drifted returns: the precision of accepted corrections (the code moves toward the truth) and recall within 16 steps. Missed returns are counted. Split by light change since the entry (< 0.02, 0.02-0.1, ≥ 0.1), by day and dark, and by gap | Precision ≥ 0.95 and recall ≥ 0.35 in every band with at least 30 returns. These are FAB-MAP's and DBoW2's operating points: at 100% precision, 48% / 37% recall (FAB-MAP), 30-40% (DBoW2) | Matches only at steady light: the split. Lookalikes: hard-negative returns counted in precision. A matcher that fixes one easy return: the recall bar (Codex) |
| **3. The causal chain** (central) | Outages of 8, 16 or 32 steps before returns to old memory, chosen as the baseline's reading 3 chose events. On the same trajectory and weights: no recognition; the current code corrected only; the current code corrected plus repair. Two references: the clean-sense code (the sense never withheld) and true alignment (simulator, scoring only). **The current-only and repair arms share the same accepted match and the same corrected current code;** repair's endpoint is fixed, so only earlier anchors move (Codex). Scored on a later, unseen view's cells first seen during the outage and revisited after the return | Repair beats current-only by ≥ +0.10, and reaches ≥ 0.5 of the clean-sense reference's gain over no recognition | The sense's return fixes it: the "no recognition" arm. Snapping the pose suffices: the current-only arm. Too few cells means the reading is unmeasurable, said so |
| **3b. Declining** | Returns to mined lookalikes (another place, most similar view) | Wrong corrections accepted ≤ 0.05 | — |
| **4. Dreams** | 16-step dreams from real starts, motion sampled, scored by verified-terrain agreement at revisits. **Paired:** starts after an outage-and-return, repaired against unrepaired memory, with the same motion draws and seeds, so only memory differs (Codex). Free-running performance across all starts is also reported | ≥ 0.85 at ≤ 16 steps where the dream's motion is right, and ≥ +0.20 over empty memory. The paired repair effect is reported with its interval | Empty memory; motion errors reported separately |
| **5. One-step motion cost** | During outages, with the reader frozen: true against predicted motion for the read's code (Codex) | Reported | — |
| **6. Identity and fine swap** | The donors are logged from the entries actually injected, and the fine swap holds the fine entry's age and metadata. On plausible, metadata-matched donors: the wrong class drawn. On inconsistent donors (code far from the queried place): how often they are rejected, i.e. not drawn (Codex) | Plausible donors: wrong-class ≥ base + 0.30 (stage 1: +0.56). Inconsistent donors: reported | — |

**Guards:** first sightings within 0.03 of P1.5 (0.341 / 0.829); G1 not rising; the grid baseline's readings beside
these, same cells.

**What the outcomes rule out:**
- Reading 1 failing with 2a passing localises the fault to the read under learned codes.
- 2b failing localises it to recognition.
- Reading 3 with repair no better than current-only means anchoring doesn't pay at this scale.
- Reading 4 says whether awake repair reaches imagination.

## Pilot gates (amended, Codex): stage B only if stage A passes

Stage A runs first, then its gates are read on held-out TRAIN episodes and on the panel's episodes 0-22. Stage B,
the 3 h denoiser fine-tune, is released only if all four hold:
1. the code's smoke tests pass (closed paths, order, offsets, origin);
2. with the sense, the right place is among the diversified candidates on ≥ 0.95 of revisits (reading 2a's bar);
3. recognition meets reading 2b's precision and recall bars on held-out returns;
4. the outages produce at least 200 drifted returns, with drift beyond the read's width, on the panel.

If a gate fails, the run stops and the failure is diagnosed before anything changes.

## Amended 11-24, after stage A's first gates: recognition, propose then verify (before any result of it)

**Why.** Stage A's recognition gate failed: recovery within 16 steps 0.019, the same as with recognition off, and
accepted corrections right 0.49 of the time (RESULTS.md). The measured cause is aliasing. One cell's appearance is
shared by many places, and the per-cell shortlist was cut before the arrangement of the view could count. Decision 6
was amended (AGENT.md; the user and Codex agreed). The parts below replace this PLAN's recognition key, candidates,
correction and gate. Everything else stands.

**Propose.**
- A learned key of the whole view, κ_v: an orderless pool over the view's world cells (token with the lighting), a
  unit 32-vector.
- The top 64 views by key among those more than 16 frames old are kept distinct by place: a view is dropped when a
  better-ranked one was stored within the read's width. The best 16 remain.
- The 4 views stored nearest the current estimate are added (Cartographer searches around the estimate).
  - Codex, checked: on the 1,522 drifted panel returns of the control, a 4-cell radius holds the true place on only
    0.217 of them, and 8 cells on 0.409.
  - So the global branch has to carry recovery.

**Verify.**
- Each view's cells get a verifier code u(token, lighting), a 32-vector.
- A pair of sightings gives evidence 2·tanh(u·u'/2 + β): bounded both ways (**choice**, bound 2).
  - The user: a moved mob or a changed cell should cost a little, never veto the match.
  - Common content can learn to count for little.
- Every alignment the camera model allows is scored: pairs of world cells (now, stored) binned by off[c'] - off[c]
  at the read's width, 221 in Classic.
  - An alignment's score is its pairs' summed evidence over the candidate's world cells.
  - The place it implies is the candidate's stored position plus that displacement.
- The verifier's answer is a softmax over all alignments of all candidates, plus a learned "none of these" logit ν.

**Decide.**
- **The gate's evidence:**
  - the probability of the best place, summed over the candidates showing it;
  - the probability of none;
  - the best score;
  - the runner-up at a distinct place, beyond two widths (Codex);
  - the score at the current estimate;
  - the best alignment's overlap;
  - |Δ|, and |Δ| over the motion uncertainty accumulated since the last anchor, and that uncertainty itself;
  - whether the sense is present;
  - agreement over 3 frames;
  - whether the agent is lost;
  - the lighting.
- **The gate learns whether the match's place is the true one** (binary cross-entropy, scored against the withheld
  sense), in two rounds as before.
  - Its acceptance threshold is the lowest in 0.50-0.99 at which large proposals (beyond the width) are right at least
    0.97 of the time on the training rows.
  - That is an operating point, as FAB-MAP and DBoW2 report recall at full precision.
- **An accepted match moves the code by k Δ,** with k = σ²_path / (σ²_path + σ²_match).
  - σ²_path is the motion variance accumulated since the last anchor. σ²_match = (width/2)² (**choice**).
  - This is TEM's precision weighting. It answers Codex's point that a correct 11-cell match applied at 0.6 still
    leaves 4.4 cells of error.
  - With the sense present, σ²_path is tiny, so a recognition barely moves the code.
- **Unchanged:** repair spreads kΔ along the trail; 3-frame acceptance; lost; trail joins.

**Training** (the TRAIN episodes; sensed positions only).
- **The key:** InfoNCE (τ 0.1) over views.
  - The positive is an older view sharing at least 16 world cells.
  - There are 63 negatives sharing none, half of them the closest by mean raw token.
  - 3,000 steps of 128 queries.
- **The verifier:** cross-entropy over alignments with a "none" answer (Bârsan et al. 2018's loss over pose
  hypotheses).
  - The candidates are built as at inference: the key's shortlist, plus the 4 views nearest an estimate displaced
    uniformly by up to 12 cells.
  - The positives are the alignments at the true place sharing at least 8 cells (**choice**).
  - With probability 0.25, every candidate showing the true place is removed, and the answer is none (Codex).
  - Frames whose only true alignments share fewer than 8 cells are skipped.
  - 3,000 steps of 64 queries.
- **Reused unchanged from the first stage A** (`run/location.pt`): the calibration, the motion model and the code.
  The new parts are in `run/location_v2.pt`.

**Built for speed.**
- Everything runs batched on the GPU: stage A's collection and gates too, in lanes of 32 episodes grouped by length.
- The per-episode CPU estimator is retired. Its code is at c299deff.
- The memory step has one host sync. Measured with 16 lanes: 5.6 ms per batched step, 0.35 ms per frame-stream,
  against P1's budget of 0.28.
  - Launch overhead dominates, so capturing the step as a CUDA graph is the next engineering step.
  - It must reproduce these results exactly.

**Gates: the bars are unchanged.** Two corrections to the gate code:
1. Gate 3 checks the bars in every band with at least 30 returns, as this PLAN says. The first gates' code checked
   only the overall figures. Those are checked too.
2. Recovery is read from the online code after each step. The first gates read the final codes, which later repairs
   could move.

Also reported (Codex), per drifted return:
- whether an alignment at the true place was scored (with any shared cells, and with at least 16);
- whether it won;
- whether the accepted corrections had the right place;
- the error after the first accept.

And across the panel:
- returns rescued and spoiled, paired against no recognition;
- wrong-place accepts on all panel frames;
- the frozen-token reference on the same frames (Codex): a shortlist by mean raw token, and alignment by mean L1 over
  at least 16 shared cells.

## Amended 11-24, after the second stage A's gates: anchors, relative labels, the operating point (before any result)

**Why.** The second stage A accepted no correction (RESULTS.md, second stage A). The user agreed four fixes, with
Codex's refinement of the second.
1. **Relative labels.** The gate learns whether the best alignment is right: whether it equals the true displacement
   between the two views, from the sense in hindsight. Labels by the simulator's position called alignments with views
   in the map's drifted frame wrong.
2. **Recognition against anchored views only,** with the filter before the shortlist.
   - A view is anchored when it is written while the code is anchored: the variance accumulated since the last anchor
     is at most σ²_match.
   - The episode starts anchored. Unsensed motion makes the stretch after it provisional, even once the sense
     returns: a clean motion reading after an outage tells how far the agent just moved, and leaves the earlier error
     in place (Codex).
   - An accepted correction re-anchors the current view. With repair, it re-anchors every repaired view since the
     last anchor.
   - Provisional views stay in memory for the read.
   - The target, on first returns: 319 of the 320 same-drift winners came from views stored during or after the
     outage. 1,429 of the 1,758 scored frames had their best true alignment to a pre-outage view (Codex, checked).
3. **The operating point is chosen on calibration episodes** the gate never trained on (Codex).
   - The gate fits on TRAIN episodes 0-119, and the threshold is chosen on 120-239, collected under the same round's
     conditions. The target is unchanged: large proposals right at least 0.97 of the time, with at least 20 accepted.
   - With no silent fallback: if no threshold meets the target, recognition accepts nothing, and stage A and the gates
     report "no operating point met the precision target".
4. **Return-like training queries.** The key's and the verifier's candidate views come from before a hidden recent
   stretch, drawn uniformly from 16 to 64 frames.
   - Returns face older, partial overlaps; random frames mostly don't.
   - This is this test's stand-in only. In P1 the key and the verifier learn from the estimator's own candidate sets
     on its own stream, labelled by the sense in hindsight, so nothing is handpicked (the user, 11-24).

**Gates: the bars are unchanged, read on all returns.** First returns, where the map is exact, are reported apart as
the clean diagnostic. Also reported:
- the relative versions of the breakdown: was a right alignment scored, and did it win;
- the operating point and its calibration curve.

## Amended 11-24, after the third stage A: repaired views are not anchors (before any result)

**Why.** In the third stage A, 0.986 of accepted corrections aligned correctly with the view they matched. But 0.969 of
the corrections wrong in absolute terms were right alignments to wrongly stored anchors. Views re-anchored by repair
were stored right only 0.423 of the time (RESULTS.md, third stage A). The user and Codex agreed:
- **Repaired views move but are not anchors.** Repair still moves the views since the last anchor by their variance
  share, for the read. It no longer marks them anchored: repair interpolates dead reckoning, it doesn't verify it.
  - Codex, checked: only 1,571 of 12,110 repaired interior views (13.0%) were within half a cell after smoothing.
- **The current pose anchors only once it agrees with the verified alignment** (Codex).
  - An accepted correction no longer clears the uncertainty. It leaves the fused variance plus the unapplied part of
    the correction, squared: k σ²_match + ((1 - k) |Δ|)².
  - A view is anchored when written with that uncertainty at most σ²_match, as before. So a partial correction keeps
    the position provisional until a further verified match finishes it.
  - Codex, checked: 102 accepted corrections had their proposed endpoint within half a cell of the truth but left the
    applied pose outside it. 51 were large; their median gain was 0.0, because acceptance had cleared the
    uncertainty.
- **The same weights first, then a full rerun** (Codex).
  1. The gates are replayed with the third stage A's weights and the new estimator rule (`gates_v4_replay.json`).
     That isolates the change.
  2. Then stage A reruns in full, and its gates release stage B as before.
- **Also reported:** how often a trustworthy anchor is available on drifted returns, by day and dark (Codex). That is
  an anchored view at least 16 frames old sharing at least 16 cells with the view, and the same with its stored
  position right.

## Amended 11-24, after the fourth stage A: trust from independent evidence (before any result)

**Why.** The fourth stage A's remaining big errors were 0.32 lookalikes and 0.71 matches to wrongly stored anchors, which
came from earlier wrong corrections; anchors were scarce in the dark (RESULTS.md, fourth stage A). The user and Codex
agreed on one mechanism for both the current pose and stored views (AGENT.md decision 6).

**The mechanism** (`batch.py`: forward, reverse, commit).
- **Evidence.** Each step, the verifier's best alignment that the gate admits (its acceptance above θ) is a measurement.
  - With the current pose provisional (variance since the last commit above σ²_match), the pool is trusted views only:
    evidence about the current pose.
  - With it trusted, the pool is provisional views only: evidence about them, the reverse path (Codex).
  - The pool is chosen before the shortlist. The local branch searches near the motion-only estimate, not the tracked
    pose, so a provisional pose can't steer its own search (Codex).
- **Forward hypotheses:** up to 4 per stream, each an offset δ to the motion-only estimate.
  - A measurement must agree with the motion history: |δ| ≤ τ (V + σ²_match)^½, where V is the variance since the last
    commit.
  - It supports a hypothesis within the read's width plus τ (ΔV)^½, where ΔV is the unsensed variance since that
    hypothesis's last support. The offset may change across further unsensed motion (Codex).
  - It is independent support only if the current viewpoint (motion-only position) and the stored view both differ
    by at least a cell from the last support's.
  - 2 independent supports commit (the user: k = 2).
  - The leading hypothesis (most supports, then newest) moves the tracked pose before commit.
- **Commit:**
  - the current pose moves to path + δ;
  - repair moves the frames since the last commit by their variance share;
  - the frames tied to the current frame by sensed motion (accumulated variance since them at most σ²_match) become
    trusted, and the interpolated ones stay provisional;
  - trails merge, and the hypotheses clear.
- **Reverse:** a measurement says a provisional stored view f is off by δ = x_now - x̂.
  - It must agree with f's own uncertainty when written: |δ| ≤ τ (unc_f² + σ²_match)^½.
  - It supports f's pending correction within the read's width, from a current viewpoint at least a cell from the
    last support's.
  - 2 supports correct f and make it trusted.
- **τ is fitted on calibration trajectories** (Codex): the 0.99 quantile of |x_true - x|∞ / (V + σ²_match)^½ under
  the training outages without recognition, on TRAIN episodes 120-239.
- **Replaced:** the gain and the 3-frame acceptance. The 3-frame agreement feature still feeds the gate, as trained.

**Gate 3, redefined before any result** (the user agreed; Codex would keep all-return recall as the gate, and the user
decided):
- Confirmed map changes (commits, forward and reverse) land within the read's width at least 0.95 of the time, in each
  direction and overall.
- Recovery within 16 steps is at least 0.35 on drifted returns where a trustworthy anchor exists, overall and in every
  band with at least 30 such returns.
- Reported beside it (Codex):
  - all-return recovery;
  - anchor availability;
  - a supported hypothesis at the true offset;
  - the old metric, toward the truth;
  - spoiled poses;
  - the paired count.

**Order** (Codex):
1. Replay the fourth stage A's checkpoint at its operating point (θ 0.64) with the new mechanism
   (`gates_v5_replay.json`).
2. Replay it at the stricter operating point, θ 0.90, the first saved point of its calibration curve right at least
   0.99 of the time (`gates_v5_replay_strict.json`).
3. Run stage A in full; its gates release stage B as before.

## Amended 11-24, after the fifth stage A: the model gates each choice (before any result)

**Why.** The fifth stage A's commits were safe, but recall halved.
- My independence rule discarded 1,186 correct measurements from new viewpoints because they matched the same stored
  view.
- Lookalike regions passed two supports.
- The commit decision was a counting rule, and the alignment threshold was tuned to a precision target. The user
  asked that the model gate each choice, keeping three viewpoints as the design choice. Codex agreed on one rule for
  both directions.

**The changes:**
- **Independence is current-side only:** the current viewpoint differs by at least a cell from the last support's,
  and the stored view may repeat (ORB-SLAM3).
- **From 3 supports** (the user's design choice), a learned commit gate (`CommitGate`) decides.
  - It gives the probability that committing lands the target within the read's width.
  - Its inputs, the same in both directions:
    - the supports' count, mean and least match probability;
    - the viewpoints' spread;
    - |δ| over the target's motion uncertainty, and that uncertainty;
    - the runner-up hypothesis's supports relative to this one's;
    - whether a reference view was reverse-verified or rooted in an earlier commit;
    - the lighting.
  - It is taught in hindsight by the sense, with the absolute label: does committing land the target? That is what a
    map change must get right. A geometrically right match can inherit a reference's error, which the alignment
    gate's relative label can't see (Codex).
- **Both gates are Platt-calibrated** on calibration episodes (TRAIN 120-239) under their round's conditions, so
  their outputs are probabilities. The two decisions are stated values, not tuned thresholds:
  - a match is admitted as evidence at a calibrated probability of at least 0.5;
  - the map changes at a calibrated commit probability of at least 0.95.
- **The alignment gate's uncertainty inputs are the uncertain target's:** the current pose when it is provisional,
  the matched stored view otherwise (Codex).
- **Stage A runs three rounds:**
  1. no admissions; the alignment gate learns;
  2. the gate admits and every candidate commits; the gate retrains and the commit gate learns;
  3. both gates are active; the commit gate retrains.
- **Still set by hand:**
  - the read's width;
  - τ, the 0.99 quantile on calibration trajectories, which stands in for a calibrated motion model;
  - the shortlist sizes, the 16 excluded frames and the evidence bound;
  - the 4 hypothesis slots;
  - network sizes and training settings.
- **Dropped, on evidence (Codex):** immediate verification against recent views. Of the 122 drifted dark returns with
  a trustworthy anchor, 121 were still inside the outage at the return frame, and only one had three viewpoints tied
  by sensed motion in the preceding 16 steps.
- **Run:** a full stage A. The gates are unchanged from the fifth amendment, and they release stage B as before.

## Amended 11-24, after the sixth stage A: the motion model, tracking, held-out calibration (before any result)

**Why:**
- **The motion model was broken since the first stage A.** It selected "stay" for every movement command (Codex,
  checked here). On held-out episodes it was right on 0.218 of movement commands, the blocked share; commands succeed
  0.782 of the time.
- **Why it broke:** exact discrete displacements drove its components into degenerate spikes. Their spread had no
  floor (log σ down to -7), and gradients weren't clipped. Its training loss swung between 0.65, 0.51, 0.63 and 0.14.
  The outages' drift (about 10 cells) came mostly from this.
- **Codex's check:** the existing verifier, comparing consecutive real views, told staying from moving as commanded
  on 0.993 of movement commands during outages (0.983 in the dark).
- **The calibration was optimistic:** the commit gate was calibrated on episodes the key and verifier had trained on.

**The changes:**
- **The motion model:** each component's spread has a floor (σ ≥ 0.05), gradients are clipped at 1, and training runs 8
  passes. Retrained on TRAIN 0-199, it is right on 0.926 of movement commands on held-out episodes (200-269).
- **Tracking** (`batch.track`): where the sense is withheld, frame t is aligned with frame t - 1 by the verifier.
  - Each alignment's score is added to the motion prior's log density for that displacement, against the verifier's
    "none" at the prior's best.
  - Where the best alignment's probability is at least 0.5, it replaces the predicted step, with variance
    (1 - p) × the predicted variance.
  - Tracking applies in every mode, so the no-recognition arm tracks too, and the paired comparison still isolates
    recognition.
- **The data split:**
  - the key, the verifier and the motion model train on TRAIN 0-199;
  - the gates fit on 0-119;
  - τ and both gates' Platt calibration use TRAIN 200-269, which no training touches, under the training outage
    schedule (the regime P1 will face);
  - 270-299 and the panel stay for the gates;
  - the camera calibration and the position code are still the first stage A's.
- **Run:**
  1. a full stage A and its gates;
  2. then a replay of the gates with tracking off on the same checkpoint (`VO=0`, `gates_v7_no_tracking.json`), which
     isolates tracking;
  3. stage B only if all four gates pass.
- **To watch:** with a working motion model and tracking, outages may drift too little to test recognition. Gate 4
  (at least 200 drifted panel returns) reports that.

## Amended 11-24, after the seventh stage A: commit-gate data, then the motion model (before any result)

**Why.**
- The seventh stage A committed nothing. The commit gate trained on 66 candidates and was calibrated on 27, because
  tracking leaves the training schedule few drifted moments.
- Its Platt parameters capped any calibrated output at 0.942, so the 0.95 decision was unreachable (Codex, checked).
- The motion model's selected motion was fragile: right 0.565 on held-out moves, against 0.926 for the same recipe
  in a standalone check.

**Two configurations, each with its own gates** (Codex: separable):
1. **The commit-gate fix alone** (`stage_a_commit`, `gates_v8a.json`).
   - v7's tracker, verifier, alignment gate and motion model stay frozen.
   - The commit gate is trained on candidates collected with tracking under the training schedule plus return-like
     outages (`return_events`, a declared test stand-in), on TRAIN 0-119.
   - It is calibrated on TRAIN 200-269, in two rounds: every candidate commits, then the gate is active.
   - Platt scaling uses Platt's own target smoothing ((N+ + 1)/(N+ + 2) and 1/(N- + 2)) and needs at least 200
     outcomes (**choice**).
   - An uncalibrated commit gate changes nothing.
2. **Plus the motion fix** (`stage_a_commit_motion`, `gates_v8b.json`).
   - The selected motion becomes the mixture's highest-density point among its component means.
   - The model is chosen from three predeclared restarts trained on TRAIN 0-169, by the likelihood loss on 170-199,
     which none of them trained on. τ is recalibrated after it.
   - Reported per restart, on the validation episodes:
     - the likelihood loss;
     - movement commands right;
     - the mass within half a cell of the realised displacement;
     - the mass outside both feasible Classic outcomes;
     - the error of 16-step sampled displacements.

Stage B runs on the second configuration, only if all four of its gates pass. The gates are unchanged.

## Amended 11-24 (night), the location code as the only state, and associative retrieval (before any result)

**Why.** The build deviated from decision 6 (the user, 11-24; Codex agreed):
- location was a 2D displacement sum with a learned embedding on top;
- the code's frequencies were fitted to a Gaussian of true Euclidean distance;
- the world's read took the 100 entries nearest in 2D, then half-cell bins, with the code's frequencies frozen;
- tolerances were Classic constants;
- the world's prediction never taught location.

The user agreed three changes. AGENT.md decision 6 points 2 and 5 now say them.

**1. The code is the only location state** (`location.Code`, `batch.BatchMemory`).
- Each frame stores its code: PH = 32 unwrapped phases. The transition turns the sensed or predicted motion into a code
  step, W m. The camera is a learned code offset per screen cell, psi.
- Integration, corrections, hypotheses, repair and the reverse path all act on codes.
- Where a code change is weighed against the motion sense's uncertainty, it is read back through the transition (the
  motion that would produce it).
- Tolerances are relative to the camera code's spacing: WIDTH is half the median nearest-cell relation, and one cell
  for viewpoint independence. They are derived, not typed in.
- In Classic this holds the same information as integrated motion (Codex's check on 49,338 transitions). Behaviour
  changes come from the read.
- **The code is trained by the decision it serves.** InfoNCE (τ 0.1) over sightings: a query cell against another
  sighting of the same world place (by the sense and the calibrated cells, in hindsight), and 63 other places, half
  from frames within 8 steps. TRAIN 0-199, 2,000 steps. W starts from the first stage A's frequencies, psi from them
  applied to the calibrated offsets.
- Checkpoints from before this amendment load with psi = W · offsets, the same geometry.
- The camera calibration is still the first stage A's. psi stays as stage A learned it; the running calibration
  still updates which cells show the world.

**2. Retrieval is associative** (`batch.BatchMemory.read`), with no coordinate cutoff and no bins. Three cues bring
the current trail's views into reach:
- **The code, per drawn cell (TEM-t's query).** The 512 views most similar to the drawn view's code, kept one per
  place (newest first on ties), give a pool of 48 places. Each drawn cell takes its 12 most similar sightings in the
  pool, one per view.
- **What is seen:** the 8 views whose key is nearest the latest real frame's, available before the target (Codex).
- **Recency:** the 4 latest views.

For those last two, the candidate is the view's best-matching cell. Each candidate carries its code difference and
similarity. 24 candidates per drawn cell, as the 25 slots allowed before.
- Built, a first pass missed: per-frame nomination by the drawn view's centre reached the right memory on only 0.880 of
  revisits with the sense present; edge cells, where revisits enter, were missed.
- The per-cell code cue reaches 0.964 (code cue alone 0.956), on 6 held-out TRAIN and 6 panel episodes with the
  previous checkpoint's parts.
- Dreamed frames carry the key of what was dreamed.

**3. The world teaches the read's relative code** (`world.install`).
- The code difference passes through a learned linear map (identity at first, full precision), then cosine and sine.
  The world's prediction trains it with the read.
- The estimator's code stays as stage A learned it in stage B. A hard shortlist passes it no gradient, and every
  stored code was integrated with it (Codex, checked). Teaching it from the world needs soft retrieval or
  re-integration, and comes after the read is shown to use what it retrieves.

**The commit gate's data, fixed** (`stage_a`). The eighth stage A's commit gate saw no reverse example.
- Round 1: no admissions; the alignment gate learns and is calibrated.
- Round 2: the alignment gate admits, retrains and recalibrates. The commit gate's candidates are collected under the
  training-only policy that every candidate commits, so both directions stay active (Codex). They come from three
  independent outage draws with return-like outages added (a test stand-in), on fit episodes (TRAIN 0-119) and
  calibration episodes (200-269).
- There is no third round. The Platt minimum of 200 outcomes stands.
- The motion model comes from three restarts (TRAIN 0-169, chosen on 170-199), as in the eighth stage A.

**Gates: unchanged bars.**
- Gate 2's coverage is now measured on the read itself: on revisit cells, any of the read's candidates shows the right
  world place.
- Also reported, Codex's test on the panel's drifted frames (the predicted code more than WIDTH from the truth): the
  right memory reachable by all cues, the code alone, the key alone and recency alone, at the same 24-view budget.
- Stage B and the readings follow only if all four gates pass.

**Cost, measured before the run:** 14.2 ms per batched step of 16 lanes (the read 3.5 ms), 0.89 ms per frame-stream,
against P1's budget of 0.28. Optimising the step (host syncs, CUDA-graph capture) comes before P1 and doesn't change
results.

## Amended 11-25, after the ninth stage A and before its gates

The ninth stage A finished (23.6 min). The chain was paused before its gates ran, for two code fixes from Codex's
review (both verified) and one shortfall in stage A itself. No design changes.

**1. The read offered fewer candidates than its budget** (`batch.BatchMemory.read`, a bug).
- The code cue marked every view in its 48-place pool as taken, not only the views each drawn cell picked. So the
  key and recency cues could not offer a pooled view that a cell never chose.
- Codex's controlled case, reproduced on the CPU: 24 views at distinct places. The combined read filled 13 slots per
  drawn cell, against 24 for each single cue.
- Fixed: each drawn cell skips only the views it already holds. The same case now fills 24.
- Check on the CPU, eighth stage A parts, 4 panel episodes, 5 frames each:
  - single-cue reads are bit-identical to before (15 of 15);
  - no view appears twice for a drawn cell;
  - combined slot counts are unchanged on these real states, whose pools held no more than 12 places.
- The occupied slots are now reported beside the coverage.

**2. A missing commit gate meant "commit everything", and gate 3 passed a direction with no commits** (a bug).
- Commit-all is stage A's collection policy. It is now explicit (`commit_policy`), set only while stage A collects,
  and never saved. Without a trained and calibrated commit gate, nothing commits.
- Gate 3 now requires a trained, calibrated commit gate, and commits measured in both directions, each landing at
  least 0.95. A direction with no commits had passed.

**3. Stage A's commit gate came out uncalibrated** (a configuration shortfall).
- Its calibration set had 161 candidates, under the minimum of 200. All 161 landed: 102 forward, 59 reverse.
- Three outage draws over the 70 calibration episodes were too few to reach the minimum, which stands.
- Only that set is collected again (`location.stage_a_calibrate`):
  - six independent draws instead of three, on the same episodes (TRAIN 200-269);
  - the same return-like outages and the same collection policy;
  - a new seed.
- The commit gate as stage A trained it, and every other part, are unchanged. This is the eighth stage A's
  selective refit.

**Speed, no change to results.** Return events are cached per episode. They depend only on positions, so the
draws had rebuilt them identically (Codex).

The gates then run on the recalibrated checkpoint. Stage B and the readings follow only if all four pass.

## Amended 11-25 (later): the motion model as learned prototypes, and its Classic parity check (before any result)

AGENT.md decision 6, point 1 (agreed 11-25).

**The model** (`location.Motion`, `fit_prototypes`, `box_logprob`).
- **Prototypes:** k-means on the sensed displacements of TRAIN 0-169. The fewest prototypes (up to 64) holding 99%
  of displacements within the verified match's spread, √VAR_MATCH, of their nearest prototype. Nothing about the
  motion's values is given.
- **Classifier and offsets:** an MLP over the view, the lighting and the command, of the same size as the mixture's.
  - Which prototype happened: cross-entropy.
  - Its offset: squared error on that prototype only (BeT).
  - Its spread: the Gaussian likelihood of the remaining residual. Its floor is numerical only.
- **Scoring, everywhere, by the probability of landing within the location's tolerance (WIDTH):**
  - stage A chooses among its three restarts (TRAIN 170-199) by this, not by continuous likelihood;
  - the most likely move uses it;
  - the tracker's prior over alignment hypotheses uses it. The hypotheses are about a cell apart, so their boxes
    don't overlap.
- Stage A trains the code before the motion model, since the tolerance comes from the code.
- The 11-24 mixture stays loadable (`MDNMotion`), so the frozen stage B checkpoint's dreams can be replayed.

**The parity check** (`motion_parity.py`). Classic is the special case where the general model must match the tested
categorical head (Codex, `20261125_dream_motion`). That head is retrained by Codex's own recipe as the reference:
seed 918, 8 epochs, the exact observed outcomes masked per command.
1. **Real inputs, the 120 DEV panel episodes, Codex's measures:**
   - one-step right on movement commands and on blocked ones (sampled, and the most likely move);
   - position within tolerance after 16 sampled steps (overlapping windows).
   - Reported for the prototypes, the categorical reference and the 11-24 mixture.
2. **The matched dream replay on the frozen stage B checkpoint (`denoiser_2000.pt`),** Codex's harness and protocol:
   - 24 DEV episodes, 2 starts each, 4 draws, 16 steps;
   - shared starts, commands, fixations, rendering noise and motion draws;
   - arms: the 11-24 mixture, the categorical reference, the prototypes, and the recorded motion.

**Bars, fixed now:**
- The prototypes fitted in Classic are its five distinct moves. A check, reported.
- **Real-input parity:** the prototypes' sampled movement-right and blocked-right each within 1.0 point of the
  categorical's, and the 16-step position within 2.0 points.
- **Dream parity:** the paired 95% episode-bootstrap interval of prototypes minus categorical includes zero or lies
  above it, for the step-16 position and for short-gap terrain agreement.
- If parity fails, the cause is diagnosed before any change: offsets or spreads not near zero, or the classifier
  weaker without a per-command mask.

**First run, failed (11-25), and its diagnosis** (`motion_parity_real.log`).
- Movement right 47.6% sampled, against the categorical's 97.8%. The true prototype's offsets were near zero (median
  0.045), so the classifier failed: it gave the true prototype a mean probability of 0.47 on movement commands,
  against 0.98.
- Four trainings on the same data localised it:

  | Variant | Probability of the true move | Most likely move right |
  |---|---|---|
  | Classifier only | 0.966 | 97.5% |
  | Plus offsets | 0.982 | 98.9% |
  | Plus the spread in the shared network (what ran) | 0.472 | 75.2% |
  | The spread on its own head | 0.982 | 98.9% |

- The cause: the spread's pull toward its floor dominated the shared network's gradient and its clipping.
- Fixed in the implementation, not the design. The spread is fitted by its own head on features it can't change,
  outside the clipped gradient. The bars are unchanged, and the check reruns.

**Second run, failed on the integrated position (11-25).**
- One step passed: movement right 97.3% sampled against 97.8%, blocked right 97.0% against 94.4%.
- The position at step 16 failed: 37.0% against 86.8%. The most likely move did worse (33.6%), so it is bias, not
  noise.
- The cause is Codex's warning: offsets are never exactly zero (about 0.045 cells), and over 16 steps the bias passes
  the tolerance.
- Selection by the one-step score also chose the restart with the worst 16-step position: 0.33 against 0.55 and 0.69.
- **Fixes:**
  - Each prototype's offset and spread are expressed in units of its own observed residual scale (the root mean
    square of its members' deviations). A prototype the sense never deviated from has neither; Classic's moves are
    such prototypes, and a robot's slipping ones are not. A parametrisation, not a rule.
  - Restarts are chosen by the sampled 16-step position (4 draws per window), the horizon dreams use, with the
    one-step score as tie-break.
  - The bars are unchanged, and the check reruns.

**What it rules out:** a pass rules out that generality costs anything in Classic. It does not test continuous
motion, which needs its own data. The blocked-move diagnosis follows separately, on the model chosen here.

## Amended 11-25 (later): the blocked-move diagnosis (before any result)

**The question.** In dreams, the motion model gets blocked moves right 74% of the time, against 97.5% from real
views (the prototypes, matched replay). Is the evidence missing from the dreamed view, or is it drawn and misread?
Codex's correction stands: of 4,910 blocked commands, 2,549 came during sleep, 1,850 met terrain and 511 a creature.

**The measure** (`diagnosis_blocked.py`, on motion_parity's matched replay, so the same starts, commands and noise).
- At every recorded movement command the simulator blocked, from the second dream step on:
  - its cause from the simulator's labels: asleep; a creature in the target cell; otherwise terrain;
  - whether the dreamed view before the move shows the evidence the real view shows, by the same S2 reader on both:
    the sleep flag for sleep, the target cell's kind for terrain and creatures. No list of blocking kinds is given;
  - the motion model's probability of the blocked outcome (landing within tolerance of no motion) from the dreamed
    view, and from the real view.
- Arms: the recorded motion (the dream's position is right) and the model's own samples.

**What each outcome rules out.**
- If the dreamed view shows the evidence and the model still misses: the model misreads generated views. The fix
  is in the model's input, as its robustness to generated tokens.
- If it misses mostly where the evidence isn't drawn: the world's drawing is the cause. The fix is to supply the
  evidence from elsewhere: remembered terrain through the memory read, sleep through the belief. A creature's
  current position has no such source.
- Split by cause, since the routes differ. No bars: a diagnosis, reported, then discussed before any fix.

## Limits, declared

- One seed.
- A denoiser fine-tune, not a world trained with the memory from scratch.
- Encoders and Mamba frozen.
- Uniform glimpses, not the eye.
- No agent read.
- The camera model is learned from the declared motion sensor, or declared (the user's call). Classic's top-down
  render makes each cell a fixed offset. A real camera gives a ray, not a ground point (Codex), so a robot would
  learn a ray and depth instead.
- The motion sensor is exact in Classic, so outages are what make the corrective machinery necessary.
- Return-like training queries (a hidden recent stretch) are a test-time stand-in. P1 must teach recognition from the
  estimator's own candidate sets on its own stream, with no handpicked returns (the user, 11-24).

## As built (11-24, before any result; `location.py`, `world.py`)

- **The read's shortlist** first takes the 100 entries of the current trail nearest the query by displacement. It then
  ranks them by code similarity and keeps at most 5 per place, newest first, 25 in all.
  - The nearest-100 step is a nearest-neighbour shortcut, as a vector index would use.
  - It agrees with ranking every entry whenever code similarity falls with distance, which the kernel training
    imposes.
- **Absent candidate slots are masked** in the attention. Cells the calibration gives no world projection get no
  candidates, only the null slot.
- **Stage B runs stage A's estimator unchanged,** one per stream, so the trained gate sees the features it was trained
  on. Training outages are seeded by episode.
- **Reading 3's true-alignment reference is the clean-sense code.** Classic's sensor is exact, so the two coincide.
- **The current-only arm** is the full run's codes with the logged repairs undone on earlier frames. So it shares the
  accepted matches and the corrected current code by construction.
- **Dreams start from snapshots of the memory as of the start frame.** No later repair leaks into a dream.

## Build and cost

- One module beside `memory.py`, reusing its read installation, panel, one-step and dream code: the motion model,
  codes, entries, recognition, gate, smoother, and stage A and B training.
- Smoke on 8 episodes before any run.
- GPU, one job at a time: stage A about 1-2 h; stage B about 3 h; readings about 2 h.
