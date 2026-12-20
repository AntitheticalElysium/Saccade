# Create a memory demand in Classic, prove its learning signal, then test the episodic read

20 Dec 2026, base 6dd80b85. The user: create the demand, "first prove that there is a significant learning signal coming from it: don't assume or guess, check it yourself. Once we're sure, launch that test." Full Craftax stays out (decided earlier). The lever is our own design's reserved law variation ([EYE_AND_MEMORY.md](../../../saccade/design/EYE_AND_MEMORY.md), Experience: "Reserve all 21 laws for stress testing"). No canonical edits. Diagnostics may use the true laws to grade. Nothing trained on a diagnostic enters a predictive model.

Why this lever: in AP1's corpus the clocks tick 7-11 times in every life and zombies hit 4 times per life, against 1.6 cow meals and almost no plant meals ([recurrence](../20261217_persistent_world_laws/RESULTS.md)). Codex's [design review](../20261217_memory_design_review/RESULTS.md) chose the three yields after comparing *yield* opportunities only ("the strict count omits ... all the other laws"). The information the other laws carry has never been measured.

## Stage 0: did the pilot's world learn the yields at all?

Score Codex's trainable pilot (`20261220_joint_init/run/fit_absent.pt`: denoiser, Mamba without its read, heads, spatial reader) on the 96 fresh worlds' drink, cow and plant conflicts with [evidence.py](../20261219_memory_demand/evidence.py)'s cases, harness and decoders, AP1's context code. Reference: AP1 world 1 on the same cases (`canonical.json`).

- Claim: the pilot's world did not learn to use yield evidence (every weight moved by at most 0.0017 over its 144 updates).
- Competing explanation: small coordinated changes produced conditional predictions.
- Reading: correct-yield rate by evidence class. If conflicts within the world's own context stay near AP1's 2.9%, the pilot could not have shown memory use at any range, because the consumer never learned the consequence.

## Stage A: how much does each law demand memory? (model-free)

Persistent worlds with corrected respawn and the corpus's players (support-v2 expert, ε mix 0.1 / 0.25 / 0.5 / 1.0 at 13 / 5 / 3 / 3 per 24). Two conditions, 48 worlds x 5,000 steps each: **all 21 laws** drawn per world from the [tested grids](../20261217_persistent_world_laws/ranges.py), and the **three yields** of the current design. For each step and each varied law k, the counterfactual next state with only law k set to standard, using the same state, action and random key.

- **Day length** is a rate, so its counterfactual advances the current phase at the standard rate.
- **Spawn chances** are stochastic. A paired draw differs with probability |Δp|, so their expected-prediction stake is |Δp| times the paired stake.

Both next frames are rendered and encoded by AP1's frozen periphery and lighting encoders. Per law and step, the **stake** is the squared token difference, as a per-element mean over 81 x 16 periphery and 8 lighting channels: the loss a predictor using the standard law takes on, which knowing the law removes.

Each visible stake is classed by the latest earlier visible stake of the same law in that world:

- **window:** within 4 frames, AP1's temporal window;
- **life:** earlier in this life (record, Mamba state or a read can serve it);
- **earlier life:** only in an earlier life (only the store can serve it, since belief and record reset at death);
- **none.**

"Memory stake" = life + earlier life. This is an operational proxy for identifiability, not an ideal observer.

**Selection, fixed now.** The varied set is the smallest set of laws covering at least 90% of the all-21 condition's memory stake. The other laws stay standard.

**Demand criterion, fixed now,** evaluated on the selected set's own corpus (Stage B's, varied worlds) against the three-yield condition, same method:

1. its memory stake per position is at least 10x the three-yield condition's, and so is its earlier-life stake;
2. earlier-life events occur in most later lives.

As context, I report the stake as a share of the pilot's held-out periphery flow error (0.00677 per element; Codex). Returns to changed terrain, which the spatial reader learned to serve, are about 0.34% of that error, and all returns about 4.7% (from Codex's integrated.json counts).

## Stage B: is the signal learnable? (model-based)

A new corpus with the selected laws, Phase 2's collector and encoder unchanged except for the law draw and the keys: half the worlds varied, half standard, map hashes unique against every earlier batch. AP1 world 1 is fine-tuned jointly, continuing its optimizer:

- **Trainable:** belief, denoiser, outcome, TSP, pixels.
- **Frozen:** perception, the published eye's tape, the world reader (no own-task step, so no hidden objective).
- **Settings:** place injection into physical tokens only; AP1's context code; Phase 3's budget and data order.

Two arms:

- **control:** nothing added;
- **oracle:** the world's true law vector, normalised, through a zero-initialised projection added to every percept token. This is a supplied answer, used as a diagnostic only.

Readings on held-out worlds, with paired noise and 10,000 whole-world resamples:

- G1 periphery and lighting error at the cells and frames with a visible law stake, by law and evidence class;
- every G1 component on standard worlds and on frames without a stake.

**Learning-signal criterion, fixed now.** The oracle lowers the error at law-stake cells by at least 25% against the control, with the 95% interval above zero, and costs at most 1% on each G1 component on standard worlds. If it fails, the belief pathway cannot use the information in this budget, the read cannot be judged here, and I stop and report.

## Stage C: the test

Written before Stage B's readings; launched only if Stage B passes.

**Arm `read`:** Stage B's recipe unchanged (corpus, data order, 1,800 updates, trainable set, AP1's optimizer state, physical-only place injection, frozen world reader), plus Phase 3's read in Mamba: between mixers 3 and 4 of 6, its store holding the world's transitions with keys rebuilt from current weights, readable from t − 5 within the life and in full from earlier lives (EYE_AND_MEMORY.md). New parameters take the oracle's group: new LR, warmup and cosine floor. The read differs from Phase 3's in five ways, each from a source:

1. **No output bias; output map at zero.** It cannot inject a constant. In 20261220_joint_init the eye's FiLM path learned a common offset.
2. **Half of each head's value channels start as the difference of the two observations** (W_after = −W_before; Codex's PAYLOAD, 20261220_joint_init). A clock tick is a one-cell change, and a difference makes it legible. In 20261220_retrieval_learnability, legible evidence learned where raw transitions did not.
3. **Unit-norm queries and keys** (Henry et al. 2020), plus a learned function of each entry's age added to the logits (relative-position terms, Shaw et al. 2018; Codex's timing basis). The age map starts at zero.
4. **The entry's age in its answer** (an episode's "when"). Its map starts at zero. A clock period is an interval.
5. **The belief at encoding in its answer.** EYE_AND_MEMORY.md stores it with each encounter. Retrieval reinstates the state at encoding (Howard & Kahana 2002), and MERLIN stores its posterior. Its columns start at zero.

**Readings,** on Stage B's held-out worlds, with the same paired noise and bootstrap:

1. **Costs nothing where unneeded:** read/control on each G1 component on standard worlds, against Stage B's ≤1% guard.
2. **Used where the need exists:**
   - read/control error at law-stake cells, overall and by evidence class;
   - the share of the oracle's gain the read recovers, by class.
3. **Source dependence:** the trained read evaluated with its store denied, and separately with earlier lives denied. Both run on every test world, so the noise pairs with the read's own evaluation (the seed follows the stream group); they are scored on the varied worlds' law-stake cells. Denied, the read's output is exactly zero, so the network is otherwise identical. This separates "the read retrieves the evidence" from "the network co-adapted around a read".
   - Retrieval: denied/on > 1 at law-stake cells.
   - Cross-life retrieval: earlier-lives-denied/on > 1 at earlier-life cells, and ≈ 1 at within-life cells.
4. **The read's statistics in the training log:** residual size relative to the stream, weight on the empty slot, weight on earlier lives.

**What each outcome rules out:**

- **A gain that disappears when the store is denied, with the earlier-life part gone without earlier lives:** rules out "the read cannot be learned in AP1's recipe".
- **No gain while the oracle passed:** rules out absent demand as the cause of Phase 3's and the pilot's nulls, and puts the failure in the read's learning.
- **A gain that survives the denied store:** co-adaptation, not retrieval.

I report readings. Architecture decisions are made together.
