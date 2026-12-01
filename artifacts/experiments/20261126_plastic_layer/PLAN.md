# A Mamba-gated plastic layer learned from natural play: plan (2026-11-26)

**The design under test** is AGENT.md decision 7, "Agreed 11-26 for a premise test", fast weights in the world with
Mamba gating the plasticity.
- The question: does a plastic layer, learned from natural play alone, carry a changed rule to its next occurrence?
- The changed rules are water giving +2 and food one more than the game gives. Neither is ever trained on.

## Step 1: the layer (`plastic.py`), with each choice's source

| Part | Form | Source |
|---|---|---|
| Fast state | Per stream, 4 heads of a 32 x 32 matrix S | TTT-Linear: the hidden state is a linear model's weights (Sun et al. 2024 §2.1, §2.7) |
| Read | q = normalise(theta_Q h) per head at each drawn periphery cell; h <- h + W_o S^T q, just before the output head | L2-normalised queries: Titans §4.4, Gated DeltaNet §3.4 |
| Write | After each real frame: S <- alpha S - sum_cells eta q e^T, with e = d(world's loss on the frame)/d(read), through the head only | Surprise as a gradient (Titans §3.1, Eq. 8); one SGD step on a regression loss (Gated DeltaNet §3.1); head-only adaptation matches MAML (ANIL, Raghu et al. 2020 §4) |
| Step size | eta = sigmoid(w [LN(h); LN(belief)] + c) per cell and head, on the error divided by its running RMS. The frame's cells are summed, each at its own rate | The rate's form: TTT §2.7, eta(x) = eta_base sigma(theta_lr x). The sum over a chunk's tokens, each at its own rate and at the chunk's starting state: Titans §3.2, Eq. 16. (Corrected 11-27: TTT's code averages its mini-batch and divides the rate by the head width, `ttt_base_lr * sigmoid / head_dim` with `token_idx = 1/k`. So "base rate 1" matches TTT only per token.) |
| Forgetting | alpha = sigmoid(w' LN(belief) + c') per frame and head | Titans §3.1, Eq. 13 (1 - alpha_t); Gated DeltaNet Eq. 10 |
| Who gates | The belief, the denoiser's memory tokens from Mamba, pooled, gives "when"; the cell's hidden state gives "where" | Backpropamine §3.2.1: the network itself outputs the modulator, to "determine how plastic connections should be at any given time" |
| Starting state | S_0 learned; reset at each episode's start | TTT §2.7, "Learnable W0"; Backpropamine §3.1, the trace reset per episode |
| Outer loop | The world's G1 with the writes running; gradients through the writes ("gradients of gradients", TTT §2.2) | TTT §2.2, §2.3 |

**Engineering choices with no source:**
- W_o starts at a tenth of its default initialisation. If S_0 and W_o were both zero, the write's error, which passes
  through W_o, would stay zero.
- alpha's bias starts at 4.6 (about 0.99), eta's at 0 (0.5).
- The running RMS of the write's error is seeded by its first measurement, with an EMA at 0.99.

## Step 2: training (`train.py`)

- P1.5 checkpoint 10, entirely frozen. Only the layer and its gates learn.
- **The training itself is stage B's:**
  - stage B's training streams, seeds and carried states, 2,000 updates of 4 micro-batches of 4 streams;
  - for the new weights, AdamW at 1e-4, warmed over 100 updates, decay 0.01, clip 1.0.
- **Loss:** the full G1, flow and bootstrap rows. The bootstrap targets read the fast state's kept trajectory, with no
  write.
- **The write's error** on every row is the flow error against the observed frame, the only target life gives. This is a
  test-specific choice.
- **State:** the fast state is carried across chunks per stream and reset at episode starts. Gradients through the
  writes are truncated at chunk starts.
- Saves at 1000 and 2000.

## Step 3: the readings (`evaluate.py`) and their bars, fixed before results

**The episodes** are `20261126_surprise_evidence/event_gradients.py`'s: 20 per event.
- Each runs under rule B (the changed rule) and rule A (the game).
- **The write pass:** the layer writes on each real frame, with the world's own loss in EV.frame_losses' life form (one
  noise draw per frame).
- **The draws:** 8 at every event, with the fast state written before it, paired with the same 8 draws without the
  layer.

**1. Carrying the changed rule** (the premise).
- Under rule B, at events with 2 or more earlier confirmations in the episode, the share of draws giving the changed
  increment with the layer is at least 0.50. Without it: water 0.013, food 0.004.
- Under rule A, the share drawing the changed increment with the layer is at most 0.05.
- Reported for each event at 0, 1 and 2+ earlier confirmations.

**2. Natural play, no harm.**
- On rule-A episodes, the world's error with the layer is no higher than without, over every frame. Map cells and HUD
  cells are reported separately.
- The true increment drawn under rule A, with against without, is reported. P1.5 misses the +1 on 22% of drinks, and
  misses recur.

**3. The gates** (reported):
- eta at the event's cell at events, against other cells at events and the same cell elsewhere;
- alpha at events against elsewhere.

**My prediction, written before the result.**
- **Food is the informative case.** P1.5's own gradients share a "food amount" direction: eat events agree at 0.20, and
  one step carries the change at safe sizes.
- **Water likely fails.** Each drink lands on a different digit, and the frozen world's features have little shared
  "water amount" structure (0.03).
- **The request risk:** on natural streams the layer is rewarded only where the world's errors recur, so it may learn a
  weak read (Yin et al. 2020's memorisation).

## Limits

- One run, one seed.
- The base is frozen.
- The training writes use the chunk form, with contexts noised by diffusion forcing. The readings' writes use the life
  form, with contexts at the sampler's context signal.
- 20 episodes per event, off-policy under rule B (the stored actions replayed).
- The only events are HUD counters.

## Cost

About 1.5 h of training and about 30 min of readings, after the score split, one GPU job at a time (`run.sh`).
