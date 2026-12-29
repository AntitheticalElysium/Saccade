# Saccade · The world model

What `saccade/` builds and trains today, part by part, with the reason for each choice. Numbers and their sources are in
[m0.yaml](../m0.yaml). The agent around the world, its eye and its life are in [AGENT.md](AGENT.md); memory is in
[EYE_AND_MEMORY.md](EYE_AND_MEMORY.md); literature is in [READING.md](READING.md). Earlier designs are in the git history.

## One frame

Frame `t` arrives with the reward and termination of the step that led to it. The action taken at `t` follows it.

```text
frame t ── periphery + lighting ──► the eye picks a window ──► glimpse
              │                                                  │
              └──────────────► percept, reward, termination ◄────┘
                                       │
                     Mamba: corrected belief at t ── action at t ──► predicted belief of t + 1
                                                                        │
           spatial record, recent frames, experience store ──► denoiser ──► frame t + 1:
                                                               periphery and lighting first, then the glimpse
```

An episode's first frame has no previous action, no reward and a zero belief, and none of these is a target there.

## Perception

- **Periphery.** One token per 7 x 7 pixel cell, 81 in all, the status rows treated like any other. Each cell is averaged
  down to 3 x 3 pixels and encoded alone by a shared MLP.
  - 3 x 3 is the coarsest acuity that keeps entities and terrain readable by day within 0.01 of full resolution
    (`eda_periphery_acuity.py`). The rule first had a second clause on night recall, which even full resolution failed on
    arrows; it was dropped after measuring and before training.
  - What the glimpse adds in Craftax is therefore mostly night evidence. A supervised reader still finds the status digits
    in the periphery.
- **Lighting.** One small vector from six statistics of the frame. It scales the periphery's features, and both pixel heads
  read it. It is the only path between cells, so it stays small. Craftax's light is global; a field with shadows would need a
  spatial version.
- **Glimpse.** The 3 x 3 cells at the fixation, at full resolution, one token per cell.
- **Token scale.** Every token is layer-normalised over its own channels, then squashed to ±3 (JEDI). It uses no batch
  statistics, so a percept never depends on another frame.

Cells are encoded alone because memory, the record and the denoiser are simpler when a token means one place. What crosses
cells is left to Mamba, the denoiser and the glimpse. A contextual encoder is a possible comparison, not a rejected idea.

## Belief

Six Mamba-3 layers read `percept, action, percept, action, …`. The output after a percept is the corrected belief; the output
after an action is the predicted belief of the next frame, which conditions the denoiser through four memory tokens.

- The glimpse enters at its own cells, joined with the coarse tokens and the lighting there.
- The spatial record enters beside the percept.
- Before its fourth, fifth and sixth layers, Mamba asks the experience store: three rounds, a later one hearing what came back before it (EYE_AND_MEMORY.md).
  In training it computes 64 frames at once, which may ask the moments before them.

**The spatial record.** Each cell keeps a fixed S4D-Lin summary of its own token's history. It has no parameters. The
denoiser reads it through the previous frame and Mamba through the current one. It carries hidden clocks that Mamba does not:
exchanging the record between matched histories moves the energy drop with it (`20261116_p15`).

## Denoiser

A space-time transformer that turns noise into the next frame's tokens: eight layers, every fourth one temporal, over the
frame and the four before it. Through its two temporal layers it reaches eight frames back.

- **What is known before the look comes first.** Periphery and lighting never read their own frame's glimpse; they may read
  earlier ones. The glimpse is then drawn given them. So no look can change what the world did.
- **Conditioning:** the noise level, the step size and the previous action.
- **Place.** In the temporal layers the 16 slowest frame bands carry the learned location code instead of time
  (AGENT.md decision 3).
- **Memory.** At four depths, each world cell asks the store for its own spot; the answer serves two consecutive layers, behind gates that start at zero.

**Training: shortcut forcing** (Dreamer 4). Each frame of a chunk has its own noise level, and periphery and glimpse have
theirs. Three quarters of the streams learn to predict the clean frame. The rest learn, from update 5,000, that one large
step equals two smaller ones.

**Sampling.** Four steps from pure noise for the periphery and lighting, then four for the glimpse. The finished frame enters
the context once, slightly corrupted, and that pass writes the store. Sampling itself never changes Mamba, the cache or the
store.

## Losses

| Group | Term | Form |
|---|---|---|
| G1 next frame | shortcut forcing | squared error on the clean tokens, averaged over the frame's 1,880 numbers, weighted 0.9 τ + 0.1 |
| G2 grounding | trans-saccadic prediction | the glimpse's pixels from the belief before the frame, the periphery and lighting |
| | glimpse reconstruction | the glimpse's pixels from its own tokens and lighting |
| G3 consequences | reward | categorical over 256 bins of symlog reward |
| | continuation | binary, given the reward |
| G4 forecasts | reward, 1 to 8 frames ahead | the reward head without the frame; distance 1 plus the mean of the other seven |
| | continuation | the same, one frame ahead |
| outside | pixel scale | likelihood at the detached mean; it trains only the scale network |
| outside | movement head | the command and the scored pass's detached tokens to the sensed displacement |

- **Every term is an average,** so its weight doesn't depend on how many elements it has. Events keep their natural
  frequency: rebalancing them installed shortcuts twice (08-29, E14).
- **Groups are balanced by HarmonyDream's rule,** `L / σ + log(1 + σ)`, with σ set to the running mean's stationary point.
  This balances losses. It doesn't balance gradients, and it doesn't protect a rare event inside a group.
- **Pixel means use squared error.** Under a joint likelihood the learned scale starved the status digits (10-30).
- **Reward is a categorical that can be sampled.** A drawn bin gives the mean training reward of that bin, so 0 stays 0 and
  1 stays 1.

## What keeps the tokens from collapsing

No distribution regulariser. Three things do the job, and S1 measures whether entities survive:
1. **Routing.** Every frame the denoiser reads or predicts is detached. G1 reaches the encoder only through the belief. A
   diffusion loss that reaches the encoder through its own target collapses it (REPA-E: spatial variance 17.06 → 0.02).
   The encoder learns at 0.3 of the denoiser's rate.
2. **A fixed target for every token type:** pixels for the periphery (trans-saccadic prediction) and the glimpse
   (reconstruction), both for the lighting.
3. **A bounded scale** for every token.

The reward, continuation and forecast heads read a second Mamba pass over detached percepts. Their gradients train Mamba and
not the encoder.

SIGReg was left out because its precedents regularise one global vector per frame, while these tokens are used directly; on
our own patches it had fought camera motion. It doesn't stop selective erasure, which was our actual failure. Revisit it if
per-patch content becomes rich (natural images, 3D), or if S1 shows collapse.

## Training

- **Two corpora, half the streams each** (the user, 12-22). The old single lives under standard rules: new ground, and clumsy and
  random players. Persistent worlds of 2,520 steps and several lives, each with its own rules, played carefully: returns, and
  memory across lives. Persistent worlds alone would show half the new ground (`20261221_memory_readings/corpus_mix.txt`). The
  mix meets diamonds and iron tools about as often as world 1 did, from three times as many examples
  (`20261222_persistent_corpus`).
- **Streams.** Sixteen episodes play in parallel, in order, in chunks of 64 frames for the first half of training and 256 for
  the second. Mamba's state, the record and the store are carried between chunks, without gradient. Each chunk also shows the
  denoiser the previous eight frames, without loss.
- **Budget.** 25.6 M frames, 15,625 updates. Learning rates follow the frames seen: a linear warm-up, then a cosine to a tenth.
- **Held out.** 5% of the single-life training episodes, chosen by a hash of their name, for the monitor and the eye's releases; and
  72 persistent worlds for the monitor, read apart. Its `g1` is the mean of the two; only the first compares with world 1.
- **Monitor.** At each of the ten checkpoints: G1's error on 2,000 fixed windows, with fixed noise and fixed looks, at every
  noise level.
- **Which checkpoint is used.** The last one, unless the monitor rose at three consecutive checkpoints; then the lowest,
  the earliest on a tie. The rule was fixed before training and never reads a semantic score.
- **Resuming** needs the same configuration, seed, source, frozen inputs, corpus and PyTorch version. It then repeats the same data,
  noise and looks, equal up to the GPU's rounding.
- **Two world seeds** are read separately, never averaged.

```sh
systemd-run --user --unit=saccade-p1-world1 --working-directory="$PWD" -p MemoryMax=16G \
  --setenv=MAMBA_DETERMINISTIC=1 --setenv=PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  "$PWD/.venv/bin/python" -m saccade.train p1 1
```

## Known limits

- **Rare outcomes are under-drawn:** damage and death most. More sampler steps help and don't cure it.
- **Creatures fade** when the world runs on its own frames. It never trains on them (AGENT.md decision 2).
- **Hidden state of other creatures** is carried only implicitly.
- **Rare events inside the frame's average** get little weight; the uniform per-cell loss under-trains an action's few
  changed cells (`20261206_steering_culprit`).

## Kept for later

- **Noise on the denoiser's record.** The record is the one input from the past that training always sees clean and a dream builds from
  generated frames. In Craftax it carried 94% of the creatures lost in dreams (`20261119_s2`), so noise was meant to steady dreams (the
  user, 12-06, at 1/16). Left out when AP1 was built on 12-10, without a recorded decision. No tried form has helped:
  - **the world's own estimates, Craftax, 4,000 updates:** it leaned on the record less and lost creatures faster
    (`20261120_switching_dissection`);
  - **the world's own errors, or 1/8 noise, Pac-Man, 128-320 updates:** no better than clean training
    (`20261205_dynamic_record`, `20261205_pacman_rollout_cause`);
  - **full training noise, Pac-Man, from scratch:** steering fell from 32 to 10 of 96, and the last motion could be read from the record
    1% of the time instead of 94% (new data came with it; `20261206_ap1_pacman_v3`, `20261206_pacman_census`);
  - **1/16, Pac-Man, from scratch:** ghosts lost in dreams 33.5% to 39.2%, +0.046 [−0.053, +0.166] (new data came with it;
    `20261206_ap1_pacman_v4`).

  Never tried: small noise alone, from scratch, in Craftax. Reopen with dreams.
- **Weighting cells by how much the action changes them** (CAER). Undecided. In matched continuations it raised Pac-Man starts with both
  commands right from 33 to 42 of 96; in Craftax its paper form helped coal counts (+13 points) and more than doubled false stone changes (5.2% to
  13.3%) (`20261206_steering_culprit`).
- **Full-resolution periphery** as a comparison.
- **A coarse colour target for the periphery.** Weak where it matters: a 1 x 1 colour summary finds night zombies at 0.59
  average precision.
- **Object records:** a small set of entity files with one coherent association per step. In replay, 7% of re-entries had a
  genuinely ambiguous identity. Worth building only if entities still fade once the world is otherwise sound.
- **Self-fed training:** AGENT.md decision 2, reopened with AL1. Two lessons for it. Putting sampled rewards or deaths inside
  a distance between trajectories trains nothing about their probability, because the draw has no gradient. And windows
  chosen for being complete exclude early deaths, which biases the target.
