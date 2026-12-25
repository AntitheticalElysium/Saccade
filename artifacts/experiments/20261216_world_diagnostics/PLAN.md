# World diagnostics on AP1 world 1: danger, creatures, late-game belief, changed places

The user (12-16) asked for these three diagnostics to be run. Codex checks the results afterwards. No fix is proposed
here: each one localises a known weakness (`20261216_ap1_integration`, `_stability`, `20261216_s1_dissection`).

## 1. Danger under-drawn and creatures fading

**Danger.** In `ap1_replay.draw`, the one-step outcome is sampled from the outcome head on the belief before the frame.
S1's generated health drops and deaths therefore test that head's calibration on real histories directly.
- **Readings** (`cpu_readings.py`, saved samples): real against generated, by the situation at t−1, for histories
  taken with the eye and with uniform looks.
- **What it separates:**
  - a head under-calibrated on real histories;
  - danger lost only once the states themselves are generated (dreams).

**Creatures.**
- **One step, CPU** (`cpu_readings.py`): is a creature seen at t−1 drawn near its place at t? Split by whether the real
  one stayed or moved, by day or night, and by kind.
  - Competing explanations: averaging over uncertain motion (the loss concentrates on creatures that moved), or lost
    evidence (it does not).
- **Within the sampler, GPU** (`creatures_gpu.py`):
  - the predicted clean frame after each of the four passes from noise;
  - one evaluation from the real target noised to signal 0.25, 0.5 or 0.75.

  If pass 1 already lacks the creature and only a mostly real target keeps it, the conditioning does not carry it. If
  pass 1 has it and later passes drop it, the sampler does. Controls: frames with no creature (false creatures).

## 2. Late-game belief (`belief_gpu.py`)

AP1's belief is below P1.5 and P1.6 on make_iron_pickaxe (AP 0.777 against 0.827), iron, diamond and the wood count.
- The gap persists with uniform looks.
- Codex decoded the achievement from AP1's current percept at about 0.994.

The test: S1.2's probe on four levels of the same frames, for AP1 and P1.5, with uniform look histories:
1. current percept;
2. the embedding Mamba consumes;
3. the belief before the percept;
4. the belief after it.

The first level where AP1 falls behind localises the loss.

## 3. Changed places shown stale (`cpu_readings.py`)

Codex's 310 returns after a witnessed change.
- **Mechanism from the code** (`model.py` Store and PlaceMemory): each write is a whole frame keyed by its pose, with
  one learned scalar weight. A read is the weighted ridge regression over every write so far, with no recency term. A
  place's read is therefore a weighted average of every frame that showed it.
- **Prediction:** what is drawn follows the count of new against old sightings, not the time since the change. The
  record should not matter.
- **Test:** a logistic fit of drawn-new on log(new/old count), log gap and exact pose, beside the empty-store and
  zeroed-record arms.

## Limits

- One world seed.
- The readers are S1's frozen checkpoint-bound readers. Generated tokens may sit off their training manifold, as
  Codex noted.
- Per-pass and noised-target evaluations are inference probes; nothing is committed and no weights change.
