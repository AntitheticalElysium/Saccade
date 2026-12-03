# The canonical place memory against the trained four-store arm (12-03)

**What this is:** the user asked on 12-03 to integrate the store into Saccade canonically, in preparation for AP1, with
four stores. The design is written in `saccade/design/AGENT.md`, decision 6, under "the current form". The code is
`saccade/model.py` (`PlaceMemory` and its runs), `saccade/train.py` (training, monitor), `saccade/data.py` (the motion
sensor) and `saccade/m0.yaml` (`memory:`).

**The question:** is the canonical code the computation that was trained and measured in
`20261202_t3_shared_stores` (four-store arm)? That computation is spread over fifteen experiment modules. Nothing here
trains or selects anything.

## What changed from the experiment's code, by design

- **One code path instead of patches.** The experiment rewrote `Block.forward` from its source and kept its state on
  the module. The canonical denoiser passes a `place` callable to each block, and the state is explicit.
- **The aligned read's route is computed in the pass, on the GPU, from each stream's sightings.** The experiment
  compiled it ahead on the CPU by replaying the data stream (`SupportedShards`, CSR tables). Same definition: poses
  first seen at least window + 1 frames earlier; best match by the location code's similarity; it must pass the null
  and beat the last 8 frames' sightings.
  - **Possible difference:** the best old match and the best recent match now come from the same score tensor, where
    the experiment scored them in two GEMMs. A pose that is both old and recent then ties exactly and isn't routed. In
    the experiment it could differ in the last bit.
- **The support rule compares positions** where the experiment compared phase bytes. They are equal when the phase
  computation is deterministic.

## Readings (`parity.py`)

1. **reference:** the experiment's code, run against today's `saccade` package, reproduces its own logged first update
   from P1.5 (`20261202_t3_shared_stores/run/main/train_log.json`, update 1). This shows that the reference itself is
   unchanged by today's edits.
2. **training:** the four-store weights at 3,000; 4 updates of 64-frame chunks, two microbatches each, from a cold
   start, as the run trained.
   - **Every microbatch goes through three arms:** the experiment's one-pass writer, the experiment again (its own
     floor: the world's backward pass is not deterministic), and the canonical `p1_losses` with the place state.
   - **Shared between the arms:** the same chunk (after the chooser), incoming world state, bootstrap rows, forecast
     windows and random seed.
   - **Readings:** every loss term; gradients of the memory and of the world; the carried memory state; the route rows
     and empty slots; the new world cache and record.
   - **Data:** the canonical `Streams` with the sensor gives the same chunk and the same positions as the experiment's
     `PosStreams` plus `positions()`.
3. **context:** the four-store weights in the context role (life, dreams and the monitor's path).
   - **Setup:** 4 chunks of the DEV evaluator's streams, comparing `T3.context_pass` with `Grouped(context=True)`
     against `place_context`, with the same inputs and draws.
   - **Readings:** every frame's reads at every layer, the route, the empty slots and the carried state.

**Rule (declared before running):** the canonical code is the experiment's computation if both of these hold:
- every loss term, read and carried state is bit-equal, or within the larger of 1e-5 relative and twice the
  experiment's own repeat;
- gradients are within twice the repeat.

Every remaining difference must be traced to a named cause (the route ties above, or float order). Anything else is a
bug to fix before any AP1 run.

**Not covered here:**
- **The streaming form** (`PlaceStream`, dreams and play). It is checked against the chunked form on the CPU in
  `saccade/tests/test_place.py`, across chunks and an episode change.
- **The monitor's memory path.** It is new code with no experiment counterpart, built from `place_context` (checked here)
  and the same reads.
