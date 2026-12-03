# The canonical place memory against the trained four-store arm: results (12-03)

**What was compared:** the canonical code in `saccade/` (PLAN.md) against the experiment's own code, on the trained
four-store weights (`20261202_t3_shared_stores/run/main/model_3000.pt`). Both see the same inputs and random draws.
Readings: `run/*.json`.

**Answer:** yes, it is the same computation, with one difference: how the aligned read treats exact ties with the
last 8 frames.
- **The rest, with the experiment's own route substituted:**
  - training: every loss term and every field of the carried state bit-equal, gradients at the experiment's own
    repeat floor;
  - context pass: every read at every layer and the carried state bit-equal.
- **One bug found and fixed:** the route was being scored under the pass's bf16 autocast.

## 1. The reference still runs as it ran (`run/reference.json`)

The experiment's code, run against today's `saccade` package, reproduces its own logged first update from P1.5. It
reproduces every logged training value bit for bit:
- every loss term;
- the harmoniser's sigmas;
- the gate norms and write-weight statistics after its optimizer step.

Only the gradient norms differ, by 3e-5 relative. The world's backward pass is not deterministic: the eye preflight
measured the same between two native runs.

## 2. Data

The canonical `Streams` with the motion sensor returns the experiment's chunk exactly: every array shared with
`PosStreams`, and every position equal to the experiment's `positions()`.

## 3. Training (`run/training.json`; 4 updates of 64 frames, 2 microbatches each, from a cold start)

Each microbatch runs four arms on the same chunk, incoming world state and seed: the experiment; the experiment again
(its own floor); the canonical code; and the canonical code with the experiment's route and support substituted. Each
memory path carries its own state.

| Update, microbatch | Canonical, route given: max loss-term difference | Gradient difference, memory / world | The experiment's own repeat | Carried state | Canonical as is: G1 difference |
|---|---:|---:|---:|---|---:|
| 1, 0 | 0 | 0.0042 / 0.0074 | 0.0040 / 0.0073 | bit-equal | 0.26% |
| 1, 1 | 0 | 0.0042 / 0.0088 | 0.0040 / 0.0089 | bit-equal | 0.13% |
| 2, 0 | 0 | 0.0042 / 0.0134 | 0.0025 / 0.0135 | bit-equal | 0.25% |
| 2, 1 | 0 | 0.0048 / 0.0077 | 0.0054 / 0.0077 | bit-equal | 0.88% |
| 3, 0 | 0 | 0.0051 / 0.0065 | 0.0045 / 0.0066 | bit-equal | 0.10% |
| 3, 1 | 0 | 0.0029 / 0.0210 | 0.0035 / 0.0209 | bit-equal | 0.21% |
| 4, 0 | 0 | 0.0032 / 0.0101 | 0.0029 / 0.0102 | bit-equal | 0.26% |
| 4, 1 | 0 | 0.0027 / 0.0075 | 0.0031 / 0.0075 | bit-equal | 0.26% |

- **Gradient differences** are relative norms of the difference over all memory or all world parameters.
- **"Carried state" covers every field:** P, Wd, the store's episode, and every pending field. It stays bit-equal
  across the chunk boundaries.
- **The gradients** sit at the floor set by the experiment repeating itself.
- **The canonical route,** as is, gives a different G1 because it routes fewer cells (section 5).

## 4. The context pass (`run/context.json`; 4 DEV chunks, 2 microbatches each)

This is the path for life, dreams and the monitor: the experiment's high-signal writer (`T3.context_pass`,
`Grouped(context=True)`) against `place_context`.
- **With the experiment's route and support given:**
  - every read at every one of the 8 layers is bit-equal (maximum difference 0) in all 8 microbatches;
  - the empty slots are equal;
  - the carried state is bit-equal.
- **With the canonical route as is:** the reads differ at the tie cells (section 5). There a memory read stands
  against an empty read, so the difference is large in magnitude.

## 5. The one difference: exact ties with the last 8 frames

**The rule (decision 6 item 4):** a cell reads aligned memory only if its best earlier match "beats every sighting of
the last 8 frames". The canonical code scores the earlier poses and the recent ones in one score tensor. When the best
earlier pose is itself a recent sighting, the two maxima are the same number: a tie, so the cell is not routed.

**The experiment** scored the two sets in two GEMMs of different shapes, so a tie resolved by last-bit rounding.

**What it means in numbers:**

| Stream | Experiment's routed cells | Canonical | Shared |
|---|---:|---:|---:|
| Training, update 1 microbatch 0 | 4,019 | 1,959 | 1,959 |
| Training, update 1 microbatch 1 | 2,254 | 995 | 994 |
| DEV chunks 1–2, four microbatches | 3,834–8,349 | 1,884–5,539 | all but 0–2 per microbatch |

- **Training stream** (`run/route_ties.json`): every cell the experiment routes and the canonical code doesn't, 2,060
  and 1,259, is an exact tie whose best earlier pose is a recent sighting.
- **DEV stream** (`run/route_context.json`, replaying the experiment's own route compiler): 2,245, 1,950, 4,608 and
  2,810 of the experiment-only cells are exact ties. 0–2 cells per microbatch each way are near-threshold rounding.
- **The diagnostic's own carry** (`route_ties.py`) after update 1 is not the model's and isn't used.

**Decided 12-03 (the user):** ties route. The canonical rule is now "at least as good as every recent sighting"
(`20261203_tie_rule`: −2.0% at tie cells, −0.86% on the whole frame).

**What followed, before that decision:**
- **AP1, from scratch:** it trains with the declared rule, consistently.
- **The four-store checkpoint run under canonical code:** it sees fewer aligned reads than it trained with. Training
  G1 differs by 0.10–0.88% per microbatch.
- **For the user:**
  - keep the strict rule (as written);
  - or route ties deliberately ("at least as good as");
  - or use the experiment's route to evaluate the old checkpoint.

## 6. Found and fixed on the way

- **Route under autocast (a real bug):** the route's scoring matmul ran under the training and context passes' bf16
  autocast. That cut the canonical routes on DEV from about 2,350 to 462 and changed which cells route. The route is
  now always scored in fp32 (`@torch.autocast("cuda", enabled=False)`), as the experiment scored it.
- **The CPU tests** (`saccade/tests/test_place.py`, all pass):
  - the route against a float64 brute-force reference;
  - the per-frame stream (`PlaceStream`) against the chunk solve, across chunks and an episode change, with the
    pending states in bf16 as under training's autocast;
  - causality;
  - zero gates leave the denoiser unchanged, and gradients reach every memory parameter, identical with and without
    activation checkpointing;
  - dreams never write the real store.
- **The existing suites** pass on CPU and GPU.
  - `test_resumed_run_equals_uninterrupted` now runs `p1` with the memory and resumes it from its checkpoint.
  - It needed `TMPDIR` on disk, because `/tmp` is full (see the report).
