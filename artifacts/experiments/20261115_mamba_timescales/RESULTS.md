# Slow visual traces in Mamba's existing state

The earlier duration experiment separated due and delayed histories,
but a deployed appearance matcher could reset its memory after an
incidental visual change. This pass tests continuous decay of the
observed features. There is no transition detector, timestamp, or
elapsed-duration feature in the slow recurrence. A next-patch-change
predictor reads those traces alongside the recent inputs.

## Neuroscience and architecture

Hippocampal time cells tile the delay between events and can retime
when the delay changes. Lateral entorhinal populations integrate
episodic time from experience. Shankar and Howard's computational
model represents history with leaky integrators at several time scales.
It supplies a design analogy rather than a learning rule established by
the physiology. Mamba already implements a recurrence with an
input-dependent decay, write and read.

- [MacDonald et al., hippocampal time cells](https://pubmed.ncbi.nlm.nih.gov/21867888/)
- [Tsao et al., integrating time from experience](https://www.nature.com/articles/s41586-018-0459-6)
- [Gavornik and Bear, learned visual sequence timing](https://pmc.ncbi.nlm.nih.gov/articles/PMC4167369/)
- [Shankar and Howard, scale-invariant temporal representation](https://pubmed.ncbi.nlm.nih.gov/21919782/)
- [Gu and Dao, selective state spaces](https://arxiv.org/abs/2312.00752)

## Results

All CPU. Clock labels select evaluation outcomes and cohorts. They
never select a training position or generate a training label. The
generic prediction target is whether the contrast-normalized appearance
of an observed coarse patch changes between t and t+1. Forecast
features depend only on observations through t and action at t.

### Existing frozen F6 belief

A nonlinear probe trained on DEV folds 0–3 and evaluated on fold 4
cannot read a positive food/energy timing contrast in the exact recent
history pairs. This replicated at two initialisations. Due-minus-delayed
risk differences are within .0002 of zero for food, and -.00051 and
-.00041 for energy. The recovery reference separates .60 and .67.
This bounds the tested readers and does not prove absence of all
information in F6's state.

The actual F6 timestep gates on 24 held-out 96-frame windows already
allow a range of memory depths. The multiplicative, write-free
survival factor across the final 32 frames exceeds .5 in 81 of
576 head-window combinations across six layers. Some early heads
preserve most of an existing value. This reading does not measure
which features are written or expressed in the final state.

### Training-only reconstruction of past visual traces

A 64-wide, two-layer CPU Mamba2 fixture learns a generic future
patch-change score on mixed real histories. An auxiliary head
reconstructs four leaky traces of visually observed changes.
Both arms fit this auxiliary head, but only the intervention
backpropagates it into the recurrence. At 1,500 matched updates
the post-sleep awake-food/drink/energy APs are .0490/.0669/.0390
for detached supervision and .0492/.0636/.0392 for attached
supervision. Restricting the auxiliary to visible locations with
8 stable observations after a witnessed change gives the same null
pattern. Exact-history contrasts remain negligible. This rejects
promoting the tested training-only recipe. It does not benchmark
that objective on the full Saccade model.

### Analytic leaky recurrence on real coarse data

One arbitrary shared one-dimensional projection of normalized 3×3
luminance shape at every patch, filtered with two fixed time constants
8 and 32 frames. A shared LightGBM predictor reads current observations
and the two trace differences. Train on 576,000 generic patch transitions
from 480 train episodes. Compare a recurrence initialised at the oldest
of the eight recent frames and the very same recurrence over the full
observed prefix, with the same tree capacity and observations.
The first row below has no absolute episode step input. Report on
independent DEV episodes after sleep with the digit stable throughout the
recent eight frames.

| Input and fit | Food AP, short → full | Drink AP, short → full | Awake energy AP, short → full |
| --- | ---: | ---: | ---: |
| Coarse-pixel one-scalar trace, no step input | .050 → .423 | .065 → .394 | .037 → .437 |
| Coarse-pixel two-scalar, five time constants | .098 → .444 | .079 → .597 | .036 → .828 |
| F6 frozen tokens, fitted linear sensory write | .060 → .080 | .082 → .114 | .038 → .102 |
| F6 frozen tokens, visually grounded sensory write | .049 → .113 | .069 → .214 | .038 → .064 |

All columns use 23,107/19,057/26,585 origins with 1,143/1,279/981
drops respectively. On exact-hunger/energy-history pairs, the compact
raw-feature model ranks the due branch higher in all 24/32 scenes.
A clipped +3/255 pulse ten frames back counting the current frame
leaves both scores unchanged in this compact fitted model. The
higher-capacity filter variant keeps the sign but loses much of its
energy contrast under that pulse. The no-step raw variant's score
on a uniform 120,600-patch screen-wide sample worsens, .169 to .185
nats. With episode step present, the compact variant's score is
.12404 to .12447. These are observation-readout guards.

### Actual F6 latent compatibility

The visually grounded scalar is fitted on actual frozen F6 periphery
and lighting tokens. Targets are the generic raw shape projection
and its between-frame difference across all locations. A fresh matched
short/full history predictor sees the same writer, short input
snapshots and action. No raw pixels are supplied as predictor inputs.
Post-sleep episode-bootstrap gains in nats/origin for food/drink/energy
are .0213 [.0198,.0230], .0322 [.0303,.0346], .0089 [.0081,.0098].
The exact-history food probability contrast is .163 vs .025 across
all 24 pairs. Energy is .0151 vs .0081 across 32. Training the scalar
write only on future prediction collapsed to near-base-rate AP in
both arms. These tests show the importance of the sensory write
under the tested objectives. They do not show that this is the unique
reason the native learner failed.

### The state does fit the existing recurrence

Numerical check with the reference selective scan from F6's actual
Mamba2 shape: two fixed EMAs of 81 scalar channels fit into the
existing (1, 4, 64, 64) carry, using 162 feature channels. The maximum
deviation from independent SciPy filtering in the fixture is 1.88e-7.
This consumes timescale allocations in the existing heads, so later
design must account for competing workloads. The test bypasses the
fitted projections and output gate. It establishes recurrence
representability, without verifying trained native inference.

## Decision it informs

Discuss structured slow visual writes in the existing state, with
early enough access to stable visual features and the existing G1
conditioning path. Preserve the existing broad representation through
the remaining modes. Changes to the input basis and timescale
allocation need a matched Saccade test, independent of any change to G1.
The bridge on frozen latent inputs is incomplete, particularly for
energy. The main remaining question is whether the usual predictor
reads the slow state and whether that state stays usable when fed its
own outputs. No production model or running job changed.

## Reproduction

Run from repo root. The two cache commands produce scratch arrays in
/tmp/saccade_temporal_teaching; each fit writes only to scratch.

```sh
.venv/bin/python -m artifacts.experiments.20261115_mamba_timescales.cache
.venv/bin/python -m artifacts.experiments.20261115_mamba_timescales.decays --profile minimal
.venv/bin/python -m artifacts.experiments.20261115_mamba_timescales.decays --profile no_time
.venv/bin/python -m artifacts.experiments.20261115_mamba_timescales.native_cache
.venv/bin/python -m artifacts.experiments.20261115_mamba_timescales.grounded
.venv/bin/python -m artifacts.experiments.20261115_mamba_timescales.native_scan
```

Other diagnostic scripts and their logs remain in the same scratch
folder. Saved measurements from all arms are in results.json.
