# How the independent checks work

[Audit scope](PLAN.md) · [Support questions](SUPPORT.md) · [Original experiment](../20261218_request_context/PLAN.md)

Frozen diagnostics only. The original 96 fresh worlds are an evaluation set for the original run. These investigations are follow-ups on those worlds. Treat the new panels and contrasts as descriptive. No new model fitting, no test-time access to alternate targets and no modifications to Saccade or Claude's experiment.

## Reconstruction

[audit.py](audit.py) loads the submitted predictions, also checking individual local archives where available. It rebuilds the three paired change contrasts independently, averages the four scheduled draws and two fits within cases, and resamples whole worlds using the original random stream. It requires both historical questions correct on the same fit and draw. Counts are paired trials, never independent training replications. The exact bootstrap calculation uses six primary cases per world and eight outcomes per case. Convolve the empirical distribution of each world's integer success difference with itself 96 times. The 5th percentile is −46/4,608. This verifies the disputed bound without Monte Carlo variation.

[exposure.py](exposure.py) checks the archived selection hashes of both seeds by replaying the actual schedule. The new reader's world-only arms use 8 present and 4 cold-present targets per update, with the real short context disabled on the latter. Rehearsal arms keep those targets and add four retrospective questions. All calls accumulate a sum divided by 16. Omitting rehearsal changes the number and total weight of the targets. It never takes away present examples, and is not an equal-compute comparison. The first physical prediction is supervised at returning cells only. The coverage audit concerns training the new readers, not original AP1 training from scratch.

[cue.py](cue.py) reuses all 286 matched pairs and both final rehearsal weights. Each pair has the same command and camera. For the direct copying check, compare the exact cue with all candidates at the address by cosine at three stages, including applying the same learned key transform on both sides. That last query is a diagnostic unavailable to the agent. For the learned pathway, reinstate the actual belief using the normal world input. Run the first physical sampler pass on CPU in FP32 with one shared noise draw within each pair. Preserve preceding reads. Compare the weights placed on A and B in both questions, averaged over heads. Correct preference requires A>B for the A question and B>A for the B question within a single depth, on a pair and fit. This is a secondary diagnostic, separate from the four-step GPU terrain outcome. It does not infer causation from a head norm or rank alone.

## Appearance and terrain

[render.py](render.py) regenerates the original transitions, matching random keys, action history, coordinates and Classic rules. It toggles **only** the sleep flag at rendering. Neither the simulation nor any network input changes. This is an alternate appearance of the same scene, not a second feasible game transition. It includes Classic's sleep overlay and central sprite change. We exclude the center from the comparison. Both images are encoded by the original periphery encoder.

[replay.py](replay.py) starts by reproducing the original frame 273/3474 within the original part and all four recorded draws. It then samples from the other 95 worlds by sleep event and light, independently of the outputs. The conditions are entering sleep, an unsuccessful sleep command, continuing sleep, waking and stationary awake no-op. Require registered living frames with eight previous frames, no displacement at the transition and no terminal boundary. Because the previous view is at exactly the same location, no target in this panel has returned after an absence. The original matched panel supplies the contrasting cases that actually require an older view. Use the current episode's real preceding eight frames, record and belief. The common history has no place injection. Use four matched draws for each question, both seeds, and the frozen terrain reader. Ages, commands, exposure and noise are identical across treatments. Never discard a failed draw.

For a forecast y, actual encoding x and alternate u, project y−x onto u−x across the 62 map cells and all latent channels. A coefficient above 0.5 means the forecast is closer to the opposite appearance. This is a measure of what the visual output resembles. It is not a classifier of an internal sleep variable. Report full periphery MSE over all 81 cells, the map error orthogonal to this direction, and per-frame accuracy over clear terrain. The two labels of a render pair are used only in scoring.

- **Identity** restores each depth's four output matrices to I/4. All learned matching functions, keys and queries are intact. Future queries are free to react to the new answers.
- **Latest + adapters** feeds an identical newest value to each head with no null and applies the trained output matrices. No learned selection remains. This crosses the retrieval and output mechanisms in both directions.
- **First / later** keeps memory active only on the first or final three steps of the four-step physical sampler. These interventions are on diffusion steps, not blocks.
- **Support** in [transfer.py](transfer.py) denies candidates on cells already present in the preceding eight observations or with no earlier sighting. It uses the same camera-derived coverage as the training mask. This is a diagnostic restriction, never a proposed game rule. In the stationary panel it reduces exactly to the empty read.
- The transfer check uses the same parts, fixed contexts and noises as the original 96-world evaluation. The untouched arm must reproduce original hard decisions and errors at worlds 216, 239 and 273. All labels and case identifiers must match. Counterfactual treatments have two fits and four draws. Empirical intervals are descriptive 95% over 10,000 paired whole-world resamples. Do not treat an isolated win on an inspected panel as a design qualification.

## Is there information for a later consumer?

[opportunity.py](opportunity.py) replays eight batches, the four training and four fresh batches, verifying positions, deaths and rewards. For the variable-law worlds use the [previous compatibility criterion](../20261217_memory_design_review/audit.py). A prior event from a different life and site must uniquely identify the yield, and there must still be at least two different possible increments compatible with relevant observations in the current life. Restrict to nonterminal interactions. Intervene on this interaction alone with the yield giving the largest different visible increment compatible with this life's evidence about that resource. Break ties by lowest yield. Replay the same random numbers and actions. Stop comparisons at the first death or tape end. No alternative policy is simulated. This tests the direct downstream consequence of the delivered amount, not the total effect of changing a world law, the action's value, or a model's forecast. The 128-step analysis follows the eight-step result and verifies it by checking every original row. Each delayed vector contains counts for reward changed, survival changed and full horizon seen. Counts are cumulative.

[hud.py](hud.py) uses a nearest-neighbor lookup of the single real periphery token for food or drink. Labeled examples are every fifth action from the fit worlds, with test-world labels excluded. The diagnostic is given the event, counter slot and source time. It tests visibility only. [reach.py](reach.py) checks whether the current camera's 62 world slots overlap either frame of an individually identifying earlier transition under the actual scope boundaries. The broader count permits any earlier life and site, even the same site. Overlap is generous since a shared map cell does not imply access to a counter. This test is about direct access to original evidence at the question, not chains of indirect recall or a small persistent state.

## Reproduction

From the repository root in the original environment with both experiments' local weights and data. The three analysis commands in the first block can use the committed archives without a GPU. The remaining commands require local inputs. Use a new audit output directory for an independent complete reproduction. The scripts resume existing complete batches in run/.

```sh
p=artifacts/experiments
u=$p/20261218_request_audit
export PYTHONPATH=.:$p/20261218_request_context:$p/20261218_phase2:$p/20261218_capability_reader
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export JAX_PLATFORMS=cpu MAMBA_DETERMINISTIC=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
.venv/bin/python "$u/audit.py"
.venv/bin/python "$u/summary.py"
.venv/bin/python "$u/summary.py" --transfer
```

```sh
mkdir -p "$u/run"
for job in exposure render opportunity; do .venv/bin/python "$u/$job.py"; done
.venv/bin/python "$u/opportunity.py" --long
for job in hud reach cue; do .venv/bin/python "$u/$job.py"; done
.venv/bin/python "$u/replay.py" --smoke
.venv/bin/python "$u/replay.py"
.venv/bin/python "$u/summary.py" --raw
.venv/bin/python "$u/transfer.py"
.venv/bin/python "$u/summary.py" --raw --transfer
```

In the event archive, score axes are observation, arm, draw, metric. Metrics are map MSE, position along the appearance axis, orthogonal map MSE, squared separation of the two references, full MSE, HUD MSE, light MSE and number of clear terrain hits. The transfer archive uses the original frame, arm, draw layout. Static controls have no seed suffix. Learned suffixes 0 and 1 are the two fit seeds.

[workload.py](workload.py) counts matching source observations across all 62 slots per registered forecast, once before multiplying by heads, read depths or diffusion steps. Returns-only counts restrict to slots previously seen and absent for more than eight observations. No timing is inferred from these counts.

```sh
.venv/bin/python "$u/workload.py"     # local acquired histories
.venv/bin/python "$u/verify.py"       # compact submitted artifacts only
MPLCONFIGDIR=/tmp/saccade-audit-plot .venv/bin/python "$u/figure.py"
```

The summary estimates resample cases with their original weight inside worlds. Fit seeds measure sensitivity to fitting. They are not resampled as extra worlds.
