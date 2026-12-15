# Which viewpoint should the record describe?

**Keep the native S4D record for AP1.** On all four frozen checkpoints, changing its coordinates to the upcoming viewpoint damaged prediction severely. Retaining the previous viewpoint while transporting the older trace preserved most performance but had no established benefit.

## Precedents

E18's earlier [world-aligned Mamba canvas](../NOTEBOOK.md) (commit 8494e0bb) had a screen-indexed readout. The [temporal memory investigation](../20261116_temporal_memory/RESEARCH.md) developed a screen-local record for temporal prediction. The [spatial attention study](../20261214_spatial_motion/RESULTS.md) changed temporal attention angles. I found no prior matched S4D transport evaluation on these AP1 continuations.

## Matched test

[Protocol](PLAN.md) · [Code](record.py) · [First results](results.json) · [Separating results](separate_results.json) · [Per-episode sums](episodes.npz).

Both native and spatial RoPE ridge backbones at update 280 on seeds 73034 and 94673. Same 96 DEV games, one real fragment of 40 observations per game. Each checkpoint saw 3,072 one-step predictions from real history, including 984 actual movements. We used fixed random real-history fixations, the same action, sensed displacement, real temporal keys, Mamba conditioning, place reads, four physical calls and noise in each comparison. All arms kept their own backbone's stored context. Only the record supplied for the current prediction changed. A frozen comparison gives the sensitivity of the existing computation, not performance after learning new conventions.

For each geographical cell the learned phases and correspondence threshold identified its previous sighting or no match. The independent geometry check passed for every query. The original check had incorrectly counted the central player position as a possible geographical source. It failed before scoring, and was corrected to test the 62 learned geographical slots. The status area and player slot never move. The transported trace shifts on each sensed motion, zeroes unmatched history and applies the original S4D update. Both follow-ups reproduced every baseline per-cell error exactly.

| Query record | Native, overlap after moving | Spatial, overlap after moving | Native, all map | Spatial, all map |
|---|---:|---:|---:|---:|
| Original | 1.00× | 1.00× | 1.00× | 1.00× |
| Shift original trace once to upcoming viewpoint | 12.04× | 11.41× | 3.96× | 3.85× |
| Transport across observations and into upcoming viewpoint | 12.02× | 11.40× | 3.94× | 3.83× |
| Zero input to record MLP | 19.77× | 18.48× | 15.51× | 15.12× |
| Shift only overlap, keep unsupported inputs | 8.52× | 8.45× | 2.61× | 2.60× |
| Clear only unsupported cells, keep rest in place | 5.85× | 5.17× | 2.59× | 2.50× |
| Transport up to **last observed** viewpoint | 1.004× | 0.996× | 1.009× | 1.004× |

Numbers are ratios of pooled mean squared errors in each encoder's own peripheral coordinates. Overlap includes 52,088 cell targets per seed. For the first transport test, native MSE rose from 0.01659 to 0.19945, a paired increase of 0.18286 [0.16079, 0.20605]. Spatial rose from 0.01666 to 0.18997, an increase of 0.17331 [0.15159, 0.19588]. Intervals use 2,000 paired episode resamples, clustering both seeds. The one-shift intervention left stationary map predictions identical. Zeroing the entire record raised status prediction error about 52× native and 51× spatial.

### What matters

The large change is tied to supplying the upcoming viewpoint in a channel trained on past screen observations. Both moving overlapping material and clearing the uncovered area contributed. This is consistent with the denoiser already transforming the observation internally. It does not prove a particular internal warp. The last-observed intervention isolated the older temporal information. Across the map it cost 0.87% native and 0.37% spatial. The spatial difference in absolute MSE had a 95% interval spanning zero. There is no basis for adding the recurrent transport or resetting its edge slots.

For a screen-stationary measurement the useful invariant is continuity at the same sensory location. For a landscape it is continuity of the same location across views. The two are complementary. Human attention can retain a short retinotopic trace after a gaze shift ([Golomb et al., 2008](https://www.jneurosci.org/content/28/42/10654)). Rat lateral entorhinal cells have been observed to signal locations of removed objects ([Tsao et al., 2013](https://pubmed.ncbi.nlm.nih.gov/23434282/)). These support the plausibility of multiple frames of reference. Neither establishes the best engineering implementation.

## Reproduce

The study used the model source of 41a6674a and the earlier spatial experiment's method bindings. Use that training source if the canonical position implementation has since changed. The original trained weights and local corpus are required. In the project environment set MAMBA_DETERMINISTIC=1, JAX_PLATFORMS=cpu, OMP_NUM_THREADS=2 and PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True.

```bash
study=artifacts.experiments.20261215_record_read
for seed in 73034 94673
do
    for kind in native spatial
    do
        .venv/bin/python -m "$study.record" "$seed" "$kind"
        .venv/bin/python -m "$study.record" "$seed" "$kind" --separate
    done
done
.venv/bin/python -m "$study.record" score
.venv/bin/python -m "$study.record" score --separate
.venv/bin/python -m "$study.receipts"
```
