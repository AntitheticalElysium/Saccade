# World-T3 unseen-pose read and shared-bank cost

No weights were trained. The recall probes use the same 256 DEV episodes,
8-frame recent window, location-code frequencies, untrained key expansion,
and true block values as the memory-fit benchmark. Corrected in-bounds
accounting gives 88,193 archived cells, including 49,390 at unseen poses.
The recall script uses the rank-one form of the same RLS update.
Its scores at written poses replicate the original results.

| RLS width | Direct read at written pose | Direct read at unseen pose |
|---:|---:|---:|
| 256 | 97.33% | 41.51% |
| 512 | 98.03% | 43.81% |

The previous screen position's block matches 73.22% of unseen-pose targets.
At width 256 the best-overlap stored donor covers 48,759 unseen-pose cells
(98.72%). Reading that donor from the RLS state and aligning its view
recovers 47,513 cells, or 96.20% with unserved cells counted as misses.
The nearest donor covers 38.94% of unseen-pose cells. Both donor selections
and the alignment use label geometry solely for measurement.

Warm CUDA timing uses 16 streams and 64 steps, five repeats, FP32
symmetric rank-one RLS, synthetic pre-encoded values, and gradients
through both the key projection and the write-weight head.

| Banks | Key width | Value width | Projected h per 25.6M frames | Test peak GiB |
|---:|---:|---:|---:|---:|
| 8 | 256 | 256 | 1.77 | 4.20 |
| 1 | 256 | 256 | 0.58 | 0.54 |
| 1 | 256 | 1,024 | 0.60 | 1.32 |
| 1 | 512 | 256 | 0.77 | 1.58 |
| 1 | 512 | 1,024 | 1.18 | 3.12 |

Peak includes the isolated memory test allocation. Percept encoding,
spatial value decoding, integration with the denoiser, and larger
training shapes have yet to be measured. Factoring the reciprocal into
the gain before the outer product avoids saving an extra dense
intermediate for backward. A symmetric FP64 comparison to the generic
solve on repeating keys matched to numerical precision.

Reproduce with `recall.py 256`, `recall.py 512`,
`recall.py 256 oracle`, and `cost.py` in the project GPU environment.
