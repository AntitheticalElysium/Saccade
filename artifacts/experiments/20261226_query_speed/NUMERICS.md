# What looked equivalent and wasn't

This study concerns a 6 GB RTX 3060 laptop with 30 streaming multiprocessors, PyTorch 2.13.0 + cu130, pilot weights and the pilot’s original BF16 autocast. The real CUDA guard leaves room for existing desktop clients. The measured allocator ceiling varied slightly with the display, around 4.86 GiB. No timing arm should override the owner's GPU use.

## Spatial addresses

The camera projection evaluates a 3-vector inner product and translation followed by division and flooring. Rounding order can move a memory to a different pixel even if the average geometry error is tiny. In calibration the natural left-to-right order changed four span lengths on one camera case. Matching the reference arithmetic on this device by adding x and z before y resolved it. [Calibration](checks_maze.json)

I then tested every step from **24 other TRAIN mazes**, 1,945,944 target cells and **187,100,725 eligible sightings**. All source IDs, starts, lengths, order and targets matched. The maximum absolute feature discrepancy was 7.16 × 10⁻⁷. The comparison includes all ten relative viewpoint features, whose logarithms and norms can differ slightly. The original and new implementations took 4.56 and 0.41 ms, 9.97 and 1.05 ms, and 27.52 and 2.73 ms for three increasing history sizes. These are operator medians. [Check](geo_check.py) · [All comparisons](other_camera.json)

The membership result does not establish bitwise model parity. Small changes can enter a later BF16 rounding. The first-update experiments switch one optimization at a time and record downstream logits, cells and gradients. Test on the actual backend if the numerical reduction or hardware changes.

## Attention panels

The unchanged joint pilot hit the memory ceiling in the **motor backward** when switched to 256 steps from checkpoint 02. It requested 642 MiB with 450 MiB physically free in the maze and 328 MiB free in Craftax. These are specific reproductions using a protected allocation, not estimates of the whole trajectory or claims about the next AP1. The failed tests used 16 world streams and the usual eight microbatches. Splitting the *entire* motor and replaying context can preserve causal dependencies in real arithmetic yet change gradients appreciably in practice.

Instead, split only the memory lookup of a layer after its temporal queries exist. All layers including early ones can still receive gradients from later frames anywhere in the full chunk under the same masks. Keep 5,120 draws per observation, the empty alternative and all 4 × 8 × 4 × 2 questions. Rebuilding the expanded memory rows from the same fields and fixed indices during backward is an implementation choice. No new look or candidate is drawn.

An unexpected failure with 32-frame panels survived changing the gradient implementation. On a 128-step maze stress case with 5,120 offers its logits differed by 1.15% in relative norm and the shared projection gradient by 11.22%. To isolate it I took the **same** queries, keys and values from the fitted motor and changed only how many frames were evaluated at once in the native attention call. In the 256-row maze test 32-row pieces changed 309,635 output scalars. On both bodies 64-row pieces and 128-row pieces reproduced the entire output bit-for-bit. [Maze](sdpa_maze.json) · [Craftax](sdpa_craftax.json)

PyTorch reported FlashAttention for all sizes. A [trace of actual kernel names](sdpa_dispatch.json) found the precise boundary. With 48 rows the regular kernel reproduced the answer. With 47 it used split-KV plus a reduction and the answer changed. This matches the [2.13.0 launch heuristic](https://github.com/pytorch/pytorch/blob/v2.13.0/aten/src/ATen/native/transformers/cuda/flash_attn/flash_api.cpp#L268-L326). It checks 80% of twice the multiprocessor count at this shape. On this device 48 is the cutoff. The panel width of 64 divides both real schedules. It is a measured machine-specific choice.

The original, unexpanded 256-row *forward* fits alone. The full unpartitioned backward still failed at 256 even in an isolated synthetic test. Check gradients against the unmodified 128-step network first, then at 256 against the literal native adjoint with only the verified 64-row local division and recomputation, using the full temporal graph. The 256-step compact implementation recovered all logits and history tensors exactly in that comparison, with relative differences of 0.41% (maze) and 0.75% (Craftax) in the combined gradient, and 0.27% and 0.37% in the shared projection gradient. The more conservative option retains the original attention adjoint. This separates identity of the forward pass, numerical sensitivity of the derivative and the held-out consequences of actual learning. [Maze](rebuild_maze.json) · [Craftax](rebuild_craftax.json)

## Checks that should stay

- The fused packing kernel must respect actual moment lengths, the empty choice and the angular waves. The compact adjoint computes the entire derivative of the query even where the keys or values are fixed data. Do not assume its specialization applies to a different field layout or number of queries.
- A reduced set of offers can miss what is relevant, even if it gives similar mean accuracy at the current weights. The [budget study](SAMPLING.md) is the reason to keep the current workload. Keeping only the top answer has a similar problem. [Interventions](FOCUS.md)
- A wider temporal block changes what Mamba has been allowed to retrieve. Updating that boundary is a change of behavior, priced and reported separately. [Availability](WINDOWS.md)
- The actual motor belongs to AW1. These motor and key tests are about the three-asker pilot and options for later learning, outside the [AP1 timing](AP1.md).
