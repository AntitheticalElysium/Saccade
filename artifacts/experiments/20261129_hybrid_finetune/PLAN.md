# Shared place-addressed memory fine-tune

Continue P1.5 checkpoint 10 and its optimizer, chooser, and data stream.
Use the T3 experiment's 3,000-update schedule, 64-step chunks, two
microbatches, parameter-group learning rates, full P1 objective, and
500/1,000/2,000/3,000 evaluations. Use the same DEV episodes, seeds,
requests, noise levels, and loss groups. Score memory, empty world memory,
foreign world memory, and given historical cell evidence.

The hybrid uses the fixed learned HaSH place scaffold, all calibrated
world cells, and unit write weights. One scheduled active covariance is
shared across the eight layers. Each layer learns its own T3 value
projection, output projection, and gate. Fine features scatter to the
cell they were observed at, as in T3. The direct bank covers calibrated
world cells, while recent context, Mamba and the record retain their
P1.5 roles. Gates initialize to zero. The comparison starts from P1.5
rather than from trained T3 heads.

The context-role pass uses the hybrid's own read. A frame's original
pre-injection hidden state is retained until its write at lag five.
Optimizer chunks flush the pending ridge group and detach the memory
carry. The overlap uses its previously emitted reads. The scheduled
geometry produces coefficients once per microbatch, shared across
layers. Values receive gradients from all causal reads in the current
chunk. Keys and weights are fixed for this run.

Preflight includes backend read and value-gradient checks against
sequential evaluation, a real two-microbatch smoke with finite nonzero
memory gradients, and evaluator smoke. Use a capped host memory service,
persist checkpoints, and record actual update time.

## Launch record

Preflight matched all 17 initial P1.5 objective terms, and the eight
value projections received nonzero gradients after the first update.
The dense-reference value-gradient relative error was 6.64e-7.
The evaluation smoke matched the first 208 requests of the existing
T3 panel. Four warm-model smoke updates peaked at 3.56 GiB allocated.

The full service `saccade-hybrid-finetune-1129` started at
15:09 AEDT on 29 November with a 6 GiB host cap. Live update 10
took 4.20 seconds. The runner trains first, then evaluates the start
and all four checkpoints. It checks request identities and writes a
paired hybrid-vs-T3 comparison after each trained checkpoint's
evaluation.
