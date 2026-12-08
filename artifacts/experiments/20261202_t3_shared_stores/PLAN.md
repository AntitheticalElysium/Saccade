# Shared historical stores with independent readers

Keep one read projection and gate at every denoiser layer. A group
of consecutive layers reads the history written at its first layer.
Use eight, four or two physical stores with the same 256-feature
bank, fit and payload dimensions. Store and solve one set of
covariance and value matrices per producer. The consumers reuse the
same aligned/support-conditioned read and train their own read-ins.
The retained writers initialize identically to the eight-bank run.

Use the observed phase or aligned donor support rule in all pilot
arms and the four-store training arm. A cold start begins with no
eligible memory, even when resuming the P1.5 stream mid-episode.
Compile support and exact donor plans in bounded shards. Preserve
both across prefix overlap and episode boundaries. The held-out
evaluators keep simulator cell labels outside all read decisions.

Compare eight, four and two FP64 stores at 64 and 256 steps, with
finite gradients, actual state shapes and solver call counts.
Check the four-store timing at each shape with only the value-side
triangular solve cast to FP32. Keep FP64 in the 3,000-update quality
run to isolate architecture. This pilot does not establish its
long-run quality. The 3,000-update run starts at original P1.5
and uses the original optimizer and schedule. Save checkpoints
at 500, 1,000, 2,000 and 3,000. Compare the same first-sighting,
recent-return and archive panels as the existing eight-store
reference, and the same eight-step controlled self-fed replay at
3,000. The reference acquired the support rule after training.
A trained eight-store supported control would be necessary for
attributing a small difference solely to the number of stores.

Training two stores remains a separate decision after the timing
pilot and the four-store quality comparison. Preserve all previous
artifacts. Run the jobs serially under the established resource cap.

## Store-count controls (12-02, the user's go-ahead; set up by Claude)

**What runs:** eight stores and two stores, each trained like the four-store arm.
- From P1.5, original optimizer and schedule.
- Support rule active from the first update.
- 3,000 updates, checkpoints at 500, 1,000, 2,000 and 3,000.
- `run.sh stores`, eight first.

**Why eight stores:** it separates the store count from training with the support rule. That is the confound named
above: the eight-store reference acquired the rule after training.

**Why two stores:** it prices the next sharing step on quality. The pilot already priced its time: 0.74 h over P1.

**Evaluation:** each arm uses the same evaluators as four stores.
- High-signal writer at every checkpoint; noisy writer at 1,000 and 3,000.
- The 16-start, 8-step controlled dream.

**The readout:** `compare.py stores` writes `store_count.json`.
- Every arm against its own emptied memory.
- Four vs eight, two vs eight, and two vs four, on the same requests and noise.

**Smoke checks:** the evaluation and dream paths ran for eight and two stores on P1.5 with zero gates
(`run/smoke_eval8`, `run/smoke_eval2`). The pilot already exercised both training paths.

**What would follow, by outcome:**
- **Eight trained with the rule matches four:** the four-store gain was training with the rule, and four stores are
  free quality-wise.
- **Eight beats four:** sharing costs quality, priced against 1.9 h over P1.
- **Two matches four:** sharing can go further.
