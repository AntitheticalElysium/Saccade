# Check the compiled read and one-pass writer together

Replay the deterministic training stream once to compile the exact
staged phase-score decisions. Rewind to the same stream state for
training. Use bank occurrence IDs so cold mid-episode starts do not
retrieve from history that the bank has not seen. Check episode/time
identity and preserve source-slot, donor-phase and cutoff decisions.
Use the compiled route at every frame serviced by a bank in the
scored pass, including the overlap if previously observed. Inject
the read in the original layer and retain the ordinary delayed
write, weighted update, gradient paths and all eight banks.

Smoke both native shapes. Compare 128 updates starting from the
trained one-pass checkpoint, with the ordinary native-read path as
the equal-update control. Evaluate the same 34-episode DEV panel,
with compiled/staged routes and an empty-memory control. Compare
archived exact and shifted poses, new cells and full loss, including
the original two-pass T3 and the previously adapted one-pass model.
An exact route proof tests the lookup; paired training/evaluation
tests the changed hidden-state dependencies from aligning earlier
frames. Keep self-fed validation separate from teacher forcing.
Probe the same matched weights under the noisy training writer as
well as the high-signal deployment writer. For the noisy probe,
compile the same routes and omit the already-checked duplicate arm.

Run a short self-fed check with recorded commands, camera motion, and
fixations. Hold real prefixes and random draws fixed across replay
arms. In each dream, generate the observations, sample reward and
termination, advance Mamba and record, and perform the usual
high-signal context commit. Align on the real prefix and dream with
the same causal compiled routing. The archive reads use only past poses.
Check original T3, the equal-update native-read control and integrated
weights with aligned and empty reads. Each empty branch starts from
the same real prefix as its paired aligned branch. Evaluate
latent errors on archived exact and shifted cells and across the
full percept. These are short conditional dreams, not autonomous
navigation or a motion-model benchmark.

The first self-fed comparison found a broad full-loss interval vs
original T3 and a large excess concentrated in two starts. The
largest is shared with the equal-update native control and appears
with empty memory. Reuse the same 16 starts and noise to locate
when it appears relative to the previous one-pass start checkpoint.
Keep all starts in the main result.

Benchmark changes to bank arithmetic separately. Preserve the
FP64 innovation/covariance math, all writes, all layer-specific
keys, values, weights and temporal resets. Profile real 64/256 shapes
before implementing a larger solver change. Only consider shipping
an optimization if carry, reads, gradients and quality agree.

Test packed FP64 triangular right-hand sides and a narrower mixed
precision probe that casts only the value triangular solve to FP32.
Both keep the FP64 factorization, covariance and key solve. Compare
five gradient routes for realized carried matrices on both shapes.
Count memory traffic separately by timing identical pinned-host and
GPU-resident carry at the integrated shapes. Keep detached math and
snapshots identical. Use independent serialized capped GPU jobs.

The FP32 value solve improved all eight captured-system timings with
maximum relative read error 2.61e-7, identical covariance, and maximum
relative gradient error 8.27e-6. Run a four-update timing at both real
shapes and a matched frozen 34-episode replay using the identical
integrated checkpoint. The FP64 key solve, covariance and innovation
factorization remain fixed. Test the implementation before considering
it for longer runs.
