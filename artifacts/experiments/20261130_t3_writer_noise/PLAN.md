# Can T3 write from the ordinary shortcut-forcing pass?

On the frozen update-3,000 checkpoint, change only how historical
values and write weights are formed. Compare the normal 7/8 context
pass with values from inputs drawn from the actual training noise law,
using four bootstrap streams per update and independent physical and
glimpse levels. Hold the draws equal across noisy arms.

For the noisy writer test its existing learned weight, the same
weight times physical signal, and the same weight times the loss
ramp. Zero signal in the signal-weight arm omits that write. Physical
signal is used because T3 writes one mixed per-view value with one
scalar weight. Retain the write delay, carried source values and
learned key. The deterministic factor follows the source observation,
including across chunk overlap.

Use the same held-out requests and denoising noise in all arms. Score
an empty memory as a control and compare to the native clean writer.
This is a frozen compatibility check rather than training the one-pass
graph or pricing its backward. It adds no learned module.

## Profile the remaining training overhead

At both native chunk lengths, time memory-off P1.5 and compact T3.
Record upload, download, the context-role forward inside the loss,
bank forward inside that context, and backward. Test a second compact
arm that detaches the bank value/key/weight computation while retaining
the existing read-in gradients. Its backward timing difference estimates
the bank adjoint cost. This is a cost intervention, with no claim about
training quality. Four real updates per arm, excluding the cold update.
