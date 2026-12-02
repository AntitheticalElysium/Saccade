# Localize first-sighting error in trained T3

Use the matched 3,000-update checkpoint and the existing 2,080
requests from 34 DEV episodes. Freeze parameters, writer, known
motion, query inputs, and all noise draws. Compare on every paired
request and bootstrap by episode. Simulator novelty labels serve
only as intervention masks. The labels contain first in-map
sightings and out-of-map cells; report those separately.

Split past-context reads and target reads. At the target, test
necessity by returning new slots to the usual empty read and
sufficiency by adding only these slots to a wholly empty window.
Read the remaining slots normally for the targeted suppression.
Check a half-strength intervention. Measure which new slots the
alignment actually replaces. On native fallback slots, decompose
the episodic read into a historical payload term and a correction
to the learned empty prior, retaining one term at a time. The
decomposition evaluates the same causal carried state and leaves
its training weights unchanged. Confirm the usual replay losses.

Use the established episode-matched panel rather than changing
its query distribution. Run separately on ordinary training-law
writes and under the deployment writer where the readout warrants
it. Check native original T3 to test whether the mechanism belongs
only to the newest writer. Model-level training history and the
local cause at this checkpoint are separate questions. A frozen
intervention cannot identify the effect of joint training from
scratch. Diagnostic masks are not a proposed read policy.

The original DEV evaluator aligned the scored target and prepared
the historical hidden payloads using the native pose read. Alignment
also runs inside the writer during integrated training. As a matched
evaluation control, align every historical context read and every
scored window read, for both write laws. Keep the causal prefix
routes across chunks. Compare the same checkpoint, noise and
requests against empty controls and target-new-slot suppression.
This checks the evaluator mismatch independently of finetuning.

Use the scorer's actual cast empty read in interventions, instead
of re-evaluating its projection at FP32. The initial deployment
replay was restarted once to enforce this control before reporting.
