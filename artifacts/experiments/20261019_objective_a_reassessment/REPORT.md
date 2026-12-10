# Objective A reassessed: simpler first training contrast, joint evidence retained

2026-10-19, Sydney. User explicitly asks for an independent assessment, not an
instruction to simplify. This review **changes the recommendation** in
`../20261019_d4mj_objective_design/REPORT.md`: do not make full matrix normalized
regret the first D4MJ training objective. Preserve that derivation as an untested
stronger criterion; preserve all prior evidence and protocols.

**Recommendation:** compare a reference-free, scale-normalized proper predictive
loss with **scalar normalized regret on individual scalar future functions**,
including nonlinear joint spatial/temporal functions. Keep full-matrix regret as
an offline, episode-replicated missed-direction diagnostic. Promote it into
training only if it identifies a stable, consequential omission that the scalar
bank misses. Do not replace individual scalar tests with one average per patch.

No world/encoder/actor training, simulator collection, GPU use, checkpoint change,
synthetic experiment or automation. Two tiny frozen-feature reference fits and
CPU cost/statistics measurements use existing TRAIN data only. These measurements
do not establish that scalar regret improves retained information or imagination.

```mermaid
flowchart LR
  T[Fixed local, JOINT spatial and temporal future functions] --> A[Simple scale-normalized proper prediction]
  T --> B[Scalar predictable-skill normalized regret]
  R[TRAIN episode-cross-fitted reference] --> B
  A --> C[Matched actual D4MJ belief comparison]
  B --> C
  C --> D[Held-out action/history consequences and coherence]
  C --> E[Full-matrix missed-direction audit]
  E --> F{Stable on different episodes and useful downstream?}
  F -->|Yes| G[Justify selected contrasts or matrix training]
  F -->|No| H[No evidence for spectral machinery in training]
```

## 1. What the extra mathematics actually protects

For a vector of frozen future tests Y_q, let C_theta, C_ref and C_0 be second
moments of prediction errors for the student, a learned same-context reference,
and a history-blind baseline. Write D=C_theta-C_ref and S=C_0-C_ref. With a known
positive S, the original full criterion is

    max_(q,v) (v^T D_q v)/(v^T S_q v).

An upper bound delta enforces D_q <= delta S_q in the positive-semidefinite order,
on the protected subspace. This is an **all-linear-directions** relative-risk
condition. It is invariant to invertible linear changes of the test coordinates
before empirical truncation/regularization. That is a genuine advantage.

Three simplifications are different:

| Formulation | Protection | Principal loss |
|---|---|---|
| One scalar ratio per vector block: trace(D_q)/trace(S_q) | Average deficit in that patch/block | A small feature can disappear inside a large well-predicted block. This repeats the dilution concern. |
| One ratio per individual scalar test: D_q,jj/S_q,jj | Every selected coordinate function, up to the chosen risk tolerance | Basis-dependent; does not control every linear combination. |
| Finite coordinates plus fixed or independently qualified contrasts | Selected joint directions | No guarantee against an untested contrast; random probes need not find a narrow small-skill direction. |

The full bound is stronger, not merely another way of writing the scalar bound.
For example, algebraically, S=[[1,1-e],[1-e,1]] and
D=e/2*[[1,-1],[-1,1]] give full regret1 in the difference direction, but coordinate
regret e/2. This is an explanation of the guarantee, **not a new experiment**. It
captures why a low-variance contrast can be hidden behind correlated common modes.
After empirical eigen-truncation the full recipe may discard directions still
monitored by a scalar bank. The ideal all-direction dominance is not automatically
preserved by those different qualification procedures.

However, the full criterion has no general unique-calibration guarantee against
an imperfect reference. Nor is it necessary for learning useful representations:
ordinary proper predictive learning can retain information, depending on data,
capacity and targets. The question is whether this stronger bound corrects a
measured D4MJ failure at an acceptable estimation cost. That has not been shown.

### Error covariance is not the world's conditional covariance

This distinction needed more emphasis in the previous proposal. If Y is a vector
of ordinary future state coordinates, optimizing its mean prediction with a full
error matrix still does not fit every stochastic dependence of those coordinates.
With two independent generated samples, the unbiased profile risk depends on the
model's conditional **test means**, not on its within-sample covariance directly.

Dependencies are exposed by choosing **nonlinear functions of joint outcomes**:
for example RFFs of two patches or an H1/H4 path. Even a single scalar function
can detect a joint-law difference. Conversely, a full matrix over only marginal
functions cannot manufacture an omitted joint test. Scalarizing the aggregation
does not require discarding these joint functions.

Characteristic-kernel embeddings can determine distributions under their ideal
assumptions. A small finite RFF bank cannot certify arbitrary future-law equality.
Neither scalar nor matrix profile predictions should be fed back as a concrete
state. Coherent individual samples and recursive behavior remain separate tests.
See [Boots et al.](https://proceedings.mlr.press/r11/boots13a.html) and
[Simon-Gabriel and Scholkopf](https://jmlr.csail.mit.edu/papers/v19/16-291.html).

## 2. The relevance problem survives both versions

The fixed bank stops a co-adapting encoder from shrinking its own targets; local
and joint tests reduce some dilution and dependence blind spots. It does **not**
establish a generic distinction between useful dynamics and predictable rendering.

R2 already places much drift in pixels/layer0, including predictable lighting and
camera changes. The earlier real-data audit found persisting-content energy58.31%
for Raw and65.99% for bounded kernels. Action centering at fixed screen positions
left87.68%/80.89%. Do not rename that entire energy nuisance; do not claim the bank
has removed it either. Day/night can also affect physical spawn probabilities.

Worst fractional predictability is a fairness criterion across future tests,
**not a utility criterion**. A perfectly predictable irrelevant appearance factor
can satisfy it as legitimately as a useful one. Local nonlinear functions and
generic action/horizon queries are explicit biases, not universal relevance.

Rare facts face two separate limits:

1. If the reference does not learn a distinction, S may be small/negative or its
   uncertainty large. Qualification can remove its training protection. Calling
   that direction "unknown" describes the problem but does not solve it.
2. Even with a good reference, the risks average over histories. Worst-test regret
   is **not** worst-event/history regret. A rare consequential error can remain
   small if no test isolates it. Both the full and scalar versions have this limit.

Native semantic labels can legitimately audit this blind spot; they must not
define the training weights. No proposed recipe gives a universal guarantee for
unobserved rare events. Better coverage, sufficiently sensitive generic tests,
and justified observation-channel correspondences remain assumptions. An
independent render-noise view is different from erasing a dynamics-relevant phase.

## 3. New bounded TRAIN measurements

### Design and scope

[PLAN.md](PLAN.md) precedes measurement. Use the existing native Raw cache's
285 four-observation windows from279 TRAIN episodes. Predict observation3 from
observations0–2 plus past/current actions. Targets are the earlier192-dimensional
multi-bandwidth RFF map at each of81 positions. Three episode folds, fixed .01
per-sample ridge; no DEV access, no hyperparameter sweep. The full-history kernel
uses **uncompressed** three-frame Raw histories and linear/bilinear action terms.

This is a cheap finite-class reference, not a Bayes oracle or an adequate
15-observation causal reference by assumption. There is one factual action per
window. This audit measures calibration/statistics and costs, not objective efficacy.

The original pure reference was much worse than copy. Before any additional fit,
[AMENDMENT_01.md](AMENDMENT_01.md) fixed one sensitivity: the same kernel/ridge and
folds fitted to a correction to the copy profile. Originals remain unchanged.

### Reference quality

| Out-of-episode per-feature MSE | Value | Gain over history-blind |
|---|---:|---:|
| History-blind action predictor | .00333771 | — |
| Full-history ridge reference | .00324048 | 2.91% |
| Copy-residual ridge reference | .00147743 | 55.74% |
| Parameter-free copy | .00113079 | 66.12% |

Both learned references are worse than copy at **all81** patch positions by total
test-vector MSE. This does not mean no direction improves, or that information is
absent. It means merely beating a history-blind baseline is too weak a qualification
to claim learned consequential or action/history-dependent skill. The improved
reference still has no evidence here of beating the strong persistence baseline.

### Matrix and scalar estimation

For the first reference, S has a median **99 negative eigenvalues out of192** per
position. For copy-residual, the median is60. S is a **difference of risks**, not
automatically a PSD covariance. A finite learned reference can be worse in some
directions even when its total score improves. Treating it as an ordinary
covariance and adding jitter can falsely create "predictable skill".

At eight uniformly spaced positions,32 episode bootstrap resamples, holding OOF
predictions fixed, give the following descriptive qualification counts:

| Reference | Positive scalar coordinates under within-position simultaneous diagonal-noise guard | Positive matrix directions under within-position spectral-noise guard |
|---|---:|---:|
| Pure ridge | 9–39 /192 | 2–4 /192 |
| Copy-residual ridge | 61–130 /192 | 2–5 /192 |

Many scalar coordinates can describe the **same correlated factor**; these are
not independent bits or evidence of more semantic retention. The matrix guard
protects a larger direction family and is consequently more demanding. These
32-bootstrap diagnostics omit reference-refitting uncertainty and adjustments
over every query group; they are not final confidence certificates.

Selecting a worst direction on one episode half and freezing it on the other is
revealing. For the first reference:

* Matrix regret71.57 on the selection half becomes−2.57 on the other, with the
  1e-4 relative eigen floor. At a .01 floor,4.93 becomes−2.77.
* The selected scalar-coordinate regret2.66 loses its positive skill denominator
  on the other half: it is not even a supported ratio there.

The copy-residual sensitivity is better but still floor-sensitive: matrix8.39→.022
at floor1e-4,1.54→.782 at .01, and .596→−.071 at .1. The selected scalar is .547→.045.
These floors are sensitivities, not statistically chosen qualification thresholds.
The data do not establish instability for every larger/better reference. They do
show why **both** estimated worst-direction procedures require out-of-episode
qualification rather than direct minibatch maxima.
The original design stops gradients through selected directions. It therefore
does not require differentiating unstable eigenvectors; that is not the criticism.
Noisy direction selection and inverse small-skill amplification remain concerns.

### Measured costs on this CPU

Ryzen5 5600H,2 Torch threads, CPU FP32 timings unless specified. Repeated timings
are medians; all data are actual cached frames/prediction errors. No GPU timing:
`nvidia-smi` could not communicate with the driver in this execution context.

| Component / scope | Measurement |
|---|---:|
| Three-fold history-blind + pure-reference fit/prediction, all81×192 outputs | .514s |
| Three-fold copy-residual reference fit/prediction | .312s |
| Diagonal error statistics,285×81×192 | 1.80ms |
| Full81×192×192 error second moments | 11.09ms |
| Full batched192×192 eigendecompositions | 85.88ms |
| Existing full-regret direction component, qualified smaller subspaces,81 groups | 32.42ms |
| Shared Linear256→192,16 roots×81 positions, forward/backward | 1.73ms;49,344 parameters |
| Shared MLP256→256→192, same batch, forward/backward | 5.02ms;115,136 parameters |
| RFF target computation,16 real roots | .787ms |
| Three FP32 full risk matrices,81 groups | 34.17MiB |
| One diagonal risk array | 60.75KiB |

The proposed head timings use the saved PI input projection to supply real inputs;
they are not Mamba training timings. The direction component uses a timing-only
.01 relative floor, not a statistically validated training setup.

For context, the historical Direct GPU job records about .31s/arm/update across
backbone, two-head forward and backward/optimizer, batch16 with15 targets. It
scored a35-token domain and used another objective. It is not valid to add these
CPU measurements to that GPU number and announce new training throughput.

**Compute does not by itself disqualify full A.** Batched/less-frequent/reduced-rank
spectral updates are feasible design options. The existing component loops over
query groups and calls `float()` per group; a GPU integration would incur host
synchronization unless improved. It is a prototype, not a measured GPU trainer.
[PyTorch's eigendecomposition documentation](https://docs.pytorch.org/docs/stable/generated/torch.linalg.eigh.html)
also explicitly notes CPU synchronization for CUDA inputs.

Total cost is still unspecified because the final number of local/joint/path
queries, reference architecture, data extraction and training schedule were not
fixed. Targets, reference outputs and decoder activations scale with bank size
for **both** scalar and matrix versions. Covariance storage scales Q*d² versus
Q*d. Scalarization does not remove reference fitting, future heads, fork replay,
or causal/action coverage. A strong nonlinear reference may cost far more than
the cheap, demonstrably inadequate ridge reference timed here.

## 4. Is the stronger formulation justified by D4MJ?

No current result prefers the full matrix over the scalar variant, a standardized
proper loss, or a different relevance criterion. We have not trained any of those
against each other on D4MJ. The original full A was a proposed scientific criterion,
not a recipe selected by the evidence.

Existing history supports narrower requirements:

* **R55/R2:** prediction geometry and predictable appearance matter; Raw target
  energy is not PI gradient attribution. Neither implies whitening skill risks
  is the right repair.
* **R59/R68:** projected readout limitations and backbone training effects differ.
  Another noncollapsed patch objective did not deliver better dynamics.
* **Corrected Part B:** isotropic regularization has a local transport conflict;
  that does not select reference normalization or a minimax eigenproblem.
* **PI localization:** belief accessibility can exceed native emission quality.
  Improvements to an auxiliary future head do not establish information was added
  or used by generation. Fresh common readouts and generated-state evaluation matter.
* **E21:** improved teacher-forced damage detection73% coexisted with only6%
  correctly represented aligned self-fed attacks. H1 improvement cannot be the
  success criterion for coherent imagination.
* **Previous kernel audit:** changing the proper score/test geometry alone did
  not remove the persisting-content allocation problem. A simple control is
  necessary, but should not be assumed to solve relevance either.

## 5. Which objective to test, precisely

Keep scalar functions of **joint** future observations. Let

    Y_j = psi_j(E_0(o_(t+1:t+k))),
    R_j(theta) = E[(g_j(b_t,U)-Y_j)^2],
    s_j = R_j(0)-R_j(ref).

The recommended **experimental treatment** is

    L_scalar(theta) = max_(j in I) [R_j(theta)-R_j(ref)]/s_j,

where I and all scales are fixed from episode-disjoint TRAIN calibration and
independently positive/replicated skill estimates. Histories reach g only through
the actual belief. The reference uses the same context/actions and no hidden
state. Use running TRAIN-population risk estimates and separate update batches,
not a minibatch-selected maximum. A finite maximum is not made reliable merely
by deleting eigendecomposition.

The necessary simple control is a reference-free, scale-normalized proper loss:

    L_simple(theta) = mean_j R_j(theta) / V_j,

with V_j a frozen TRAIN history-blind error/scale, uncertainty-floored before
evaluation. For a genuinely reference-free control, its bank J is fixed using
TRAIN target scales, not learned-reference qualification. The scalar treatment's
reliably qualified subset I may be smaller. Architectures, available functions,
targets and batches are shared, and evaluation covers the full J, including
functions not protected by I. This is an explicit coverage difference in the
proposed recipe, not a controlled isolation of reference weighting alone. Using
the same reference-selected I in both arms would control that difference, but
would no longer test whether the pipeline can dispense with the reference.
This does not claim the control is inferior. Its expected irreducible error is a
constant, but finite-data gradients/noise and competition under capacity remain.

The contrast tests the qualification/normalization/prioritization package. If it
wins, it does not identify which ingredient caused the benefit; a further
decomposition would require evidence that this matters. If unsupported functions
or consequential audits deteriorate, a better qualified-subset score is not a win.

Why not simply a hard maximum of R_j/V_j without a reference? Completely
unpredictable tests can impose an irreducible worst-case floor and obscure other
improvements. The reference-free **mean** is a more useful control. Why not quietly
use softmax? It is an optional optimization relaxation with a real trade-off:
softmax risk lies within tau*log(|I|) of the maximum. With15,552 tests, making that
worst-risk gap <=.1 requires tau<=.0104. Smoothing cannot be advertised as both an
arbitrarily tight max and immunity to calibration noise. No temperature or
CVaR fraction has been empirically selected here.

This treatment is **simpler and weaker**, not equivalent to full A. The acceptable
trade-off is conditional: retain joint functions; show real held-out action/history
benefit; test matrix-selected contrasts out of episode. If a reproducible harmful
combination escapes the scalar bank, add that generic contrast or justify a small
block/low-rank matrix. Do not choose top variance PCs and assume they preserve rare
directions. Full high-dimensional matrix training is warranted only if its added
protection is both estimable and useful.

## 6. Most informative economical real-model comparison

**Do not launch the previous1k continuation against the weak reference measured
here.** Such calibration does not establish new action/history information beyond
the strong persistence/readout behavior already exposed by copy.

Use one bounded calibration pass on correctly staged real histories and existing
forks: test a fixed reference pool including copy, a learned correction, and
future-test heads on current Raw/TC/PI beliefs, cross-fitted by episode. Demonstrate
incremental generic action/history skill over latest-frame/copy controls; report
the unqualified bank and semantic audit coverage. Do not keep expanding the
reference after a failure. If a fixed pool cannot supply reliable relevant skill,
the reference-dependent objective is not ready; do not treat that failure as
evidence against Mamba, or replace it with another synthetic demonstration.

Then one two-arm continuation: L_simple versus L_scalar, both existing plain PI
initializations, frozen Raw, matched input projection/Mamba/future heads,15-frame
context, same H1/H4 TRAIN action queries, data, optimizer and fixed budget. This
retains the earlier proposed1k screen as a **recipe screen**, not a budget-adequate
verdict on long memory or full dynamics. Fresh common readers distinguish head
co-adaptation from representation accessibility.

Use the full matrix offline: choose contrasts on TRAIN, freeze them, and measure
their denominator/excess risk on different episodes with reference-refit
uncertainty. A large in-sample eigen-regret is not an upgrade trigger. Its omission
must reproduce and matter on independent real action/history/consequence audits.

The first retention screen is not an actor/world-readiness claim. Changing belief
coordinates then judging an unchanged PI emitter is not a clean generation
comparison. Ultimately test concrete H4/H8 generated futures with compatible
readouts/objective integration; never feed mean profiles as states. PI's swap-only
chance support still cannot express all mob-count/HUD alternatives. No scalar or
matrix allocation loss expands that support by itself.

## 7. Final assessment against WHITEBOARD

Full A's theoretical all-direction guarantee is real under strong assumptions.
The current proposal does not demonstrate those assumptions, necessary reference
quality, or superiority on the actual model. Its complexity is presently
**unjustified as the default training recipe**, chiefly for statistical/scientific
reasons rather than an insurmountable hardware cost.

Scalarization on individual joint functions is a defensible **first treatment**;
scalarization to one loss per large block is not an adequate substitute. Neither
version solves predictable nuisance or unobserved rare consequences. The five
WHITEBOARD obligations remain: relevance without semantic lists, coherent compact
chance, sparse-history retention, spatial retrieval, and decision value per unit
compute. The proposed comparison measures part of retention; the others cannot
be inferred from a better normalized loss.

Evidence: [results.json](results.json), [reference sensitivity](reference_sensitivity.json),
[actual component timing](prototype_timing.json), preserved source/protocol hashes
and frozen prediction caches. The whole first audit took2.70s, plus the separate
sensitivity/benchmark. CPU reader fitting is distinct from world training.

## Primary research consulted

* [Boots et al., HSE-PSRs](https://proceedings.mlr.press/r11/boots13a.html): observable future tests, interventions and distribution profiles.
* [Simon-Gabriel and Scholkopf, kernel distribution embeddings](https://jmlr.csail.mit.edu/papers/v19/16-291.html): characteristic kernels versus finite test-bank limitations.
* [Ledoit and Wolf, well-conditioned covariance estimation](https://doi.org/10.1016/S0047-259X(03)00096-4): high-dimensional inversion amplifies estimation error. This does not justify making an indefinite risk difference positive by fiat. Primary journal abstract and author page/PDF search excerpt inspected; PDF direct opening failed.
* [Sagawa et al., group DRO](https://arxiv.org/abs/1911.08731), §§2–3,5: minimizing empirical worst-group risk need not improve worst-group generalization. Their groups are example groups, whereas our proposal indexes test functions; it is a caution, not a transferred D4MJ theorem.
* [Ni et al., self-predictive state/history representations](https://arxiv.org/abs/2401.08898): expected successor representations, distributions and relevance grounding must remain distinct.

No paper is claimed to validate this specific proposed objective. No new novelty,
optimality, capacity-bound, rare-event or actor-performance claim is made.
