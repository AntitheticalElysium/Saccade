# What was already established, and why the loss still deserves its direct test

2026-10-19. The user's challenge is correct: the recommendation to park ObjectiveA
on the failed finite-reference history gate was too strong. Another general
demonstration that Mamba holds information is not the missing experiment.

```mermaid
flowchart LR
    E["Raw: relevant visual facts are decodable"] --> B["Mamba: some action consequences and historical facts are accessible"]
    B --> P["Loss allocation: scalar regret versus normalized mean, directly tested"]
    B --> O["Emission: graded information can be suppressed"]
    O --> R["Recursive imagination: consequential fidelity remains inadequate"]
    C["Chance operator: output support restricts new content"] --> R
```

## Verified existing evidence

- NOTEBOOK R54b: anchored label-free heads on PI belief give immediate within-root
  escape-consequence AUC .711/.697 at the two seeds. Their multihorizon risk ranking
  exceeds native PI rollout ranking by .110 [.052,.169] and .077 [.019,.134]. The
  earlier unanchored ridge failed; the anchor was a documented post hoc correction.
  This is direct evidence of useful action-conditioned information before native
  emission, not a guarantee of all counterfactual effects or all calibrated outcomes.
- The independent PI-localization experiment: uncompressed belief health-decrement
  AUROC .915/.904 versus .800/.861 from native emission/readout; drink .635/.645
  versus .546/.561. Food remains .542/.576, and belief heads do not beat refitted
  emission readers on overall resource squared error at both seeds. This supports
  partial accessibility and a downstream mismatch, not an all-information ceiling.
- E17, a different earlier Mamba lineage: same-slot age6–15 terrain capture rises
  .2469/.2788 with window15 versus5. Fixed-clock older-visual interventions show
  gains .3636/.3358; resetting SSM each step reduces them to .000437/.000567.
  Genuine older-history use is established there. Moved-slot benefits remain
  unresolved; this is not proof that current PI knows every hidden phase/location.
- R55 identifies nuisance-heavy Raw target geometry; it does not measure PI's
  actual optimizer allocation. R68 finds no consequence improvement from the
  tested patch-trained encoder and worse matched persistence/motion despite
  similar static zombie AP (.987 Raw versus.986 MoP).

## What I inferred incorrectly

The recent gate tested whether one finite RFF reference extracted an average
H4/history advantage on a particular89-root panel. It did not train scalar regret,
did not supersede the earlier positive belief/memory results, and did not identify
which training objective is better. The frozen-feature numerical discrepancy was
subsequently ruled out as a sufficient explanation for that gate failure.

The proper response is a cautious, direct loss comparison with fixed references,
not treating the reference assay as a verdict on the loss. The failed original
gate remains in the record; the followthrough is explicitly exploratory and
prospectively specified before new model/readout outcomes.

## Encoder versus objective

A better encoder could improve invariance and feature geometry. It is not an
evidence-backed substitute for changing predictive allocation in the current
pipeline: relevant input facts and some predictive belief facts are already
accessible, while generation/reading/recursion fail. Choosing which invariances
and distinctions the encoder learns also requires an objective/data signal.
Encoder training and objective design are therefore coupled choices, not separate
answers to relevance. R68 rules out its tested recipe, not all encoder learning.

A loss change also cannot expand a swap-only chance operator's support by itself.
Learning to retain/use information, sampling it correctly, maintaining it during
recursion and benefiting decisions remain distinct empirical requirements.

## Concrete experiment now

The existing scalar-versus-normalized candidate is being tested on the actual
finite-capacity PI input projection/Mamba, both parents, at1000valid updates per
arm, fixed15-history data and common held-out readers. Raw stays frozen to isolate
the objective. No more learned reference fitting or full-matrix machinery.

During the initial attempt, a real calibration defect was diagnosed: penalizing
the history-blind intercept made unconditional RFF offsets look like predictive
skill. Corrected centered-ridge algebra removes the repeatedly selected artifact
functions;7379 tests remain. The same fixed FIT mean/sqrt(V) prediction coordinates
are now used in both arms, without a Raw/state-dependent bypass or learned capacity.
The old partial attempt is preserved and excluded from the valid comparison.

In these coordinates, the selected regret loss is standardized squared error
times V/skill. This factor has median1.1168,95th percentile1.6258 and maximum3.3941
on the corrected support (qualification bounds it by20). The initial extreme
absolute-offset conditioning is removed without altering the intended physical
proper-risk formulas. This is not a claim about eventual native performance.

Fresh common readers, independent of the trained heads, test native action-effect
and historical accessibility, with parent and real-future controls. An auxiliary
head improvement alone is not success. A positive earns further investigation;
a negative is a bounded result for this bank/reference/optimization recipe, not
evidence that all needed information is absent or that full-matrix complexity is
the automatic next step. No native imagination or actor improvement is asserted.

Sources: NOTEBOOK R54b, E17 completed endpoint review and recurrence lesions;
`20261019_pi_failure_localization/REPORT.md`; R55/R68; this directory's
`FOLLOWTHROUGH_PROTOCOL.md`, `CORRECTION_03.md`, and preserved source-bound artifacts.
