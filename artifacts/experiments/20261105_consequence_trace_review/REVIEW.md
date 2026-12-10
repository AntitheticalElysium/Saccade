# Review of be525f12: consequence trace

2026-11-05. Reviewed the committed plan, research, 391-line trace, noise arithmetic,
reused information-probe/feature constructors, actual P1 objective/sampler,
installed Craftax rules, Dreamer 4 paper (including PDF Table 2), DIAMOND paper and
official config, JEDI paper/source, and Lin et al. No Stage B GPU measurement or
training intervention was launched. Claude's six committed files are unchanged.

**Verdict:** the question is worthwhile and more directly relevant to failed
coarse consequences than another generic mixer probe. Do not run the current
protocol as an attribution test yet: it contains a contaminated reader control,
mislabels a clipped diagnostic as training loss, and has a decision rule that
can diagnose a learning failure in an exact denoiser. The measurement can be
retained after those repairs and narrower interpretations.

## 1. Concrete control error: the last-frame arm includes prior memory

`trace.py:333-338` reuses `IPB.features` and slices an entire `IPB.FRAME` as the
"last frame + action" control. `IPB.FRAME` is 2,205 coordinates, comprising:

1296 periphery + 576 glimpse + 49 fixation + 8 lighting + reward/termination
(zeroed by IPB) + 17 previous action + **256 predicted belief** + 1 validity.

The belief block comes from `s1.conditioning_features`, which concatenates each
frame's features with `r['bp']`. It carries earlier history. The new
`e_embedding_action` arm contains the percept embedding and action but no such
prior belief. Thus c > e could be caused by extra history in c, not a projection
deficit. This is particularly consequential for the attack/cooldown population.

Required: construct raw-current-percept + action explicitly from p/g/v/fix, and
compare that against percept-embedding + the SAME action. Name a separate
last-frame-plus-prior-belief arm if desired. Do not call a negative MLP result
proof of lost information; the current R1 'lost at projection/Mamba' wording
contradicts its own one-sided-reader qualification.

For a *physical-direct-route* reader, also distinguish coarse p/v history from
glimpse history: factorisation prevents physical tokens from reading historical
glimpse tokens directly. An unrestricted raw feature reader is not automatically
an implementable physical route.

## 2. Pure-noise versus real-plus-noise does not isolate learning failure

`trace.py:183-205`, plan R2/R3. At finite sigma these are different input
distributions:

- Training marginal: X = Y + sigma * epsilon.
- Sampler start: X = sigma * epsilon.

Even the exact conditional-mean denoiser need not have the same mean prediction
under them. `check_interpretation.py` integrates an exact two-outcome Bayes
denoiser with Gaussian quadrature. There are no fitted parameters or GPUs:

| True outcome probability | separation / sigma | Mean on real+noise | Mean on pure noise | R2/R3 flags learning failure |
|---|---:|---:|---:|---|
| 0.15 | 1 | 0.150000 | 0.130052 | no |
| 0.80 | 2 | 0.800000 | 0.407937 | no (rho just above cutoff) |
| 0.80 | 3 | 0.800000 | 0.185561 | **yes** |
| 0.50 | 4 | 0.500000 | 0.034299 | **yes** |

These are counterexamples to a diagnostic implication, NOT explanations fitted
to F2. They show that a large 'leak' is insufficient evidence for under-training
or insufficient loss weight. Retain the exact production first-call assertion
and common-randomness sample tracing: they correctly measure what happens in the
deployed recipe. Interpret the gap initially as an initialization/input-
distribution sensitivity. Attribute conditional-mean miscalibration from the
real-plus-noise experiment with valid controls, not from the pure-noise gap alone.
Use measured consequence geometry/prior information to judge relevance of this
analytic mechanism rather than assuming the illustrative separation fits F2.

There is another qualification to the tower-property reference: it is exact for
a class and functional measurable from the denoiser's conditioning. Simulator
facts used to select rows, or subgroups defined by hidden cooldown, need not be
measurable from its noisy/learned conditioning. Conditional subgroup shrinkage can
then be appropriate even for an exact denoiser. A strong reader helps establish
predictability; it does not make that measurability an identity.

## 3. B4 is not the actual P1 objective

`trace.py:200-208` calculates squared errors using `M.denoised`, which calls
`clean_estimate` and clamps to [-3,3]. `M.denoise_loss` trains the **unclipped raw
network output** against the preconditioned target. Those errors differ whenever
the clamp activates. The plan notes the clean-context approximation, but not this
additional discrepancy.

Moreover, actual factorised P1 draws independent physical/glimpse sigmas, and
independently noises the history. B4 uses one sigma for all target parts and
context fixed at 0.1. The monitor profile used by `noise_profile.py` has those
same inference-context/shared-sigma limitations.

Required: keep B2 as inference instrumentation, and either measure B4 through
the actual raw-output P1 loss with its real noise/context distribution, or rename
it as a fixed-context, clipped inference diagnostic and stop using it to quantify
the training objective. If reporting the physical consequence's noise allocation,
separate physical and glimpse loss contributions rather than assigning the joint
monitor error profile to physical sigma alone. None of these requires retraining.

## 4. The research contains useful differences, but the headline is too strong

Verified against primary sources:

- DIAMOND Appendix C and official config use sigma_data=0.5, lognormal parameters
  -0.4/1.2; JEDI explicitly changes sigma_data to 1. Our preconditioning matches
  the latter. This halves sigma/sigma_data, **not the actual sampled absolute
  noise by itself**. Sigma_data is a preconditioning assumption, not an automatic
  measurement of the pixels'/tokens' standard deviation or task information.
- Dreamer 4 changes prediction/loss parameterization and uses shortcut training.
  Its cascade table really reports FVD 326 -> 151 for x-loss and then 102 for
  ramp weighting. This is video quality after other changes, not an isolated
  consequence-prediction experiment on Saccade.
- The three-step Euler schedule puts 95.8% of the first updated state on the
  first clean estimate (plus 4.2% of the churned noise). That is the interpolation
  coefficient, **not proof that 95.8% of the final semantic outcome is decided**:
  subsequent nonlinear calls can alter the result.
- The current lognormal puts approximately 2.78% of draws at/above the first
  production noise level. This is a real recipe fact.

The 80%/70% table is a *frozen-F2 surrogate reweighting*, not a measurement of
Dreamer 4's objective or our actual stochastic-context training loss. In
particular, it does not measure gradient norms or how much learning occurs in a
band. The profile has only eight monitor levels (maximum ~4.22), so the first-call
level ~6.67 and higher are extrapolated. The document declares extrapolation;
the short message should retain that qualification.

The 'D4' arithmetic also does not reproduce the whole shortcut training mixture:
the paper samples a step size and then a compatible signal grid, and uses
bootstrap targets on larger steps. A uniform continuous tau curve or a fixed
1/8 grid with ground-truth F2 error is a D4-style weighting illustration. For
example, if step sizes 1,1/2,1/4,1/8 are sampled equally and their reachable grids
are used, pure-noise mass is 46.875%, not 12.5%. The exact implementation/source
and finest-step versus bootstrap mixture must be named before calling a number
Dreamer 4's allocation.

Neither finite-noise EDM nor the departure from D4 is intrinsically an
implementation defect. DIAMOND and JEDI are counterexamples to that inference.
Lin et al. support examining training/start mismatch, not assuming its Stable
Diffusion failure is Saccade's measured cause.

## 5. The route perturbation is a stress test, not a clean route identification

R7's paired DO-minus-NOOP contrast is an improvement over interpreting any output
shift as lost evidence. However, setting all eight context frames to sigma 5
changes their distribution and their interaction with clean memory. The probability
that eight independent training physical sigmas all exceed 5 is about 2.4e-11.
The past-frame memory tokens remain clean inside the temporal cache too.

Thus a larger action contrast under this stress does not uniquely establish that
the usual direct context suppresses an otherwise correct memory prediction, or
that the clean memory route caused the training problem. Report sensitivity and
conditional interactions, and keep N3 causal attribution unresolved unless a
matched route-specific control supports it.

## 6. B0's threshold retains substantial information

sigma_star=|b-a|/2 corresponds to d'=2, not absence of information. With two
known isotropic Gaussian modes and equal priors, optimal classification is still
84.13% there (Phi(1)); just above it the signal is weaker, not gone. Rename this a
declared SNR threshold and report the continuous separation/sigma curve. Otherwise
the argument 'only these draws force prediction from memory' is too categorical.

## Recommended bounded revision

Keep one reviewed measurement, not a chain of speculative repairs:

1. Fix the B1 inputs and one-sided wording.
2. Distinguish actual raw P1 loss allocation from fixed-context inference error.
3. Retain first-call/production tracing; add the analytic exact-field control
   and use it to prevent R2/R3 from declaring undertraining automatically.
4. Retain R7 descriptively; do not elevate it to a unique route-competition cause.
5. Perform one real GPU batch smoke after the F2.1 queue is free, including
   first-call parity, instrument controls, host/GPU peak memory and time. Reuse
   recomputed NOOP inputs between noop and noop_ctx5 to avoid duplicate full-prefix
   Mamba runs. The one-hour estimate per world is not qualified by a CPU smoke.

Stage C/noise-training changes still need their own separating design and user
approval. Stage B can localize model behaviour without proving why training
produced it, or promising that a D4-style loss would fix it.

## Primary sources

- [Dreamer 4](https://arxiv.org/abs/2509.24527), equations 4/7/8, PDF Table 2.
- [DIAMOND](https://arxiv.org/html/2405.12399), Appendix C;
  [official config](https://github.com/eloialonso/diamond/blob/main/config/agent/default.yaml).
- [JEDI](https://arxiv.org/html/2605.13013v1), Appendix B and Table 2.
- [Lin et al.](https://arxiv.org/html/2305.08891v4), finite terminal SNR and sampling-start mismatch.
