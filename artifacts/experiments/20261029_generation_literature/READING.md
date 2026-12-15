# What the source papers say about the generation failures

2026-10-29. Read-only paper/source audit; no model or recipe changes and no new training.

The core sources were read at the methods, relevant experiments/ablations, limitations and algorithm/hyperparameter
appendices. Dreamer 4's PDF was used because the HTML extraction omits its full design ablation; Table 2 was also
visually checked. Local JEDI LaTeX was checked alongside its paper. This is not a claim to have verified every proof
or reproduced any paper's benchmark.

## Paper evidence and its limits

### DIAMOND — arXiv 2405.12399v2

Sections 2.3 and 5.2, Figure 4, Appendix L and section 8 are directly relevant. A single denoising prediction is a
conditional mean; multimodal alternatives can therefore produce an observation outside the real distribution.
Iterative sampling resolves the Boxing example. Appendix L compares three versus one step: Boxing return falls
from 86.9 to 41.9; the one-step arm uses one seed. The default three steps are empirical, not a calibration theorem.

Our inference: this anticipates the family of averaging/sampling concerns. It does not establish our conditional
death rates or prove that three steps transfer to a differently learned representation.

[Paper](https://arxiv.org/html/2405.12399#S5.SS2)

### EDM — Karras et al., NeurIPS 2022

Sections 2–5 distinguish an ideal denoiser from its neural approximation and numerical integration. Section 3 studies
discretization and Heun corrections. Section 4 reports that stochastic corrections can remove details and cause
color drift with practical denoisers; settings need model-specific choices. Section 5 motivates concentrating
training on intermediate noise levels. The paper therefore explicitly studies interactions between learned
denoising and sampling quality.

Our inference: sampler sensitivity is expected to be measurable, and more steps/noise need not deliver monotonic
semantic improvement. This does not make a measured high-noise mean a universal ceiling on all generated event rates.

[Paper, sections 3–5](https://papers.nips.cc/paper/2022/file/a98846e9d9cc01cfb87eb694d946ce6b-Paper-Conference.pdf)

### Dreamer 4 — arXiv 2509.24527v1

Section 3.2 trains a step-size-conditioned shortcut objective for four-step generation. Section 4.4, Table 2 and
Figure 8 measure the fast-generation trade-off. In the cascade, ordinary diffusion forcing goes from FVD 306 at
64 steps to 875 at four; adding the shortcut model gives 329 before subsequent changes. Sections 4.2 and 6 also
acknowledge unclear/changing inventory and limited memory. These are generation/task results, not our event-rate metric.

Our inference: its architecture is not, by itself, evidence for fast inference under an ordinary denoising objective.
M0 deliberately borrowed the backbone but deferred the shortcut objective.

[PDF, printed pages 13, 15–16 and 18](https://arxiv.org/pdf/2509.24527v1)

### JEDI — arXiv 2605.13013v1

Sections 3.1–3.2, 4.4, 5 and Appendix A.3/B are the closest source. Its table specifies three Euler steps and
churn=1 only for stochastic experiments. It uses learned spatial latents, output clamping and random switching to
denoised context; switching/clamping ablations affect performance. Its limitations explicitly distinguish the
information-bottleneck motivation from an optimization guarantee. Its empirical evidence is online RL performance,
not a conditional death/rare-event calibration audit.

Our inference: three-step latent diffusion can work. It is not intrinsically invalid, but JEDI does not validate
M0's different conditioning, normalization, losses and offline dataset.

[Paper](https://arxiv.org/html/2605.13013v1)

### Self Forcing — arXiv 2506.08009v1

Sections 3.2–3.3 and the ablations explicitly address the gap between real-context training and generated-context
deployment. They train self-generated rollouts and compare complete video distributions using DMD, SiD or GAN losses.

Our inference: this supports investigating rollout robustness. It cannot explain the whole current failure because
our deficit already appears one step after real histories. Our proposed P2 energy-score objective is an adaptation,
not one of that paper's validated losses.

[Paper](https://arxiv.org/html/2506.08009v1)

### The minority-generation papers cited in PLAN.md

Um et al., section 3.1, demonstrate minority attributes disappearing from posterior-mean denoising at high noise.
Qin et al. study poorer quality/diversity in tail classes under class-imbalanced image training. Both motivate
investigating rare content. Their minority-guidance/class-balancing objectives are not guarantees of calibrated
conditional world-event frequencies. Deliberately increasing rare samples is a different goal from predicting
their correct probability.

[Um et al.](https://arxiv.org/html/2301.12334#S3.SS1),
[Qin et al.](https://arxiv.org/html/2305.00562)

## What M0 actually borrowed

The active recipe in `saccade/m0.yaml:81` and `saccade/model.py:416` / `:445` is a combination:

| Choice | Provenance and current implementation |
|---|---|
| Latent denoising and three Euler calls | JEDI supplies the precedent; our percept has separate periphery, glimpse and lighting blocks. |
| Transformer and per-frame noise | Dreamer-4-style backbone and diffusion forcing; no shortcut/bootstrap objective or requested-step-size input. |
| Noise training/preconditioning | DIAMOND/EDM-style raw-output regression and noise settings. |
| Sampling equations | EDM-scaled initial noise and evaluation at the churn-adjusted noise level; order-one integration. |
| Conditioning | Our Mamba belief plus recent context; not JEDI's four-frame latent stack alone. |
| Representation training | Our grounding heads and per-token LayerNorm/tanh; not an unchanged copy of JEDI or Dreamer 4. |
| Self-generated conditioning | JEDI switching was explicitly dropped in CURRICULUM section 2; P2 is planned but unrun. |

The currently published DIAMOND code initializes unit noise and evaluates the first denoiser at the unadjusted sigma;
NVIDIA EDM uses sigma-scaled noise and the churn-adjusted sigma. Our audit already documented the difference on 10-27.
These code paths are not identical references. Their existence does not make our stated EDM implementation a bug or
prove which would work better here.

[DIAMOND sampler](https://raw.githubusercontent.com/eloialonso/diamond/main/src/models/diffusion/diffusion_sampler.py),
[NVIDIA EDM sampler](https://raw.githubusercontent.com/NVlabs/edm/main/generate.py)

## What this establishes for our diagnosis

The literature anticipated several relevant mechanisms: ambiguous conditional means, numerical sampling errors,
model-dependent stochastic correction, and generated-context exposure bias. The core sources do not supply a
demonstration that our combined recipe preserves the correct conditional frequency of health changes and death.

The current one-step error therefore needs its own evidence. The papers do not identify its training cause, clear
all memory/conditioning, prove that missing switching caused it, or select a fix. Their calibration/quality/return
metrics must not be treated as interchangeable. A toy exact-field result is evidence about that sampling system;
it does not establish the probability mass held by the learned field in M0.

For source identity, the pinned local PDFs read were:

- `third_party/papers/2605.13013v1.pdf`: SHA256 `f78f2d417cbd156a859a204773e0efe010bf35b8174530c4fcacc5d7c1421c81`.
- `third_party/papers/2509.24527v1.pdf`: SHA256 `8655cce4bf12ce6210f6694f83c1a723c7acd7579214ca3ebc57c4394d0b1aeb`.

The paper lock's known JEDI title typo was not edited. Canonical `saccade/` source/design were left untouched.
