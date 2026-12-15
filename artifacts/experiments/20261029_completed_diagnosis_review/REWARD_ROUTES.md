# What P1 reward supervision teaches

2026-10-29. Read-only clarification of the implemented P1 training graph, prompted by the user's question about
whether reward heads should force small consequences to be predicted. No optimizer step or model/recipe change.

## Verified graph

In saccade/train.py:117-130, the real frame is encoded as Pc. Denoising uses stop-gradient frame inputs/targets,
plus differentiable memory from the predicted belief. In :143-147 the outcome heads receive the predicted belief
and `emb = model.belief.percept_embed(Pc)`, the embedding of the REAL successor percept. The reward and continuation
losses do not consume a denoiser output. They update perception, belief and outcome-head parameters, but not
denoiser parameters directly. The shared perception/belief path can affect generation indirectly over training.

During imagination the chain is different: the denoiser samples a successor percept, then the outcome heads read
that generated percept. Accurate outcome recognition on real successors therefore does not certify the resulting
prior-predictive reward/death distribution. This graph is declared in STEP_SPEC.md sections 2-3 and covered by the
existing gradient-route test in saccade/tests/test_m0.py.

## Runtime wiring check

Loaded the trained checkpoint-10 weights, selected four real frames using the canonical data streams, and evaluated
canonical `train.p1_losses` on CPU with the reference Mamba recurrence. Took autograd derivatives of reward plus
continuation loss. This is a graph-dependency check, not a learning or architectural ablation.

| Module | Parameter tensors connected to reward + continuation loss | Gradient L2 |
|---|---:|---:|
| Perception | 22 / 22 | 0.61272 |
| Belief | 60 / 62 | 0.22417 |
| Denoiser | 0 / 93 | 0 |
| Outcome heads | 10 / 10 | 0.13916 |

Some connected outcome gradients are zero in this particular batch; connectivity and numerical nonzero gradient
are distinct. The result does not quantify the typical strength of these routes or prove the cause of poor
generation.

## Reward coverage

Installed Craftax-Classic game_logic.py:1694-1700 computes newly unlocked achievement count plus 0.1 times the
health change. Collecting wood (:203-205) and drinking (:311-314) set persistent achievement flags. Repeating either
action after its achievement is unlocked need not yield immediate reward. Correct immediate reward prediction is
therefore not sufficient to enforce every inventory or drink-level change, including changes important later.

## Interpretation

A small loss share is expected bookkeeping when few coordinates change on few frames; it is not by itself evidence
of a broken objective or its causal role in the observed failure. Reward heads can preserve useful features in the
representation without directly supervising the generator to emit those features at the right future time.

JEDI's equations 6 and 9 likewise distinguish latent diffusion generation from reward/end prediction on encoded
real latents; DIAMOND section 3.2 uses a separate reward/end model. Published precedent supports this factorization,
not a guarantee of consequence calibration for M0.

- https://arxiv.org/html/2605.13013v1
- https://arxiv.org/html/2405.12399#S3.SS2
