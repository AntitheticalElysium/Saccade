# Focused primary-source notes — 2026-10-19

These sources inform separating experiments; none supplies a demonstrated repair for our PI checkpoints. Local
measurements take priority over architecture analogies.

- [LongMamba, Zhang's context-scaling study](https://github.com/jzhang38/LongMamba): contrasts longer-context fine-tuning
  with delta rescaling; the unscaled longer-trained baseline beats the rescaled version in that language experiment.
  Its proposed sequential carry training preserves document order and reports instability in the preliminary version.
  Transferable design point: train at the intended history length and keep temporal order. It does not demonstrate
  spatial correspondence or Craftax consequence fidelity.
- [LongMamba, Ye et al., 2025](https://arxiv.org/html/2504.16053v1): a distinct, training-free method with the same name.
  Classifies channels and filters state updates using thresholds calibrated on TRAIN sequences. It is not evidence that
  our problem is fixed by a named replacement module. Skipping updates in a physical clock task would itself require
  elapsed-time tests; we have not applied it.
- [Stuffed Mamba](https://arxiv.org/html/2410.07145v2): measures state over-retention and failure beyond trained lengths,
  including failure on recent retrieval. Its diagnosis differs from an assumption that every long-context failure is
  forgetting. For our study, separate in-distribution longer-context training, inference extrapolation, and same-weights
  history-reset controls. No state-size or decay modification follows without our own measurements.
- [Long-Context State-Space Video World Models](https://arxiv.org/html/2505.20171v1): combines block-wise causal scanning
  with local attention and evaluates retrieval after viewpoint changes separately from general video quality. Its video
  diffusion/VAE recipe differs from ours. The relevant experimental discipline is to measure spatial retrieval, not infer
  it from a longer sequence or better next-frame loss. The existing E18 read-address defect remains our local evidence.
- [Self Forcing](https://arxiv.org/html/2506.08009v1): uses generated contexts and holistic distribution matching, with
  gradients truncated through cached prior frames. Its practical teacher/critic infrastructure is substantial. Merely
  regressing a stochastic imagined branch onto a different factual future is not this recipe. Local R21/E8 negatives
  therefore constrain those tested recipes, not all distribution-level self-fed training.
- [PlaNet](https://planetrl.github.io/): latent overshooting matches multi-step priors to informed posteriors, stopping
  posterior gradients at longer distances. The useful distinction is distribution consistency versus treating one
  stochastic factual continuation as the unique correct imagined continuation. Our PI operator is not a PlaNet posterior.
- [Stochastic MuZero, authors' explanation](https://www.julian.ac/blog/2022/05/15/planning-in-stochastic-environments-with-a-learned-model/):
  separates afterstates and chance, infers codes from future observations for training and learns a prior for inference.
  Its state is value-equivalent; it does not establish preservation of an observation-level mob census or spatial scene.
  A learned chance variable must be assessed through its downstream joint outcomes, not its existence or entropy alone.
- [JEDI](https://arxiv.org/html/2605.13013v1): learns reconstruction-free latents through conditional denoising and
  reward/termination prediction, with future-target stop-gradient, output clamping and random switching of conditioning
  source. It demonstrates that direct point prediction is not the only reconstruction-free objective. It is not a
  low-cost, controlled swap into PI: latent learning, sampling and training exposure differ. Any residual-generator test
  here must hold representation/belief/data fixed and test persistence, arrivals and consequences together.

No new architecture or world training was launched on the basis of this reading. The next empirical memory question is
whether matched longer-context training learns history dependence; the stochastic question first asks what probability
information is already accessible before the native sampler.
