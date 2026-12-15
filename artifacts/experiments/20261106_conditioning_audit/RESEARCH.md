# Primary-source checks of the proposed explanation

2026-11-06. This is a falsification audit, not a recommendation to import an entire image-generation recipe.

## What a first denoiser estimate means

For squared-error denoising, the population optimum is the posterior mean
`D*(x_sigma, c, sigma) = E[x_clean | x_sigma, c]`. It is not a complete generated outcome or an event-probability
head. At high noise the estimate can be intermediate even when iterative sampling correctly produces distinct
modes. The score/ODE, its initial distribution, and subsequent denoiser evaluations collectively determine final
frequencies. Thus correlation between a first projected mean and the final event rate is not a localization proof.

Source: [EDM, Karras et al., NeurIPS 2022](https://papers.nips.cc/paper_files/paper/2022/file/a98846e9d9cc01cfb87eb694d946ce6b-Paper-Conference.pdf),
Fig. 1, Eq. 2 and the sampling discussion. The original uses sigma_max=80 with sigma_data=.5, illustrating that
successful continuous/variance-exploding-style implementations need not literally reach infinite sigma; the
initial marginal needs to be approximated sufficiently well. That number is not a portable prescription for our
learned latents.

Our exact two-atom conditional-mixture counterexample (CPU.json) has a true rare-branch probability .1, produces
.10184, and has initial-noise AUC 1 for branch selection. Its first posterior-probability estimate stays around
.095-.105 on 98% of initial samples. This refutes the proposed rule that noise predicting a branch diagnoses
under-conditioning, or that a blended first estimate is itself a failure. It does not exonerate F3's incorrect rates.

## Finite-start mismatch is plausible, but not equivalent to all conditional failures

[Lin et al., 2024, Common Diffusion Noise Schedules and Sample Steps are Flawed](https://arxiv.org/html/2305.08891v4)
identifies a mismatch between residual data signal during terminal training and a pure-noise inference start,
including an effect on brightness. Its zero-terminal-SNR training recipe is formulated in variance-preserving
coordinates. Raising the start of a frozen finite-sigma EDM sampler neither recreates that training recipe nor
proves which learning incentives caused the model's current behavior.

[Everaert et al., 2023, Exploiting the Signal-Leak Bias](https://arxiv.org/html/2309.15842v2), Section 3.2,
explicitly distinguishes the existence of residual signal from a practically significant bias: what matters is the
training/inference distribution mismatch. Their examples include inference-time initialization changes, without
retraining. This supports testing an inference lever and contradicts the prior exclusion “not the sampler.”
An analogy with pixel brightness is not yet a measurement of the global mode in Saccade's normalized token space.

For a fixed pair separated by distance d with isotropic additive Gaussian noise sigma, equal-prior discrimination
has accuracy Phi(d/(2 sigma)). d≈29 makes the pair very distinguishable at 5, but still roughly 77% distinguishable
at 20. This is a two-point, same-background ideal discrimination calculation, not a real reader benchmark or a
measurement that the trained denoiser reads the signal. It cannot justify a claim about 99% of actual gradient
pressure, especially with F3's x-space weighting.

## Conditioning and guidance are distinct

[eDiff-I, Balaji et al., 2022](https://arxiv.org/html/2211.01324v2) measures strong text-conditioning influence early
and weaker influence later in image generation. It motivates noise-dependent capacity/training analysis; it does
not establish that the very first call alone determines every consequence in F3.

[Applying Guidance in a Limited Interval, Kynkaanniemi et al., NeurIPS 2024](https://arxiv.org/html/2404.07724v2)
finds high-noise guidance can harm diversity; its ideal-denoiser example also illustrates that a perfectly modeled
conditional distribution need not benefit from CFG. Guidance changes the sample distribution rather than being a
universal correction that preserves calibrated event frequencies. FID gains are not proof of accurate rare risks.

## History guidance is not categorically untestable without binary dropout

[History-Guided Video Diffusion, Song et al., ICML 2025](https://arxiv.org/html/2502.06764v2), Sections 4-5 and
Appendix A.6-A.7, obtains flexible conditioning using independently noised frames rather than binary history
dropout. It explicitly discusses causal implementations and additional conditioning channels. Therefore “no
conditioning dropout, so no history-guidance test is possible” is too strong.

F3's independent context noise gives a basis for testing *visual-history* dependence. Its always-clean Mamba
memories mean that masking frames does not create a truly unconditional model: memories still contain the history.
The finite noise cap also leaves residual visual information. Any proposed guidance branch must specify exactly
what it conditions on, instead of zeroing memory and calling the result a trained unconditional estimate.

The same paper reports overly static/copying videos at large vanilla history-guidance scales. This is relevant
because our count failure is already copying: making outputs more history-consistent might help sleep while
worsening changes. No guidance test is launched in this audit; the bounded sampling/first-call experiment comes
first, and the user gets the results before further intervention.
