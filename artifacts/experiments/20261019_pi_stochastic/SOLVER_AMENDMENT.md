# Pre-training solver verification

2026-10-19, before feature extraction or optimization. The registered18step Heun solver gives standard deviation .5281
for an exact conditional-Gaussian denoiser whose true std is .5, failing the predeclared≤.025 absolute moment tolerance.
With identical noise,32steps gives .5083 and64steps .5023. Preserve the failed18step check. Use32steps (63denoiser calls)
for this experiment, the cheapest tested value passing the independent analytic control. No DEV data/model result was
used. Loss, head, budget and scientific outcome gate are unchanged; report the added sampling cost.
