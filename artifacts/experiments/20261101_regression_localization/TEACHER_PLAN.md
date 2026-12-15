# Pixel-teacher mechanics, CPU diagnostic (declared before reading)

Evaluate the saved P1-F and beta checkpoint-10 perception/TSP/pixel heads on D1's 512 random dev frames, both gaze
policies. Use cached native predicted beliefs and exact corresponding replay pixels; no recurrence approximation,
model optimization, stochastic future, or cross-checkpoint module swap. CPU float32 is explicit; this is an objective
geometry diagnostic, not exact replay of mixed-precision training updates. Only labels used are evaluation strata.

On each world's SAME mean/scale/target tensors, compare squared error, ordinary detached-scale logistic NLL, and
the implemented detached-scale-weighted NLL. Record scalar loss and derivative wrt pixel mean, by day/night map,
HUD, and available rare content. A derivative wrt mean is not a parameter-gradient or Adam-update share.

Also decompose beta's scalar into its value above the best possible quantized-pixel likelihood at that fixed scale
and that likelihood's unavoidable floor. For interior bins the maximum mass has mean at the observed bin centre;
absorbing edge bins have infimum NLL zero. Subtract only this detached floor, so the mean gradient is EXACTLY
unchanged; verify this numerically. This is NOT a proposed training change or a claim that the shared harmonizer
caused the regression. It reveals any loss-value dependence of that balancer that is independent of the mean's
gradient, which must be separated from gradient-shape and nuisance effects before claiming a loss mechanism.

Report model normalization and sharing contracts: scale reads lighting and screen position, not object identity;
fovea reconstruction shares that scale and the mean decoder. No inference that every rare pixel is assigned its
own uncertainty, or that an observed scalar/gradient difference proves a full-run failure cause.
