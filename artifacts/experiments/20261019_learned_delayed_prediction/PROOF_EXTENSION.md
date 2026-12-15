# Population identification for the actual two-regime mixture

This strengthens PROOF.md without changing any pinned training source or claim
about finite-sample optimization. Assume the same iid emission noise, symmetric
stationary chains, two distinct positive q_i=1-2 alpha_i, positive
A_i=(1-2 beta_i)^2, and **known equal episode mixture probabilities**. All rates
are below1/2. Hidden regime labels need not be observed.

The pooled nonzero-lag correlations obey

    C_k = .5 A_0 q_0^k + .5 A_1 q_1^k,  k>=1.

Let s=q_0+q_1 and p=q_0 q_1. Then C_(k+2)=s C_(k+1)-p C_k. Solve

    [ C2  -C1 ] [s] = [C3]
    [ C3  -C2 ] [p]   [C4].

Its determinant is C1 C3-C2^2 = .25 A0 A1 q0 q1(q0-q1)^2 >0.
The roots of z^2-s z+p recover q0,q1 up to permutation. The invertible two-by-two
system C1=sum(v_i q_i), C2=sum(v_i q_i^2) then recovers v_i=.5 A_i. Thus
alpha_i=(1-q_i)/2 and beta_i=(1-sqrt(2 v_i))/2 are identified up to regime
permutation from the observation law. An independent four-state transition-matrix
calculation in supplemental_controls.py checks these moment identities numerically.

This result would require more evidence if mixture weights were also unknown:
these moments alone confound weights and emission amplitudes. It also becomes
ill-conditioned as the q_i approach each other. Our actual finite TRAIN-only
moment inversion is preserved as a failure of accurate parameter estimation,
despite exact population recovery. The learned GRU was neither given nor trained
with this inversion, and its near-optimal forecasts do not establish accurate
recovery of these physical parameters or unique latent coordinates.

Independent emission noise and model-family assumptions are doing essential
identification work. Generic delayed prediction cannot infer which temporally
correlated visual factor is irrelevant to unobserved future tasks.
