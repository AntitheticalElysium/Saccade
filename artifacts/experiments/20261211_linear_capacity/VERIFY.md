# Reproducing the mathematical note

The note and both verifiers are standalone. They use Python 3 and NumPy. The Saccade model and its data are unnecessary.

1. Run `python certificate.py`. It constructs the finite-field value bases from v1 Appendix B, verifies the geometry, computes the worst score gaps over all allowed bindings by extending Appendix A, and cross-checks the oracle against direct enumeration on two small fixtures.
2. Run `python witness.py`. It constructs the actual 256-by-256 Hebbian state for the 320-key example and verifies its attaining margin. The output includes the entire assignment, a perturbation that reaches a tie for that pair, and an exhaustive small-simplex check.
3. Compare the files under `run/` with `expected/`. The pentagon and icosahedron decimal entries may differ at floating-point roundoff across machines. The 320-key witness uses dyadic entries and gives exactly 0.0625 in the dense forward pass.

The zero/negative values under repeated labels concern a fixed candidate vocabulary with unused labels still available. The permutation-only guarantees in Guo et al. remain intact. The upper bound for exact output-normalized recovery and the pentagon and icosahedron examples came from the supplied companion analysis. The bounded-reuse construction combines finite-field incidence keys and the paper's real mutually unbiased bases.

Primary sources are linked in the PDF. No publication-priority claim is made.
