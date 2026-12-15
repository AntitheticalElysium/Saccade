# Numerical equivalence in the pre-training mechanics check

2026-10-19, before campaign training. The first check required bit-identical short-history gradients despite the protocol
requiring numerical matching. Loss, statistics, native inputs and initial weights are bit-identical; the largest gradient
difference is 2.18e-10. Retain that failed assertion/log. Use the already registered 1e-6 numerical equivalence bound for
gradient comparison as well as resume parameter comparison; record the actual difference. The short path delegates to
the original loss and input code without a new equation. No objective, threshold on scientific outcomes or data is changed.
