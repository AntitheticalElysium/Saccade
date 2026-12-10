# Which claim survives dimension, and which does not?

1. For any normalized distribution q(Y|b) and finite true conditional law p(Y|h),
expected excess log score is E[KL(p||q)]. This identity is dimension independent.
Representations must preserve differing queried laws at a realizable optimum.
It neither supplies finite-data/optimization guarantees nor decides which future
observable should count as a nuisance.

2. Exact compression counterexample. Let S be a fair decision-relevant bit and
N1..Nm independent fair static distractors. Observe all of them. The next signal
is S'=S xor B, with independent B~Bernoulli(.1); the distractors persist unchanged.
Let the downstream decision be to guess S', earning1 for a correct guess. Keeping
S permits90% expected success; keeping only N1 permits50%.

Restrict the belief to at most1bit of information. For a proper JOINT future score,
the maximal possible reduction of uncertainty is I((S',N);Z)<=H(Z)<=1bit. Z=N1
attains the upper bound exactly. Thus encoding only a nuisance is globally optimal
for future-observation prediction, despite losing the valuable decision distinction.
Z=S reduces predictive entropy by only1-h2(.1)=.531004bits. For the sum of marginal
proper scores the same result holds: independent future coordinates give
sum_j I(Yj;Z)<=I(Y;Z)<=H(Z), again attained by N1.

There may be multiple optimal nuisance encodings. This is an existence
counterexample to an intrinsic preference for consequential information, not a
claim that every optimizer must fail. A soft compressor that preserves ALL future
observation laws cannot discard N1 at all: it really changes those laws.

3. Without task/observation-channel structure, relabelling a persistent variable
as appearance versus physical state can leave the observable process unchanged.
No passive prediction objective universally identifies that semantic distinction.
Valid paired views add information; they are assumptions to establish, not facts
inferred merely because a pair is adjacent in time.

4. The learned scaling experiment has a32-real-coordinate GRU, not a1-bit belief.
Its outcome is empirical and need not match this bottleneck construction. The
counterexample proves a limitation of the generic claim; the neural experiment
checks one practical instance of competing targets at a fixed budget.
