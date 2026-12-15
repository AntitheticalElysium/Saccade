# What can and cannot be proved

## 1. Separating state transition rate from independent observation noise

For a single stationary symmetric binary Markov chain written as signs S in
{-1,+1}, let Pr(S[t+1]!=S[t])=alpha, 0<alpha<1/2. Observe X[t]=S[t]E[t],
where iid signs E are independent of the entire state trajectory, with
Pr(E=-1)=beta, 0<=beta<1/2. For k>=1,

    C[k] = E[X[t]X[t+k]] = (1-2 beta)^2 (1-2 alpha)^k.

Proof: S[t]S[t+k] is the product of k independent transition signs; the two
independent emission signs contribute their squared mean. Consequently,

    1-2 alpha = C[2]/C[1],
    (1-2 beta)^2 = C[1]^2/C[2].

Thus the law of observations identifies alpha and beta within this family.
Two lagged correlations distinguish a persistent dynamics change from iid
observation corruption. This is not an identity for correlations pooled over
episode regimes, nor a finite-sample neural convergence theorem. At alpha=1/2
or beta=1/2, correlation vanishes and this identification fails. Temporally
correlated nuisance can be indistinguishable from state without extra evidence.

## 2. Generic delayed proper-prediction objective

Let H[t] contain only observations through t, B[t]=F_theta(H[t]), and choose a
query K independently with positive weights on a specified horizon set. Minimize

    L = E[-log q_theta(X[t+K] | B[t], K)].

For each history h and queried k, let p(h,k) be the true conditional law. The
population excess log loss equals E[KL(p(H,K)||q(B,K))]. Therefore a global optimum
with sufficient model capacity has q=p almost surely. Any two positive-probability
histories with different queried future laws cannot be merged into one state at
that optimum. This is a functional distinction: a noisy contradictory observation
with weak persistent evidence need not cause the same forecast update as sustained
evidence for a changed state. No hidden/noise label is required in the objective.

For binary Brier scoring, if two histories occur with equal conditional weights
and true probabilities p1,p2, merging them costs at least (p1-p2)^2/4. For BCE the
corresponding penalty is their positive Jensen-Shannon divergence. Unequal weights
give w(1-w)(p1-p2)^2 for Brier. The bound concerns that pair's conditional mixture;
multiply by its population probability for an unconditional bound.

The recurrent update must continue to support these forecasts as evidence arrives;
the loss does not require an unchanged internal vector or a particular named
latent coordinate. It also does not force unused capacity to remove every noise
bit. Preservation of predictive capability differs from compression/invariance.

## 3. Context changes the interpretation of the same surprise

With known previous state0 and a surprising observation1, regimes (.08,.02) and
(.02,.08) both assign surprise probability .0968. Their current hidden-state1
posteriors are .809917 and .190083; next-observation1 probabilities are .749917
and .250083. The conditional equal-weight merged Brier penalty is .062459.
These numbers assume the previous state and regime are known. They are a clear
witness of the importance of context, not the exact finite-history oracle for the
neural benchmark. The benchmark instead integrates all hidden states and unknown
regime using its observed history. Observed histories with identical current bit
but different pasts have different conditional forecasts, verified by enumeration.

## 4. Limits and counterexamples

* Two different hidden causes can produce exactly the same observation history.
  No observation-only learner or oracle can identify the realized cause perfectly.
* Unknown observation channels and temporally correlated noise can create
  observationally equivalent state/noise decompositions. No universal objective
  resolves that without assumptions, views, interventions or downstream evidence.
* Distant forecasts can forget a genuine fast state: C[k] tends to0. Removing all
  short lags is not automatically more selective or useful.
* One-step autoregressive log loss already identifies the entire observation
  sequence law at a realizable population optimum. Multiple horizons may affect
  finite-capacity learning, but no theorem here says they must beat one-step loss.
* Separate marginal forecasts do not identify joint stochastic coupling. The
  autoregressive law must be evaluated separately for coherent imagination.
* Without actions, rewards or multiple tasks, useful control abstractions and
  arbitrary future-goal relevance are not identified by this experiment.

This is a proof for a controlled family plus a generic proper-scoring argument,
not a novel universal theory or a proof that neural optimization succeeds.
