# Closest prior art and checked boundaries

Five primary manuscripts archived in sources/, with URLs and PDF/text digests in
source_archive.json. Reading focused on objectives, theorem assumptions, learning
procedures and the experiments relevant to this question, not every appendix.

| Primary source | Established connection | Important boundary |
|---|---|---|
| [Venkatraman et al., Predictive-State Decoders, NeurIPS2017](https://proceedings.neurips.cc/paper/2017/file/61b4a64be663682e8cb037d9719ad8cd-Paper.pdf) | Sections2–4: attach a future-statistics decoder to learned recurrent states; optimize the original loss plus an auxiliary future-prediction term. GRU/LSTM filtering, imitation and RL experiments. | Their reported simple decoder predicts first moments with squared loss. Their own horizon/weight sweeps include worse-than-baseline settings. This is strong neural precedent, not a guarantee of unique physical factors, iid-noise rejection or universally beneficial delay. |
| [Downey et al., Predictive State Recurrent Neural Networks, NeurIPS2017](https://proceedings.neurips.cc/paper/2017/file/2bb0502c80b7432eee4c5847a5fd077b-Paper.pdf) | Introduction/Sections3–4: state as predictions of future features, statistically motivated two-stage-regression initialization, then BPTT refinement. | Their architecture/initialization differ from our ordinary randomly initialized GRU. Consistency of a PSR learning procedure is not a convergence theorem for our SGD run. |
| [Hsu, Kakade and Zhang, A Spectral Algorithm for Learning Hidden Markov Models, COLT2009](https://www.learningtheory.org/colt2009/papers/011.pdf) | Conditions1–3, observable representation, Theorems6–7: learn observable sequence/conditional distributions with sample guarantees under spectral and positivity assumptions. | The elementary theorem is not directly applicable to our two-symbol/four-hidden-state static-regime mixture: observation-column rank and strictly positive cross-regime transitions fail. Our explicit moment argument is separate. |
| [Lehtinen et al., Noise2Noise, ICML2018](https://proceedings.mlr.press/v80/lehtinen18a.html) | Section2: corrupted training targets can preserve the population regression solution when the relevant conditional target expectation is unchanged; actual learned image-restoration experiments. | Not a temporal state-persistence theorem. Binary corruption here is not an unbiased clean-bit target: E[X given S] is attenuated. Our BCE predicts the noisy future law, not a clean bit via their theorem. |
| [Batson and Royer, Noise2Self, ICML2019](https://proceedings.mlr.press/v97/batson19a.html) | Definition and Propositions1–2: conditional noise independence plus a predictor that excludes the target's own noise permits self-supervised denoising risk comparisons. | Unbiasedness and conditional independence are essential. Correlated lighting or arbitrary observation channels do not automatically satisfy these assumptions. |

Our formula is a conventional strictly proper predictive score with delayed
queries; the controlled HMM and explicit tests make the assumptions auditable.
Neither that formula nor the broad idea of learning memory through future
prediction is claimed as novel. This targeted search establishes close precedents;
it is not an exhaustive priority search for every version of this exact benchmark.
