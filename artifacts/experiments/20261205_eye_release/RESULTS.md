# Independent qualification of a conservative gaze update

The existing current-only eight-block gaze computation is the reference. Initialize its original learned head and preserve the visual output weights. The update lives in its existing last-layer reward weights. Fit a target distribution formed from the original look probabilities and matched predictive gains. Both heads use the same runtime code, features and 20% uniform floor. There is no inference-time scene classifier in the candidate. The training strata affect the policy target only.

The broader collection added 336 real TRAIN episodes, one full 49-look reward-credit query per episode, including 225 negative outcomes. Combining this with the archived tape gives 1,009 scenes and 391 negative outcomes. Joint visual targets are observed on the archived tape. Strength and retention are chosen on validation. The locked candidate's validation differences are +0.000272 reward nats on negative outcomes and +0.00000034 visual nats on ordinary scenes. There are no claimed gains from the teaching fit itself. The release check uses 192 new negative anchors and 96 new ordinary episodes. The candidate was retained exactly across a correction to the evaluation batch assembly for different episode lengths. [Data and strength selection](run/fit.json)

| Paired difference against the original eye | Episodes | Mean in nats | 95% episode interval |
|---|---:|---:|---:|
| Rare reward, same acquired history as the original eye, exact over last look | 192 | +0.000390 | [+0.000121, +0.000709] |
| Rare reward, each eye's own acquired history, exact over last look | 192 | +0.001885 | [−0.000439, +0.004174] |
| Rare reward, each eye's own acquired history and realized last look | 192 | −0.001305 | [−0.005472, +0.002700] |
| Ordinary future visual score, each eye's own acquired history | 96 | −0.000009 | [−0.000705, +0.000689] |

The update makes measurably better rare-outcome choices on the incumbent's state. Its naturally acquired histories and ordinary visual prediction still miss the existing release bounds. The independent centered estimates contain both the marginal gain and the acquisition difference. Keep the active AP1 recipe unchanged. The fixation analysis and end-to-end timing reserved for a qualifying eye were never launched. [Sealed release check](run/guard.json)
