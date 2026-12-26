# What changes after the look

26–27 December 2026 · [Prior evidence](PRIOR.md) · [Proposed organizations](ARCHITECTURE.md) · [Literature](RESEARCH.md)

**Preserve preparation, acquisition and correction. Leave the exact state handoff open.** The early maze learner can carry the instruction in a provisional state. Giving that state to the eye did not establish that the agent selected more informative detail or earned more. The independently trained, motor-free Craftax parent and its AW1 experiment have separate evidence.

![The causal alternatives](flow.png)

## Why the current motor has two sets of activations

The prototype has eight learned starting vectors and one stack of weights. The prior and post-look activations use different information and attend to their own temporal histories. The prior cannot see the current nine fine tokens or posterior. Its first token plus a zero-initialized projection of the post-look token produces the command. This gives a correction a place to start and allows both streams to be evaluated under a single attention mask in training. There is no trained label on what the preliminary guess ought to be.

A smaller 20 December experiment actually carried an earlier motor state into the later pass. Refinement lost 0.0328 nats of command log likelihood on 549 demonstrations. That was a 48-wide implementation. The later full one-token experiment on Craftax tested the residual organization against pre-only and post-only. The residual version gained 0.306 [0.136, 0.485] discounted return on 640 plays against post-only. It never compared carrying that larger provisional state with making a fresh one. Those questions became conflated in the discussion. [Recount of the original results](history.json)

The original training program acquires its looks before it trains either motor state. Sending the resulting diagnostic “first guess” back to those looks would travel backwards in time. A real link requires preparing before looking. We implemented both an independent full recomputation and an interleaved version which updates only the nine newly acquired tokens. The timing, mask and gradient checks establish that these are viable execution paths. Whether to prefer them depends on training and behavior. [Controls](CONTROLS.md)

## Did the policy need what was actually seen?

At 107 naturally timed changes of instruction in 73 large probe mazes, I held the whole earlier state fixed. For each command pair, I replayed all 49 possible locations with their 49 same-location low-resolution controls. I also ran deliberately chosen visible and hidden stress tests, for 332 decisions and 65,072 counterfactual observations in all. These analyses use the 5,000-update joint pilot. They do not evaluate the later continuation.

| At the natural changes | Measurement |
|---|---:|
| Command changes after looking | 34.75% |
| Command changes when the same pixels lose sharp detail | 0.24% |
| Mean change in demonstrated-command log likelihood, sharp over degraded | −0.00009 [−0.00021, +0.00002] |
| Change from swapping only the current request given to a fitted eye | +0.00402 [0.00200, 0.00618] nats for the right request |
| Change from swapping only the first provisional token | −0.00002 [−0.00094, +0.00089] nats for the right token |

Using all eight vectors improved linear access to the request. Even allowing each candidate crop to attend to all eight yielded an unresolved +0.000040 [−0.000630, +0.000850] nats from giving the right motor state. A positive control could learn to seek visible requested objects. In a matched replay, changing the content at a location retained most of the apparent task benefit, whereas changing the address undermined it. A useful motor cue has to improve which evidence is obtained. A change in an action probability caused by the crop address can impersonate that gain. [All crops](PILOT.md) · [Messages and controls](MESSAGES.md) · [All-token test](BOTTLENECK.md)

## Closed-loop check

I ran 24 unused 15×15 layouts under each of five gaze choices, 1,000 actual commands per layout. The same frozen 5,000-update motor acts for itself throughout. The four proposed selectors retain a mixture of predictive and demonstration objectives. Each has one independent training seed per batch of eight layouts, matched across arms. The cue and the entire history up to that choice are legal inputs. [Plan and replay](GUIDED.md)

| Gaze | Total rewards on 24 layouts | Layouts with any reward | Mean distinct squares |
|---|---:|---:|---:|
| Uniform | 8 | 6 | 28.1 |
| Image | 9 | 7 | 29.3 |
| Image + request | 13 | 9 | 31.4 |
| Image + request + prior belief | 13 | 9 | 35.1 |
| Image + request + provisional motor | 13 | 8 | 32.3 |

The extra motor input over request alone yielded **0.000 [−0.250, +0.208] rewards per game**, while changing mean gaze travel by +0.222 [0.092, 0.346] cells per step. Versus uniform the total difference was +0.208 [−0.083, +0.542] rewards per game. On these same starts the scripted reference earned 344 and a random policy 2. The learned controller's success was so sparse that this is weak evidence on subtle improvements. Eight complete 1,000-step games were independently replayed. [Scores](guided.json) · [Reference floors and replay](navigation_reference.json) · [Selector verification](guide_checks.json)

## Recommendation

Keep the motor out of AP1. It learns a choice from demonstrations, whereas ordinary pretraining conditions on actual commands to learn consequences. Keep the predictive eye as the reference. In AW1 compare the fresh and carried state at matched computation, and split and late at a smaller matched budget. Use the predictive teacher, preserve the causal boundary, and separately test passing the provisional intention to the eye. The neuroscience supports availability of a preparatory state, top-down selection and feedback. It does not require two disjoint token banks or serializing every fixation behind an entire motor computation. [Research notes and primary sources](RESEARCH.md)

The proposed campaign fitting eight controllers to the old one-fifth worlds was superseded when the user chose to invest the night in a clean parent. [New AP1](../20261227_ap1_shared/README.md) · [AW1 protocol and status](../20261227_aw1_refinement/PLAN.md).
