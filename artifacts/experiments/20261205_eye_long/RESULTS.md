# Long 49-reward, four-visual P1.5 eye continuation

All eight rounds completed. This is a head-only continuation on the frozen mature P1.5 past-glimpse checkpoint. The 800 head updates used 384 fresh acquired histories, with 3,481 new teaching sites and 461 negative-outcome sites. Both heads learn on the same growing replay. Dense reward teaches all 49 alternatives at fresh sites. The matched control uses the four reward comparisons associated with the same visual queries. Both retain the same dense archive, score scales, optimizer schedule and four visual comparisons. At round 8 the dense validation change against the starting bootstrap was +0.001524 rare nats and −0.000494 visual nats. Every snapshot failed at least one validation metric. The rare-best checkpoint was 700 updates and entered the sealed test descriptively. [Learning and selection](run/rounds.json)

| Acquired-history metric relative to original eye | Dense, update 700 | Matched sparse, update 700 |
|---|---:|---:|
| 192 negative anchors, exact marginal over the final look | +0.005173 [−0.004689, +0.014987] | +0.005441 [−0.002106, +0.013406] |
| 96 ordinary episodes, fine visual log score | −0.000030 [−0.000933, +0.000954] | +0.000131 [−0.000835, +0.001136] |

The paired dense-minus-sparse contrast is −0.000268 rare nats [−0.007403, +0.006082] and −0.000161 visual nats [−0.001005, +0.000684]. A larger fitted tape and longer adaptation improve the validation rare score late in the run. The improvement does not separate from the matched sparse fit in the independently acquired histories or qualify the eye for release. Repeated optimization of this frozen-world objective has now been tested with substantially more fresh evidence. The result does not test joint adaptation of the visual world and the eye. [Sealed guard](run/guard.json)
