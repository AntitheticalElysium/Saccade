# Memory demand in the data · results

19 December 2026 · Claude · Plan: [PLAN.md](PLAN.md) (aca74f26, before running) · Readings:
[evidence.json](evidence.json), [expert_memory.json](expert_memory.json)

## 1. The world does not use a yield it has seen, however recent

Conflicting events on the 96 fresh worlds (the true counter after the interaction differs from Classic's). Predicted
counter decoded with Codex's readout (100% correct on the true frames), four paired draws per case.

**Drink**

| Evidence for the yield | Cases | AP1 beliefs: correct | Classic's rule | Phase 3 beliefs: correct | Classic's rule |
|---|---:|---:|---:|---:|---:|
| Same life, ≤ 8 steps earlier (inside the world's own context) | 313 | 2.8% | 89.4% | 3.8% | 84.2% |
| Same life, 9–64 steps earlier | 99 | 0.0% | 90.9% | 0.0% | 86.9% |
| Same life, > 64 steps earlier | 315 | 0.1% | 93.2% | 0.0% | 89.9% |
| Only in an earlier life | 276 | 0.3% | 91.8% | 0.6% | 92.9% |
| None yet | 41 | 0.0% | 93.9% | 0.6% | 91.5% |
| *Reference: standard-compatible events* | 566 | *93.2%* | | *88.9%* | |

*Conditioning check (after Codex's [CONDITIONING.md](../20261219_phase4/CONDITIONING.md)):* the harness coded the
context frames' 7/8 signal with step index 2; AP1 trains with step index 3 (saccade/train.py). Re-scored with AP1's
code ([canonical.json](canonical.json), `evidence.py --canonical`): every class moves by 0.6 points or less (drink,
same life ≤ 8 steps: 2.9% correct, Classic's rule 89.5%; reference 92.8%).

**Cow** (the world mostly predicts no change): 0–1.7% correct in every evidence class (502 same-life, 187 earlier-life,
29 none), against 42.1% on standard-compatible events (29.6% with Phase 3's beliefs). **Plant**: 0–3.7% in every
class (72 cases), reference 36.5%.

The planned outcome is the first: same-life evidence, even inside the world's own 8-frame context, scores like no
evidence, and the world applies Classic's yield. This is the natural-data version of Codex's
[localization](../20261219_belief_audit/local.md) (the counter follows the current record plus Classic's yield), and
it extends it from earlier lives to the same life. Phase 3's fine-tune (Mamba trained on 921,600 frames of
varied-yield worlds, the world frozen) left within-life cases at 0% and lowered the standard reference (drink
93.2 → 88.9%, cow 42.1 → 29.6%).

So no retrieval could have passed Phase 3's cross-life test with this world: the consumer cannot express a yield
it has just seen. AP1's world was trained on support-v2, where every yield is Classic's, so no example ever made a
consequence depend on experience.

## 2. The corpus's player remembers far back within a life

The support-v2 PPO expert (GRU on Classic's symbolic observation, ε = 0.1, 32 worlds × 1,000 steps, 23,808 scored
steps, policy entropy 0.80 nats). KL from its full-history action distribution to the one it gives when its state
restarts k steps back (from another world's real state; the zero-state restart agrees from k = 4 on):

| History kept | Mean KL (nats/step) | Steps with KL > 0.1 | Same greedy action |
|---|---:|---:|---:|
| Current observation only | 3.70 | 78% | 41% |
| Last 4 steps | 1.86 | 60% | 56% |
| Last 16 steps | 1.23 | 49% | 65% |
| Last 64 steps | 0.52 | 30% | 79% |
| Last 256 steps | 0.04 | 6% | 94% |

(Zero-state restart: 5.22, 1.67, 1.04, 0.42, 0.02 nats.) This contradicts the plan's claim that imitating this player
rewards memory only over short horizons: the second outcome holds. An imitator that sees only the last 64 steps loses
0.5 nats per step, two thirds of the expert's own entropy, and 30% of steps depend on content older than 64 steps.
The dependence fades by 256 steps. Across lives it is zero by construction: the expert's state resets at death.

## What this does and does not show

- **Shown:** the frozen world ignores experience of a yield even when it sits in the world's own context. AP1's
  prediction targets in standard Classic never required a consequence to depend on experience, and the world never
  learned to let one. Imitating the corpus's player, by contrast, needs history up to about 256 steps within a life.
- **Not shown:** whether the world can learn experience-conditioned yields when it is trained on varied worlds;
  whether Mamba's recurrence alone carries 64–256 steps for imitation; what the expert remembers (places, its own
  intent, or the state of its task). The expert sees observations only, while an imitator also sees past actions, so
  part of the dependence may be recoverable from recent actions. AL1's demand is not measured.

## Limits

One expert, one ε, standard laws for the expert. Teacher-forced beliefs and Phase 3's harness for the world. The
same-life ≤ 8 class is one-sided towards drinking (repeated drinks at the same water).
