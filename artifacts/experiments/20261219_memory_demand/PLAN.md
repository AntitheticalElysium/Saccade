# Memory demand in the data · plan

19 December 2026 · Claude, at the user's request after Phase 3 ("could it be that the world isn't providing the examples
we want to learn? Memory for Mamba more useful in AW1/AL1? Or something else? Run what you need") · Settings:
[config.yaml](config.yaml)

Written before running. Measurements only: nothing is trained, no architecture is chosen. Context: Phase 3
([results](../20261218_memory_in_belief/RESULTS.md)) learned no use of Mamba's read; Codex's
[audit](../20261219_belief_audit/RESULTS.md) found the frozen world sets the counter from the current S4D record plus
Classic's yield, and a target-directed belief change barely moves it.

## 1. Does the world use a law it has seen? ([evidence.py](evidence.py))

**Claim.** The world cannot express a yield it has seen, however recent the evidence, so Phase 3's failure sits in the
world's dynamics before it sits in retrieval. **Competing explanation.** The world uses recent experience (its 8-frame
context, Mamba's recurrence) and fails only when the evidence is old, so retrieval is the bottleneck.
**Separating measurement.** Every conflicting drink, cow and plant event on the fresh worlds 216–311 (the true counter
after the interaction differs from Classic's), split by where the yield's evidence is: earlier in the same life, at
ages ≤ 8 (inside the world's own context), 9–64 and > 64 steps; only in an earlier life; nowhere yet. Score the
predicted counter (correct, Classic's rule, unchanged) from AP1's beliefs and from Phase 3's fine-tuned beliefs, with
Phase 3's harness. Standard-compatible events (1 in 8) are the harness's positive reference.

- Same-life evidence, even at ≤ 8 steps, scores like no evidence (Classic's rule): the world does not condition the
  consequence on experience. Retrieval cannot help this world; the dynamics must learn to depend on experience first.
- Same-life scores well above no evidence, earlier-life near no evidence: recent experience is used, recall is the gap.
- Fine-tuned beliefs score above AP1's on same-life cases: Mamba learned some within-life tracking the world can show.

## 2. How far back does the corpus's player remember? ([expert_memory.py](expert_memory.py))

AW1 imitates support-v2's PPO expert (a GRU on Classic's symbolic observation, state reset at every death). **Claim.**
Imitating it rewards memory only over short horizons, and never across lives. **Competing explanation.** Its actions
depend on long history (where it saw water, a table), so imitation would give Mamba's read long-range examples.
**Measurement.** The expert plays Classic at ε = 0.1 (32 worlds, 1,000 steps). At every step from 256 on, the KL from
its full-history action distribution to the one it gives when its state restarts k steps back, k ∈ {0, 1, 4, 16, 64,
256}; also greedy agreement. The KL is what an imitator seeing only that window loses per step. Two restarts: the
zero state (a life's start; mid-life it is off-distribution, so it adds a warm-up transient, seen in the smoke run)
and a real state from another moment and world (on-distribution, wrong content), which isolates dependence on content
older than k.

- KL near zero by k = 16–64: the expert's memory is within Mamba's recurrent reach; AW1 gives the read nothing new.
- KL substantial at 64–256: imitation carries long-range examples (within a life only).

## Limits

- Counters are decoded with Codex's nearest-example readout; four noise draws per case; teacher-forced beliefs.
- The expert's memory measures what imitation of this player could reward, not what a law-aware or human player would
  need. AL1's demand depends on the agent's own task and is not measured here.
