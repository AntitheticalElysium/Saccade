# What a biological account can explain

**A command, a forecast of its consequence and evidence of executed motion are three different signals.** That distinction matters especially when motion can be blocked. Proprioception is feedback about the body, including limb or neck position and movement. Turning that into a change of location also depends on the body, its environment and other cues. Craftax's exact displacement sensor is an unusually favorable observation of the result.

```text
command ───→ motor prediction ──────────────────┐
                                                ↓
actual movement → body and vestibular signals → compare → revise estimate
                                                          ↑
                                                   visual landmarks

imagined movement → predicted consequences only
```

The diagram is a computational interpretation. The papers examine different systems and tasks.

- [Zobeiri and Cullen, 2024, Fig. 5d](https://thecullenlab.org/wp-content/uploads/2024/09/s41467-024-48376-0.pdf) tested rhesus macaques attempting to move their heads against unexpected restraint. The population of Purkinje cells carried predictive motor activity even when movement failed. Mean activity reached significance about 20 ms before the attempt by one measure and about 10 ms by another. An early signal can be useful for prediction while still being wrong about completed movement.
- [Brooks and Cullen, 2014, Figs. 5–7](https://thecullenlab.org/wp-content/uploads/2019/07/Brooks2014Early.pdf) perturbed active head motion. The usual suppression of responses to self-produced vestibular input depended on agreement of actual and expected proprioceptive feedback. This is good evidence for comparing expected and observed consequences in waking movement.
- [Jayakumar et al., 2019](https://pubmed.ncbi.nlm.nih.gov/30742074/) moved landmarks relative to a running rat. Sustained disagreement altered the gain of the hippocampal path integrator measured from place cells. A spatial estimate can learn from cross-sensory error.
- [Kilteni et al., 2018](https://www.nature.com/articles/s41467-018-03989-0.pdf) measured the effect of imagined self-touch on a real tactile stimulus in humans. The timing and location dependence support sensory prediction during imagery. This task does not establish a mechanism for visual navigation during sleep.
- [Pfeiffer and Foster, 2013](https://pmc.ncbi.nlm.nih.gov/articles/PMC3990408/) found sequences of rat hippocampal place-cell activity representing paths to goals before the animals travelled those paths. Prospective location sequences can occur without taking the depicted actions. That experiment did not decode a matching sequence of visual images.

## Consequence for AP1

Use the actual self-motion signal when it exists. In a free dream both the image and the displacement are predictions. Adding a second predictor of movement supplies no independent sensory observation. A shared predicted body outcome is a reasonable hypothesis, provided we can establish that it preserves the evidence for what happened in the scene. Neither a single unconditional command-to-displacement rule nor a claim that the brain reads motion from its own fully rendered image follows from the studies.

The [existing design](../../../saccade/design/AGENT.md) already integrates the actual displacement for waking memory. The [dream harness](../20261212_shared_dream_motion/live.py) adds a separate forecast that can differ from the denoiser. The discriminating tests here change the forecast's information source, the command inside generation, or the address used by memory, while keeping the current world weights fixed.
