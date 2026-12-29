# Does an imitator need its teacher's corrections? What the literature measured

**For:** the user and Codex. 29 December 2026. Every line below was read in the paper itself.

**Short answer: no, not as a rule.** Dreamer doesn't use them, nor do the large imitation agents. They help most where the recordings are few or narrow, and learning from consequences does the same job better, without a teacher.

## Agents that learn without corrections

| Agent | How it learns |
|---|---|
| [Dreamer 4](https://arxiv.org/abs/2509.24527) (3.3, 4.1) | Clones recorded human players, "without allowing the agent to interact with the environment for learning". It learns to predict the next **eight** commands, then improves by reinforcement learning **in its own dreams**, which "consistently improves" both how often and how fast it succeeds |
| [SIMA](https://arxiv.org/abs/2404.10179) (3.2, 3.3) | Clones human players in 7 games, in "sequences of 8 actions" |
| [VPT](https://arxiv.org/abs/2206.11795) | Clones 70,000 hours of play, then learns from rewards |
| [SPOC](https://arxiv.org/abs/2312.02976) | Clones shortest paths in simulation, "no RL", no human: 49.9% over its tasks, 65% when told where the objects are |
| [DITTO](https://arxiv.org/abs/2302.03086), [MILO](https://arxiv.org/abs/2106.03207) | Cure the drift away from the teacher **inside a learned world model**: no corrections, no real games |

## The same agent with and without them

Success in houses never seen, following an instruction:

| Agent | Watching only | + corrections | + learning from consequences | Source |
|---|---:|---:|---:|---|
| DifNav | 21.0 | **83.3** | | [2508.09444](https://arxiv.org/abs/2508.09444), Table V |
| MapNav | 23.9 | 33.5 | | [2509.12618](https://arxiv.org/abs/2509.12618), Table I |
| NaVid | 33.1 | 37.4 | | same |
| **ActiveVLN** | 38.5 | 45.4 | **50.1** | same: the only one measured all three ways |
| StreamVLN | 45.5 | 50.8 | | same |
| BudVLN's baseline | 57.0 | 57.1 | 57.6 (with its own rectification) | [2602.06356](https://arxiv.org/abs/2602.06356), Tables 2 and 3 |
| MARVAL | 63.7 | 64.8 | | [2210.03112](https://arxiv.org/abs/2210.03112), Table 3 |

- **The better the agent already is by watching, the less corrections add:** +62 points at 21%, +0.1 to +1 at 57 to 64%. ActiveVLN's authors say the same: "its effect diminishes once the IL baseline is already strong".
- **DifNav is the warning.** It had few recorded paths ("limited availability of expert trajectories"), and couldn't play without corrections.
- **A reason to be careful with them:** a correction "at a deviated state often contradicts the agent's accumulated visual history" (BudVLN).

## Theory

- [DAgger](https://arxiv.org/abs/1011.0686) (2011): errors of an imitator can grow with the square of the time it plays; corrections make that linear.
- [Foster et al. 2024](https://arxiv.org/abs/2407.15007): with today's loss (the logarithmic one) and a policy that can represent its teacher, "online IL cannot improve over offline IL" in general.
- [Zhang et al. 2025](https://arxiv.org/abs/2507.09061): recordings in which the teacher's commands are disturbed at random do the job of corrections, which are then "unnecessary". Our recorded walks have such disturbances, 0 to 25% of their commands.
- [ADVISOR](https://arxiv.org/abs/2007.12173): when the teacher uses what its pupil can't, the pupil learns the average of its answers. Rewards close that gap; more imitation doesn't. [PIRLNav](https://arxiv.org/abs/2301.07302) (Table 4): cloning 240,000 shortest paths gives 6.4% success, 77,000 human searches 64.1%.

## Hesitating, and keeping to a choice

- In robotics, imitators that predict one command at a time "can pause indefinitely" ([ACT](https://arxiv.org/abs/2304.13705)) or "fail to commit" to one way around ([Diffusion Policy](https://arxiv.org/abs/2303.04137)). Both predict several commands at once. [Bidirectional decoding](https://arxiv.org/abs/2408.17355) measures the price: less reaction to what is new.
- In the brain, the basal ganglia keep a chosen action going, which "can prevent unnecessary switching, or 'dithering', between closely matched competitors" ([Prescott et al. 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC10967936)).

## Turning one's back on the goal

- **The detour problem.** Finding a way around "counter-intuitively, might require an initial movement away from the ultimate goal"; the prefrontal cortex sets a new subgoal while "the hippocampus simulates the new path" ([Spiers and Gilbert 2015](https://www.frontiersin.org/journals/human-neuroscience/articles/10.3389/fnhum.2015.00125/full)). The brain holds both distances to a
  goal: as the crow flies, and by the way there ([Howard et al. 2014](https://pmc.ncbi.nlm.nih.gov/articles/PMC4062938/)).
- **Infants of 7 to 9 months** who see a toy through the closed side of a clear box "reach straight for it"; later they go around ([review](https://pmc.ncbi.nlm.nih.gov/articles/PMC2822225)).
- **Robots that are drawn to the goal and pushed away by walls** fall into "trap situations", "cyclic behavior": "the best-known and most often-cited problem" of that method ([Koren and Borenstein 1991](https://ykoren.engin.umich.edu/wp-content/uploads/sites/122/2014/05/4-Potential-Field-Methods-and-Their-Inherent-Limitations-for-Mobile-Robot-Navigation.19853.pdf)). Their cure is a planner with a map.
- **A model that learned to predict unseen moves from a few separate memories** finds its way between any two points in 96.8% of cases, by imagining the path first ([ESWM, ICLR 2026](https://arxiv.org/abs/2505.13696)). Small, discrete worlds.
