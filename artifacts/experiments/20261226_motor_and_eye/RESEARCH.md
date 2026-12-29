# What can be inferred from neuroscience?

The strong case is for a **revisable decision before commitment, and an opportunity to direct sensing with task information**. A count of banks or a prescribed direction of connections is a modeling choice. Four observations put useful constraints on that choice.

## 1. The movement need can alter what the eye seeks

In Bekkering and Neggers' search task, pointing and grasping put different demands on knowing an object's orientation. The first saccade showed the corresponding feature-specific difference. Color errors did not change in the same way. A system can therefore use what it is preparing to do to decide which *property* it needs to resolve. [Bekkering & Neggers, 2002](https://pubmed.ncbi.nlm.nih.gov/12137141/)

In a walking task, participants allocated more looks to obstacles or targets depending on their instructions. Adding uncertainty to irrelevant objects did not have the same effect as making relevant objects uncertain. The information needed at a turn can concern the ground or a nearby obstacle, even when the goal itself remains out of view. [Tong, Zohar & Hayhoe, 2017](https://pmc.ncbi.nlm.nih.gov/articles/PMC5256682/)

**Consequence for Saccade.** A learned provisional state could make the eye better at prioritizing the evidence needed to choose. The cue is especially valuable when two plausible actions depend on different information. An eye trained to forecast the whole image can lack this incentive. Simply projecting a latent into the head can move its preferences without improving the evidence obtained. Any intervention has to interact with *which* patch would be seen. Adding an identical scalar to every window's score cancels in the softmax.

## 2. The eye has more than one source of control

Jonikaitis and Deubel found that attention could be allocated concurrently to separate reach and saccade goals, with a benefit when the goals coincided. [Jonikaitis & Deubel, 2011](https://journals.sagepub.com/doi/10.1177/0956797610397666) In macaque visual search, target-feature information was maintained in ventral prearcuate cortex. Inactivating that area impaired feature-guided search and disrupted feature effects in frontal eye fields while sparing spatial effects there. [Bichot et al., 2015](https://www.sciencedirect.com/science/article/pii/S0896627315008673) Weak stimulation in frontal eye fields modulated responses in V4 for an appropriate location. That result concerns oculomotor preparation and visual processing. It does not establish a mandatory hand-to-eye serial channel. [Moore & Armstrong, 2003](https://www.nature.com/articles/nature01341)

A recent human study cued a feature from memory at the time the search display appeared. Its measures of internal goal selection and external target selection could evolve concurrently, even with conflicting spatial locations. That experiment used remembered objects, a search display and a key press. It puts useful pressure on an architecture that would always require full internal deliberation before visual selection could begin. [Concurrent selection of internal goals and external sensations during visual search](https://doi.org/10.1126/sciadv.adx8191)

**Consequence.** Compare a direct goal signal, a provisional motor message and both. The motor need not be the only way the eye can learn what is currently being asked. The closer analogue of a prospective action here is a representation of a possible movement. The recorded command is a later event, unavailable when the look is selected.

## 3. Reuse and specialization coexist

Preparatory activity in macaque motor regions need not propagate to movement-producing outputs. Population activity can vary in combinations that cancel at the downstream readout. [Kaufman et al., 2014](https://pmc.ncbi.nlm.nih.gov/articles/PMC3955357/) Elsayed et al. reported distinct, nearly orthogonal preparation and movement subspaces in motor populations. Despite the separation, preparatory patterns predicted movement patterns well across the tested reaches. Orthogonality describes how neural activity is organized, not independence of causes. [Elsayed et al., 2016, Fig. 7](https://www.nature.com/articles/ncomms13239) In perturbation experiments, early visual feedback likewise entered output-null dimensions before subsequent activity produced a correction. [Stavisky et al., 2017](https://doi.org/10.1016/j.neuron.2017.05.023)

The number of simultaneous plans is itself unsettled. Cisek and Kalaska reported population signals for multiple possible reaches before choosing. Dekleva et al. instead found evidence for one evolving plan at a time in simultaneous single-trial population recordings under their task. [Cisek & Kalaska, 2005](https://pubmed.ncbi.nlm.nih.gov/15748854/) · [Dekleva et al., 2018](https://doi.org/10.1038/s41467-018-05959-y)

**Consequence.** Let the same units change what they represent, allow new evidence to revise the state, and delay commitment. Keep a control where preparation and correction are computed separately and combined. Neither premotor result identifies an artificial token with a particular action. Do not force the pre-glimpse classifier to be correct if the sharp evidence needed to choose is unavailable.

## 4. What machine learning contributes

A recurrent glimpse model with a common state feeding the location and action networks is an existence proof for shared state and separate decisions. Its repeated observations accrue to the recurrent state in a different timing arrangement than Saccade's current step. [Mnih et al., 2014, §3](https://arxiv.org/pdf/1406.6247) The Perceiver revisits inputs with a latent array and explores weight sharing, showing an approach to iterative, bounded processing. It is a computational precedent, without this sensory intervention. [Jaegle et al., 2021](https://proceedings.mlr.press/v139/jaegle21a/jaegle21a.pdf) SUGARL uses different motor and sensory policies with shared training incentives. The source concerns active vision under limited observation and uses an additional reward. [Shang & Ryoo](https://arxiv.org/abs/2306.00975)

Dreamer 4 supplies task embeddings to its agent tokens, and the world cannot read back from them. It does not establish how to time a foveal look. [Hafner et al., §3.3](https://arxiv.org/pdf/2509.24527#page=6) Saccade should protect factual world predictions from private plans and unobserved crops in every candidate. Whether sharing internal state improves the final action remains empirical.

I used the primary texts and results sections for the walking, internal search, linked-subspace and model comparisons where accessible, and indexed abstracts or summaries for several of the animal, attention and motor studies. Anatomical interpretations above are inferences. The test for software is the causal behavior of the trained network.


## 5. A robot can learn coordination without receiving a proposed hand command

[EyeRobot, §§3.2–3.3 and 4.3](https://arxiv.org/html/2506.10968v1) is a useful alternative to the serial design. Its eye is rewarded through the hand imitator’s predictions on demonstrated motions using a panoramic recording. The policies share some input projections. They have separate transformers, and the input list includes proprioception and gaze. The hand's provisional latent is not a required message. This demonstrates a learning route to coordination, while leaving the potential benefit of an explicit message unresolved. Its search pretraining, large real scenes, camera motion, pretrained vision, continuous hand actions and reward are different from ours. The separate search target during pretraining is removed for downstream training.

[Adaptive allocation of vision under competing task demands](https://pmc.ncbi.nlm.nih.gov/articles/PMC3102292/) varied motor placement tolerance and perceptual discrimination difficulty independently. Participants changed how long they kept vision on the current placement versus sampling the next item. That is a reason to keep immediate online control, the future usefulness of a fixation, and deliberation time separate. It provides no guarantee that sensing directed by the immediate teacher's next action will optimize the future route. In particular an action classifier can be correct when the crop has poor value for acquiring a lasting map.
