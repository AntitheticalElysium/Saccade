# What a shared memory should share

21 December 2026 · Interpretation and design constraints. The experiments are reported separately.

## Bind aspects of experience without requiring each system to read the same features

The closest theoretical treatment is [Gershman, Fiete and Irie, *Key-value memory in the brain* (2025)](https://doi.org/10.1016/j.neuron.2025.02.029). Their proposal distinguishes optimizing a cue for discriminating relevant occasions from preserving the content needed to reconstruct them. They hypothesize a division between medial temporal and cortical contributions. This is an organizing hypothesis for our comparisons, not evidence that cortex stores tensors or that hippocampus uses one specific learning rule.

In a human fMRI experiment, people learned events containing different types of elements. During encoding, the types had distinct cortical representations. At retrieval, information incidental to the particular queried association could also be reinstated. [Horner et al., 2015](https://pmc.ncbi.nlm.nih.gov/articles/PMC4506995/) is evidence for a binding process. [Hippocampal indexing theory](https://pubmed.ncbi.nlm.nih.gov/17696170/) proposes that an index can reinstate activity in distributed cortical systems. Neither requires one concatenated vector to contain every detail independently of the rest of the brain.

Attention can shape which of many inputs are represented. [Aly and Turk-Browne](https://pmc.ncbi.nlm.nih.gov/articles/PMC5712489/) review evidence for flexible weighting according to ongoing goals. In rats doing a context-dependent object task, [Place et al.](https://www.nature.com/articles/nn.4327) found functional coupling consistent with different directions of hippocampal–prefrontal information flow during context entry and object sampling. This is suggestive about timing. It does not imply that every network needs its own query or that every connection must send information both ways at every instant.

For Saccade, let a shared reference bind the different measurements that were present together. Preserve the identity of a window and its position alongside its content. Let the requester express which aspect matters through its own state. The current state can reflect earlier retrieval, making the system bidirectional through time. Record that interpretation separately from the measured outcome. [Koster et al.](https://www.sciencedirect.com/science/article/pii/S0896627318306822) discuss how a retrieved representation can become a new cue, which would support a second read if one is needed later.

## Episodes and repeated regularities coexist

Human neuroimaging shows signatures consistent with both integration and separation of overlapping experiences ([Schlichting et al., 2015](https://www.nature.com/articles/ncomms9151)). [Schapiro et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC5124075/) give a computational account in which the more direct entorhinal–CA1 pathway extracts regularities while the route through dentate gyrus and CA3 retains distinct episodes. That division of labor is a model, not an anatomical assignment for our software. The transferable lesson is to compare two different questions: what usually happens in these conditions, and which particular event changed the answer?

During naturalistic narratives, neural activity exhibits stable patterns at different durations and transitions between those patterns ([Baldassano et al., 2017](https://pmc.ncbi.nlm.nih.gov/articles/PMC5558154/)). Human single-neuron work finds boundary changes associated with a trade-off between content recognition and temporal order ([Zheng et al., 2022](https://www.nature.com/articles/s41593-022-01020-w)). Do not equate one model tick with a psychologically meaningful event. Use the tick to enforce causality. Let learned representations summarize activity over different timescales. A remembered action can be part of a later sequence, a scene, a decision and a repeated situation simultaneously.

[The Tolman–Eichenbaum Machine](https://pmc.ncbi.nlm.nih.gov/articles/PMC7707106/) offers a model of structure and sensory content that can be bound while supporting generalization. [Vector-HaSH](https://pubmed.ncbi.nlm.nih.gov/39814883/) factors an indexing scaffold from learned content. These architectures motivate preserving addresses separately from observations. Neither establishes that Saccade must use a fixed grid, that a single address space is optimal, or that later sensory states can replace original measurements.

## Biological plasticity is evidence for a capability

[CA1 behavioral-timescale plasticity](https://pmc.ncbi.nlm.nih.gov/articles/PMC7289271/) can change synaptic efficacy over a seconds-long, asymmetric window with few experiences. [Yagishita et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC4225776/) studied a different circuit, dopamine-sensitive striatal spines, where the timing of subsequent modulation matters. [Mongillo et al.](https://pubmed.ncbi.nlm.nih.gov/18339943/) proposed transient synaptic mechanisms for working memory. Fast associative change is biologically plausible. These findings neither identify a positive dot-product kernel in tissue nor show that transient synapses alone provide lifelong memory.

[Distributional coding of value](https://www.nature.com/articles/s41586-019-1924-6) concerns learned reward-prediction signals and distributions of future value. Our categorical representation of the observed immediate reward is different. The relevant generalization is modest: when different consequences matter, preserving distinctions among them can be more useful than storing their average. A population of channels is one way to do that. [Identity-specific coding of outcomes](https://pmc.ncbi.nlm.nih.gov/articles/PMC4413264/) is a further reason to keep outcome identity accessible even if two outcomes have the same scalar value.

## Why the implementation question has an exact answer in one case

Let q, k be positive learned query and key features and let v be an observed probability vector. For legally available rows i, the explicit read and the associative table read are

```
              Σ (q · kᵢ) vᵢ       qᵀ (Σ kᵢ vᵢᵀ)
reply     =   ─────────────   =   ───────────────
                Σ q · kᵢ            qᵀ (Σ kᵢ)
```

Either implementation returns zero on no evidence. With unit-mass v the denominator can be recovered by summing the numerator. These are the same read even during learning when write gradients, detachment and weight versions agree. This is the linear attention identity in [Katharopoulos et al.](https://proceedings.mlr.press/v119/katharopoulos20a) and the fast-weight interpretation in [Schlag, Irie and Schmidhuber](https://proceedings.mlr.press/v139/schlag21a). It does not establish equivalence to softmax over arbitrary row logits or to an order-sensitive read.

The table is a sufficient statistic for this question only. A common key with two equally weighted outcomes gives the same sum in either order. The time and original contents can be lost even while the expected consequence is well estimated. Binding time into the representation or using a learned state update changes that limitation. The delta rule in the latter paper is one possibility. Our earlier [local write tests](../20261218_shared_store_review/RESULTS.md) show that a learned update can preserve an unobstructed sighting and revise an actual change. Those tests did not qualify a complete spatial replacement. [MERLIN](https://arxiv.org/pdf/1803.10760) and [HCAM](https://arxiv.org/abs/2105.14039) are complementary examples of learning with distinct retrievable experiences. Compression is a choice of which queries to keep cheap and exact.

## The horizon beyond Classic

[Reinstated episodic context can influence human reward choices](https://www.nature.com/articles/nn.4573). A long-term action system may need to distinguish which route or action produced a good result. The outcome statistic can inform that system without being sufficient to replay the actual counterfactual path. [The Scene Memory Transformer](https://openaccess.thecvf.com/content_CVPR_2019/papers/Fang_Scene_Memory_Transformer_for_Embodied_Agents_in_Long-Horizon_Tasks_CVPR_2019_paper.pdf) uses stored observations in embodied decision-making. [ORB-SLAM3](https://arxiv.org/abs/2007.11898) illustrates a different requirement: reusing earlier measurements while correcting spatial estimates and associating maps. [Rapid Motor Adaptation](https://arxiv.org/abs/2107.04034) shows the value of inferring physical conditions from recent sensorimotor history, with privileged training in that particular system.

For the rover, preserve clocked sensory evidence, action timing, sensed motion, orientation, calibration, uncertainty and the originating body. A pose estimate can be revised after loop closure. An image, wheel encoder or inertial measurement must retain its own time and coordinate frame. A drive command may precede visual consequences by many samples. A wheel-slip association can summarize many encounters while a landmark used to correct localization may require one earlier view. These are design requirements to test in a rover environment. Classic cannot validate 3D geometry, sensor synchronization, bounded lifelong retention or transfer across chassis.
