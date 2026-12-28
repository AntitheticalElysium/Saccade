# What should the agent remember, and what should it work out?

**Keep the encounter. Let the interpretation change.** The agent can keep a record of a camera view even when it no longer believes its original location. The stronger proposal is that it can answer questions about the layout from the current state alone. These abilities are separable. The [measurements](RESULTS.md) test both.

Imagine seeing a landmark through a doorway and filing that view two meters too far along the corridor. A later return discloses a familiar corner but the doorway is out of view. Three responses are possible.

1. A new estimate of where I am changes every bearing at once. That can fix a bad estimate of the present location.
2. I now interpret several earlier observations as having been made further back. This can move the remembered doorway relative to other places while leaving every old record intact.
3. I know enough about the layout to infer an untraveled connection or an obstruction that I have never seen directly. This requires a stronger experiment. Neither a better bearing nor a better pixel alone demonstrates it.

## Separate scales

| What is learned | Where it can live | What would demonstrate it |
|---|---|---|
| How motion, perspective, uncertainty and repeated views fit together across many worlds | Slow learned parameters throughout perception, belief and prediction | Transfer to new layouts and sensors |
| Which relationships are plausible in this world now | A recurrent state that can change after evidence, with access to the sensory archive | Later information moves the right *other* places. Estimates persist without repeating the same lookup |
| What was sensed, including where it seemed to be sensed | The world-specific archive | The source can still be recovered after a conflicting later observation |
| How to express a question about space | A small readout of the belief, conditioned on the question | The measured answer is useful to the actual denoiser or actor |

The head is an expression of understanding only insofar as the necessary work happened upstream. A head that retrieves every old image, solves alignment afresh and runs a planner could answer a spatial question even if the belief were empty. A linear read of a genuine recurrent state, denied the old coordinates at query time, is a stricter test. The stricter test is also less efficient when the question asks for high-resolution detail.

## Which computation exists?

In the [AP1.6 package](../20261227_ap16_mazes/arm/maze/saccade/model.py), Belief interleaves an observation and its outcome with the executed action. Perception, S4D, the incoming egocentric displacement and the requested color enter the percept token. Three recollections precede mixers four, five and six. They ask about the remembered moment. PlaceStore separately retains each filing's camera center, direction and sensor points. PlaceStore.candidates projects eligible old points into the query image, and PlaceMemory.read retrieves the contents. The temporal attention layers also project older local tokens. No mechanism tells Mamba that two filed addresses disagree. I changed only the address data, leaving the motion channel fixed, to verify this experimentally.

The earlier [experimental localizer](../20261228_motion_teaches_sight/place.py) already uses a much richer relation to memory. It builds a signed displacement and local curvature from old and current views, and reports reliability statistics. It updates a **single camera trajectory estimate**. The evidence passed onward has largely lost which old sighting raised which disagreement. The [subsequent world study](../20261228_camera_world/ROUNDS.md) also tried multiple rounds of spatial corrections. The [fixed-file test](../20261228_fixed_places/RESULTS.md) found little value in editing the most recent 128 filed positions when distances were guessed. That test did not ask if today's interpretation could vary across two unchanged old records.

## One causal loop

```text
before seeing frame t
    previous belief + action + available body measurement
        → predicted viewpoint
        → ask about an earlier observation s in the current belief
        → project that evidence temporarily → predict the view

after sensing frame t
    new sight + sensed movement + discrepancy with old observations
        → update the active interpretation
        → append the actual observation and its original filing once
        → use the revised interpretation on later questions
```

Only the second line of the loop has seen the new image. The world is never allowed to choose a better camera from the answer it is being scored on. The test of a landmark that has disappeared distinguishes a new answer due to later evidence from an answer that was already available.

**Why one pose alone is insufficient.** A translation or rotation of the current reference frame leaves the distance between two old points unchanged. This gives an unusually good falsifier. Changing the inferred separation requires a change in the relationship, and changing it toward the right separation is substantially harder. A new rigid transform can still explain improvements in individual bearings.

**The small prototype.** The camera produces signed comparisons from pairs of sensor views under the agent's own estimated poses. A learned, compact rule determines how strongly to use the new comparison and how much previous information to keep. The earlier moment's timestamp has a smooth code. A two-row matrix holds a displacement as a function of this code. Each new comparison contributes a low-rank update. A query evaluates the function at the old moment. This time dimension models correlation in a *journey's error*. It is not the identity of the place. Two sightings of the same feature can have different filing errors, and consecutive different views can have almost the same one.

One realization writes into the actual recurrent matrix of the last Mamba-3 mixer. A second realization needs just 48 evolving numbers for that function. The calibrated version also uses a small history of reliability statistics. Both require the trained comparison, projections and original sensor archive. The 48 numbers alone do not contain the maze. The operational addition belongs to the current belief. Using the existing recurrence is technically possible. Whether it is warranted depends on the [host controls](attribution.json) and the physical prediction test.

**Which roles should be shared?** Let the visual reader ask what evidence fits this view. Let movement estimation ask which earlier measurements disagree with the current one. Let the motor eventually ask where an intended target is relative to the body. A common spatial interpretation should constrain their answers. It need not force the same retrieval weights or the same question. In an imagined walk, a generated image can condition that private branch. It cannot become independent evidence that the real map was correct.

## What the biological evidence actually favors

- **Some parts can be reconciled while others stay put.** When trained regions were joined, grid activity reorganized especially around the removed divider, with more stable fields at the far walls. In a different connected-room preparation, an initially repeating local pattern developed toward a global one over experience. These are separate tasks and time scales. [Wernle et al.](https://www.nature.com/articles/s41593-017-0036-6) · [Carpenter et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC4425461/)
- **The organism changes its estimate of movement itself.** Boundary encounters constrain accumulated grid error. History-dependent distortion can arise from which boundary the animal recently encountered. With prolonged conflict, landmark manipulations can also recalibrate path integration after the landmarks disappear. A geometric correction and a change in the gain of future movement are different tests. [Hardcastle et al.](https://neuroscience.stanford.edu/sites/default/files/2015_hardcastle_graduate_student_winner_neuron.pdf) · [Keinath et al.](https://elifesciences.org/articles/38169) · [Jayakumar et al.](https://www.nature.com/articles/s41586-019-0939-3)
- **Several estimates coexist.** Distal and local cues can control different subsets of place cells within a session. Grid and speed responses in mice depend on the direction of conflict between locomotion and the visual scene. There is weak support for interpreting a single scalar as *the* brain's universal confidence signal. [Knierim](https://pmc.ncbi.nlm.nih.gov/articles/PMC6757929/) · [Campbell et al.](https://ganguli-gang.stanford.edu/pdf/18.landmark.pdf)
- **What and where can come apart.** In mice some entorhinal responses code distance and direction relative to objects across changes in object appearance. Even visual contrast on a wall can elicit these responses. This motivates separating a vector from the problem of binding the correct referent to it. A regional frame of reference also influences human imagined orientation. [Høydal et al.](https://www.nature.com/articles/s41586-019-1077-7) · [Andersson et al.](https://www.nature.com/articles/s42003-021-02727-5) · [Marchette et al.](https://www.nature.com/articles/nn.3834)
- **Time is one cue, with an important limit.** Temporal information in rat lateral entorhinal activity spans multiple scales. In a human associative task, a relational distance could explain the signal after accounting for temporal proximity. A timeline can describe motion error without containing the structure of a place. [Tsao et al.](https://www.nature.com/articles/s41586-018-0459-6) · [Garvert et al.](https://elifesciences.org/articles/17086)
- **Integration and preservation can coexist.** Human imaging finds evidence of both event separation and integration in different regions. Recurrent inference over distinct stored encounters is a viable computational account. Human recall can also change after a reminder. Keeping the old observation immutable is a useful engineering commitment to provenance. The biology does not demand it. [Schlichting et al.](https://www.nature.com/articles/ncomms9151) · [REMERGE](https://stanford.edu/~jlmcc/papers/KumaranMcC12REMERGE.pdf) · [Hupbach et al.](https://pubmed.ncbi.nlm.nih.gov/17202429/)

The closest organizing precedent is the [Tolman–Eichenbaum Machine](https://pmc.ncbi.nlm.nih.gov/articles/PMC7707106/). Learned transition structure, rapidly acquired bindings to sensory evidence and retrieval-based correction have different jobs there. The [Bicanski–Burgess model](https://elifesciences.org/articles/33752) makes another valuable distinction between body-relative perception and longer-lived spatial relations that can regenerate a particular view. These are models. Neither constitutes evidence that one Mamba module is the hippocampus. The architecture-level analogy is the recurrent interaction.

One correction to the reading of [PLACE.md](../../../saccade/design/PLACE.md) matters here. People navigated the [wormhole environments](https://pubmed.ncbi.nlm.nih.gov/28577445/) despite global inconsistencies. A [later study on the same data](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1011748) found that a distorted metric embedding predicted responses comparably. Navigation success alone cannot identify the internal map's format.

## Machine precedents and their limits

[Memory Maze](https://arxiv.org/abs/2210.13383) motivates egocentric questions and separate probes. [Blind navigation](https://arxiv.org/abs/2301.13261) goes further by intervening on recurrent state and measuring navigation. Those agents received start-relative position and heading. [CUT3R](https://openaccess.thecvf.com/content/CVPR2025/papers/Wang_Continuous_3D_Perception_Model_with_Persistent_State_CVPR_2025_paper.pdf) is an existence proof for reading scene properties out of evolving state, with direct 3D training information. These systems use different sensors, objectives and state sizes.

[Mamba-3](https://openreview.net/pdf/302a1e7dbb2a1c68b7f89c4076ab02c06cbd1ac7.pdf) has a matrix-shaped state, data-dependent decay and rotations. This makes a small linear spatial interpretation technically attractive. It does not imply that rotation parameters automatically track physical headings. The [grid-cell modeling critique](https://proceedings.neurips.cc/paper_files/paper/2022/file/66808849a9f5d8e2d00dbdc844de6333-Paper-Conference.pdf) is a useful warning about reading a particular mechanism into behavioral success. [Linear fast weights](https://proceedings.mlr.press/v139/schlag21a.html) explain why nonorthogonal cues interfere. [Gated DeltaNet](https://openreview.net/pdf/3b2c0abfb1a7e49a0aec0aacedcce4ef8fbd620d.pdf) motivates testing selective replacement instead of endless accumulation. [Continuous-time trajectory estimation](https://roboticsproceedings.org/rss10/p01.pdf) motivates representing a changing trajectory independently of the observations. Our small basis function estimator does not implement batch SLAM.

## Where this could transfer

The rover will have separate body measurements, terrain-dependent slip, changing illumination, moving things and occlusion. Keep camera-relative evidence, acquisition time, the motion source and its uncertainty. Let the current state estimate which parts of the traveled path share an error. A rover needs full three-dimensional rotation and translation, a distinction between movement of the observer and movement of the observed thing, and a way to keep competing explanations when a scene is ambiguous. In SE(3), compose transforms and their uncertainty. Adding planar translations is only a first test.

Global translation, yaw and, with monocular video alone, metric scale can be unobservable. Keep the frame relative. Learn local range by reprojecting actual observed views when enough parallax exists. Learn the longer correspondence from measured relative steps when they exist. A trustworthy body signal can set units. If both motion and sight have the same persistent bias, successful internal agreement does not reveal it. There is no evidence here that the exact-camera AP1.6 solved these problems unassisted.
