# The proposed forward pass, without a second map of the world

This is the experiment's computational proposal. It changes the physical interpretation of a memory while it is read. It never changes a date, sensory code, old measurement or original address in storage.

## Before

[The running recipe](../20261227_ap16_mazes/arm/maze/saccade/model.py) receives a camera matrix and placed points, including local depth. Before drawing t, a cell can read older points that project into it. Earlier points also determine the positions in temporal attention. The four visual reads learn to choose among the projected candidates. If the right point misses the cell, that choice is often impossible. Three other queries inside Mamba read moment features. No query supplies the signed disagreement of a past camera with the current image to the existing Mamba.

## Proposed separation

- The **encounter** is evidence. It contains original observed local rays and their visual codes, the measured displacement, action, time, pose estimate at filing, and what followed. Measurements and inferred fields must remain distinguishable.
- The **active state** is a current estimate of spatial relationships. Keep its coordinate frame relative to an initial body orientation. It can be wrong and can change. A spatial belief does not have to keep a high-resolution copy of every view.
- The **readout** takes a question and expresses the relevant relation in the current body frame. This operation can be very small. A question can identify an earlier date without knowing its correct location.
- The **learned parameters** are the part that can carry knowledge of regularities into a new environment. Do not confuse a useful prior acquired across many layouts with memory of the current layout.

Suppose the original world-frame position of one point in row s was f(s). The agent's current unadjusted camera origin is a(t) and its current orientation is R(t). In a planar translation experiment a temporary body-relative answer is

```text
current direction and range  =  transpose(R(t)) · [f(s) + C_t(s) − a(t)]
```

The same correction C must apply to the row's camera and its points at this query. That keeps the row's internal shape and viewing direction intact. In the experiment a separate adjustment to the row's yaw is not available. A sensor's current reading may arrive before the corresponding image. An image-derived adjustment is usable only on future target frames.

## How to fit it in the belief

A 2 × 24 matrix H and an old cue b(s) express C_t(s) = H_t b(s). The goal of learning is to say which old evidence belongs together. If b(s) is the same for every row, it gives a common change. If the cue is a sensory embedding, visually similar moments can interact even if their pose errors are unrelated. If it is a smooth timestamp code, neighboring moments share errors even when a turn completely changes their appearance. We tested all three.

The temporal code has one constant, 11 sine-cosine pairs, and a spare zero component. The periods and the relative weights are learned. Its inner product is a weighted sum of cosines of *differences in time*, plus a constant. One initialization range is part of this hypothesis. No slot or part of the maze is assigned a frequency. For two dates, the relationship version uses

```text
query(s,t) = [b(s) − b(t)] / √2
response   = H · query(s,t)
```

The same raw H must produce a zero displacement for a date paired with itself, the negative displacement when the question is reversed and the sum of the two displacements along any chain. A nonlinear multiplier applied per answer can break that last property. Propagating a globally coherent transformation would require either confidence in the update itself or a confidence-weighted estimate for each endpoint before taking differences.

### Write after the observation

In the experiment the proposal is a signed discrepancy z between two views. It comes from the local ranges, appearance, angle and the positions currently on file. A small network can estimate z by learning from the recorded displacement between views when the odometer has been degraded artificially. Neither the local matching features nor a query see the true old displacement at test. The comparison must be robust to a flat wall, partial overlap or a different object.

Ignoring multi-head indices, the update tested inside the recurrent state is equivalent, in the frozen lower trajectory, to

```text
estimate for an earlier view   y_i = H b_i
innovation for its cue          v_i = A_i z_i − B_i y_i
new information                 ΔH = sum_i v_i transpose(b_i)
```

The two gains are learned from local evidence. Their separation permits both withholding a new observation and replacing an old interpretation. The time code is the address of the correction, not the evidence the correction is based on. Each support update in the prototype samples two earlier cameras according to sensed movement and facing direction. This selection and the cadence of eight steps are diagnostic implementation choices. They are not proposed as behavioral rules.

### Inside Mamba or adjacent to it?

The staged layer has four matrices S of shape 64 × 64. A pair of learned orthonormal bases U and V can read a small projection Uᵀ S V. A low-rank addition U ΔH Vᵀ changes that projection by ΔH. This is an actual write to the layer and can affect the ordinary output. It is not a change of the old archive or a separately projected clean world performed at inference.

The experiment fitted narrow directions initialized from low-energy axes of the TRAIN state. The normal Mamba decay and input keep acting in these axes. The [frozen component check](carrier.py) exploited linearity at fixed lower input to train inexpensively. The [world replay](world.py) directly changes the carried matrices and allows future moment queries to see the altered responses. The comparison with [a separate state](attribution.py) asks whether the trained procedure actually needs the rest of that matrix.

The small control maintains 48 live scalars for H, apart from calibration statistics, rather than adding another historical table. The frozen learned comparison alone has 22,226 parameters. The evaluation still stores the original observations and scans them for relevant overlaps. Calling the entire system a 48-number map would be incorrect.

## What I would try in a joint continuation

1. Keep the real archive immutable and keep the original mission score and observation losses. Give the existing belief a small fast state that is explicit enough to audit. Let a spatial question consume it alongside the relevant old evidence. Treat sharing the present Mamba matrices as a controlled alternative.
2. Let the current image reveal signed disagreements with earlier evidence after the earlier forecast has been scored. Condition both the proposed locations and their uncertainty on actual observations. Use directional uncertainty for ambiguous views. Two views staring at a uniform wall may constrain distance across the wall and leave position along it almost open.
3. With a reliable short motion instrument, apply a likelihood to relative displacements and their scale. Use the trusted measurements as supervision, with several partly independent ways of corrupting the input. If only video exists, learn local image alignment first and keep global scale open. The [earlier video study](../20261228_sensed_place/RESULTS.md) tested short-range teaching. These longer results do not grant metric scale to monocular video.
4. Judge a held-out scene before the current image, then the revised posterior on later observations. Require the causal identity tests, return-cell addresses and actual forecast. Retain an explicit no-read control and a one-common-shift control. Stage motor policy experiments separately in AW1.6. There is no purpose in training AP1 against the diagnostic object detector.
5. On the rover, treat angular error and translation together. A changed camera attitude can dominate the screen displacement of a distant feature. Represent rigid motions by composition in SE(3) and keep uncertainty over angles. Do not translate a moving animal and the entire room just because a visual feature changed. A recurrence may learn the difference, but a dataset with no moving landmarks cannot evaluate that claim.

## How a belief could learn to do this

**A place can matter greatly in the forward pass and receive no credit for its position.** [PlaceStore.candidates](../20261227_ap16_mazes/arm/maze/saccade/model.py#L874) runs with gradients disabled. It floors a projected position to choose a cell. The [optimized implementation](../20261226_query_speed/projection.py#L143) is also outside differentiation. Even the continuous viewing terms of the selected candidates receive no derivative from [Recall.backward](../20261227_ap16_mazes/arm/maze/saccade/asking.py#L344). The reader's question, viewing preferences and newly written features can learn. This says specifically that a new pose estimator plugged in **only at this spatial lookup** would not learn how to move a misplaced source from the image error there.

I checked the real final model with a TRAIN recording, step 64. Shifting the archive's camera centers and points 25 cm along one axis changed which source-cell pairs were returned. There were 287 before and 286 after, with 282 in common. None of the four returned arrays carried gradients. A simple mean over the continuous projected coordinates did carry gradients to both the current camera and the displacement of the old points. I tested the reference and the CPU fallback, and read the GPU implementation. This is a wiring check. It cannot establish that optimizing a particular alignment loss will help. [Reproducer](address_training.py) · [Values](address_training.json)

My proposed continuation uses one observed discrepancy available after seeing the frame. Feed its signed value and ambiguity to the ordinary recurrent update and to a compact spatial part of that same belief. A proposal conditioned on the observed Mamba state can influence which relationships the update revises. Keep the head linear in the spatial state for an individual question. A competing control computes the same update without Mamba features. If the two are indistinguishable, keep the smaller computation. A separate no-correction control can learn how much to trust an old view. That isolates whether the extra operation actually moves information to the right place.

For teaching, use a trustworthy measured relative displacement where it exists. For video, ask whether the old evidence from the **predicted** viewpoint agrees with the arriving view, using a continuous local projection before the hard lookup. At time t the target can supply a training loss and inform the update used at t+1. It cannot improve the forecast being scored at t. Test that gradients reach the proposed pose and that a small update improves the sign of a known perturbation. Repeated textures, lighting changes, blank walls and movement of other things can all defeat a naive match. Requiring consistent support from additional views is one design to compare. The prototype used the measured-motion teacher. I have not demonstrated that long-range video-only learning works.

In an ordinary forecast the denoiser can then consume the inferred relative location. In AW1 a request for an object can first identify a dated observation by its learned sensory code, then ask the **same belief** where that observation would be now. A motor may still need to infer whether the route to that object is open. Test that separately on fixed-location goals with different walls, and on switched instructions with the very same evidence. A reader that only changes the camera estimate and an agent that can infer a new route should behave differently on those tests.

## The strongest direct alternative we tried

There is also a stricter reading of “the head expresses what the belief knows.” Remove every old camera address from the evidence path. Supply the old image in its local camera frame, its local range and date. Let the current estimate of the earlier camera live entirely in a recurrent matrix. It must even find the earlier views worth comparing from that matrix.

For this test the body measures an increment and composes its current position and heading. Let x(t) be that location and the cosine and sine of heading, four scalars. Bind it to a date code b(t) by addition of an outer product to a matrix G. The direct read is

```text
G         ← G + x(t) b(t)ᵀ
relative estimate for s   = [G − x(t) sum(b(u), u ≤ t)ᵀ] b(s)
camera estimate for s     = x(t) + relative estimate for s
```

The code and its cumulative sum are the same across all worlds. They can be learned or analytic. Applying the origin change to the state and current camera cancels translation and rotates the relative output. A second low-rank component accumulates **what the visual evidence changed** using the earlier update. It sees proposals computed from those recovered cameras. The original record is no longer required to carry the location to this computation. The heading in this test is compressed. The correction only adjusts planar translation.

[The direct experiment](ACTIVE.md) uses a fixed 1,001-frame duration, a strong simplification. At full rank an orthogonal basis change is just a lossless code for the recorded trajectory. Even perfect placement from such a code would not demonstrate discovery of a shortcut, a representation of traversability or semantic recognition. Discarding old measurements would also make a later disagreement harder to audit. I would preserve the available local evidence and measured movement in all variants.
