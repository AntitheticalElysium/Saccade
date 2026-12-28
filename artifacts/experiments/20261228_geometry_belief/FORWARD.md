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
