# What Saccade actually computed

[Main question](PLAN.md) · [Training arms](LOCK.md) · [Code that attaches the estimate](core29.py) · [One complete read](read29.py)

A common position is a **question about an old measurement**, evaluated using what is known now. If a walk appears to have drifted, the reading of the old camera can change. The photograph and measured displacement stay as recorded. The experiment asks whether Saccade can learn that reading and whether the general recurrent state can carry it.

## One observation

```text
   earlier measurements and codes          prior Mamba state + temporal history
                   │                                    │
                   │   movement into this observation   │
                   ▼               │                    │
       where does each ray land? ◄─┘                    │
       how much do we trust it?                         │
                   │                                    │
                   └────────► denoiser ◄────────────────┘
                                 │
                       forecast the new view
     · · · · · · · · · · · · · · · · · · · · · · · · · · · · ·
             only now receive the observation and its outcome
                                 │
         compare sensed surfaces with two proposed old views
                    │                        │
                    │                        ▼
                    │            Mamba + three memory reads
                    │                        │
                    └──► update relative ◄───┘
                           positions
                              │
         store one experience └────► later questions
```

**Before seeing t.** A real preceding command has been issued. The model has the movement reported into t, the previous neural prediction, earlier sensory record, temporal attention cache, spatial estimate through t−1 and past observations. It can address only rows through t−5. The address of each sensed point and camera from a row at s is shifted by the same amount in the horizontal plane. An uncertain contribution is attenuated according to projected patch size. Membership is discrete. A measured direction, position within the cell and agreement with older reports still affect the learned read. The denoiser consumes its usual multi-layer contents. The next-view judge gives it noise in place of the **entire arriving image**, draws four times, and never reveals current range or the selected new glimpse. During ordinary training the usual range of corruption levels is retained, including partially observed inputs.

**After seeing t.** The newly observed view, local range and body motion can disagree with older ones. Two older views are proposed by reported proximity and heading. Comparison statistics from visible color, distance and surface direction are compressed and added to the percept stream immediately after the first of three rounds of asking memory. Mamba then processes the observation. Its post-percept output, before the new command, can inform the update. This happens in parallel with filing the actual experience. The comparison inputs are deterministic and prepared from measured history. Their proposer is a geometric heuristic, and does not consult the corrected positions to select new evidence. That is a limit, especially under large errors.

**Three ways to retain geometry.** In the structured versions the live spatial coordinates of the belief are a 2 × 24 array. It expresses a correction at each date. Subtracting its answer for the current date from its answer for the earlier one gives a relative displacement. Adjacent dates share information, and a pair read in reverse receives the opposite correction. The measured difference and a learned gain revise the same array. The combined version uses Mamba's input to that rule. The local version omits it. In the direct version a linear projection of the post-percept Mamba state expresses all 48 numbers afresh, in the most recent camera's axes and relative to that date. It has no separate persistence of the corrections. All three retain the ordinary neural history, sensory record, shared memory and path of estimated uncertainty.

The 48 numbers describe **errors in a measured trajectory**. They are insufficient on their own to reconstruct the points, objects, visible wall surfaces or which routes are possible. A lookup also needs the original measured pose, ray and date. This trial does not correct the old camera's orientation or revise its measured depth. It cannot distinguish multiple incompatible poses by maintaining multiple maps. The uncertainty is a scalar accumulated along the interval. It can discount one stretch without debasing an entire walk. New evidence cannot lower an old contribution retrospectively in this design. A perfect interval, a repeat sighting and a large patch justify different levels of reliance.

## Two sources of learning

1. **What actually came into view?** The native image loss was already reaching Mamba through the predicted belief. I added a derivative through the spatial read, including the continuous geometry and strength of the read. Previous candidate sorting and binning do not supply that gradient themselves. A held-bin derivative can be local even when moving the point crosses a discrete boundary. The [direction check](LOCAL.md) explicitly moves the points to test this approximation.
2. **How far apart were two observations?** In training only, compose the reliable recorded increments between earlier dates and now. Predict their difference from the supplied, sometimes degraded, movement and score that displacement and its scale together. No indication of which camera was right, object centroids, routes, reward for fixing the camera or uncertainty labels enter this lesson. In the corrupted conditions the undegraded measurement is privileged. Neither a compass fixed to the building nor a globally meaningful origin is needed. The existing action-to-movement prediction and log-range losses use detached features in [the original trainer](../20261227_ap16_mazes/arm/maze/saccade/train.py#L186-L192). Predicting whether a step will succeed and recovering a prior displacement after seeing the result are distinct computations.

The sensory and consequence losses continue. The measurement lesson and the extra spatial derivative are independently switchable. The ordinary-loss-only fit gets no spatial pretraining or movement teaching on this continuation. All arms inherit the world trained on the original camera data. The image evidence that the location head uses is a hand-designed comparison of observed RGB-D inputs. A gain can establish learned use of that evidence without establishing discovery of depth, geometry or a notion of place from raw video.

## What could use it later?

The action system could ask for the measured point of a remembered object, or for the positions of surrounding surfaces, in the same current frame. It can use what returned and its reliability in the four layers before looking and refine its decision in the four layers after. It would have to learn whether a remembered surface blocks a route. Existing visibility does not guarantee that the motor retrieves or uses it. A clean future test is to change only a previously visible barrier, hold the current input and goal the same, and require a different first move when the route changes. This stage gives no motor a corrected address, does not train an actor, and cannot establish a navigation gain.
