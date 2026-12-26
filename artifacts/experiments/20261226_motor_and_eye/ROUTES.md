# Why are the before and after decisions different?

Follow-up after the primary 107-site CPU sharpness measurement. On 26 December the command changed 34.8% of the time between the provisional readout and the final one, but only 0.24% on downsampling the chosen pixels at the same address. These proportions measure different changes. The motor can revise a decision by using a better belief, by taking in coarse evidence, by using its final projection, or because the position of the glimpse affects its response.

## Natural inputs

On the same image and prefix, transfer a hindsight choice from a downsampled crop to the true crop. Transfer a location maximising the probability of the same teacher command from the other assignment to this one. Remove each command's mean across locations and the arbitrary offset common to all actions before comparing effects on logits. The comparison uses the same command coordinates, since correlations between two *different correct actions* can be negative even if the motor entirely ignores which goal is active. A location preference can also serve as a way of signaling an intended action without obtaining useful sensory evidence. Use an empirical average location response estimated from all **other** environments to test whether such a shortcut is possible. Labelled, hindsight selectors measure sensitivity. None is proposed for use or training.

## Removing paths

On the GPU replay of the pilot's actual 8,192 offers, recompute the post stage with the incoming belief held at the prior, with attention to the current fine entries disabled, and with both restrictions. Preserve the previous post-stage history. Include use of the pre state twice, so the extra learned output transform is the only change. Compare commands, margins against swaps and teacher log probability. In a second contrast use the current pre state but the updated belief conditioned on the other request. Keep the explicit goal, the fine keys and all pre computations unchanged. Distinguish updated evidence from reacquiring a task signal.

## Address and content

Use a cyclic permutation of the seven-by-seven grid to exchange the address where a sharp crop is taken with the address supplied to the belief and temporal/spatial embeddings. This uses each real piece of the same frame once on each margin. Score the two matched cases and both crossed ones. Compare location-induced changes in the motor logits when content alone or address alone changes. Off-diagonal inputs are physically contradictory. Do not add such lessons to training or interpret their performance as what realistic gaze achieves. Use this mechanism check alongside the stronger, coherent same-location downsampling and transfer tests. All of these are conditional on one decision. They cannot price effects on memory far in the future.

## Navigation

The physical test uses a simulated 15-by-15 maze with a separate renderer, its original physics, a fresh seed per layout and no lessons or actions passed into the policy. Per the pilot the agent receives exact camera geometry, the separate requested color and real observation stream, never the segmentation, scripted teacher route, desired action or target ID. All comparable fit arms use the same uniform fixation indices, sampled offers and noise generators until their actual choices change what is observed. Rewards, teacher agreement on states each visits and travel are reported alongside any failure to progress. Use one seed for a layout across all arms, paired resampling over independent layouts and individual training seeds. A short-route diagnostic has no standing as an official maze score.
