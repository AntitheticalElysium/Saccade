# Can these games reveal a grip on the task?

After seven of the fifteen eye runs finished, I counted only 16 rewards over the combined 56,000 decisions (all arms pooled). This is a risk of too little scoring range. Without changing a pilot policy, add an evaluation reference and a check on the same starts.

1. Drive the 1,000-step courses with the same scripted instructor that labels every requested object. It has its own map-building and navigation code plus access to the observation annotations. It is a check on opportunities, not a competitive learned baseline.
2. Independently sample uniform random commands on the same maps for a low-information reference. Keep the same controller noise seed per layout for both families of comparisons.
3. On a sample of saved sensor-controlled trajectories, reproduce every position, payoff, requested identity and contact on a detached simulator with no teacher present. This checks for silent interactions between the teacher's temporary switches of task and the real simulation.
4. Report sample efficiency and route quality separately. If the most likely action is a poor way to use the distribution, the learned conditional action probabilities may do better when sampled. Independently of the fresh candidate results, compare the same four fresh policies at unit-temperature sampling on the same 24 starts per seed, sharing a tape of uniform variates for the categorical choices. Keep greedy as the primary endpoint. The sampling arm is a sensitivity test, never a replacement selected by the better outcome.

No new action enters the training sets, no trajectory is chosen for success, and no view from the future is available when the motor acts.
