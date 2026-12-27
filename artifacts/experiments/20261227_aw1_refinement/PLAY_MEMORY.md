# Does the controller use memory when it plays?

Additional decision test specified before either policy evaluation. The teacher's full and shortened histories already distinguish demonstrations on fixed trajectories. Actual players can drift into other situations. A policy may depend on a read without it improving return. This check holds fixed the starting states, random draws, model checkpoints, policy weights and official acquisition used in the main live experiment. There is no retraining, scoring of a teacher or next-state feedback before the command.

On the carried policy compare the ordinary trajectory with four interventions from reset. Report the packed policy's direct denial too.

1. Deny the **motor's own** retrieval. Send just its legal null slot while preserving the normal random draws. The belief and world remain free to read. Earlier percepts, memory writes, the record and recent attention stay intact.
2. Deny all three consumers of the store **while keeping the record and recurrent state**. Hide the world identifier of every older entry for the duration of the step. The spatial candidate set and the list of old moments in the belief must both become empty. Restore the stored identifiers and keep the new observation. Again use a direct null reply in the motor.
3. Keep sampled entries at most 64 observations old. Missing entries have the original invalid-slot score. Keep the original offer count and acceptance computation.
4. Keep an equally sized selection irrespective of age. Pair with 3 by rotating the exact same eligibility decisions halfway around the random draw sequence. The number of offers can itself affect abstention. Compare 3 versus 4 as well as 3 versus 1.

The primary statistic is undiscounted return through 256 real actions or first death, paired by starting state with the original live tests. Compare controller access versus denial, and recent versus equally many unrestricted addresses. Ages only diverge after action 64. Verify no earlier command changes in either age control. With all interventions step zero must equal the observed intact start. Preserve zeros and unfavorable results. Use the same maps for both policy initializations and resample whole starts after averaging. The early pressure and the 256-action limit can make a small or null effect inconclusive for a longer task. Action changes do not establish better behavior.

[Interventions and CPU fixtures](deny.py) · [Paired effects and achievement rates](play_breakdown.py)
