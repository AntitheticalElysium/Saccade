# Does the answer become a query?

The early design describes two possible kinds of recurrence. Across steps, the corrected state may inform the next retrieval. Within a moment, a motor may ask a second question after the first answer. The current mid-stack Mamba read is below only the last three mixers. Check whether the preceding answer can actually change its next cue, as distinct from the values it will see when the next block is written.

On the 5,000-update Craftax world, DEV indices 0, 1, 48, 72, 108 and 143, choose two prespecified times per world at 900 and 1,800 observations (advance up to 63 steps to allow a continuing life and at least two more observations in the block). Intervene on the availability of a real read at that step only. Re-run the whole history twice, once with the factual write tape and once letting the subsequent store respond to the change. Hold all actions and observations fixed. Measure the signal added by the read, the upper-layer corrected state, the raw input to the next Mamba request, the request itself, the answer and the change after the next block. Test an identical replay and a changed input control. Trace the construction of the broken field and differences between streams. This is a path diagnostic. It cannot say which way of wiring feedback learns better.

## What the probes showed

At 12 fixed interventions across six worlds the corrected upper state moved by a median 12.05% of its previous norm on the edited step and 1.45% at the next observation. The **input to every subsequent recollection and the questions themselves were identical**. They remained identical even when later writes were allowed to change. If the row history was held fixed the answers also remained identical after the pulse. Allowing the later store to respond changed some answers after a new block was written. Substituting a real previous sensory input as a positive control changed the current query every time.

This follows from the layer order. An answer enters above layer 3. On a fixed observation and action stream that preserves the computation from which later queries originate. Indirect paths through future observations, behavior and stored data remain possible. The motor really can ask a follow-up question. A controlled exchange of one first-round answer changed the vector of the second-round questions by around 25% in norm. [Motor comparison](HANDOFF.md)

I would keep the efficient Mamba reader for aggregation and test a genuine feedback route only when the agent needs to ask “which event?” and **then** make a new request conditioned on that answer. There is no evidence here that putting the same read at a different layer would improve the agent.

**Noise control.** The first 256 values of the broken channel were identical across all six one-world CPU replays. The seed is tied to the stream metadata, which repeat on these single-world passes. In multi-stream training the metadata can differ. This is a useful irrelevant input, with no evidence of exploitation here. It is weaker than independently resampling the test stream. A cleaner follow-up would compare several independent test noises and both address-only and complete field removal.

[Program](feedback.py) · [Traces](reentry.json)
