# "Where did I see the red ball?" The test works, and the mazes make it easy

**For:** the user and Codex. 23 December 2026. Planned first ([PLAN.md](PLAN.md)). Tried on 240 trial mazes after learning from 240 others. **No trained Saccade has been read:** these are the references for the pilot's first checkpoint.

11,911 questions about objects seen before and out of view for 65 steps or more, 3,017 about objects never seen. The same small reader for every source:

| What it reads | Finds it | Points at something else | "Never seen", said rightly | Finds it, never asked for before | Finds it, only ever seen small |
|---|---:|---:|---:|---:|---:|
| **Raw patches** | **89.2%** [87.6, 90.8] | 0.7% | 96.3% | 70.6% | 17.9% |
| Raw patches and their neighbours | 90.6% | 0.9% | 94.3% | 75.5% | 15.9% |
| **An untrained Saccade's** percept codes | 87.5% [85.6, 89.3] | 0.5% | 97.5% | 65.0% | 3.4% |
| its stored keys | 84.5% [82.4, 86.5] | 1.2% | 95.3% | 58.4% | 2.5% |
| its four stored values | 79.8% [77.8, 82.0] | 3.6% | 91.5% | 50.0% | 0.0% |
| Raw patches, not told which object | 2.8% | — | 91.5% | — | — |
| Codex's colour rule at 0.999, no learning | 67.3% | 27.2% | 51.0% | — | — |

- **Patches are enough to find objects like these,** and a learned question is what makes it work: the hand rule sees the same patches and claims half of the objects it never saw. Asked for another object over the same history, the reader points at that one 84% of the time.
- **An untrained network scores 80–88%.** Each object has one fixed, vivid colour, which survives any random encoding. **So a high score at the pilot would prove nothing.** What it can show:
  - *damage:* stored values below 80%, or below 50% on objects never asked for, would mean training erased things;
  - *learning:* only the two right-hand columns have room. Training should raise the values there, towards the raw patches and beyond.
- **Objects only ever seen small are a matter of sight.** No source finds more than 18% of the 647 questions. That is the eye's job, and the glimpse reaches only the stored values.
- **Squeezing 256 numbers into 16 per depth doesn't by itself lose the object:** random projections kept 80%.

**The limits:** it says nothing about telling two red balls apart, or following one that moves; objects here never do either. And finding isn't using: that needs a motor. A harder test of *things* needs harder objects than these mazes have.

*Corrected on the way.* A control with another maze's patches was dropped: every maze has the same colours. The first run let training see stored frames at a random phase; now every source is read at the same frames, one in three (first run: 88.3%, and 99.0% declined). Three seeds find 91.8–92.3% before the threshold.
