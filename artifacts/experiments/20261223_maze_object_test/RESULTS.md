# "Where did I see the red ball?" Raw patches are enough, for objects like these

**For:** the user and Codex. 23 December 2026. The test was planned first ([PLAN.md](PLAN.md)) and is tried here on raw patches, on 240 trial mazes, after learning from 240 others. **No Saccade code has been read:** this is the reference its codes must approach at the pilot's first checkpoint.

11,911 questions about objects seen before and out of view for 65 steps or more, 3,017 about objects never seen:

| | Finds it | Points at something else | "Never seen", said rightly |
|---|---:|---:|---:|
| The learned reader, raw patches | **88.3%** [86.5, 90.1] | 0 of 11,911 | **99.0%** [97.6, 100] |
| The same, with the neighbouring patches | 90.4% [88.9, 92.0] | 0.1% | 98.0% |
| The same, not told which object | 0% | 0% | 100% |
| Codex's colour rule, threshold 0.999, same questions | 67.3% | 27.2% | 51.0% |

- **It answers the question asked:** over the same history, asked for another object, it points at that one 83% of the time and at the first 1.6%.
- **Learning to ask is what matters.** The hand rule and the reader see the same patches. The rule claims half of the objects it never saw; the reader 1%.
- **No object slots are needed for this.** An object spreads over 6.5 patches, but its history holds a clear one almost every time.
- **Where it fails is sight, not memory.** Objects that never filled half a patch: 19% found (647 questions). Objects no patch centre ever fell on: 0% of 446, by construction. That is the eye's job, and the glimpse isn't in this test.
- **Objects never asked for before** are found less often: 70% [65, 75] of 3,293. They were also seen less; this test doesn't separate the two.

Three seeds find 91.7–92.0% before the threshold. **The limits:** each object has its own fixed colour and never moves. So it says nothing about telling two red balls apart, or following one that moves. And finding isn't using: that needs a motor.

*Corrected on the way:* a control with another maze's patches was dropped after a dry run, because every maze has the same colours.
