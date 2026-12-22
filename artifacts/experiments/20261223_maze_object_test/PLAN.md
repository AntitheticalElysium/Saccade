# "Where did I see the red ball?" The object test, built before the model it will test

**For:** the user and Codex. Written before the code, 23 December. CPU only. **No Saccade code is read yet:** the pilot's first checkpoint comes later. Tonight the test itself is built and tried on raw patches, on trial mazes; the judge's mazes aren't touched.

**The question,** at a moment `t`, about any object of the maze: it is out of view, and has been for 65 steps or more. Where is it? The reader gets the object's colour and everything stored up to `t − 5`, and answers with one stored patch, or with "never seen".
The answer is right if that patch's own point lies on the object. All the objects of a maze are asked about at the same moment, over the same history: only the question differs.

**The reader** is the same small network for every source: a key from each stored patch's code, a query from the colour, one softmax over every patch and an empty answer. It is told no place, no time and no camera, so the code alone must say what a patch shows. It learns from the true
places on batches 10–19 and is tested on 20–29. That supervision is the probe's own: nothing of it ever reaches Saccade.

| Source, tonight | What it tells |
|---|---|
| the raw patch, as the encoder sees it (3 × 3 colours) | the reference a stored code must approach |
| the patch and its eight neighbours, averaged | whether a wider view of the scene helps |
| the raw patch, **asked for another object** | it must point at the other object: the question matters |
| the raw patch, **without the question** | what habit alone earns (the object seen most) |

*(A fifth control, another maze's patches, was dropped after a dry run on 72 mazes: every maze has the same three or six colours, so another maze also holds a red ball. Objects never seen are the control for false recognition.)*

**For the pilot,** the same reader then gets the sources Codex lists: the percept codes, the stored keys, each of the four stored values, all four, and Mamba's belief (which holds no patches: a head reads the direction from it instead). One rule for all: same mazes, same moments, same budget.

**An untrained network is read the same way** (added on 23 December): whatever it scores isn't learning.

**Read:** found (of the objects seen before), "never seen" said rightly and wrongly, and both together when the threshold is set on the fitting mazes. Intervals over mazes. Apart: objects never prompted before `t` (incidental learning), and those that never filled a patch.

**What it can't say:** whether Saccade *uses* such a memory. That needs a motor.
