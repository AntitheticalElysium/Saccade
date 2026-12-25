# The maze judge and the trial corpus: what came out

**For:** the user and Codex. 23 December 2026. CPU only. No model was trained, and none has been judged yet. [PLAN.md](PLAN.md) says what was asked and why.

## 1. The trial corpus: 240 mazes

The collector equals the official environment step for step: same pictures (no pixel differs), poses, rewards and prompts ([check.txt](check.txt)). By the same code, against 240 mazes of the first corpus:

| | First corpus | New | New, mazes with bursts |
|---|---:|---:|---:|
| Forward commands that hardly move | 0.04% | 1.10% | 4.21% |
| Mazes where that happens | 12% | 34% | 100% |
| Walls met, per maze (with motion) | not recorded | 3.2 (2.3) | 11.4 (8.6) |
| Free squares entered | 66.9% | 66.0% | 66.2% |
| Rewards per maze | 9.3 | 9.1 | 7.5 |
| Cells last in view 65+ steps ago | 2.1% | 2.0% | 1.8% |
| Of them, also from a similar direction | 70% | 73% | 71% |
| Touches of an object that isn't the prompted one, per maze | not recorded | 4.3 | 4.2 |
| Prompted object seen before, but out of view | not recorded | 67% of frames | 66% |
| Full turns on the spot, per maze | 0.02 | 0.04 | 0.02 |

- **Walls are now covered,** at no cost to exploration or returns, and 2% fewer rewards overall. At this rate the full 2,880 mazes would hold about 9,300 meetings with a wall.
- **The player never looked around:** a full turn on the spot in one maze out of 25. **Added on 23 December (the user):** from batch 20 on, another quarter of the players turn once round now and then. In 240 more mazes ([census-v2-turns.txt](census-v2-turns.txt)) those players do it 1.7
  times each, and places last seen 9–64 steps ago rise from 2.8 to 3.5% of cells. Exploration (66.0%) and long returns (2.0%) don't move; rewards 9.0 per maze against 9.1.

Full tables: [census-v1.txt](census-v1.txt), [census-v2.txt](census-v2.txt).

**Objects and patches,** on the 96 judge mazes: an object of 6 pixels or more touches 6.5 cells on average, and in 44% of its views no cell is mostly that object. 2.6% of cells hold any object pixel. In Craftax one cell is one object.

## 2. The judge

96 new DEV mazes, 48 frames each: 373,248 cells, of which **11,349 long returns** (8,165 seen from a similar direction, 3,184 only from others, 364 on objects); 23,808 moments with all six commands, of which 700 first meetings with a wall on a command not taken; 2,304 drawn moments; 19,087 touches.

**It gives the right verdict on every planted answer** ([test_judge.txt](test_judge.txt)): 10 for memory, 9 for motion, 4 for reward, 2 for pictures, and an untrained network's answers to every question. With no real difference it says "gain" in 1.0% of 300 shuffles. A gain must save more than 2% of the error: a copy
at 3% strength is one, at 2% it isn't. It sees walls known at 20% strength, not at 10%: knowing only one's own motion already earns 10 of the 64 points there are.

**What a perfect copier would gain,** in colour: on long returns 41% less error than the average contents. From a similar direction 57%. **From other directions, nothing (−7%):** copying can't help there, only adapting what is recalled can. That group is where the
planned changes must show.

## 3. What testing the judge corrected

| Fault | Found by | Now |
|---|---|---|
| A model cautious everywhere passed as "knows walls", and so did one stuck against a wall that only felt its own motion | planted answers | First meetings only; against the same command at the same speed in the open, and against `blind.py` |
| **16% of the "long returns" had been in view within 8 steps.** The ray had to reach the same *piece* of the scene, but floors and walls are made of overlapping pieces | comparing with the depth images | The ray must reach the same point. The two methods agree on 99.1% of long returns |
| Only 76 long returns showed an object | counting | Frames where an object comes back were added: 364 |
| **An untrained network "followed commands",** in motion and in pictures | reading one (23 December, before any trained model) | An answer must be nearer to its own command's truth than to the others', and nearest for more than half of the commands. A constant answer now scores exactly 0 |
| The same network came within a hair of a memory "gain" of 0.02% of the error | the same | A gain must save more than 2% |

**For Codex:** `surface_truth.py` line 31 asks for the same piece too (`tag == geom[idx]`), so your counts of long returns are probably a little high as well.

**A property of the depth sensor:** the renderer takes each pixel's depth from the first of its four samples, 0.375 pixels below the centre. On the floor that is about 1.3% of the distance. Colours are centred.

## 4. Not done

- **Reading a trained model.** `20261222_maze_3d/answers.py` lets a checkpoint answer every question: 38 minutes on the laptop's GPU. It has only read an untrained network: no gain, walls unknown, commands and instruction ignored, as it should be.
- **FINAL** (batches 6–9) isn't collected. **The full corpus** waits for the discussion.
- The judge is frozen in `frozen.json` (`python freeze.py check`). It was frozen again on 23 December for the two faults above and for the turning players (from batch 20); its mazes and its questions haven't changed.

## A fault in the reward question (found 24 December)

It asks about every touch, also when the body was already against the object. The game never pays there: the first contact pays and changes the instruction, and a new one skips what is being touched. That is 16,412 of the 19,087 touches, and in none was the object really the one asked for. So "not followed" can come from a model that knows the game well. **Read it on fresh contacts only:** [instruction.py](../20261222_maze_3d/instruction.py). The frozen files are unchanged, and the other questions don't use touches.
