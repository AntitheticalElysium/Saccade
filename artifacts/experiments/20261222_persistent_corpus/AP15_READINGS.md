# AP1.5's readings

**For:** the user and Codex, to discuss. Measurements, no decisions. AP1.5 trained from 16:07 on 22 December to 04:58 on 23 December: 15,625 updates, 25.6 M frames, half from single lives under standard rules, half from persistent worlds of several lives. One seed. World 1 is AP1's first world (15 December):
the earlier memory, single lives only. **Completed on 23 December with Codex's investigation** ([20261223_ap15_review](../20261223_ap15_review/RESULTS.md)), which corrects two statements below. Both are read on the same 1,009 DEV games and the same questions (S1). The persistent worlds are 144 other DEV worlds (`saccade/eval/memory.py`).

## 1. Places that come back

**In single lives, drawn after one step** (the share of ground read correctly in the drawn frame; the real frame read the same way is the ceiling):

| | Cells | World 1 | AP1.5 | Ceiling |
|---|---:|---:|---:|---:|
| Out of view for more than 8 steps | 4,639 | 94.5% | **97.7%** | 98.9% |
| over 256 steps | 488 | 92.2% | **96.9%** | 98.6% |
| **that had been seen to change before leaving** | 310 | 67.1% | **91.0%** | 97.1% |
| In view within 8 steps | 238,310 | 98.2% | 98.6% | 98.8% |
| Never seen | 5,020 | 70.1% | 71.4% | 99.4% |

**Across lives, in persistent worlds** (error of the cell's code, mean over noise levels; places last seen only in an *earlier* life):

| The denoiser's memory | Unchanged since: 10,036 cells | Changed since: 95 cells |
|---|---:|---:|
| **its own** | **0.0070** | **0.204** |
| only this life's | 0.0518 | 0.289 |
| none | 0.0521 | 0.290 |
| its own places, another world's contents | 0.2337 | 0.304 |

So it remembers what it saw before it died, 7 times better than without, and this life's memory alone gives nothing there. Sleep onsets are not harmed: memory lowers their error (0.0024 against 0.0027), the opposite of the memory fine-tuned on 21 December.

## 2. Mamba's memory: used, but not for what is particular to this world

Extra error of the reward forecast (nats per step; 221,435 steps in later lives):

| Mamba's read | All steps | Steps with a reward: 15,545 |
|---|---:|---:|
| its own | 0.1202 | 1.286 |
| removed | +0.0058 ± 0.0017 | +0.084 ± 0.026 |
| only this life's | +0.0013 ± 0.0008 | +0.026 ± 0.013 |
| **another world's earlier lives instead** | +0.0004 ± 0.0005 | **+0.007 ± 0.007** |

Taking it away costs about 5–7% of the error. Giving it another world's past costs almost nothing. It learned to use experience in general, and hardly this world's own rules. The clearest exception is worlds where zombies hit differently: removed +0.0116, another world's +0.0011 ± 0.0007.

## 3. Movement and outcomes

- **The movement head** is right on 99.99% of 175,512 moves, blocked ones included (13,957).
- **Reward, once the frame is seen:** 0.0061 nats against 0.0068.
- **Reward, before the frame,** under the original rules and with each world's own eye: 0.0878 against 0.0741, **18.5% worse** *(corrected: I had quoted uniform looks, 8%)*. **Codex found why.** 78% of it is one event, health recovering by itself. World 1 had learned the original clock by heart; AP1.5 has lived with several.
  On the 144 persistent worlds, where recovery is faster or slower, the same forecast is **0.103 against 0.557.** On 8,506 steps of the slow worlds world 1 was over 99% sure of a recovery that didn't come; AP1.5 never was. It lost precision under one rule and gained robustness under many. It still expects too few fast recoveries.
- **Commands tried from the same states:** the movement head, asked before seeing the result, is right on all 1,152 (Codex). *(Corrected: I reported "best immediate reward 96.9% against 93.8%". Only 32 of the 192 states have rewards that differ between commands, so that is 31 right instead of 30: no improvement can be claimed.)*

## 4. The eye

Served from the second checkpoint, withdrawn at the third, served again from the sixth (60% of training); every later candidate was "inconclusive", so the sixth's stayed. In the final reading its looks lower the forecast error of a changed reward by 0.035 nats [± 0.004] against uniform looks; world 1's eye gave 0.136. At every release the candidate
helped the forecasts of changed rewards and of deaths, and slightly hurt the reward forecast over all steps together (0.001 to 0.008 nats worse), which is what kept most of them out. Its looks go to the status rows in 43% of cases against 11%, and cover fewer zombies (55% against 72%) but more skeletons at night. Exchanging the two eyes' looks doesn't recover the lost forecast: each world does best with its own (Codex).

## 5. The price of trusting memory (Codex)

- **When a place changes unseen,** AP1.5 draws what it remembers more often: 48 of the 65 cases there are, against 28. It is right in 12, against 9. Most are tables and furnaces destroyed by arrows, and plants that ripened. Nothing in the picture announces these changes.
- **It keeps drawing arrows that are gone:** 22% against 10%. It also keeps more of those still there: 31% against 25%.

## To discuss

1. The memory of places does what it was built for, across lives. Nothing here speaks against carrying it to the mazes, where nothing changes unseen. On the rover, what endures and what doesn't will matter.
2. **From robust to informed.** AP1.5 copes with worlds that differ, but Mamba's read still says almost nothing about *which* world it is in: histories from worlds with the wrong recovery speed cost 0.00009 nats [−0.00002, 0.0002] more than histories with the right one (Codex). The earlier studies said why: predicting one step rarely needs it. A question for AW1,
   where choices would.
3. The eye gained less than in world 1. The mazes need its test before anything relies on it (`20261222_maze_3d/eye_test.py`).
