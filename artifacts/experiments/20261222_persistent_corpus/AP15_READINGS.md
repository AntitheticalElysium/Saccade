# AP1.5's readings

**For:** the user and Codex, to discuss. Measurements, no decisions. AP1.5 trained from 16:07 on 22 December to 04:58 on 23 December: 15,625 updates, 25.6 M frames, half from single lives under standard rules, half from persistent worlds of several lives. One seed. World 1 is AP1's first world (15 December):
the earlier memory, single lives only. Both are read on the same 1,009 DEV games and the same questions (S1). The persistent worlds are 144 other DEV worlds (`saccade/eval/memory.py`).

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
- **Reward, once the frame is seen:** 0.0061 nats against 0.0068. **Forecast before the frame:** 0.0897 against 0.0829 with uniform looks, 8% *worse* on single lives. Half of AP1.5's experience has other rules, so some of this may be honest doubt about which rules hold; not tested.
- **Commands tried from the same states** (192 simulator games): best immediate reward found 96.9% against 93.8%.

## 4. The eye

Served from the second checkpoint, withdrawn at the third, served again from the sixth (60% of training); every later candidate was "inconclusive", so the sixth's stayed. In the final reading its looks lower the forecast error of a changed reward by 0.035 nats [± 0.004] against uniform looks; world 1's eye gave 0.136. At every release the candidate
helped the forecasts of changed rewards and of deaths, and slightly hurt the reward forecast over all steps together (0.001 to 0.008 nats worse), which is what kept most of them out.

## To discuss

1. The memory of places does what it was built for, across lives. Nothing here speaks against carrying it to the mazes.
2. Mamba's read carries little about *this* world. The earlier studies said why: the world rarely needs it to predict one step. Is that a matter for AW1, where choices need it?
3. The eye gained less than in world 1. The mazes need its test before anything relies on it.
