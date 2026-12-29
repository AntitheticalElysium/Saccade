# Dreams with a moving camera: results

**For:** the user and Codex. 29 December 2026. AP1.6's last checkpoint, nothing trained, 96 held-out mazes. [The plan and its marks](PLAN.md) came before the results; the search for what breaks a long dream was added in the night, and is dated there.

## In short

1. **In dreams of 15 steps, a motor can practise.** All four marks pass.
2. **Dreams of 500 steps collapse,** far below the best published. But the maze isn't lost: the same views, drawn in one jump from what it had watched, stay good to the end.
3. **What breaks them is the memory, alone:** Saccade files what it dreams as if it had seen it, then takes it for evidence. The other three sources of its past do no harm.
4. **If a dream files nothing, the published test goes from 14.0 to 21.3 decibels** [19.9, 22.7], level with the best published (21.15). Filing *in doubt* changes nothing: the agent has never learned what to do with doubtful evidence.

## 1. Practice dreams: all four marks pass

1,440 dreams, one from every 64th moment of each maze, under the recorded commands.

| By itself | Mark | After 15 steps (5.4 m) | After 32 (11.3 m) |
|---|---|---|---|
| **The body within half a metre** of where it would be | over 90% | **96.7%** [95.4, 97.8] | 56.2% [53.3, 59.2] |
| **In a wall** | under 1% of the steps | **0.6%** [0.4, 0.9] | 1.0% [0.7, 1.3] |
| **Paid when it should be,** within two steps | over 80% | **90.3%** [86.4, 93.7] of 216 | 73.5% [68.9, 77.5] of 426 |
| **Paid for nothing** | under 5% | **0.6%** [0.2, 1.0] | 0.7% [0.2, 1.2] |

- **So AL1 can practise in dreams of the length it was designed for** (15 steps). Longer ones can't be trusted yet.
- **A dream holds or breaks; it doesn't fade evenly.** Told its place, the best fifth of the dreams are nearly as sharp after 32 steps (28.4 decibels) as after 4 (31.3); the worst fifth have collapsed (14.4). A dream that loses its way typically does so in one step, by turning 7 degrees too much or too little.

## 2. The published test: far from it, for a reason

PSNR in decibels, 48 mazes of 9 x 9, against the pictures that really followed.

| | 500 watched, 500 imagined | first 64 | 65 to 250 | 251 to 500 | 256 watched, 64 imagined |
|---|---:|---:|---:|---:|---:|
| Awake, one step ahead | 30.9 | 30.9 | 30.9 | 30.9 | 30.7 |
| **In one jump, told the place** | **24.9** [24.3, 25.4] | 25.7 | 24.7 | 24.8 | 22.9 |
| The average of what it watched | 18.8 [18.6, 19.0] | 18.9 | 18.7 | 18.9 | 18.6 |
| **Dreaming, told its place** | 17.4 [17.1, 17.8] | 24.3 | 18.6 | 14.8 | 22.1 |
| The last picture, held still | 15.9 [15.4, 16.3] | 16.2 | 15.8 | 15.9 | 15.5 |
| **Dreaming, told its heading** (as the published models are) | **14.0** [13.5, 14.4] | 22.9 | 13.5 | 12.0 | **21.0** [20.0, 21.9] |
| Dreaming by itself | 13.6 [13.2, 14.0] | 21.5 | 13.0 | 12.0 | 19.5 [18.6, 20.4] |
| Dreaming, told its place, with another maze's memory | 12.7 [12.5, 12.9] | 14.5 | 12.8 | 12.2 | 14.3 |
| *Best published* ([Table 1](https://arxiv.org/abs/2611.25610)) | *21.15* | | | | *24.72* |
| *Plain transformer; Mamba* | *16.95; 17.02* | | | | *22.02; 19.01* |

- **Not something to show.** Told its heading, the long dream scores 14.0 against 21.15, and under the average picture. The short one is in the middle of the table.
- **Its memory isn't at fault.** Any view of the next 500 steps, drawn in one jump from the moment it closed its eyes, scores 24.9, and as much at the end as at the beginning. (The jump is told its place, as one published model is: CoME, 15.80.)
- **Its own memory does serve in the dream:** against another maze's, it is worth 4.7 decibels [4.4, 5.1]. The fifth mark passes.
- **The body goes astray with the pictures:** told its heading, it is 0.4 m off after 64 steps and 6.6 m after 250.
- **One difference in training matters here:** all of the paper's models were trained to imagine 16 steps in a row. AP1 has only ever foreseen the next picture.

## 3. What breaks a long dream

**One source at a time.** 48 dreams, told their place, steps 65 to 250, decibels. Paired maze by maze, leaving the memory to life wins **8.8** [8.2, 9.5]; the window 1.6, the record 1.9, the belief 0.3 [0.0, 0.7].

| Source of the past | everything dreamt but this one | this one alone dreamt |
|---|---:|---:|
| **The memory** (filed moments) | **27.5** [26.8, 28.1] | **21.0** [20.4, 21.6] |
| The window (the last four frames) | 20.3 | 27.3 |
| The screen record | 20.5 | 26.2 |
| Mamba's belief | 19.0 | 24.5 |
| *All four dreamt: 18.6. None dreamt (one jump): 24.7. Sight: 30.9* | | |

- **The memory is needed to break the dream, and enough to break it.** The other three, dreamt, even help: they carry the scene from one step to the next.
- **How it looks:** a wall appears in front of the camera where there is none, is measured as near, filed, and stays. Many dreams end up facing one. (The film: `~/.cache/saccade_runs/20261228_maze_dreams/published.mp4`.)
- **How it works, as far as I could measure** ([inventions.py](inventions.py), 12 mazes): in the cells that go wrong, its own inventions carry 19% of what it recalls, against 10% in those drawn right. Where they carry most of it, they stand too near in almost half of the cases (45%, against 5%), as a wall in front of the true one would. But that is only a sixth of the wrong cells. For the others, I don't know how the damage spreads.

**The change, in two forms,** on the published test (500 watched, 500 imagined):

| | Told its heading | By itself | Told its heading, body within 1 m at the end |
|---|---:|---:|---:|
| What it dreams is filed as seen (as built) | 14.0 [13.5, 14.4] | 13.6 | 4% of the dreams |
| **It files nothing** | **21.3** [19.9, 22.7] | 15.4 [15.0, 15.8] | **44%** |
| It files in doubt (quality 0.1, that of a view drawn from noise) | 14.0 [13.5, 14.5] | 13.6 | |
| *Best published* | *21.15* | | |

- **Level with the best published, not above it.** Our interval holds its score; and by its other measures it is still ahead (mean squared error 0.0133 against our 0.0240; SSIM 0.70 against 0.67), because some of our dreams still lose their way entirely: the good ones draw at 25.4 decibels, the lost ones at 18.2.
- **By itself, it still loses its heading.** Right pictures keep its feet on the ground, not its sense of direction. That is the movement head, or the sense of place.
- **Doubt, added afterwards, isn't enough.** It works as intended: its inventions then carry half as much of the recall (10% instead of 19% in the wrong cells). The pictures are no better for it. I first blamed a preference for the newest sighting; that was wrong: a sighting ten times older counts for almost as much. In training, the agent has never met a memory that was wrong, so it takes what comes back at its word. Codex met the same lack from the other side, on this very checkpoint: with poor movement, believing misfiled memories costs more than twice the error of ignoring them, and *learning* how far to trust each brings nearly all that can be won ([its final test](../20261228_geometry_belief/RESULTS.md)).
- **Filing nothing isn't the general answer.** In a world that dreams can change, it would forget its own deeds after four frames. Mazes don't show that.

**Corrected during the night** (Codex): with the memory left as life left it, the first dreamt outcome was still written into the last real moment. One row in 500; on two mazes it moved the score by 0.0005 and 0.06 decibels. The runs above still had it; the code and its test no longer do.

**In practice dreams the change matters less:** after 32 steps, 65.7% [62.5, 69.0] of the bodies are in place when nothing is filed (56.2% as built, 57.6% in doubt), and 77.7% of the payments (73.5%). Over 15 steps nothing changes (97.2%). What a short dream loses is its direction.

## 4. What it says about understanding space

The maze is all there in its memory: any view of the next 500 steps can be drawn from it in one jump. What the agent lacks is the ability to tell evidence from its own ideas, and to carry on without seeing. It was never asked to: AP1 foresees one step ahead, always from a real picture.
