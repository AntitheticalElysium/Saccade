# What must the memory be told about each sighting? Two facts, tested on new mazes

**For:** the user and Codex. Written before the code, 23 December. CPU only, small diagnostic readers on colours: no Saccade model is trained or read, and the frozen judge's mazes aren't touched.

**Why now.** Two changes are planned for the maze arm: telling the reader from which direction each place was seen, and carrying what it recalls into the present view. On places truly unseen for 65 steps, Codex's corrected numbers leave the first
unresolved (+3.5 points [−0.7, +8.0], 624 cells) and support the second (+3.7 [2.2, 5.1]). I'd rather know before building than after a pilot. The two sets of trial mazes (240 each) give about ten times the cells.

| | Claim | What else could explain a gain | The control that separates them |
|---|---|---|---|
| **Direction** | The reader picks better sightings when it knows the angle and the side they were seen from | More inputs, or a better fit on recent frames | The same two numbers, **shuffled among the sightings of the cell.** And only long returns count |
| **Carrying** | Shifting and scaling the recalled patch by its own geometry fits it to the present view | Blur: any resampling averages noise away | The same shift and scale, **taken from another cell** |

**Reader.** As before (`20261222_shift_audit/reader.py`, Codex's `values.py`): a small network scores each stored sighting that the arm's address would offer, a softmax with an empty answer, the content is the 3 × 3 colours. Fourteen epochs, the last one
kept, three seeds. Fitted on batches 10–19, tested on 20–29.

**Cells that count:** long returns by the judge's definition (five of nine points seen 65 or more steps ago in one frame, none since), from the recorded depth images. Split into those that a similar view (within 30°) saw, and those seen only from other directions.

**What each outcome decides,** intervals over test mazes:
- **Direction** beats the reader without it, *and* its shuffled copy: it goes into the arm. If not, it stays out: it is one more thing to learn for nothing.
- **Carrying** beats copying, *and* the wrong geometry: it goes in. If not, it stays out.
- On places seen only from other directions, neither may help: colour patches of 3 × 3 can't be turned. That would say the *model's own codes* must do the adapting, and the pilot must show it.

**What it can't say:** how much a trained Saccade would use either. Its codes carry more than colour, and its reader also matches content.
