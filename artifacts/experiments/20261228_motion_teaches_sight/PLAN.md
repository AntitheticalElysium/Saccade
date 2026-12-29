# Can the agent's own movement teach its sight where it is?

**For:** the user and Codex. 28 December 2026, written before any result. The user's wish: the sense of place should be learned **inside AP1**, with what AP1 brings: everything from scratch, one pass over recorded play, no expert, no true positions given as answers, little room on the card.

## Why another teacher
[PLACE.md](../../../saccade/design/PLACE.md) lets the next picture teach the place: the same stretch is drawn twice, from two places, and the better picture wins. Codex tested it on the finished maze agent ([RESULTS.md](../20261227_localization_review/RESULTS.md)): it points the right way in 74% of cases for a shift and 39% with a turn, and a better picture can come from a
*worse* place that dodges the old memories. And in AP1 it can't work at first: the world can't judge a place before it can draw.

## The idea
**The mirror image of what the world already learns.** The world hides the look and foresees it from the place. Here the agent hides its place and foresees it from the look. A memory, a question and an answer are the same kind of thing, an experience with some parts filled in: "how did it look here?" leaves the look blank, "where have I seen this?" leaves the place blank.
The answer needs no teacher from outside, because the agent feels its own movement: over a short way that sense is good. So at any time it can lose itself on purpose (walk on a sense of movement made worse), look around, ask its memory, and check itself against the movement it really felt.
**Movement teaches sight where movement is good; sight then corrects movement where it is not.** It needs no world model, so it can start at AP1's first update.
- *In the brain:* a fly's compass is carried by its own turning, and learns within minutes which sights go with which direction ([Fisher 2019](https://doi.org/10.1038/s41586-019-1772-4), [Kim 2019](https://doi.org/10.1038/s41586-019-1767-1)). The leading model of the hippocampus is taught its place too: what sight says of it must agree with the place counted from the steps
  ([Whittington 2020](https://pmc.ncbi.nlm.nih.gov/articles/PMC7707106/); their code's `lg` and `lp_x`).
- *In robots:* perception taught by an odometry that itself drifts ([Nava 2021](https://arxiv.org/abs/2103.12007)).

## How the place is found: the memory completes the blank
One formula, the agreed one: a memory's score is how much its look is like what is seen, less how far it lies from where the agent now believes that surface to be. The sum over memories says how well the place fits all it sees. **The place that fits best is one step up that hill, worked out in closed form; three rounds, three steps.** The hill's steepness says how sure it is, in each direction: along a bare wall
it is flat, so sight says nothing there. The step is weighed against the place counted from the movement by the two doubts. A small recurrent network (here a stand-in for Mamba) says how far to trust what it recognised.

## The test
A small module alone, no world model: 480 mazes of the training corpus, the looks as the maze agent's eye codes them, true walks, movement made worse as in `drift.py`. Then it walks the **same 20 unseen mazes, with the same drift**, as [often.py](../20261227_spatial_belief/often.py) and Codex's [frequency.json](../20261227_localization_review/frequency.json), filing every moment where it then believes itself to be.

| | Never asks | Best hand-made judge so far | Exact places |
|---|---:|---:|---:|
| Old memories within 25 cm of where it looks for them (poor robot) | 7% | 34% | 96% |
| How far off it is, on average | 1.69 m | 0.88 m | 0 |

**Claim.** Its own movement is teacher enough. **Rival.** What it learns is only to follow its last steps closely, or to trust depth alone; or it holds on the mazes it was taught on. **What separates them.** Unseen mazes; the same with looks that belong to other surfaces; the same without anything older than 64 steps.

| | Passes | Fails |
|---|---|---|
| **1. It keeps its place** (poor robot, within 25 cm) | 65% or more | 40% or less |
| **2. It leaves a right place alone** (movement exact) | at most 5 cm off on average (Codex's one-view reader: 11) | more than 10 cm |
| **3. It recognises** | 15 points better than with wrong looks, and than without old memories | less than 5 better |
| **4. A teacher that drifts itself will do** (the rover: nobody feels its movement exactly) | keeps four fifths of the gain over never asking | loses half |

In between, we look together. Read beside them, without a mark: with the eye **untrained** (AP1's first hours); after how many updates it works; a slip of 1 or 2 m that it doesn't feel; whether its doubt says the truth.

**What each outcome rules out.** If 1 fails, movement isn't enough of a teacher in this form, and the next picture has to do it. If 3 fails, it is tracking and not recognition. If 4 fails, it can't teach a real robot. **What it can't show:** that Mamba learns it beside its other lessons, or that the world gains from it.

---

## Added at 3:00, after the first walks and before the fresh mazes: living the past again

**What the first walks showed.** With its memories put where it truly was, the localiser stays within 21 cm (median 14). With its own, 55 cm. So its sight is good, and what costs it is its own map: moments filed while it was drifting stay misplaced. And the first mark (65%) was out of anyone's reach under the rule that memories never move: a perfect recogniser gets 36%, or 47% if it bends its last stretch
along ([ceiling.py](ceiling.py)). Refitting every position gives 73%.

**The idea: replay.** Between two stretches of life, the agent lives an old stretch again: the same module, the same questions, with all that it remembers *now*; forwards from where the stretch's beginning lies, and backwards from where its end lies. The two are weighed by their doubts, and those moments are filed where that puts them. What was seen, felt and done is never touched. No new network, no graph, no rule about what to correct.
In the brain: after a run, rats replay their path backwards from where they are ([Foster & Wilson 2006](https://doi.org/10.1038/nature04587)); and a model in which replay corrects the map produces such sequences by itself ([Evans & Burgess 2019](https://papers.neurips.cc/paper_files/paper/2019/file/aa68c75c4a77c87f97fb686b2f068676-Paper.pdf), read).

**First reading, on the mazes that suggested it** (nothing retrained): two old stretches lived again for each new one, drawn at random: 44% to 59% within 25 cm.

**To confirm,** on 24 mazes never read here, 12 small and 12 large, same localiser, same poor robot. **Claim:** the whole map gets better, because what was recognised late reaches the moments filed before. **Rival:** it only smooths the last steps; or it works only where a walk soon crosses itself. **What separates them:** large mazes; and replay among the last 128 steps only.

| | Passes | Fails |
|---|---|---|
| **5. Replay corrects the map** | at least 10 points more within 25 cm than without, in small and in large mazes | less than 3 more in either |
| **6. ... all of it** | replay of any stretch beats replay of recent ones by 5 points or more | no better |
| **7. ... and spoils nothing** | movement exact: still at most 5 cm off | more than 10 cm |

Read beside them: how much replay is enough (2, 6), and whether its doubt still tells the truth.

---

## Added at 3:40: a lesson without any true place, as the idea has it

**What mark 4's training does wrong.** Its answer is the recorded count since the life began. On a poor robot that count is metres off after some hundred steps. So when the module rightly recognises an old place, the lesson calls it a mistake. After 400 updates it had learned nothing (0.536 m, against 0.532 without asking; the exact teacher was at 0.37). But the idea was that movement is good *over a short way*.

**The lesson as it should be: get lost on purpose, and find the way back.** The agent lives by its movement as it was recorded, drift included, and files its moments where it believes itself to be. In half of the lives of each stretch it is displaced by a known amount (5 cm to 2 m, up to 20 degrees) and senses its steps worse. The answer: where it believed itself to be, and on from there by the recorded steps, 64 at most. True places appear nowhere,
neither in the lesson nor in the memory (`place.py learn NAME teacher=own lives=0`).

**Claim:** recordings without a single true position can teach it. **Rival:** its own misplaced map spoils the lesson, or it learns only to trust its steps. **What separates them:** the exam of the plan, unchanged: true walks, never seen, old memories.

| | Passes | Fails |
|---|---|---|
| **4b. No true position anywhere** | keeps four fifths of what the exact teacher gained over never asking: 37% within 25 cm or more | loses half: 26% or less |

If it fails, AP1 needs recordings with good positions, or another teacher.

---

## Added at 3:55: no true distance either

The user's constraint for AP1: recordings "may lack ground-truth position and depth". The lesson above needs no true position. This run takes the true distances away as well: colours only, with the distances that Codex's network reads from them. It learned those from colours and short, noisy movements, without a label ([20261228_sensed_place](../20261228_sensed_place/RESULTS.md)); 89% are within a factor of 1.25, half of the surfaces within 12 cm of their true spot, one in ten over 64 cm off.
Given to a module that learned on true distances, they cost most of its gain (Codex). **Claim:** it can learn to live with them, by trusting each surface as it deserves. **Rival:** such distances are too poor to recognise a place by. **What separates them:** the same training on guessed distances (`teacher=own lives=0 sense=guessed`), the same exam, with guessed distances there too.

| | Passes | Fails |
|---|---|---|
| **8. No true position, no true distance** | 37% within 25 cm or more | 26% or less |

If it fails while 4b passes, AP1.6 needs a sense of distance, as the rover has one. This is the last run of the night on this question.
