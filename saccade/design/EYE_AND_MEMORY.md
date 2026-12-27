# Saccade · The eye, memory and belief

Designed by the user and Claude, tested by Codex, canonical in `saccade/` ([AGENT.md](AGENT.md) decision 6 gives the exact
form). A whole agent learned it from scratch in Craftax (Codex's AP1, 27 December), Mamba asking once per step. Its three rounds are
canonical since the 28th, and untrained.

## Memory in one paragraph

One store per world holds the agent's own experience, one entry per step, written once in the codes the agent used
at that moment. The memory keeps, binds, orders and serves. Every part that needs the past asks it in the same way, with its own
learned questions and its own reading of the answer, trained only by the objective it already has. What matters, and
how much an entry's age matters, is decided by each asker. No game fact or rule decides what is kept or found.

```text
  step t: what is seen, coarse and sharp · light · motion · command · what came of it, and how it surprised · Mamba's belief
                                   │ written once, never re-weighted
                                   ▼
                  one store per world: ordered, timestamped, causal, never decays
                                   │ one key, one way of asking
        ┌──────────────────┬───────┴──────────┬────────────────────────┐
     denoiser        Mamba, three rounds    the motor (AW1)      eye and value, later
        each with its own questions and its own contents, trained only by its own loss
```

## Principles

1. **The whole agent remembers.** Memory is a faculty, not a subsystem with rules for its users. Complex use
   comes from how the parts interact with one store.
2. **Store the agent's own codes.** An entry holds what the agent sensed and understood at that moment, in the
   codes it used then. It is lossy and improves as the encoders improve. Entries are not rebuilt when weights
   change: a world's store lives for about 40–80 training updates, and reads that kept their original keys worked.
   Exact raw data stays in the corpus and the simulator logs, for training and evaluation, outside the agent.
3. **One key, many questions.** Every consumer asks the same entries through the same key, with its own questions, and keeps its own
   contents ([below](#one-way-of-asking-agreed-25-december-the-user)).
4. **Learned, never ruled.** What is found, how recent it should be and what it means are learned through existing
   objectives. No new training signal, recall task, game fact or recency rule enters the agent.
5. **Legible from the first read.** A read learns its output side first, so its first, diffuse reads must already
   carry signal. Each field is stored in the code its users already have. Raw evidence and freshly learned codes
   failed for this reason (How we decide).
6. **Distinguish sensing, recalling and imagining.** Dreams read private copies and never write factual entries.
   One observation read twice is not two pieces of evidence.
7. **Present from the start.** Memory develops with the agent in AP1, as the hippocampus matures through use. It
   is not added to a trained world.
8. **Test the need.** Before attributing a failure to architecture, establish that the experience demands the
   skill, the evidence is accessible, the loss rewards its use and credit reaches the relevant weights.

## What memory does, and what the askers do

**The memory** (agreed with the user, 21 December):
1. **Keeps** every step, written once in the agent's own codes. Nothing decays and no strength is applied.
2. **Binds** everything about one moment into one entry.
3. **Orders and links:** each entry's time, life and world boundaries, and the link from a moment to what followed.
4. **Serves:** causal access (a read at `t` sees entries through `t−5`, and earlier lives after a signalled death),
   one store per world, private overlays for dreams, never rewritten by recall or dreams.
5. **Later, when storage is limited (the rover):** compresses or drops entries, chosen by how much the askers have
   used them, as MERLIN overwrites its least-used row, with replay re-encoding old entries into current codes.

**Each asker:** what to ask, how much each field counts in a match, how sharply to select, how much recency matters, whether anything
matches at all, and how to use the answer.

**Recency and salience are not memory mechanisms.** A shared write strength and a forget gate per reader were
dropped on 21 December. Codex's fits gave them a small, inconsistent gain (+0.001 nats, one of three fits negative)
and learned strengths that disagreed across fits; a common decay cannot single out one stale place; and the outcome
stream gains nothing from forgetting (no time constant beats none by more than 0.0005 nats,
[recency](../../artifacts/experiments/20261221_memory_readings/recency.json)). Salience at encoding, if needed when
storage is limited, is recorded as a fact about the entry for askers to use, never applied as a weight.

## What an entry holds

One entry per world and step, each part in the code that its organ already gives:

- **of each thing in view:** its look; the sharp look, where the eye was; where it is;
- **of the moment:** the light, the agent's own motion, the command that led there, what the display says, and Mamba's belief once it has
  taken the frame in;
- **with the next frame:** what came of it (reward, ending), how that surprised (what came, less what had been foreseen), and the command that was
  carried out;
- time, life and world.

There is no event type. On death, commit pending entries and reset the body,
recent attention, S4D record, Mamba, action and intention. Keep the store and the weights, and signal the
discontinuity. A new world starts a new store. A dream reads a private overlay.

## Memory operations

**Write.** Every step appends one entry. In training, the denoiser's part comes from the scored pass itself, so it is
computed at that frame's noise level. The level is stored with the entry as a fact and the denoiser's question adds its log to the
score; in life and dreams it is constant. This isn't write strength: nothing about the step's content or importance sets
it. The scored pass has already recalled, so an entry also carries some of what was recalled.

**Ask.** One operation, for every asker, described in [the next section](#one-way-of-asking-agreed-25-december-the-user). What differs is which moments each one
searches, and what it brings back:

- **The denoiser:** four questions for each world cell, among the sightings of that very spot. It brings back what it wrote there itself. The restriction to the same
  place is a shortcut for cost.
- **Mamba:** four questions per step and round, among all the moments of its world lived before the 64 frames being computed. It brings back its own view of a whole
  moment. Three rounds, before its fourth, fifth and sixth layers: a later one hears what came back before it.
- **The motor:** four questions per token, at every second layer, among all that its world has shown. It brings back the whole memory, and where it is from here.
- **Later:** the eye, and the value function (returns, in AL1).

"Nothing" is always one of the answers, and how much it weighs is part of the question.

**Time.** The store keeps each entry's time; each question decides what to do with it, through its weight on the log of the age. So resolution falls with age, as the
brain's time cells' does ([Cao et al. 2022](https://elifesciences.org/articles/75353)).

**Cost.** Codex's Craftax AP1 took 14 h 21 min for 25.6 M frames, checks included, on a 6 GB card. Longer worlds cost more: the asking grows with what there is to search.

## One step

- **Predict.** Use legitimate history, the preceding action and available motion. The physical prediction
  cannot see its own answer or a clean current glimpse. The ordinary long-memory read at step t sees
  observations through t−5. The recent window covers the intervening steps.
- **Look.** Awake, use the real periphery. In a dream, generate the periphery first. The eye uses available
  world features to choose one crop. No candidate sees its own sharp evidence before selection.
- **Correct.** After the crop, a refined retrieval may help the belief. Commit one corrected observation
  update. Preserve the actual observation separately from the interpretation.
- **Act.** Consume the logged action in AP1, and later the selected action. The current action cannot
  appear in the inputs used to predict it. A look or action changes the next experience.

## Why this form

**Biology.**
- An index binds what each region sensed at one moment; recall reinstates each region's content
  ([Teyler & Rudy 2007](https://experts.colorado.edu/display/pubid_53637),
  [Wheeler et al. 2000](https://pmc.ncbi.nlm.nih.gov/articles/PMC27159)). Keys sit in the medial temporal lobe and
  values in neocortex ([Gershman, Fiete & Irie 2025](https://arxiv.org/abs/2501.02950v2)). Each system also forms
  memories of its own ([Squire 2004](https://pubmed.ncbi.nlm.nih.gov/15464402/)).
- The brain stores processed codes, not raw input. Codes drift and memories transform
  ([Ziv et al. 2013](https://pmc.ncbi.nlm.nih.gov/articles/PMC3784308),
  [Moscovitch et al. 2016](https://pubmed.ncbi.nlm.nih.gov/26726963/)). Infant memory is lossy and matures through
  use ([Travaglia et al. 2016](https://pubmed.ncbi.nlm.nih.gov/27428652/)).
- Recency comes mostly from the retrieval cue: the context used to recall drifts over time, so recent memories
  match it better, without traces fading ([Howard & Kahana 2002](https://people.bu.edu/marc777/docs/HowardKahana02-JMP.pdf)).
  Everyday forgetting is attributed to interference ([Wixted 2004](https://cenl.ucsd.edu/Jclub/Wixted_2004.pdf)),
  and "lost" memories are often stored but inaccessible ([Ryan et al. 2015](https://pmc.ncbi.nlm.nih.gov/articles/PMC5583719)).
  Active forgetting ([Davis & Zhong 2017](https://pmc.ncbi.nlm.nih.gov/articles/PMC5657245)) and salience at encoding
  ([McGaugh 2004](https://pubmed.ncbi.nlm.nih.gov/15217324/)) exist as maintenance and as neuromodulatory signals from
  predicting systems. Forgetting helps decisions where environments change
  ([Richards & Frankland 2017](https://public.3.basecamp.com/p/8vUmWMnbvEhA5bz7X7qSaEkS/attachments/33022474-9435-11ee-9030-82252566b7e4/download/persistence-transience-memory.pdf)),
  so its use depends on the job and the world.
- Within the hippocampus one pathway separates patterns to keep distinct episodes and another overlaps them to
  extract regularities ([Schapiro et al. 2017](https://pmc.ncbi.nlm.nih.gov/articles/PMC5124075/)): the sharp
  spatial read and the pooling outcome read.

**Prior work.** No published system combines all of this in a world-model agent. Each part has a precedent:
- [MERLIN](https://arxiv.org/abs/1803.10760): one memory of the agent's own latent state, written every step,
  unweighted, read by the world model (three keys) and the policy (one key), each trained only by its own loss and
  setting its own sharpness. Later consequences are added to earlier rows. Nothing decays; when the memory is full,
  the row its readers used least is overwritten.
- [DNC](https://deepmind.google/blog/article/differentiable-neural-computers): the controller decides what is
  written and freed; the memory tracks usage and the order of writes.
- [Stick-breaking attention](https://arxiv.org/abs/2410.17980): the most recent high-scoring entry takes the
  weight first, with no position encoding. [Linear attention](https://proceedings.mlr.press/v119/katharopoulos20a)
  is the positive kernel and its associative table.
- Considered and not adopted on 21 December: learned forget gates
  ([Forgetting Transformer](https://arxiv.org/abs/2503.02130), [Expire-Span](https://arxiv.org/abs/2105.06548v2)) and
  write strength from surprise ([Titans](https://arxiv.org/abs/2501.00663), [MemoWM](https://arxiv.org/abs/2610.10778)).

A capability enters `saccade/` once an arm shows that it costs nothing, within a declared tolerance, where it
isn't needed, and that it can be used when the need exists. It does not have to show that current data needs it.
An explicit graph between entries, selective writes and a separate search are hypotheses for AL1 and the rover.

## One way of asking (agreed 25 December, the user)

> **A memory, a question and an answer are the same kind of thing: an experience, some of whose parts are filled.**

Canonical since 28 December. Whole agents have learned to live with it, in Craftax and, for two fifths of a training, in the mazes
([the first test](../../artifacts/experiments/20261225_grown_together/RESULTS.md), [the whole AP1](../../artifacts/experiments/20261227_ap1_shared/RESULTS.md)).

**A part is a field, and a field is whatever one of the agent's organs delivers** (the user). Nobody chooses the parts. Each sense, the agent's own motion, its command, what
came of it, how that surprised, its belief: one field each, in the code that organ already gives. A new organ adds a field to every memory, a blank to every question and a weight to
every asker. Older memories hold a blank there. A blank matches nothing.

| | Fields today |
|---|---|
| **Of each thing in view** | its look; its sharp look, where the eye was; where it is |
| **Of the moment** | the light; where I stood and faced; my motion; the command that led there, and the one I gave; what came of it (reward, ending); **what surprised** (what came, less what I had foreseen: 26 December, the user); what my body or the instruction says (Craftax's display, the mazes' colour); my belief; when |

**One operation.**

```text
score(memory) = sharpness · Σ share(part) · likeness(question's part, memory's part) − recency · log(age)
what comes back = the memories, each counting for softmax(score)          how strong the match was = log Σ exp(score)
```

- **One key for everyone.** Like is compared with like, field by field. Codes are compared by their cosine, in two learned views each; places by how near they are, at several scales.
  The views belong to the memory and are the same for every asker.
- **The asker's own,** set at each moment from its own state: what each part holds (what is present, what it wishes for, or nothing), how much each part counts (the shares add up to 1),
  how sharp the choice is, and how much recency matters. That covers direction, one match or a blend, and "the newest".
- **Its contents are its own,** as each area of the cortex keeps its own ([Gershman, Fiete & Irie 2025](https://arxiv.org/abs/2501.02950v2)).
- **The answer is an experience too:** it can be asked again, by the same asker or heard by another. Several questions at once show where memory disagrees.
- **Shortcuts for speed change nothing of the form.** The world asks "this very spot" of the few memories that show it.
- **Mamba asks too** (26 December, the user), in place of a blended read, a key of its own and notes it had to learn to write. It asks all the earlier moments of its world, in three
  rounds (27 December, the user): with a single one, its question was formed below the layer where answers enter, so it never heard them (`20261227_mamba_rounds`). A question that
  holds nothing blends the whole past: with what surprised, that is December's best memory of a world's rules (`20261223_memory_read`, `20261223_own_errors`), and several weights on recency are its
  several spans. A share on the situation asks "in moments like this one". What to take from a moment is learned when it is read, so no lesson travels back in time.
- **No wall between kinds of evidence.** The old split, spatial questions for the denoiser and contextual ones for Mamba, lives on in which memories each one searches (its own spot; its whole
  world) and in what it gets back. It is not imposed on what a question may hold: the motor needs both kinds in the mazes, and "when the ground looked like this, how much did I slip?" crosses it.
  Whether the split appears by itself is read in the test.

**Why.**
- **The brain** seems to have one operation and many questions: theories of recall, recognition and categorisation arrived at it separately. It keeps apart other *learners* that ask nothing
  (habits, regularities). Any element of an event brings back the others, in any direction. Sources, and what was read of each: [RESULTS.md](../../artifacts/experiments/20261225_one_recall/RESULTS.md).
- **Six askers of ours can live with it,** each with four to seven weights (`20261225_one_recall`, nothing trained). Every direction has its asker: the motor finds what it wants in the mazes 76% of the
  time asking from outside, 73% from inside, 84% from both. No rule made for one asker did noticeably better.
- **Fields do as well as parts chosen by hand** (`20261225_grown_together/fields.txt`): nothing lost in Craftax, by any asker. In the mazes the motor loses 5 points with one comparison per field, 1 with two.
- **Others do the same.** A search engine whose records are fields, their scores added with weights that the question sets, beat its rivals; with fixed weights it got 23% fewer first answers right
  ([mFAR, Li et al. 2025](https://arxiv.org/abs/2410.20056), paper and code). A model of how people learn categories finds what each dimension is worth by gradient descent on its own errors
  ([ALCOVE, Kruschke 1990](https://papers.nips.cc/paper_files/paper/1990/hash/8fe0093bb30d6f8c31474bd0764e6ac0-Abstract.html)).

**What it replaced:** the world's mixed key and its two kinds of heads, Mamba's key, addresses and learned notes, the motor's separate comparisons of looks and of situations, and every choice
of parts by hand.

**What a whole agent showed** (Craftax, 25.6 M frames, against AP1.5; one training; Codex, `20261227_ap1_shared`):

| | AP1.5 | One way of asking |
|---|---:|---:|
| Rewards foreseen, loss | 0.1034 | **0.1010** |
| Late in a world | 0.1013 | **0.0970** |
| What another world's memory costs, in place of its own | 0.0002 | **0.0217** |
| Damage dealt in this world, amount right | 55% | **73%** |
| The pictures' monitor | **0.00160** | 0.00163 |

- **The weights are learned.** One of Mamba's questions narrows from about 122 memories on ordinary waking steps to 2.6 on repeated awakenings, and ranks the earlier paid one
  first in 182 cases of 196. The denoiser's sixteen questions prefer about seven different sightings per return.
- **Following up matters.** Keeping the denoiser's earlier answers from shaping its later questions more than tripled its error on places hidden within a life.
- **The shared views learn little,** so the askers can hardly disturb each other through them. Put back to their first state in the trained agent, they serve nearly as well; whether a key
  fixed from the start would have done is open.

**Not known:** what three rounds bring to Mamba; rival memories kept apart; who else should hear an answer
([the programme](../../artifacts/experiments/20261225_way_of_asking/PLAN.md), phases 4 to 6); the cost of a question over a very long life.

## Experience

Use persistent Classic worlds. Terrain, plants, laws and time survive respawn. Reset all transient
creature and projectile state, including health, and exclude the former body from spawn occupancy.
Keep standard laws as the reference and vary water, cow and ripe-plant yields for the initial variable
condition. Reserve all 21 laws for stress testing. Do not give the agent the laws.

**Home stays clear.** Classic respawns on the nearest free cell to home, so an occupied home shifts the next life by
about one cell without the agent sensing it (376 of 6,467 later lives, every one with home occupied). Nothing can be
placed on the home cell in the new corpus, so every life starts at the same place. It is a rule of the world, not a signal
to the agent, and simulator positions stay in the logs for evaluation only. Correcting drift from landmarks waits for the
rover, whose drift is continuous.

For the full corpus, preserve player shares by transition, separate entire worlds across splits and
retain a standard first-life panel. Budget, world length, mixture and the case for regional variation
remain open. Compare world-level inference against a small cross-life context. A global constant or a
location statistic can solve some questions without retrieving a particular event.

## Eye and learning

Keep the current acuity and predictive eye. Give equal weight to visual and joint reward/continuation credit. Teach
continuously in shadow, start uniform, then use 80% learned looks after qualification and the learned distribution in
use. Compare with uniform and the incumbent on their own histories. Track exposure separately from objective weights.
The first fit's sites stay as half of every later fit, and its scale stays too: on world 1 at 23 M frames, dropping
both gained nothing (`20261222_saccade_audit`). Neither did a new head trained on three times the labels per site.
Whether the credit's noise or the head's inputs limit the eye there is open.

After memory helps reproducibly, compare two feasible sharp looks at one real moment. Replay the same
actions and subsequent observations with matched noise and separate writes, retrievals and beliefs.
First hold later looks fixed, then allow them to change. Score delays 1–4, 5–8, 9–32, 33–64 and beyond,
including later lives for sensory prediction. Motor returns end at death.

## How we decide

**What continuations of world 1 taught,** with the readers of that time; each line's numbers are in its folder.

| Question | Answer | Source |
|---|---|---|
| Does the world use the memory to revise a place that changed? | Yes. Stick-breaking heads add about 5 points; what they cost behind obstructions is unresolved | `20261218_phase2`, `20261218_capability_reader`, `20261218_request_context` |
| Can one store serve the denoiser and Mamba? | Yes, without interference and without synergy. One store rests on simplicity | `20261221_phase5` |
| What does Mamba's read give? | Mostly what kind of world this is, above all how dangerous; about a tenth is tied to what happened when. No recall of a single event | `20261221_ap1_decision`, `20261221_memory_readings`, `20261221_phase5` |
| What must a value be? | Something its reader can already read: raw evidence and new codes left the read worse than none | `20261221_shared_memory` |
| Can the scored pass write the store? | Yes: revision and obstruction hold, 16% less time. A small echo of what was just recalled remains | `20261221_memory_runtime` |
| Does Mamba's read need an age term? | No (under 0.03% of its loss). The denoiser's does: 2.7 points on changed places | `20261221_memory_runtime` |

**Learned from scratch** (AP1.5, one seed; `20261222_persistent_corpus/AP15_READINGS.md`): places seen only in an earlier life are redrawn with 7 times less error than without
memory; ground that had changed before the agent left is drawn right 91% of the time, against 67% for world 1; sleep onsets aren't harmed. Mamba's read is used, but hardly for what is
particular to a world. On the mazes, places long out of view are redrawn with 3.5 times less error than without memory (`20261222_maze_3d/RESULTS.md`).

**What is not known:** dreams; whether the echo grows over a full run, now that the belief is stored too and holds what it recalled.

**What any new form must show.** At its checkpoints, the store intact, emptied, and cut to the present life:
- **the world:** places that changed, places behind obstructions, sleep onsets, ordinary frames;
- **the belief:** the forecast of outcomes across lives, under each law;
- **the cost** in time, and an exact resume.

**Later:**
- **Memory and gaze.** Change the earlier memory and measure the next look. Change that look and measure its later benefit
  through the actual write and read.

Predeclare tests and controls. Keep learning and scoring separate. A supplied answer, a fitted probe or
an artificial comparison can locate a failure. State exactly what remains untested. Stop to discuss
findings that challenge the design.

AW1 adds imitation and measures acuity
(sharp versus blurred at the same position) and allocation (two different sharp looks), initially with
zero action weight in eye learning. AL1 tests independent decisions, return and qualified dream practice.

[Experience and resets](../../artifacts/experiments/20261217_memory_design_review/DECISIONS.md) ·
[Biological motivation](../../artifacts/experiments/20261218_association_audit/RESEARCH.md) ·
[Shared access](../../artifacts/experiments/20261218_shared_store_review/DISCUSSION.md) ·
[Association and reversal](../../artifacts/experiments/20261218_association_factorial/RESULTS.md) ·
[Shared memory study](../../artifacts/experiments/20261221_shared_memory/BIOLOGY.md)
