# Saccade · The eye, memory and belief

Designed by the user and Claude, tested by Codex, canonical in `saccade/` ([AGENT.md](AGENT.md) decision 6 gives the exact
form). It has not been trained from scratch yet: the next AP1 does that.

## Memory in one paragraph

One store per world holds the agent's own experience, one entry per step, written once in the codes the agent used
at that moment. The memory keeps, binds, orders and serves. Every part that needs the past reads it with its own
learned question and its own reading of the answer, trained only by the objective it already has. What matters, and
how much an entry's age matters, is decided by each reader. No game fact or rule decides what is kept or found.

```text
  step t: sensed tokens · look · motion · action · observed outcome · Mamba's state after the step
                                   │ written once, never re-weighted
                                   ▼
                  one store per world: ordered, timestamped, causal, never decays
                                   │ one read interface; each reader its own kernel
        ┌──────────────────┬───────┴──────────┬────────────────────────┐
     denoiser        Mamba, mid-stack       eye, later        motor and value (AW1, AL1)
        each with its own query, key and value projections, trained only by its own loss
```

## Principles

1. **The whole agent remembers.** Memory is a faculty, not a subsystem with rules for its users. Complex use
   comes from how the parts interact with one store.
2. **Store the agent's own codes.** An entry holds what the agent sensed and understood at that moment, in the
   codes it used then. It is lossy and improves as the encoders improve. Entries are not rebuilt when weights
   change: a world's store lives for about 40–80 training updates, and reads that kept their original keys worked.
   Exact raw data stays in the corpus and the simulator logs, for training and evaluation, outside the agent.
3. **One interface, many questions.** Every consumer reads the same entries and learns its own query, key and value
   projections. Keys are per consumer: one shared address made predictions at changed places 13.4% worse (12-20
   pilot). The similarity a reader uses can differ by job (below).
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

## What memory does, and what the readers do

**The memory** (agreed with the user, 21 December):
1. **Keeps** every step, written once in the agent's own codes. Nothing decays and no strength is applied.
2. **Binds** everything about one moment into one entry.
3. **Orders and links:** each entry's time, life and world boundaries, and the link from a moment to what followed.
4. **Serves:** causal access (a read at `t` sees entries through `t−5`, and earlier lives after a signalled death),
   one store per world, private overlays for dreams, never rewritten by recall or dreams.
5. **Later, when storage is limited (the rover):** compresses or drops entries, chosen by how much the readers have
   used them, as MERLIN overwrites its least-used row, with replay re-encoding old entries into current codes.

**Each reader:** whether and when to ask, what to ask, what counts as a match (its own key over any field, the
entry's age included), how sharply to select, how much recency matters, and how to use the answer.

**Recency and salience are not memory mechanisms.** A shared write strength and a forget gate per reader were
dropped on 21 December. Codex's fits gave them a small, inconsistent gain (+0.001 nats, one of three fits negative)
and learned strengths that disagreed across fits; a common decay cannot single out one stale place; and the outcome
stream gains nothing from forgetting (no time constant beats none by more than 0.0005 nats,
[recency](../../artifacts/experiments/20261221_memory_readings/recency.json)). Salience at encoding, if needed when
storage is limited, is recorded as a fact about the entry for readers to use, never applied as a weight.

## What an entry holds

One entry per world and step, written once the step's evidence exists:

- the sensed periphery tokens, the glimpse with its fixation, and lighting;
- sensed motion and the learned place code;
- the action taken;
- Mamba's state after the step, which carries the observed outcome because reward and termination enter its input. A
  separate field for the outcome added nothing (`20261221_phase5`), so there is none;
- time and life.

There is no belief-at-encoding field and no event type. On death, commit pending entries and reset the body,
recent attention, S4D record, Mamba, action and intention. Keep the store and the weights, and signal the
discontinuity. A new world starts a new store. A dream reads a private overlay.

## Memory operations

**Write.** Every step appends one entry. In training, the denoiser's part comes from the scored pass itself, so it is
computed at that frame's noise level. The level is stored with the entry as a fact and the reader adds its log to the
score; in life and dreams it is constant. This isn't write strength: nothing about the step's content or importance sets
it. The scored pass has already recalled, so an entry also carries some of what was recalled.

**Read.** Consumer `c` asking at step `t` weighs every eligible entry `i` by its own similarity and normalizes:

```text
weight(c, t, i) ∝ similarity_c(q_c(t), k_c(i))        answer = Σ_i weight(c, t, i) · v_c(i)
```

- **Denoiser:** one query per cell; its key draws on the place code and the entry's age, and its value is that
  cell's tokens. Mixed heads: softmax heads, and stick-breaking heads,
  where the newest entry the query accepts takes the weight first
  ([Tan et al. 2025](https://arxiv.org/abs/2410.17980)). Stick-breaking is recency gated by content, inside the
  reader; it added 5.7 and 4.8 points on revision; its cost behind obstructions is unresolved (lower bound −1.43).
  Restricting candidates to the same place stays as a shortcut for cost.
- **Mamba:** one query per step from its residual stream before mixer 4, with the normalized positive kernel
  (eight channels): with Mamba's own stored state as the value it beat softmax clearly (4.5% against 0.7% over no
  history, Codex). Its value is that state's view of the next step. Asking from the percept or from the action token was
  equal within noise. The kernel read is kept as an associative table (8 × 256), equal to reading the rows within
  2.7 × 10⁻⁷.
- **Later:** the eye, the motor (value from the action field) and the value function (returns, in AL1).
- An explicit empty answer is an option per reader, kept only where it helps: the denoiser's softmax heads have one.
  Mamba's read has none: with one, an earlier form learned to answer nothing (`20261218_memory_in_belief`).

**Time.** The store keeps each entry's time; each reader decides what to do with it. The denoiser has a learned clock on
log age, so its resolution falls with age as the brain's time cells' does
([Cao et al. 2022](https://elifesciences.org/articles/75353)). Mamba's reader has none, which makes its read an exact
8 × 256 table at constant cost.

**What is stored today.** Only what the two readers use, with position, life, world, noise level and time. The full entry
above is the design; the corpus keeps the raw frames, and a new reader (the eye, the motor) adds the field it needs.
Codex's version also archived every sensed field on the CPU; nothing in AP1 reads it.

**Cost.** No mechanism beyond the reads: each reader's projections and heads. Codex projects AP1 at 13.4–13.8 h on a half
original, half persistent mixture, and 14.4 h if the draw is all persistent and heavy. The canonical trainer runs at the
same speed. Longer worlds cost more, so the corpus's world length sets the margin under 14 h.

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

## Open: one way of asking (the user, 25 December)

**The idea.** One way of asking for every consumer, never one question. A question is a memory with parts missing. Each consumer learns
which parts to give, how sharply to focus (one match or many) and how many times to ask. It is written here as an open question. Nothing is
replaced for it.

**Where the readers stand.** All three already compare a cue with the entries, sharpen the scores and blend the answers, which is the form
most memory models share ([Millidge et al. 2022](https://proceedings.mlr.press/v162/millidge22a.html)):

| Reader | Its cue | Focus | Depth |
|---|---|---|---|
| World | This exact spot, then content and age | Learned; two heads take the newest match first | One read per pair of layers |
| Mamba | The situation | None: it always blends everything | One read |
| Motor (`20261224_maze_motor`; the eye later) | Look, situation, place, age | Learned, from one match to many | Four rounds |

**For it.** In the brain any part of an event can bring back the rest ([Horner et al. 2015](https://pmc.ncbi.nlm.nih.gov/articles/PMC4506995/)).
TEM asks one memory by place or by what was seen; its transformer version proposes that any subset of parts could be the cue, their likenesses
added up, and doesn't test it ([Whittington et al. 2022](https://arxiv.org/abs/2112.04035), section 7). MERLIN's world model and policy share
the store and the formula, and each learns its own questions.

**Against forcing it.** On 20 December the world, the eye and Mamba were given a common cue. Returns to places that had changed were predicted
13.4% worse, and neither main goal was met (`20261220_joint_init`; a short continuation in Classic). The world's place rule also makes its read
affordable: in mazes, about 90 candidates per cell, not the 40,000 in store. It stays, until a rover's uncertain position turns "this spot" into "somewhere like this".

**First test: can Mamba recall a single event?** Beside its blended read, which stays as it is:
- a second read in the motor's form: situation compared with situation, a learned focus, an empty answer, an output that starts at zero;
- **the need first** (principle 8): a task where one past event decides the forecast. "Did this already pay, since I was reborn?", with Mamba's own state cut to
  64 steps: 332,569 training cases in the persistent worlds, and 46,566 more where an earlier life is a match that misleads. "Did it ever happen?" isn't enough: a sum answers it;
- **the control:** a second blended read of the same size. If it does as well, what helped was capacity, not focus;
- **the check:** take that one event out of the store. If the forecast doesn't change, it wasn't recalled.

Nothing is replaced unless the focused read adds what the blended one can't, and costs nothing elsewhere. It waits for the result of the first motor,
which tests this form on one consumer.

**Open question 1: can several matches be kept apart instead of averaged?**
- **Fast recall keeps them apart, by taking turns.** When a rat's surroundings are switched at once, its recall network flickers between the two places, often with a
  complete replacement from one cycle of about 125 ms to the next, "rather than sliding through a continuum of intermediate activity states" ([Jezek et al. 2011](https://doi.org/10.1038/nature10439)).
  At a fork, the two possible paths alternate in the same way ([Kay et al. 2020](https://pmc.ncbi.nlm.nih.gov/articles/PMC7126188)). In people, competing memories come back at
  different moments of the same rhythm ([Kerrén et al. 2022](https://elifesciences.org/articles/80633); seen after repeated recall).
- **Blending exists, slowly or by another path.** Mice that met many goal places match their distribution better after 30 days than after one ([Richards et al. 2014](https://doi.org/10.1038/nn.3736)).
  A model of the hippocampus gives single episodes and regularities a pathway each ([Schapiro et al. 2017](https://pmc.ncbi.nlm.nih.gov/articles/PMC5124075)). People's choices
  are explained better by recalling single past outcomes than by a running average ([Bornstein et al. 2017](https://pmc.ncbi.nlm.nih.gov/articles/PMC5490260)).
- **A chain brings back several, but not all, and only if it doesn't turn back.** In a model that predicts how many words people recall, each word calls the one most like it, except the
  one just recalled. It ends up going round in circles: about √(3πM/2) of M are found ([Naim et al. 2020](https://arxiv.org/abs/1905.02403)).
- **Focus is not binary, but success may be.** People either fail to recall a place or recall it with varying precision
  ([Harlow & Yonelinas](https://pmc.ncbi.nlm.nih.gov/articles/PMC4466092)). In the model closest to attention, a cue can settle on one memory,
  on the average of a few alike, or on the average of all ([Ramsauer et al. 2020](https://arxiv.org/abs/2008.02217)).
- **What an average loses,** measured on the motor's codes (`20261225_way_of_asking`): two memories side by side say which place goes with which look 86% of the time, their average 9%.
  An entry is a sum of its parts, so an average keeps the parts and loses who belongs to whom.
- **Ours:** every question returns one average. The motor is built to ask 32 at a time, and each could settle on a different match, but nothing makes
  them differ. In the pilot they didn't: 4 questions, eight times each.
- **Candidates:** taking turns, where a later round passes over what an earlier one found (the world's newest-first heads already do this along
  time); or returning the best few as separate answers. "Several" must mean several places or events, not several sightings of one.
- **The need:** in mazes each thing has its own colour, so rival matches are rare. Similar situations that ended differently are the real case.

**Open question 2: can depth be learned instead of fixed at four?**

| | Who decides the depth | How |
|---|---|---|
| [LoopFormer](https://arxiv.org/abs/2602.11451) (read in full) | **The user.** Its authors name depth per input as future work | One block repeated, told where it is and how big its step is. A short route is trained to end where the full one does. 1.5 times the training computation |
| [T-LoopFormer](https://arxiv.org/abs/2609.15160) | Each token, before it starts | A small router reads its first state. 3.7 loops of 8 on average |
| [Frey et al. 2026](https://arxiv.org/abs/2603.08391) | Each token, at every loop | A learned chance of stopping weighs every loop's result. The ordinary loss alone; no penalty on depth |
| [MEMO](https://arxiv.org/abs/2001.10913) | The reader of a memory, at every hop | It stops once its attention no longer moves, as in a model of human recall (REMERGE). Trained by reward, with a cost per hop |

- **What fits us:** Frey's stopping needs no new objective and no rule, and MEMO's signal is the natural one for a memory: ask again while the
  answers still change. LoopFormer's training is the shortcut idea our denoiser already uses. It would make depth adjustable, not learned.
- **A warning from LoopFormer:** simply stopping early in a looped model gives states that barely change from loop to loop. Depth has to be trained for.
- **What stands in the way:** the motor's four rounds have their own weights, each beside another pair of the world's layers. Learned depth needs a
  round that can be repeated.
- **First reading, without training:** in the finished motor, does leaving out each round change its choices, and do its questions differ?

**A chain, or many questions at once?** Neither is better in general. A chain is needed when the next question is in the last answer; independent facts are better asked for together, being easier to
learn and quicker. When old walls decide the way in a large maze (measured without a model, `20261225_way_of_asking/way.txt`), one volley around the body gives the right command 12% of the time, a pure chain 81%
after four steps, and one step followed by a volley 88%: first where the thing is, then all the old walls near the line to it.

**Focus belongs to each question.** MERLIN, the DNC and its masked version ([Csordás & Schmidhuber 2019](https://arxiv.org/abs/1904.10278)) set how sharply to compare, and the last one also which parts, for each question.
The first motor can too, by adding to what it looks for: from 0.6 to 3.4 times its head's sharpness, moment by moment. What it lacked was variety: its eight tokens had become copies of each other
(`20261224_maze_motor/RESULTS.md`).

**The programme** (`20261225_way_of_asking/PLAN.md`; phase 1 is done). The user, 25 December: the aim is how an agent recalls, guided by the brain, whatever it does and wherever it lives. A world shows whether a
faculty works; it never justifies one. Seven phases, each ending with a discussion:

| Phase | Question |
|---|---|
| 1 | What can bring back what? The recall panel, without training, and the yardstick afterwards |
| 2 | The cue: parts chosen by us, or the whole present state? |
| 3 | Whether to recall at all: a gate that opens when the present leaves a gap |
| 4 | One event, several kept apart, or the gist |
| 5 | What comes back, and who hears it: one recall into the belief for everyone, or private ones |
| 6 | And then? The answer as the next cue, across moments first; following an event forward |
| 7 | Grown together, in a new AP1, in more than one world |

**What phase 1 found** (`20261225_recall_panel/RESULTS.md`; no training, Craftax and mazes, one trained agent each, read once on held-out worlds):
- **Two kinds of recall.** Sight and place lead back to the same event (47 and 42% of the time by plain likeness of looks; the belief 12 and 21%, chance 4%). The belief leads back to the same kind of moment,
  and another world's past does it nearly as well. What it recalls, it already knows: read directly it tells rewards to come better (0.81 and 0.99, against 0.62 and 0.90; 0.5 is no telling).
- **An event wants one memory, a kind wants many.** How sharply to recall belongs to the question.
- **What is wanted decides which parts of the present count.** One mix for all costs each want 4 to 16 points of closeness. Even one perfect recall for all would cost 4 to 10.
- **The look holds the thing, but its likeness compares the picture.** In another light, plain likeness finds 9% of the events, a view learned from the agent's own returns 44%. So looks need a learned comparison, not another code.
- **A match says how far to trust it:** familiar or new, right or wrong. None of our readers is told.

Proposed, not agreed: decide phases 2 to 4 by design from these facts instead of small trainings, and first ask what the belief lacks that memory has.

**What the second panel found** (`20261225_one_recall/RESULTS.md`; no training, same agents and worlds, eight claims with their marks set first). The user: one could ask by the inside for the outside, or by both; and the denoiser, the eye and the motor ask too.
- **The brain seems to have one operation and many questions.** Theories of recall, recognition and categorisation arrived at it separately: compare part by part, each part counting as much as attention gives it. What it keeps apart is other
  learners that ask nothing (habits, regularities). Whether familiarity is a system of its own is disputed.
- **Six askers of ours can share one operation,** with four to seven weights each: the world, the eye, the motor both ways, the belief, the value. No rule made for one of them did noticeably better.
- **Every direction has its asker.** The motor finds what it wants in the mazes 76% of the time asking from outside, 73% from inside, 84% from both.
- **An answer can be asked again.** In Craftax nearly all the motor's misses were true memories gone out of date; "what stands there now?" lifts 70 to 85%. In the mazes the asker gives that second answer no weight.
- **How much the recalled memories disagree** tells the eye where it will be surprised (62 and 69%, 50 being no telling; how long ago it was seen: 52 and 59).
- **Recalling single events adds nothing to the belief** about rewards, harm or waits (under half a point), on top of the blended read it was trained with. The world, the motor and the eye are the ones who need to ask.

**Proposed shape, for the user to accept or not.** *A memory, a question and an answer are the same kind of thing: an experience, some of whose parts are filled.*
- **Parts** of a thing seen: its look, as it was and freed from the light; its spot. Of the moment: where I stood and faced, the light, what I needed, whether that need was met, what I believed, when.
- **`recall(question, weights)`** compares like with like in one key that all askers share, and gives back the event and how strong the match was. Each asker keeps its own contents, as each area of the cortex does.
- **The asker's own:** what it puts in each part (what is present, what it wishes for, or nothing) and how much each part counts. That one setting covers direction, focus and recency.
- **The answer** is an experience too: it can be asked again, and heard by others.
- **Mamba's blended read** is not a rival: from the same cue it learns this world's regularities, as the hippocampus's second pathway may.
- **Open:** whether an agent learns these weights, whether askers disturb each other through a shared key, how the look freed from the light is learned, and the cost of a question over every memory.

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

**What is known.** All of it comes from continuations of world 1; each line's numbers are in its folder.

| Question | Answer | Source |
|---|---|---|
| Does the world use the memory to revise a place that changed? | Yes. Stick-breaking heads add about 5 points; what they cost behind obstructions is unresolved | `20261218_phase2`, `20261218_capability_reader`, `20261218_request_context` |
| Can one store serve the denoiser and Mamba? | Yes, without interference and without synergy. One store rests on simplicity | `20261221_phase5` |
| What does Mamba's read give? | Mostly what kind of world this is, above all how dangerous; about a tenth is tied to what happened when. No recall of a single event | `20261221_ap1_decision`, `20261221_memory_readings`, `20261221_phase5` |
| What must a value be? | Something its reader can already read: raw evidence and new codes left the read worse than none | `20261221_shared_memory` |
| Can the scored pass write the store? | Yes: revision and obstruction hold, 16% less time. A small echo of what was just recalled remains | `20261221_memory_runtime` |
| Does Mamba's read need an age term? | No (under 0.03% of its loss). The denoiser's does: 2.7 points on changed places | `20261221_memory_runtime` |
| Does the canonical code match the tested one? | Within 0.3% on outputs, 0.5% on gradients | `20261222_memory_canonical` |

**What is not known:** learning from scratch, dreams, recall of a particular event, quality and time on the persistent corpus,
whether the echo grows over a full run, and rare bad draws at sleep onset.

**What the next AP1 must show.** At every checkpoint, the store intact, emptied, and cut to the present life:
- **the world:** places that changed, places behind obstructions, sleep onsets, ordinary frames;
- **the belief:** the forecast of outcomes across lives, under each law;
- **the cost** in time, and an exact resume.

**After it:**
- **Memory and gaze.** Change the earlier memory and measure the next look. Change that look and measure its later benefit
  through the actual write and read.

Predeclare tests and controls. Keep learning and scoring separate. A supplied answer, a fitted probe or
an artificial comparison can locate a failure. State exactly what remains untested. Stop to discuss
findings that challenge the design.

Then compare the integrated AP1 from scratch with world 1. AW1 adds imitation and measures acuity
(sharp versus blurred at the same position) and allocation (two different sharp looks), initially with
zero action weight in eye learning. AL1 tests independent decisions, return and qualified dream practice.

[Experience and resets](../../artifacts/experiments/20261217_memory_design_review/DECISIONS.md) ·
[Biological motivation](../../artifacts/experiments/20261218_association_audit/RESEARCH.md) ·
[Shared access](../../artifacts/experiments/20261218_shared_store_review/DISCUSSION.md) ·
[Association and reversal](../../artifacts/experiments/20261218_association_factorial/RESULTS.md) ·
[Shared memory study](../../artifacts/experiments/20261221_shared_memory/BIOLOGY.md)
