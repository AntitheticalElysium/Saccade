# The recall panel: what can bring back what?

**For:** the user and Codex. 25 December 2026. Phase 1 of [the programme](../20261225_way_of_asking/PLAN.md). The text down to "What it can't say" was written before any result; the last section was added after looking at the worlds where choices are made, and before the worlds that judge. **Nothing is trained.** It measures facts about our agents' memories; it doesn't choose an architecture.

**The question.** An agent recalls when something in its present brings back a moment of its past, and with it the rest of that moment. In our agents, which parts of a moment can do that, and what comes back?

## A hole in the first version

The programme said: take a past moment, hide some parts, cue with the rest. But an exact copy of a memory always finds itself. That test would give 100% and mean nothing. In life the cue is a **later** moment that shares something with the past: the same place from another side, the same thing in another light. So here every cue is taken from the agent's
present, and only from **another visit** counts: at least 64 steps ago, and the agent has been out of sight of here in between.

*Measured first (census):* there are plenty. In 63% of Craftax moments, 95% in small mazes and 75% in large ones, the agent had already seen half of what is before it on another visit, usually on 2 to 4 of them.

## The parts of a moment

The same for both worlds, and the same code reads both. A code is what our agent holds; the truth comes from the simulator and never from the agent.

| Part | The agent's own code | Truth: how far apart two moments are |
|---|---|---|
| **Sight** | The coarse look of every cell that shows the world | *Things:* the share of what is in view now that wasn't in view then (seen from both places, and unchanged) |
| **Place** | The place it senses, as place cells of six sizes would tell two places apart (fields of 1 to 32 units) | *Place:* the distance between the two |
| **What is felt** | Craftax: the look of its status rows. Mazes: its last motion and what it is asked for | *State:* Craftax: health, food, drink, energy, inventory, sleep, light, creatures in view. Mazes: what it is asked for, whether it is in view, whether it was ever noticed |
| **Command** | The command | The same or not |
| **Belief** | Mamba's state once it has taken the moment in | *Hidden past,* what no picture shows: Craftax: what it has achieved in this life. Mazes: which things it has noticed so far |
| **What followed** | (never a cue here: the present doesn't know it) | Over the next 8 steps: reward, displacement, change of state |

**Finding a memory.** Like is compared with like: the cosine of the two codes, once standardised. Each part's likeness is put on one scale over the agent's past (how many standard deviations above that past's average), and the parts are added, each counting the same. The best moment is the one recalled. No weight is tuned.

**Judging it.** For each part, one number: **the recalled moment is closer to the present than x% of the agent's past.** 50 is a memory taken at random, 100 the closest one it has. It needs no threshold and means the same for every part and every world. Beside it, plain hits: when it had really seen half of this before, or been within 2 units, does it find such a moment?

## Four claims, their rivals, and the controls that separate them

**1. Each part can be a cue.** From one part alone, the recalled moment truly shares that part.
- *Rival: it is only recent, or a favourite.* Controls: the same recalled moments dealt out to other questions; other moments of the same ages; the newest one allowed.
- *Rival: the raw picture would do as well, and learning added nothing.* Control: the same network before any training. For the belief this is a strong rival: an untrained integrator already carries a rough sense of place ([Howard & Natu 2005](https://pmc.ncbi.nlm.nih.gov/articles/PMC1444898)).
- *Rules out,* if a part fails in both worlds: using it as a cue as it stands.

**2. The rest comes back.** The other parts of the recalled moment fit the present too.
- *Rival: any world's past would do,* because such moments always go together. Control: the same cue asked of another world's past. What is left over is what only *this* past could give.
- *Ceiling:* the same cue made of truth, not codes. If even that brings nothing back, these worlds hold nothing to recall there, and no reader should be tested on it.

**3. Parts add up.** Several parts together find a better moment than the best of them alone.
- *Rival: one part does all the work.* Controls: every subset, all 31; and the place known only roughly (an error of 4 units), as on a robot, when no part can win alone. In people, senses are combined by how reliable each is ([Ernst & Banks 2002](https://doi.org/10.1038/415429a)).
- *If the sum fails,* weights fitted on other worlds are tried, before saying that the parts don't add up.

**4. The belief holds the event.** Mamba's state alone does as well as all the other parts together. This is what "one recall for the whole agent" would need, in its simplest form.
- *Rival: it mostly tells the time.* Controls as in 1.
- *Rival: it knows, but plain likeness doesn't show it.* Control: the best linear view of the same state for telling "the same" from "another" (a discriminant fitted in closed form on other worlds). Only if this fails too may we say that the belief doesn't hold it, linearly at least.

**How much of a cue is enough?** The mark of completion in animals is recall from a fraction of the cues ([Nakazawa et al. 2002](https://pmc.ncbi.nlm.nih.gov/articles/PMC2877140)). So sight is also given as one cell, 3 × 3, 5 × 5, and whole; and in another light (Craftax) or from another side (mazes).

## Three facts on the side, from the same recalls

They are for the later phases, and cost nothing more.

- **Does it know when it is right?** Whether the strength of the match tells a true recall from a false one. *(Phase 3)*
- **Do rivals disagree?** When several past visits fit, how often do they differ in what they would tell? Where they agree, a blend is enough. *(Phase 4)*
- **Can it be followed forward?** 1 to 32 steps after both moments, is the recalled one still a guide to the present? *(Phase 6)*

## Predictions, written first

1. Place finds places, trivially: it is given. Sight finds the same things in Craftax (a flat world always seen the same way up), and less often in mazes.
2. The belief alone brings back state and hidden past, but hardly more than moments of the same age. It is weak on things and place. A linear view helps.
3. Training adds little to sight as a cue, and something to the belief.
4. With the place known exactly, nothing adds to it. Known roughly, sight and place together beat both.
5. For things and place only this past helps. For state and what followed, another world's past does nearly as well.
6. The strength of the match tells true from false for sight, less so for the belief.

## The instrument

- **Worlds and agents.** Craftax: AP1.5, 144 held-out worlds of 2,520 steps and several lives. Mazes: AP1, 240 held-out games of 1,000 steps, half small, half large. Both finished, frozen, one training run each. The looks are drawn at random, not by the agents' eyes, as in our earlier memory readings.
- **Choices are made elsewhere.** Whether sights are compared cell by cell or each cell with its best partner anywhere, the discriminants and the fitted weights are settled on the monitor worlds (72 and 48), then frozen. The final sets stay untouched.
- **Intervals:** 95%, over whole worlds.
- **Before any reading, the instrument itself is tested** on made-up worlds where the answer is known: planted returns must score near 100, codes without any must score 50, a cue that only knows the time must fail against the same-age control, and truth used as a cue must reach the ceiling.

## What it can't say

- **What a trained reader could do.** Plain likeness and a linear view are a floor, not a ceiling.
- **What the agent would gain.** That a memory can be found doesn't mean that anyone needs it.
- **Anything about people.** The brain gives the questions, not the numbers.
- One training run per world.

---

# Settled on the monitor worlds, before the judged ones

Everything here was decided on 72 Craftax worlds and 48 mazes that judge nothing. The held-out worlds (144 and 240) are read once, after this is committed.

## What I changed, and why

| Change | Why |
|---|---|
| **The agents use their own eyes,** not random looks. The untrained networks are given the very same looks | Both agents trained with their released eye for 80% of their looks. With random ones, "the belief doesn't hold the event" could have been the looks' fault. (On the monitor mazes it made no difference: 22% against 23% hits) |
| **Sights are compared as an arrangement that may be displaced,** and what is rare counts more | Best of six ways on average: 51% (Craftax) and 46% (mazes). Cell by cell: 45% and 45% |
| **Place has a direction,** and a rough place enters as evidence: how likely it is to be there again, its error being known (4 units, 30 degrees) | My first place code called a spot 24 cells away more alike than the next one. And a rough place, put on the same scale as the others, counted for too much |
| **What followed is read in three parts:** where it went, something good, something bad | One number for all of it meant nothing |
| **What Mamba carries is a cue too,** beside what it gives out: its 98,304 recurrent numbers, turned back to the present, in a random projection of 2,048 | If the belief fails as a cue, is it the belief, or only its output? |
| **Mamba's own memory of situations is read as it reads today:** a blend of everything, by an address of 8 numbers | Judging it by its single best match would be unfair to it |
| **The belief is also read directly,** without any memory (the best linear reading) | "What the belief recalls, the network knows already" needs its control |
| **The truth takes the place of the looks** (Craftax): what each cell really shows, compared in the same way. And the name of the thing *read* from the look, linearly | When sight fails: is it the comparison, has the look lost the thing, or does a comparison of looks not see it? |
| **Mixes:** for each thing the agent may be after, the weights that recall the best moments, by the measure they are judged on; then without each part in turn; and one mix for all wants. Beside it, the truth: the one past moment that is closest in all respects together | The equal sum failed, as this plan foresaw. The truth separates "our codes can't find one moment that serves all" from "there is none" |
| **One moment, or a blend?** The same cue recalls its best moment, or averages of its past, from a few moments to nearly all | The question of phase 4, and it can be measured without training |
| **Familiar or new?** Whether the strength of the match tells a moment seen before from a new one, beside right from wrong | Whether to recall (phase 3) depends on this one too |
| **Chance is given for plain hits,** and other marks than one half | A hit rate means nothing without it |
| **The better view of sight is learned from pairs of the same *spot*** on two visits, changed or not | That is all the agent knows from its own sense of place. My first version also used the simulator's word that nothing had changed |

## The claims, as they now stand

The numbers are the monitor worlds', Craftax then mazes. Each claim has the mark at which it falls, in either world.

**A. What is outside leads to *which* moment; what is inside leads to *what kind* of moment.** Outside: sight, place. Inside: the belief, and in Craftax the status rows.

| | Craftax | Mazes |
|---|---|---|
| Same event found: by sight / by the belief / by chance | 51 / 14 / 6% | 46 / 22 / 4% |
| Something good foretold by what the belief recalls, in points: this past / another world's past | 28 / 20 | 81 / 75 |
| The same by what sight recalls | 9 / 3 | 41 / 11 |
| The belief before training: same event, something good | 20%, 24 | 8%, 9 |

- *Rivals:* it is only recent (moments of the same ages); a favourite (dealt); the looks (own eye); the belief is just small (sight squeezed into as few numbers, 256 drawn at random: 45 and 44%); only Mamba's output is too narrow (what it carries: 16 and 26%); plain likeness doesn't show it (best linear view: 15 and 25%); any network would do (untrained).
- *Falls* if the belief finds the event within 10 points of sight, or if another world's past gives less than half of what the belief brings back.
- *Smaller than I first thought:* training made the belief so in the mazes, hardly in Craftax, where the status rows give it to any network.

**B. What the belief recalls, the belief already knew.** Read directly, without any memory, it tells whether something good comes within 8 steps better (0.81 and 0.99; 0.5 is no telling) than the moment it recalls does (0.61 and 0.90), or a blend of such moments (0.67 and 0.95).
- *Falls* if what is recalled tells as much as the belief itself.

**C. Kinds want many memories, events want one.** From the best single moment to a blend of many, what the belief recalls foretells better (0.61 to 0.67; 0.90 to 0.95), while the event that sight and a rough place had found is diluted (80 to 47%; 50 to 27%).
- *Falls* if a blend doesn't beat the best one for the belief by 0.02.

**D. The look holds the thing, but likeness compares the picture** (Craftax). What a cell shows is read from its look 95% of the time, 69% in the dark. The same event is found by the looks 51% of the time; by the looks through a view learned from the agent's own returns, without a label, 70%; by names read from the looks 72%; by the true names 89%. When every true return was in another light: 10, 48, 45 and 81%.
- *Falls* if the learned view, on worlds it has never met, gains less than 10 points on plain likeness. If it stands, the remedy is in the asking, not in the writing.
- In mazes the limit is the standpoint: 82% when a true return was within 1 m and 15 degrees, 31% up to 2 m and 30 degrees, 7% beyond. The learned view doesn't help. Whether a better comparison could, this panel can't say.

**E. No single mix of cues serves everything the agent may be after.** The one best mix loses 4 to 8 points of closeness to each want's own mix in Craftax, 9 to 17 in the mazes. (For foretelling something good: nothing in Craftax, 9 points in the mazes.)
- *Rival:* one moment could serve all, and only our codes don't find it. *Control:* with the truth in hand, the one best moment still loses 4 to 8, and 7 to 10, to the best for each want. So part of the price is in the worlds: a moment rarely comes back whole.
- *Falls* if the one mix comes within 2 points of the others.

**F. Parts add up when each counts for what it tells.** Sight (learned view) and a rough place together find the event 80% and 50% of the time, against 70% and 48% for sight, 35% and 19% for the place. All five parts counting the same do worse than sight alone (39% and 41%).
- *Falls* if the two together don't beat the better one.

**G. A match says how much it can be trusted.** *Familiar or new,* by how alike the best match is: place, even rough, 0.96 and 0.88; sight 0.80 and 0.79; the belief 0.70 and 0.65 (0.5 is no telling). *Right or wrong,* by how much the best match stands out: sight 0.79 and 0.65; the belief 0.43 and 0.65.
- *Falls* if sight comes under 0.7 for familiar or new.
- *Restated:* I first had the belief blind to familiarity (0.49 and 0.56). That was my scale, which says how much a match stands out, not how alike it is.

**On the side.** Several past visits fit in 43% and 61% of the questions, and where they went next they differ as much as any two moments do.

## Attacks already made

The same readings with one choice changed (`monitor.txt`, attacks): only returns at least 256 steps old; half the numbers of what Mamba carries; looks at random; each cell with its best partner anywhere; a second untrained network. No claim moves. One number does: the event found through a learned view of what Mamba *carries* falls from 37 to 28% (Craftax) and 52 to 47% (mazes) with half the numbers, so it is a floor, and no claim rests on it.

## What will be run

For each world: the trained agent, the same network before training with the same looks, and a second one with other first weights. Then no more choices: whatever the numbers say is reported, and the claims above are kept, narrowed or dropped by their own marks.
