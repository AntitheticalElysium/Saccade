# Can Classic give memory something to learn? Plan (12-17)

The user (12-17): the rover comes after Classic, so no full Craftax; "we still need to develop the memory either way".
Two environment changes that mirror the rover were proposed (`saccade/design/EYE_AND_MEMORY.md`, section 9, decision 1):

- **A world that outlives a life.** On death the body respawns at the world's spawn point (nearest free cell): health,
  food, drink, energy, their clocks, inventory and achievements reset; the map with every edit, creatures, plants,
  time and light are kept. The demonstrator's recurrent state resets (it is a new life for the player too).
  *Amended after the first run (`run/persistent_creatures_kept.json`):* keeping creatures leaves the zombies that caused
  a death at the spawn, and the random player's later lives last 18-34 steps (99.7% zombie deaths). Respawn now
  clears creatures, as Classic itself treats them as transient (they despawn beyond 14 cells and respawn by its spawn
  rules); terrain, plants, time and light are kept.
- **Laws that differ from world to world.** Classic's numeric laws become per-world parameters: what a cow, water and
  a ripe plant give; the hunger, thirst, fatigue and health-recovery clocks; zombie damage awake and asleep, zombie and
  skeleton cooldowns, arrow damage; a sapling's ripening time; day length; creature health; spawn chances.

Three facts about the data and the environment decide whether these are worth building. No model is trained or read;
the players are support-v2's (`artifacts/collect_support.py`: the PPO expert `ppo_expert_v2.msgpack`, its action
sampled, replaced by a uniform action with probability ε in {0.1, 0.25, 0.5, 1.0}).

## A. Persistent world (`persistent.py`)

128 new worlds per ε, 5,000 steps each, respawning on death. Per step, for the 7×9 view (geometric visibility; darkness
ignored): cells entering the view, by when they were last seen (never; this life 1-8 / 9-64 / 65-256 / 257+ steps ago;
only in an earlier life, same bins); view cells the agent changed in an earlier life (map differs from generation, last
change in an earlier life); distance to the nearest earlier death site; deaths with their cause (lava; zombie adjacent;
skeleton in view or arrow adjacent; food, drink or energy at zero; other). Life 1 of every world is ordinary Classic
and is the comparison.

**Reads:** how much of a later life meets places earlier lives saw or changed, how often a death site comes back into
view, and how the long-gap share of entering cells compares with an ordinary life.

## B. Law ranges (`ranges.py`)

One law at a time over a grid of values around the standard (listed in the script), 64 paired worlds per value
(same reset and step keys across values), the expert alone (ε = 0), 2,500-step lives as in the corpus. Per life:
length (censored at 2,500), death, achievements unlocked.

**Criterion, declared before running:** a value is retained if the expert's mean achievements and mean life length
under it are both at least those of the corpus's most competent player (ε = 0.1) under standard laws, on the same
worlds. The criterion anchors "competent" to the spread the corpus already has; it isn't a judgement of difficulty.

**Joint check (one, declared now):** 256 worlds each drawing every law uniformly from its retained values; the expert
against the same criterion, and the four corpus players' life lengths against standard laws on the same worlds (the
data volume a varied corpus would yield). No narrowing loop: if the joint draw fails, it is reported as such.

## C. Recurrence in AP1's own data (`recurrence.py`)

From `artifacts/eda/s0/s0_train_labels.npz` (support-v2 TRAIN, the corpus AP1 trained on): per life, for each
consequence a law would govern — cow eaten, ripe plant eaten (and its delay from the planting at that cell), water
drunk, the hunger / thirst / fatigue ticks, a health-recovery tick, a zombie hit, an arrow hit, a zombie / skeleton
killed — the share of lives with at least one and at least two, the count per life, the delay from the first to the
second, and all consecutive delays (median, 90th percentile, share > 64 and > 256 steps), by ε. For cows and plants,
the share of eats that reveal the amount (food low enough that the cap doesn't hide it).

**Reads:** which laws the agent sees often enough for the belief to track (Mamba's job) and which only through rare,
widely spaced encounters (recall's job).

## Limits

- Geometric visibility overstates what is seen at night.
- Respawn rules are our choice, modelled on Minecraft's (world spawn, inventory lost); the rover's version (a new
  operating session in the same place) differs.
- The expert ignores the laws; that is acceptable for AP1, which learns by prediction, but it means the corpus shows
  what the laws do to a fixed behaviour, not what a law-aware player would do.
