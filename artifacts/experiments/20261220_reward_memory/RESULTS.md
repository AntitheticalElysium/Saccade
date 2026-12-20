# Reward memory: Mamba's reward forecast leaves no gap that grows with age

20 Dec 2026. [Plan](PLAN.md), [measure.py](measure.py), [reward_memory.json](reward_memory.json).

AP1 world 1, frozen, on its native GPU recurrence, over all 304,898 transitions of the 1,009 held-out DEV games. The quantity is the forecast-mode reward distribution and continuation at every action token, the trained `reward_forecast_1` and `cont_forecast`. Labels come from Codex's achievement ledger.

**Parity check:** on the 4,076 moments Codex's binding study saved with untouched histories, my replay's large-reward probability agrees with his: correlation 0.99999, mean difference 0.00016.

## Where the reward-forecast loss is

| Class | Transitions | Share of loss | Mean predicted P(reward ≥ 0.5) |
|---|---:|---:|---:|
| First payment of an achievement | 10,528 | 24.2% | 0.795 |
| Repeat (already paid in this life) | 38,150 | 11.0% | 0.013 |
| Health change only | 9,245 | 41.6% (damage 32.5%, gain 9.0%) | 0.007 |
| Quiet | 246,975 | 23.2% | 0.004 |

At repeats, the part of the loss that knowing "this already paid" could remove is the large-reward mass, −log(1 − p). It totals **3.0%** of the reward loss. The rest of the repeat class's 11.0% comes from health bins at those steps.

## Repeats by age of the earlier payment

| Age (steps) | Repeats | P(large) | 95% interval | Share of loss |
|---|---:|---:|---:|---:|
| 1-16 | 3,479 | 0.016 | 0.014-0.019 | 0.7% |
| 17-64 | 4,622 | 0.026 | 0.023-0.029 | 1.6% |
| 65-256 | 13,684 | 0.019 | 0.017-0.021 | 4.9% |
| > 256 | 16,365 | 0.003 | 0.003-0.004 | 3.8% |

**There is no forgetting trend.** The error is lowest for the oldest payments. The pattern holds within game-time bands: at steps 200-499 it reads 0.022, 0.037, 0.014 and 0.005 across the four ages. It also holds within type:

- **Drink:** 0.009, 0.014, 0.004, 0.0002.
- **Cow:** 0.11, 0.11, 0.06, 0.01.
- **Coal:** 0.13, 0.11, 0.08, 0.01.
- **Stone:** 0.020, 0.031, 0.032, 0.003.

The highest repeat errors fall within 64 steps of the earlier payment, inside Mamba's training window, and mostly on fights and mining (cow, zombie, skeleton, coal, iron).

## Competing explanation: a time proxy instead of memory

Late in a game the agent has almost surely drunk already, so "already paid" could be guessed from elapsed time. A proxy would fail on the rare first payments that come late. Memory would not.

- **First drinks:** 0.929 at steps 0-99, 0.924 at 100-199, 0.917 at 200-399 (n = 58, interval 0.86-0.96). No drop, so for drinking the forecast tracks the event itself. Codex's edit study shows it uses the earlier reward input (MECHANISMS.md, +13.7 points).
- **Other types drop late:**
  - wake-up: 0.88, 0.73, 0.17 (n = 21);
  - cow: 0.64, 0.52, 0.35;
  - zombie: 0.67, 0.68, 0.50;
  - stone: 0.96 to 0.86.

  Late fights and late first wakes also happen in different situations, such as at night or under attack.
- **Bound:** summed over all types, first payments after step 100 exceed their type's early loss by **3.7%** of the reward loss. That is an upper bound on any "falsely believed already paid" gap.

## Continuation

74% of the continuation loss sits on the 1,004 death transitions. The forecast gives survival 0.70 at a death and 0.9993 elsewhere.

## Reading against the plan

The first outcome holds: a small share, and no rise with age. Memory could touch at most 3.0% of the reward loss at repeats, plus at most 3.7% at late first payments, a bound inflated by situation differences. Neither grows with the age of the evidence. The reward loss sits in:

- health changes, mostly damage (32.5%);
- whether an action pays the first time (24.2%);
- quiet steps (23.2%).

Those depend on the present state and the dynamics. In Classic, Mamba's state already covers what reward needs to remember across a whole life. Phase 3's read had no reward gap to fill.

**Scope:** these are AP1's own held-out games: corpus players, standard laws, one life per game. Achievements reset at death in our persistent worlds too, so earlier lives carry no reward information either.
