# Fresh Pac-Man production corpus and acceptance targets

Declare these before collecting this wave. Compare with v2/v3 actual optimizer exposure at the native six-game-update cadence. A target is a release gate for a usable corpus, not a claim that its measured event density guarantees learned steering.

| Gate | Target |
|---|---:|
| Optimizer TRAIN observations | at least 2,000,000 |
| Observations from complete fresh games | at least 1,064,280 and at least 45% of TRAIN |
| Successful keyed open-junction outcomes | at least 3× v2 actual rate, measured per million all TRAIN observations |
| Genuine reversals | at least 2× v2 actual rate per million |
| Verified matched turn/straight roots | at least 12,000 across at least 1,000 fresh parent seed families |
| Strict perpendicular subset | at least 4,000 roots |
| Matched spatial support | at least 160 distinct tile, incoming-heading, requested-turn choices |
| Ordinary lifecycle and scoring mechanics | at least the better v2/v3 rate, separately for each listed mechanic |
| Bell and key fruit captures | at least 100 each, in at least 80 independently seeded games |
| Fourth frightened ghost capture | at least 25 exact events |
| Active stationary transitions | at most the v2 rate |
| Split ancestry | no parent seed shared by TRAIN, DEV or FINAL |

Ordinary-mechanic floors cover pellets, energizers, frightened onset/end, frightened captures and each named ghost, fruit spawn and capture, each fruit type with a nonzero baseline, fruit expiry, deaths, READY! restarts, maze clears, game overs, extra lives, and tunnel wraps. Count exact engine events, outcome-bearing observations and distinct parent seeds. Audit the final loader schedule at 12,802,048 observations, with no warmup or branch prefix removed from the denominator.

The additional action audit before the release includes all ordinary right-angle changes, all no-key commands, no-key commands during active play, and distinct onsets of no-key runs. Each must meet the better old exposure rate. The original two steering targets remain in force.

Preserve sustained release by separately gating runs that reach 6, 12, 15, and 17 consecutive no-key observations. A clip gets credit only when it retains the observations needed to witness the duration. Measure the old thresholds from the actual action tapes under each checkpoint's reproduced stream schedule.

An exact action fork uses the same render history, same engine prefix and both actual joystick commands. Every branch must match the game replay and show the claimed first response. Use fresh full games, matched branches, and independent targeted positive/control windows. Frame-count diversity measurements count identical factual prefixes once. All their training exposures are charged. Every finite support interval is truly contiguous and carries a truncation flag when cut. A game over remains a terminal transition. The next game enters by a real reset, as required by the current five-action model contract.

Collect telemetry first, checkpoint the ancestry and target stats, select without reference to held-out scores, and render and pack only selected factual streams. Separate long natural games from high-density verified contexts. Multiple policy families and start-level bands give genuine progression and phase context. Keep old worlds/data for evaluation only. The first telemetry batch is a calibration wave and its output is ineligible for sealed DEV/FINAL. Report all misses before any corpus is described as accepted.
