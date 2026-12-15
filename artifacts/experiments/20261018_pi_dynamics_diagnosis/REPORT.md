# Plain PI: where useful persistence stops being reliable imagination

2026-10-18. Independent evaluation of D and plain PI seeds 1/2. Actor pilot deferred; PI_ENTER excluded.

```mermaid
flowchart LR
    H[Observed history and actions] --> B[Predictive belief]
    B --> T[Hard copy/edit plus map-only chance]
    T --> Z[Imagined spatial state]
    Z --> B
    Z --> R[Consequence readout]
    B --> P[Earlier anchored probe finds immediate consequence information]
    Z --> F[New measurements: danger and arrivals underpredicted; resource forecasts degrade]
    R --> Q[Actual-state reader controls pass; generated-state transfer is only partly localized]
```

**PI is a useful spatial improvement over D, but the present evidence does not support treating it as a reliable H16 simulator for imagination training.** Ordinary action effects can work. The failures are selective: missing arrivals, deficient danger accumulation, weak resource-clock consequences and recursive degradation. Neither “the encoder lost everything” nor “longer self-fed training will fix it” follows.

**What was reused and added.** Audited WHITEBOARD and NOTEBOOK, especially R19/R23/R24/R33/R35/R41–R54 and the later encoder studies. Reused saved D/PI forecasts and the completed matched fresh-history executions. New work decoded all 16 existing HUD/inventory outputs and recovered exact movement by CPU replay on the same 200 distinct DEV episodes. One bounded simulator extension reused all existing 32 fork keys per root through H16; all 6,400 H1 layouts, health/resource counters and player positions exactly reproduce the old forks. No model or reader fitting, GPU use, world/actor training, architecture changes or sealed-set access. [Protocol](PROTOCOL.md), [fork amendment](FAN_AMENDMENT.md).

This compares existing endpoints, not isolated architectures: PI adds 3k updates to the same 45k D ancestor, with different continuation objectives/sampling. Both PI seeds share that ancestor. All use frozen Raw spatial features and the native rolling 15-frame runtime. The original Raw/TC and Direct/Flow tables are not imported as interchangeable performance rankings.

**What already works.** On 87 H1 movement attempts, camera-reader agreement with exact simulator movement is 97.7% for D and 99.9%/100% for PI. All models match all 15 blocked cases. These are small-support readout results; the same camera reader itself scores 99.1% on real transitions, and its moved-case accuracy is 97.6%. PI detects all 11 factual H1 inventory gains; D detects 9. This refutes a blanket “PI only copies” account. Wood forecasts also improve over copying at H16 in both PI seeds.

The new 32-key expected H16 joint mob-path energy score is **.07287 D versus .05811/.05847 PI**; lower is better. PI–D differences are −.01476 [−.01784,−.01166] and −.01440 [−.01750,−.01133]. The empty-map control scores .06740. Independent bank-reader results and the existing reader-held-out 50 episodes retain PI’s advantage. This establishes better forecasts of these spatial observables, not correct stochastic trajectories. [Full scores](../../eda/pi_dynamics_diagnosis_v1/fan_scores.json), [sensitivities](../../eda/pi_dynamics_diagnosis_v1/qualification.json).

**Danger does not accumulate correctly.** Probability of a zombie becoming adjacent at least once by the stated horizon, averaged across the same open-loop plans:

| Horizon | Simulator, 32 keys | D | PI s1 | PI s2 |
|---|---:|---:|---:|---:|
| H1 | 5.67% | 5.00% | 4.19% | 4.88% |
| H4 | 10.70% | 5.00% | 7.75% | 8.69% |
| H8 | 17.14% | 5.00% | 10.00% | 10.00% |
| H16 | **25.06%** | **5.00%** | **11.81%** | **11.69%** |

PI’s H16 biases are −13.25 pp [−17.66,−9.12] and −13.38 pp [−17.55,−9.23]. Both remain negative under the bank reader, bright-only evaluation and reader-TEST50. Thus the shortfall is not explained by one unlucky factual future or dark-frame decoding alone.

At H16, among roots initially lacking the type, visible zombie presence is **21.3% simulator versus 1.16%/.33% PI** (151 roots); cow presence is **31.7% versus 2.63%/3.07%** (114 roots). Bank-reader estimates are higher, but both deficits remain resolved. “Arrival” includes entry from outside view and spawning; this study does not identify their separate contributions.

**A confirmed support restriction explains why conservation is insufficient.** At H1, every PI ensemble has exactly constant HUD outputs and mob-type totals across its eight samples. The simulator fan varies zombie/cow/skeleton totals at **19/87/14 of the 200 roots**. Source confirms that fresh chance is an adjacent permutation of map tokens; HUD and player tokens cannot move, and the deterministic afterstate handles generation/edits. This is an architectural trade-off, not an implementation bug. It provides coherent reassignment of retained content without general stochastic creation/deletion or resource uncertainty. [PI implementation](../20261015_whiteboard/pi_model.py), [chance operator](../20261012_oracle/transport_model.py), [measured support](../../eda/pi_dynamics_diagnosis_v1/qualification.json).

The older “100% valid one-step” result covers only 14 selected source states: 3 zombie, 8 cow, 3 skeleton. It does not establish calibrated probabilities. Existing R53’s separate danger-fork protocol finds pursuit .25/.30 for PI versus .457 simulator and .050 D, and next-step damage given adjacency .12/.14 versus .257 and .051. These conditional diagnostics support specific deficits; they are not entity-tracking or full-distribution guarantees. The new 32-key temporal-shuffle test also preserves the earlier negative: scrambling sample identity across depths slightly **improves** path score, by .000330/.000453 with intervals excluding zero. Native temporal coupling has no demonstrated score advantage under this test.

**Consequences degrade beyond mobs.** Factual endpoint health MAE, native 0–9 units:

| World | H1 | H4 | H8 | H16 |
|---|---:|---:|---:|---:|
| D | .227 | .449 | .657 | 1.146 |
| PI s1 | .192 | .364 | .527 | .942 |
| PI s2 | .169 | .349 | .533 | .922 |
| Observed-root copy | .196 | .335 | .487 | .919 |

The 32-key proper health score also leaves both PI–copy differences unresolved, despite resolved gains over D. Conversely, **food’s H16 proper score is worse than copying in both seeds**: excess normalized score +.01570 [.00680,.02496] and +.01237 [.00347,.02166]. Drink is worse than D by +.01797 [.00846,.02744] and +.01447 [.00539,.02346]; factual drink MAE is .907/.874 versus D .732. Inventory is not uniformly broken: both PI wood scores beat copying, and seed2’s stone score does too. Aggregate inventory-gain probability can be close while event timing/state allocation is poor. [Counter and event measurements](../../eda/pi_dynamics_diagnosis_v1/diagnosis.json).

**Where the failure is localized.** The real-state reader detects all 83 health drops and 127 drink drops, and 95/95 wood gains; gross inability to read the observation features is not the explanation. Generated-feature transfer can still contribute. On 3,200 fresh-history predictions, PI detects **53.0%/68.7% of realized health drops**, versus D 79.5%, but only **.8%/1.6% of drink drops**, versus D 5.5%. Thus resource-event failure already exists before recursive drift. PI’s H16 health MAE falls to .230/.219 when each step receives fresh real history, versus .942/.922 recursively; that gap includes newly available information and does not isolate exposure error.

R51/R54 already supply stronger localization for immediate damage: changing the output interface recovers information accessible in belief plus the current-state anchor. Their eight-frame, danger-selected protocol is kept separate from these fifteen-frame numbers. They do not establish that all resource information survives in belief. Our strict within-window clock control reconstructed phases correctly but contained **zero imminent-drop examples**; it cannot reject a memory limitation. No BN explanation applies to these native worlds: verified BN count is zero. [Localization measurements](../../eda/pi_dynamics_diagnosis_v1/localization.json), [original R51/R54 sources](../20261015_whiteboard/multihorizon.py).

**Interpretation and next tests.** Defer the actor pilot as requested. Current dynamics have useful short-horizon action/resource information and better spatial forecasts, but systematically distort danger and some consequences. An actor benefit remains unmeasured; no universal readiness threshold is claimed. Against WHITEBOARD §9: row separation is partial; chance support/calibration is incomplete; consequence retention must be checked in belief as well as emitted states; imagined addressing remains vulnerable; and efficient decision benefit is unestablished.

1. Extend the existing anchored belief-versus-emitted-state consequence control to food/drink and interaction changes, using one fixed episode-held-out TRAIN/DEV recipe. Reuse R54 machinery and saved outputs where possible; include the existing phase-identifiability labels. This distinguishes information accessible in belief from output failure, while keeping insufficient history explicit.
2. If recursive errors remain after that separation, run a frozen-checkpoint feedback intervention: replace only the latest imagined frame with its matched real frame, retaining earlier imagined history; compare against existing full-real-history and recursive arms. Score movement, danger and resource events. Recovery would locate an input/feedback problem; failure would motivate examining belief dynamics/readout. This is a localization oracle, not a deployable repair or proof that self-fed training solves it.

These results select limitations to investigate, not LongMamba, a new stochastic objective or a persistence redesign.

**Limits and integrity.** Exploratory, already-open DEV; nominal episode-bootstrap intervals condition on these checkpoints and finite sample tapes. Real-fit mob readers overlap part of this panel, hence bank and existing TEST50 checks. Factual windows are survival-selected; new forks include 142/6,400 terminal branches by H16, frozen after termination. Full-state forks do not bound partial-observation uncertainty, and fixed action plans do not measure adaptive policy outcomes or matched alternative-action values. No original source, checkpoint, NOTEBOOK or WHITEBOARD was edited. [Integrity](../../eda/pi_dynamics_diagnosis_v1/integrity.json), [reproduction](REPRODUCE.md).

![Plain PI dynamics diagnosis](../../eda/pi_dynamics_diagnosis_v1/dynamics_summary.png)
