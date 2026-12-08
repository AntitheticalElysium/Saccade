# Pac-Man corpus coverage and record noise

## Read

The v3 noising law materially degrades the fine motion evidence recoverable from Saccade's fixed record. The native v2 training corpus contains many real turns, including many new keys, and is much thinner in exact same-history action alternatives and long-tail events. These are separate findings. The v2-v3 training comparison changes the data, the record writes, the carried attention history and the bootstrap teacher contract. The frozen probes identify concrete mechanisms, while the attribution of the trained steering drop needs controlled training arms.

## Exact engine census

The pinned game revision is `7407174c1d6a38be8cd230577489e39e0873145b`. The audit replays the archived commands at six engine updates per observation. Every replayed saved transition matches archived score, lives, level and phase. The native atomic score totals also reconcile to each episode's final recorded score. The original and expanded instrumentation agree on all their common native counters. The fork suffixes and shared prefix anchor checks also pass. No training data or model was changed.

The native corpus contains 1,500 games and 1,406,680 transitions. Adding 1,500 episode-initial observations gives 1,408,180 observations. The TRAIN column means the actual optimizer split after the trainer holds 57 games for its monitor. The branch column contains the actual 5,000 suffixes, counting their 16 new observations, and is separate from native games. For events detected at engine ticks, the CSV distinguishes atomic occurrence counts from how many six-tick observations contained the event.

| Gameplay event | TRAIN | Monitor | DEV | FINAL | Branch suffix |
|---|---:|---:|---:|---:|---:|
| Games or branch episodes | 1,129 | 57 | 167 | 147 | 5,000 |
| Recorded transitions | 1,063,151 | 53,177 | 155,740 | 134,612 | 80,000 |
| Active-to-active transitions | 742,720 | 36,878 | 108,173 | 93,757 | 73,187 |
| Observed right-angle heading changes | 97,793 | 4,805 | 14,023 | 11,672 | 2,756 |
| Observed reversals | 24,463 | 1,241 | 3,382 | 3,094 | 0 |
| Open-junction perpendicular keys available at start | 16,824 | 805 | 2,380 | 2,003 | 1,079 |
| These keys executed within the sampled transition | 14,064 | 680 | 2,054 | 1,602 | 1,065 |
| Stationary active transitions | 76,393 | 3,816 | 11,303 | 10,826 | 22,386 |
| Tunnel wraps | 652 | 43 | 98 | 79 | 185 |
| Regular pellets eaten | 279,933 | 14,190 | 40,959 | 35,356 | 17,827 |
| Energizers eaten | 4,430 | 219 | 652 | 564 | 51 |
| Frightened mode starts | 4,310 | 212 | 637 | 555 | 46 |
| Frightened mode ends | 4,302 | 211 | 637 | 555 | 433 |
| Frightened ghosts eaten | 2,471 | 124 | 338 | 305 | 129 |
| Fruit spawns | 2,482 | 125 | 364 | 322 | 231 |
| Fruit eaten | 1,313 | 63 | 186 | 135 | 35 |
| Fruit expires during play | 493 | 21 | 66 | 95 | 72 |
| Fruit removed by phase change | 478 | 31 | 77 | 64 | 0 |
| Extra lives | 54 | 5 | 9 | 6 | 1 |
| Deaths | 3,441 | 176 | 510 | 447 | 1,010 |
| READY! restart after death | 2,312 | 119 | 343 | 300 | 0 |
| Maze clears | 453 | 22 | 68 | 50 | 3 |
| Game overs | 1,129 | 57 | 167 | 147 | 0 |

The distinct TRAIN game counts are 1,105 for energizers, 744 for ghost captures, 643 for fruit eaten, 54 for an extra life and 316 for maze clears. The four capture-chain counts are 1,743 at 200, 585 at 400, 132 at 800 and 11 at 1,600. Each of the four ghosts participates in chases, capture, house mechanics and fatal collisions. Fatal collisions by ghost are 1,397 Blinky, 1,095 Pinky, 677 Inky and 272 Clyde. TRAIN fruit eats by sprite are 630 cherry, 253 strawberry, 221 orange, 76 apple, 67 melon, 59 Galaxian, seven bell and zero key. TRAIN reaches level 12, with only 697 transitions at that level. This scope is gameplay in the pinned classic generator. The collector disables intermissions. A zero here is an absence under this corpus and its recorded episode horizons.

Of the 97,793 observed native training right angles, 61,449 come with a newly changed matching key, 36,319 with an already held matching key, and 25 with release. The five active command counts in order release/up/left/down/right are 13,175 / 190,894 / 196,371 / 147,306 / 194,974. There are 130,033 key changes between consecutive active transitions. The 1,129 TRAIN games come from 440 scripted human-like, 502 planner and 187 walker games. Their respective maze clears are 119, 334 and zero.

Junctions are grouped by pre-transition tile, heading and available perpendicular key, with forward also available. The native training corpus sees 220 such geometric choices, presses 211, completes the requested turn in 202, and has at least ten such completed turns in 139. The 202 also have an observed straight continuation in the same geometry bin. A tile and heading group can contain different sub-tile positions, joystick histories, hazards and game state. It is weaker evidence than a matched engine fork. The exact 1,000 forks have one immediate turn and three straight outcomes with the same predecision history, while the early command changes its preceding history.

### What the v3 mix actually changes

The 5:3 replay of the native TRAIN and branch lists amounts to 6,281,400 observation slots per complete nominal mix. Of these, 720,000 (11.46%) are the branch prefixes and 240,000 (3.82%) the branch suffixes. The audit replays each unique shared prefix once and counts its five copies per root before applying the mix weights. The nominal mixture is the expected exposure of the lists. It is a separate quantity from the individual randomized stream schedule consumed during the 12.8M-frame run.

| Event rate per million observation slots | v2 | v3 nominal mix | Relative change |
|---|---:|---:|---:|
| Right-angle motion | 91,887 | 93,492 | +1.75% |
| Completed open-junction key turn | 13,215 | 14,053 | +6.35% |
| Reversal | 22,985 | 22,200 | −3.42% |
| Stationary active transition | 71,779 | 80,584 | +12.27% |
| Tunnel wrap | 613 | 760 | +24.09% |
| Energizer | 4,162 | 4,071 | −2.19% |
| Death | 3,233 | 3,221 | −0.36% |
| READY! restart | 2,172 | 1,867 | −14.07% |
| Maze clear | 426 | 362 | −14.95% |
| Game over | 1,061 | 899 | −15.28% |

Right-angle motion is 13.17% of native active transitions and 12.85% of nominal mixed active transitions. The forks add a targeted source of matched action evidence and barely change the corpus-wide turn rate. The 16-observation suffixes supply zero READY! restarts, reversals or game overs. A zero in the expanded native-only instrumentation is kept distinct from an untracked branch measurement in the CSV.

[Full exact event table](coverage.csv) · [Grouped raw counts](coverage.json) · [Tile/heading coverage](junction_coverage.csv) · [Weighted v3 event rates](v3_mix.csv).

## How much evidence the record loses

V3's record writes use the same sampled physical inputs as temporal attention. The nominal 75% flow and 25% bootstrap mixture has an average signal fraction of 0.3802 and 23.96% pure-noise writes, versus 7/8 signal and zero pure-noise writes in deployment. Its additive-noise coefficient has RMS 0.688, versus 0.125 at deployment. These quantities follow from the actual finest grid 0 through 7/8 and the three coarser bootstrap grids. Pure-noise writes happen when an entire frame's contribution to the record contains no percept signal. During the first phase, only flow rows contribute target loss, and the flow-only noise audit gives the same qualitative defect.

The linear S4 record was recomputed from the complete factual history and checked against the native recurrence to 3.6e-7. A ridge read reconstructs the last two coarse observations from the record. A downstream position readout is also fitted separately at each tested corruption level. It sees only the reconstructed coarse features and no test labels. The fit uses 704 anchors from 88 TRAIN games, the paired evaluation 1,336 readable/active motion anchors from 167 DEV games, resampled by episode. Real position supervision is the same archived image-derived label used for the factual readers. This is a diagnostic information readout, separate from the denoiser's own usage and from closed-loop repair.

| Write condition | Position within 2 px | Previous motion within 45° |
|---|---:|---:|
| Clean record | 75.3% | 94.4% |
| V3's deployed 7/8 signal | 34.7% | 87.2% |
| V3 training mixture | 0.7% | 1.3% |
| Half the sampled corruption | 5.6% | 41.8% |
| Quarter of the sampled corruption | 20.8% | 78.8% |
| One eighth of the sampled corruption | 49.6% | 90.6% |
| Noise coefficient capped at 1/16 | 62.0% | 92.5% |

The sharp drop persists after refitting for the noise and appears with v2's frozen encoder under the same synthetic law. The v2 probe uses its original factual reader after fitting the reconstruction. Real motion information is available in clean coarse latents, and much harder to recover at the record's training dose. The experiment measures the decoder's recoverable signal, not the information-theoretic ceiling on every possible readout. A clean inference-time swap into already-trained v3 failed to recover action response in the earlier audit. That is compatible with a training problem.

Separating the two terms on the same draw shows that both matter. With only the randomized signal gain and no Gaussian term, heading recovery is **27.9% [25.5, 30.5]** and 2-px localization **7.1%**. Preserving the full signal with only the Gaussian term gives **29.3% [26.9, 32.0]** heading and **3.7%** localization. Together they give **1.3% [0.7, 1.9]** heading. This also explains why treating the record problem as merely a global amplitude rescaling would miss it. [Decomposed frozen readouts](record_noise_v3_decomposed.json).

A possible dose-only control uses the same random student attention inputs, current target noise and bootstrap teacher contract as v3. It writes the clean percept plus the same draw's residual clipped by noise amplitude, with a 1/16 cap applied at training and deployment. Each bounded write is calculated when the observation first arrives and carried across the overlap. Mixing the previously stored noisy prefix with a freshly re-encoded clean prefix would violate the persistence contract. The CPU check preserved attention inputs exactly, matched a direct capped draw within 4.8e-7, and matched whole-history record state with batched carry bit for bit. The extra carried prefix is 663,552 bytes at 16 lanes. This test certifies the write computation, not training benefit.

The primary Diffusion Forcing source motivates uncertainty-aware history, with independently noised tokens and mild rolling context during deployment. It does not prescribe propagating the full denoising grid into Saccade's fixed linear side record. Dreamer 4 also distinguishes the training diffusion distribution from lightly corrupted committed past observations. The proposed cap keeps the existing temporal attention law, and bounds only the side record's loss of evidence. [Diffusion Forcing, §3](https://arxiv.org/html/2407.01392v3) · [Dreamer 4, §3.2](https://arxiv.org/html/2509.24527v1).

[Calibrated v3 probe](record_noise_v3_calibrated.json) · [V2 encoder replication](record_noise_v2.json) · [Bounded-write parity](cap_parity.json).

## Two independently anchored training comparisons

Claude's saved key intervention measures a mean signed turn-versus-straight projection of 0.396 on v2 and 0.242 on v3 from pure noise. Bootstrapping the same 96 roots gives a difference of −0.154 [−0.182, −0.125]. Each value is normalized to that world's encoded branch difference. The direct denoiser key accounts for nearly all of the response on this intervention. V2 already has imperfect absolute steering with a clean record and natural data. The measured record failure is a strong explanation for the additional v3 cliff. It cannot explain all the original control weakness.

1. Compare **v2 with the original v3 branch mixture** against the completed v2 at the same initialization and budget. Keep the teacher, record, sampling, and loss on the v2 contract. That identifies what the existing dataset helps or harms on the v2 architecture.
2. Compare **v3 with the capped 1/16 side-record write** against the completed v3, keeping that same branch mixture, attention history law, teacher and sampler. That identifies whether the measured dose problem matters after joint training and tests a plausible demo improvement.

The two runs answer different questions from the two existing reference checkpoints. They leave higher-order interactions and generalization to new policies open. Use both first directions at the same held-out junction as the main control score, with immediate turn, straight and speed outcomes alongside. Retain held reversals, release/late paths, and event selectivity controls. Use an independent final steering sample for model selection because the 96-root panel informed this design. Ordinary G1 is too broad to replace that gate.

Claude's matched 4× localized loss pilot is an orthogonal test of credit assignment, using labels for diagnosis. The live control was corroborated by process and checkpoint logs. Inside its gather loop, open NPZ access re-materializes the full 11 MB position member for each frame. A direct 24-lookup parity benchmark gives 6.15 ms per repeated lookup and 2.44 microseconds with one cached array, with identical positions. The experiment files and worker are untouched. No overnight run was launched by this audit.
