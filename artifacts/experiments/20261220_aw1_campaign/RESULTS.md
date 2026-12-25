# The motor benefits from revision. What should guide the eye?

20–21 December 2026 · AP1 world 1, Craftax Classic · experimental only

**Use the provisional state plus a residual update as the next motor candidate. Keep the small predictive eye as the reference.** The gains in actual play survived a separate panel of maps. Feeding the provisional state to the eye made the eye react, but the correct state did not reliably improve the next decision. Giving the eye action credit taught it something measurable on some decisions. In a second panel the forecast was useful specifically on commands followed by changed rewards. Giving that signal exclusive control of the eye severely damaged outcome prediction.

```text
history, belief prediction, periphery
       │
       ├── physical pass ─────► predictive eye ─────► 3×3 observation
       │         │                   ▲                      │
       │         ▼                   │ B3                   ▼
       │   provisional motor ────────┘             posterior + fine pass
       │         │                                          │
       │         └───────────────► add learned correction ◄──┘
       │                                  │
       │                     predict eight commands, issue the first
       │
       └─ training only ── compare how different feasible looks change
                           demonstrated-command likelihood ──► C2 teacher
```

The provisional motor is a latent before choosing the crop. It never observes the command it is asked to predict. It has no independent loss on a tentative action in the revision arm. The glimpse changes both the world features and the belief available to the posterior. The world and the motor continue learning. Eye and motor losses have no gradient into the world. Simulator state is used only to audit and score. [Methods and commands](METHODS.md) · [Plan](PLAN.md) · [Frozen lock](LOCK.md) · [Common motor lock](LIVE.md) · [Active treatments](TREATMENTS.md)

## 1. The full motor changes the earlier conclusion

We continued all AP1 world terms and optimizer states for 625 updates, 16 streams × 256 frames, with 1,813,110 valid first-action examples. Each policy had a private eight-block expert, width 256, reading the actual denoiser's keys and values, including its four-frame temporal window. The three received the same world, action masks and gaze history. The pre-only and post-only experts have 6,482,056 weights. Revision has 6,547,592, an extra 65,536, and uses the same expert twice. The second computation and updated belief can contribute independently of sharp information.

| Policy | Correct command | NLL, lower is better | First 320 maps | Next 320 maps | All 640 |
|---|---:|---:|---:|---:|---:|
| Pre-look only | 52.12% | 1.4165 | 4.281 | 4.383 | 4.332 |
| Post-look only | 52.96% | 1.4011 | 4.651 | 4.668 | 4.660 |
| Provisional plus revision | **54.01%** | **1.3703** | **4.907** | **5.024** | **4.966** |

The first two columns use 35,955 held-out nonrandom commands. The last three use actual actions sampled in Classic from reset to death or 256 commands with discount 0.997, without any demonstration to guide play. Paired gains over post-only were +0.256 [0.008, 0.507] then +0.357 [0.110, 0.608]. Pooled +0.306 [0.132, 0.484], about 6.6%. The first undiscounted comparison was inconclusive, the pooled one was +0.358 [0.134, 0.588]. The revision policy earned 0.36 more achievements on average. Survival at 256 commands stayed close to 9–10% for all three. Both panels share the trained fits. Pooling resamples the 320 shared random-tape slots, with both reset keys together in each slot. [Imitation](motor_samples.json) · [First](motor_games.json) · [Replication](second_games.json) · [Pooled](pooled_games.json)

![Actual play](play.png)

**Does the glimpse itself help?** On 167 ordinary sites with demonstrated commands, scoring all 49 sharp crops from an identical history gives the published predictive eye +0.00377 [0.00068, 0.00687] nats of expected action log probability over uniform under revision. Hindsight provides +0.04804. Sharp versus the same crop at periphery acuity gives +0.00232 [−0.00105, 0.00607] on the ordinary sites and +0.00409 [0.00083, 0.00746] on all 409, including the oversampled events. Post-only is more sensitive to which crop is read. The prior-only control is exactly invariant after matching batch shape. So a useful crop signal exists. The whole return difference cannot be attributed to its acuity. The pre-look state read directly through the **revision** action head scores 50.72% and 1.638 NLL. That state is optimized to be corrected. [49 windows](full_motors.json) · [Matched acuity](motors_acuity.json)

### The absolute skill gap remains large

* Replaying the 96-game, 5,747-demonstration benchmark with the archived look tape and context-noise draws, revision scores 1.274 NLL. The earlier frozen inputs reader scores 1.429 and its final-world-block counterpart 1.439. The older models were smaller with different training budgets. The full motor can learn much more than this earlier comparison implied. [Replay](readouts96.json)
* A stronger historical comparator is the three-fit sight and goal ensemble, which scored **10.72** on the first 320 reset keys, with a different procedure and simulator noise. Even a single fit scored 60.6% on the 11,907 shared demonstrated commands, versus 54.4% for revision. Sharpening the new policy with a temperature chosen only from TRAIN monitor brought a small unresolved +0.141 [−0.093, 0.375] return. [Demonstrations](archive_demo.json) · [Games](archive_games.json) · [Temperature](temperature_games.json)
* Replaying state transitions reconstructed every reward, termination and achievement up to the first death in all 320 episodes per arm. Revision had table access, resources and an awake body at least once in 259 games. It built a wooden pickaxe in 116 (45%). The older controller converted 311 of 317 (98%). Revision issued about 1.48 pre-achievement attempts per episode, but 0.73 were away from the table and 0.59 lacked resources. These reasons overlap. Stone pickaxe conversion fell to 7 of 31 versus 221 of 255. The corrected joint arm reaches 128 of 247 for wood and 4 of 36 for stone. These are behavioral bottlenecks. They do not identify an exact pathway defect. [Mechanical replay](mechanics_extended.json)

## 2. A2, a full motor-style stream for gaze

The eye reads all eight physical layers and scores spatial windows with projected dot products. The capacity control repeats the last layer's evidence at every depth. The small endpoint is the current look head. All three use a single pre-glimpse pass and no direct episodic query. The earlier frozen test and this live comparison differ in training, rehearsal and context. Their absolute scores are not directly comparable.

**Fixed teacher.** Two paired training seeds, 1,800 source games and 4,579 held-out sites on 1,009 DEV games. Compared with the endpoint, the full token lost 0.02189 nats on changed rewards, 0.05882 on deaths and 22.49 percentage points of zombie coverage. Both were useful over uniform. The full token fit the early 608-site rehearsal set far more closely. At matched acquisition and replay counts, spreading four-label replay across all prior sites instead of repeating those initial sites improved the full eye's joint score by +0.00324 [0.00059, 0.00685]. It still lost 0.01731 nats on deaths and 4.85 points of zombie coverage against the similarly trained endpoint. [Frozen](frozen_scores.json) · [Training fit](fit_check.json) · [Replay](rehearsal_scores.json)

**Continuing world.** A third initialization from spread rehearsal, with full temporal and place context, 256 updates of 16 × 64 frames per eye. The direct arm gained +0.02243 [0.01433, 0.03068] on the next visual probe and +0.00900 on changed rewards over endpoint. Its overall outcome score slipped −0.00126 [−0.00213, −0.00041]. Quiet transitions are 54,723 of 59,951 observations, and lost 0.00211 nats each. The full eye covered 56.2% of visible zombies versus 65.4% for endpoint and 57.1% for the equally deep last-only control. [Paired outcomes](eyes_samples.json) · [Spatial details](gaze_detail.json)

**Which part improved?** We ran every fitted eye in every fitted world plus a matched uniform tape. On identical uniform looks the direct-trained world still led endpoint by +0.02374 [0.01546, 0.03219] visually. Exchanging the two eyes and the two worlds in both orders decomposes the original +0.02243 into **+0.02414 from switching worlds and −0.00171 from switching eyes**. With the three worlds held fixed in turn, substituting direct for endpoint cost 0.03273 nats on deaths [−0.05855, −0.01117]. There is no evidence here for a stronger gaze policy from the larger head. A difference between worlds can be useful even if it fails to transfer with the eye. One initialization cannot distinguish the effect of training under that eye from incidental training variation. [Swaps](crossed.json)

![Fixations](gaze.png)

The first two maps compare A2 against its matched head. The remaining four compare B3 and C2 using a different initialization and later common world. The heat maps describe sampled gaze on identical logged action histories. No creature label or HUD coordinate trains any agent.

## 3. B3 and C2 with actual acquisition

All four variants start from the same trained revision policy, AP1's published eye and the continued world. They each see 262,144 additional positions with their own gaze, including 20% uniform exploration. For 8,192 sites per arm we score eight feasible windows, with 5,497 nonrandom command sites. The eye responds to visual and joint outcome credit in every arm. B3 is the detached 256-channel provisional motor state versus a constant input of the same size. C2 adds a forecast of relative log likelihood of the demonstrated first action. The effective mixing coefficient rises from zero to 0.25 relative to predictive credit over 32 updates. The extra label is masked for random commands.

| Gaze input and credit | Return | Imitation NLL ↓ | Visual log score ↑ | Outcome ↑ | Death log score ↑ |
|---|---:|---:|---:|---:|---:|
| Predictive | 5.147 | 1.36395 | −1.84964 | −0.08669 | −0.69393 |
| B3, motor state | 5.215 | 1.36472 | −1.85266 | −0.08601 | −0.72116 |
| C2, action credit | 5.246 | 1.36430 | −1.82755 | −0.08643 | −0.65937 |
| B3 and C2 together | 5.092 | 1.36536 | −1.87338 | −0.08616 | −0.72298 |

The combined arm misses both predeclared goals. Versus predictive only, return changed −0.055 [−0.235, +0.123] and imitation log likelihood −0.00141 [−0.00204, −0.00080]. The interaction on return is −0.223 [−0.478, +0.039]. No arm proved higher actual return. The results concern one continued world per treatment. [Logged histories](ramp_samples.json) · [Real play](ramp_games.json)

**Why the first result moved.** We found a nonzero mixing buffer on the first of 256 updates before evaluating the original arms. Its action logits were zero, which changed only the effective gaze temperature on that first packet. Both C2 arms were trained again from the common snapshot. The corrected first gaze concentration, probability of selected looks and four world losses now agree exactly. Attention backward leaves small gradient differences. The original joint arm's +0.142 [−0.038, +0.324] return advantage became −0.055. Its visual gain reversed too. This illustrates sensitivity of one training trajectory. C2 alone improved visual and death log scores in both versions. [Correction](RAMP.md) · [First step](packet_one.json) · [Original](cross_games.json) · [Sensitivity](perturb_samples.json)

**Does intention matter?** Swapping in another game's state moved 40.2% of fixation probability mass for B3 alone and 15.5% with C2, averaged over regular sites. On ordinary expert sites the favorite window changed in 50% and 35% respectively. Integrating over all 49 choices shows the effect of the correct intention on demonstrated-action log probability was −0.00075 [−0.00259, +0.00107] for B3 and +0.00007 [−0.00092, +0.00104] together. The eye uses the input. Correctness has no resolved benefit here. The intention is a function of prior evidence. Craftax did not provide a separately varying private goal on the same scene. [All-window scores](full_choices.json)

**Temperature.** C2 alone beat the identical temperature schedule with no action signal by +0.01254 [0.00423, 0.02037] visually and +0.04674 [0.03243, 0.06255] on death forecasts. Its return difference was +0.060 [−0.126, +0.244]. [Forecasts](temp_samples.json) · [Play](temp_games.json)

**Swapping the C2 eye.** The gain was mostly specific to the fitted world and motor. Exchanging just C2 and the temperature-control eye accounted for +0.00007 [−0.00174, +0.00186] of the +0.01254 visual gain and +0.00486 [0.00009, 0.00994] of the +0.04674 death forecast gain. The rest stayed with the world. Against ordinary predictive gaze, exchanging eyes gave +0.00016 visual and +0.00288 death, both unresolved. These are averages of exchanging the eye first and second. The larger training difference might reflect useful experience or optimizer variation. [Temperature-controlled swap](transport_warm_00.json) · [Predictive swap](transport_live_00.json)

### A conditional motor signal

The motor's ranking of crops on 217 calibration demonstrations had mean correlation 0.941 across noise draws. A motor can therefore provide repeatable labels. To check whether the eye can actually anticipate that ordering, each ordinary held-out scene has a forecast before the crop, 49 post-crop motor predictions for the same expert action and the real probability of acquiring each crop. Center within scene and compare the forecast to the realized log probabilities. Remove the C2 logit at inference with the temperature held fixed to estimate its marginal value. The realized choice is never given the correct future command. [Calibration](dose_cuda_625.json) · [Diagnostic](DIAGNOSIS.md)

On the first 167 ordinary expert sites, C2 alone had a mean correlation of −0.054, and B3 + C2 had +0.023. Their marginal gains were +0.000007 and −0.000036 nats, both unresolved. On the separately sampled 177 changed-reward expert sites, correlations rose to +0.143 and +0.139 with gains of +0.00024 and +0.00027 nats. Those strata are sampled by outcome after the fact. This exploratory split motivated a separate confirmation before scoring any second-panel windows. [First split](events.json) · [Confirmation rule](CONDITIONAL.md)

**Confirmation passed for C2 alone.** On 192 change sites among the following 320 DEV games, its mean within-site correlation was +0.191 [0.133, 0.247]. Including the motor score at the trained weight gained +0.000165 [0.000047, 0.000282] nats of expected action log probability, with both intervals at 97.5%. On the 175 ordinary demonstration sites the correlation was −0.003 [−0.061, +0.053], with +0.000015 [−0.000119, +0.000145] nats. The difference between cohorts resolved for correlation. The direct contrast of the two small action gains still included zero. B3 + C2 showed +0.149 correlation on changes. Its change-site gain interval included zero. The second set had been used for motor-only play, never for this conditional test. [Predeclared check](confirmation.json) · [Full second analysis](events_second.json)

**Why we should not just turn up C2.** Feed the current motor the window the C2 forecast likes most, without any hindsight when selecting it. On changed-reward demonstrations this beats uniform by +0.00915 and +0.00864 nats in the two panels. In the second panel the actual mixed gaze scored −0.00337 versus uniform, despite the tiny positive incremental effect above. The hindsight maximum was +0.04450. Positive action credit can therefore coexist with an overall look choice that prioritizes other evidence.

On the second panel, choosing by the action score alone instead of the current gaze distribution gains +0.01200 [0.00637, 0.01764] nats for the demonstrated action on changes. It loses **0.739 [0.552, 0.946] nats** of joint reward and continuation log score on the 206 terminal sites, and it gains nothing reliable for ordinary actions. Comparing the two deterministic favorites instead of sampled versus deterministic gives essentially the same loss. The first set of 215 terminal sites lost 0.820 nats. These are immediate forecasts conditional on a recorded history. They are not death rates. The exploratory correlations were particularly different for crafting (+0.243, +0.359) and moving (−0.165, −0.141) in this event-enriched sample. The controller does not know which stratum it is in. [First intervention](preference.json) · [Second intervention](preference_second.json)

## What I would carry forward

1. **Motor.** Keep the provisional latent and a shared-weight post-look correction as the preferred integration candidate. Before treating its advantage as evidence for the precise mechanism, compare with an equally expensive second post-look pass. Determine why the stronger goal-conditioned policy times prerequisites better. An unconditioned motor that frequently acts away from a table is not ready to be the reference for AL1.
2. **Eye.** Keep the endpoint and its predictive objectives in AP1. Let the smaller eye train on refreshed evidence. Avoid treating a large head's close fit to a repeated early sample as progress. Keep C2 measurable in shadow in AW1. Do not bypass prediction guards or supply future event labels. A subsequent principled test would give a policy a reason to want particular evidence, through alternative goals or plans known before looking, then ask whether a learned allocation helps the resulting decisions. The present latent and a privately specified goal are different objects.
3. **Training effect.** A2 and C2 offer evidence that training trajectories can differ even when isolated policy improvements are small. If revisiting that hypothesis, replicate learning across seeds and cross the trained eyes before changing the architecture. The fixed weights and game intervals here do not prove a reliable training effect.

## Runtime, safety and scope

* The common 625-step pass cost a median 12.36 s/update training three motors. Active A2 at 64 steps cost 4.354 s versus 4.188 s endpoint and 4.434 s for the equally deep final-layer control. Direct has 6,430,592 parameters against 34,178. The corrected motor combination measured 4.902 s versus 4.881 s for the fitted 00 comparison, both already running the action diagnostic. These are unoptimized experiment costs on this machine, not isolated production overheads.
* The initial full-size preflight exceeded the per-process GPU limit. One stream per training microbatch fixed it without truncating the temporal horizon. The first resume checks caught trace ownership and dtype mismatches. The active replay now restores the same chosen windows and first resumed G1. The common run matched windows with a 0.000056 maximum first-action loss difference. When the archived proposal was recomputed in a different batch shape, it flipped 4 of 852 direct and 7 of 852 last-only sampled windows, zero elsewhere. All primary measurements use the actual acquired choices. The matched-shape secondary evaluation exactly reproduced the original sharp trajectories, and the blind policy's spurious blur response disappeared. [Commissioning](INTERIM.md) · [Audit](verified.json)
* All active cells used the same episode stream and action-mask counts. Teacher draws matched within each experiment. Active results use one seed per condition and one AP1 checkpoint. The learner follows recorded commands in training and acts without assistance at evaluation. The test implements the full proposed AW1 motor, without the unrelated displacement head, a new memory system, a new AP1 from scratch or AL1 training. It did not jointly test A2 with B3 + C2. The latter pair uses the v3521 interface for all four arms. The guard panels are research diagnostics, not canonical publication.
