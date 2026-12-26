# Did a new field earn its place?

**Yes for the signed outcome error in Craftax Mamba.** The pilot turned on three preallocated channels halfway through training. The main checks test whether the model at 5,000 updates depends on them. They cannot say how it would have developed without them, how well it could absorb an unexpected schema in a mature agent, or whether another modality would get the same treatment.

## Direct use in Mamba

I recomputed the last evaluation from [the final field judge](../20261225_grown_together/blank.py) on 72 of the held-out worlds. The history was replayed from the start. An ablation makes a field unavailable **in both its comparison and the returned information**, with the intact original write history held as the source. The estimates below are changes to late next-reward log loss on 90,612 transitions. Positive means the field helped. Units are thousandths of a nat per transition.

| Earlier field hidden | Extra loss | Interpretation |
|---|---:|---|
| Earlier belief | **2.487 [0.758, 4.667]** | Largest single omission on this test |
| Signed outcome error | **0.970 [0.342, 1.754]** | Clear benefit |
| Outcome | 0.271 [0.002, 0.590] | Borderline |
| Outcome and signed error | **1.156 [0.407, 2.080]** | Two overlapping sources |
| All three meaningful fields above | 2.384 [0.656, 4.587] | Omissions are not additive |
| Noise field | 0.029 [−0.018, 0.077] | No resolved aggregate effect |

**Precision check.** The table uses 200,000 additional whole-world resamples, with the same point estimates. The original 4,000 resamples put the lower bound for raw outcome at +0.0065 in these units. My independent 6,000 put it at −0.008. Increasing the number of resamples does not increase the number of worlds. The 144-world forecast judge and the field judge have identical scores before the first memory block. Their intact late scores on the overlapping worlds differ in absolute value by 0.00095 nats per prediction on average, but in signed mean by only 0.0000013 nats. Using that separate run as the baseline moves the raw-outcome interval just across zero. The main inference uses the paired scores **inside the same run**, where the original no-change control reported identical beliefs. I did not establish the source of the between-process differences.

**Which information remains once the other field is gone?** Adding surprise to a memory that lacks the raw outcome helps by 0.886 [0.342, 1.562] in these units. The analogous estimate for the outcome when surprise is missing is 0.186 [−0.099, 0.506]. For an individual already rewarded waking the relative sizes can be reversed. See [the targeted edit](EPISODE.md). Forecast value depends on the question.

**Where?** Removing the signed error costs 4.486 thousandths on late sleeping transitions and 0.081 on late awake transitions. It can even *help* to withhold it on the particular first awakening that pays. Positive cases, negatives and the aggregate are different outcomes. The benefit is narrow compared with the ambition to use predictive corrections throughout a robot's sensorimotor system.

**What do the heads ask?** The first two Mamba heads put roughly one third of their comparison weight on the signed error. Their log-age penalties have coefficients 0.12 and 0.11. The other two have much stronger age penalties of 1.10 and 1.98. That is actual differentiation of the questions. The percentages by themselves do not say which information changed the answer. The approximate ages printed by the experiment count rows back from the block’s start. They omit the additional within-block offset of a particular request.

## Why a field can matter without receiving much attention

The question can identify a place by sight and return where it lies. Likewise a prior success can be identified by a similar belief and deliver the surprise or reward without a high weight on those two fields at lookup. In the official motor exam the “without field” interventions change the **comparison** and redistribute weight among the other fields. They leave the delivered contents in place. The world search changes groups of preferences. It does not blank each field throughout the world. Absence of a measured effect therefore has different meanings across readers.

In the 672-step supplementary maze branch I altered score contributions only, contents only, and both. Removing the earlier instruction from scoring changed 8.93% of actions. Removing it just from the returned value changed 0.74%. The resulting differences in accuracy were uncertain. On the ten-maze subset with previous success, blanking the two outcome fields at the relevant row affected the teacher score. The targeted [direct motor tests](PAID_TARGET.md) give a more specific answer than the pooled exam. The noise signal in single-world replays also has a repeatable seed. I would require independent test noise before saying the agent has learned to ignore *any* uninformative new organ.

[Original and higher precision intervals](field_precision.json) · [All strata](field_use.json) · [Score and content interventions](cue_2.json) · [Programs](fields_report.py) and [precision check](precision.py)

### Denominators in Claude’s final report

The stated 2.4 thousandths for “the whole past” in the omission table comes from blanking belief, surprise and outcome (2.384). Other fields are still available. For the same subset of 72 worlds on the direct history test, denying the full store costs 2.197 [0.559, 4.229] thousandths and exchanging it costs 2.044 [0.625, 3.909]. These are different operations. Calling the benefit of surprise a particular *fraction* of total memory performance should be avoided.

The seven-world example where fatigue is fastest is consistent with a concentration in this narrow situation. With achievement bits supplying the night history, I counted 1,702 first-sleep transitions after at least three earlier waking achievements there. Hiding surprise costs 55.3 [35.0, 76.3] thousandths. This uses a stricter historical label than a net reward cutoff. Neither the seven-world example nor a sharpness preference proves a specific calculation of how the clock works.
