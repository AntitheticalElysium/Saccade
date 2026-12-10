# Learning-curve evidence for a staged encoder comparison

2026-10-17. Saved source/log/JSON extraction only; no model calls, new fitting,
training, simulator execution, or changes to active experiments. Machine-readable
curves and source hashes: `artifacts/eda/encoder_recipe_audit_v1/learning_curves.json`.

The evidence supports a staged budget, not a universal 42k requirement. The
short 500–3k successes are warm-started additions to a substantially trained world.
Conversely, longer natural-loss training repeatedly failed to improve rare health
changes and eventually worsened mob erasure.

## What first appears, and what does not

| Historical recipe | Earliest available evidence | Later result and limit |
|---|---|---|
| IC v3, fresh chance operator on pretrained D world | +500: valid .932/.933, all-source movement .172/.174; +1500: valid1.0, movement .298/.299 | +3000: movement .368/.448, cows .340/.426. One-step semantic movement learned; recursive mobs still fade. |
| PI, hard persistence/scroll/edit plus IC chance on the same pretrained D parent | +500: valid1.0, movement .291/.200; +1500: movement .311/.282 | +3000: movement .388/.413, d16 persisting-mob score .726/.706 versus IC .376/.363; recursive motion/pursuit measured only at final, not established at +500. |
| D-loss slot-Mamba from scratch, seed7, short six-frame windows | 6k: generator beats copy on only2.1% of health hits; 34 emitted hits/254 false drops | 12k:49.5%,311/181; 18k:51.9%,411/177. These are teacher-forced health diagnostics, not a within-root action-ranking success. |
| Same scratch D, hidden ingredients | 6k phase AUC .970; approach-adjacency .671 | 12k phase .978, adjacency .764; 18k .977/.842. Adjacency advantage over matched L1 is unresolved at6k, resolved at12k/18k. Probe seeds are not independent world-training seeds. |
| Natural L1 slot-Mamba from scratch | HUD-change excess5.812 at6k | 5.727 at36k: only1.5% reduction. D16 cow count/five-real-future count1.302→.314→.147→.220→.167→.107. More optimization increases erasure. |
| Scratch D loss, same data/architecture | HUD-change excess4.705 at6k | 3.663/3.750 at12k/18k,3.179 at36k. Improves rare changes, but one-step cow census overshoots .976→1.502; not a coherent stochastic world. |
| Natural-loss temporal recall | Mamba recall capture .191/.218 at6k, .269/.273 at12k | .331/.321 at18k, .685/.612 at30k, .778/.718 at36k. The larger Mamba-over-attention edge appears by18k at both seeds. This is mostly same-slot recall; moved-slot capture remains about .29 at36k. |

IC/PI data: `oracle_v1/transport/{ic,pi}_seed{1,2}/eval_u{0500,1500,3000}/analysis.json`.
Consequence curves: `levers_logs/inflight_scratch_d_at*.log` and `hci_scratch_d_at*.log`.
Matched L1/D negatives: `health_chain_v1/pd_summary.json`.
Recall: saved JSON lines in `levers_logs/check_recall_curve.log` and `check_recall_s8_36k.log`.

## Warm-start accounting

Both IC and PI independently load exactly
`oracle_v1/paired_event/training/paired_u0000.pt`, SHA256
`d272fde5ce12e09df6f7ec78ca0388c374440c1c3565681bb7b82857c05e0d97`.
PI does not inherit the trained IC model. Both seed sets share the seed7 pretrained
D ancestor; their later initialization/noise/data streams differ.

The parent lineage verified with the parallel D-lineage audit is scratch D36k
(B40,T6), then +6k long-window training (B40,T16), then +3k unconditioned control
(B16,T16), for45k world updates before either IC or PI. Each then adds3k. Thus
their strong endpoints have about48k inherited world updates, not3k from scratch.
The historical 42k D endpoint is itself a36k+6k schedule, not a single uniform
42k exposure budget. See the D-lineage audit for checkpoint payload evidence.

Frame-target counts distinguish the schedules without claiming equal compute:

| Recipe | Next-frame targets/update |
|---|---:|
| R56 patch predictor, B128,T4, two context-eligible transitions |256|
| Legacy short world, B40,T6 |200|
| Legacy long world, B40,T16 |600|
| IC/PI extension, B16,T16 |240|

The D parent therefore contains11.52M next-frame target presentations; IC/PI
extensions add.72M. A fresh12k short-world pilot is2.4M presentations, close in
count to R56's10k/2.56M, while differing in architecture, context, objective and
compute. These counts do not establish equal optimization difficulty.

## Negative continuations matter

IC3k→4.5k without self-feeding changes d16 persisting score only .376/.363 to
.386/.394. Chance-forced self-feeding produces .391/.452, but the cow-census and
decision effects reverse between seeds; the registered verdict is partial.
No general claim that another1.5k fixes recursion is supported.

Natural-loss attention had at most1% of health-hit generator candidates beat copy
even at100k. Natural-loss Mamba remains below.2% from6k through36k in the historical
health-generator probe. The codebook-based stochastic posterior likewise failed
to recover random zombie moves over6k–36k; a separate label-derived allocation
diagnostic recovered them after a2k warm-started phase. That last result diagnoses
allocation under a supplied future and is not a fresh, prior-sampled success.

## Cheapest defensible staged recommendation

Use one pinned stronger downstream recipe with fresh, matched initialization on
frozen Raw and candidate states; do not transplant Raw-trained world weights into
the candidate interface and call that a fair encoder comparison. Match windows,
actions, target exposure, schedule, precision, clipping and readout folds.

Context must be fixed equally across arms before launch. The6k/12k/18k D curves
above are T6 (five observed frames), and cannot establish retention of the
since=6 hidden cooldown phase. The stronger historical decision endpoint used
T16 after a short-window curriculum. For a claim about those hidden-timer
consequences, fixed T16 for both fresh arms is preferable, with the staged budget
explicitly treated as an unvalidated extrapolation (B16,T16 has240 targets/update
versus B40,T6's200). Exact T6 replication is cheaper but supports a narrower
within-context comparison. Alternatively preregister one identical curriculum
for both arms; do not switch context selectively after an arm fails.

1. Mechanically validate the Raw arm at6k. Do not call this a consequence or
   convergence verdict: the historical scratch D6k health output was weak.
2. Use12k as the first substantive short-world checkpoint, with a preregistered
  18k escalation if the Raw curve is improving but has not passed. Historical
   teacher-forced health gains appeared by12k; temporal recall remained immature.
3. Require a Raw positive control on the capability actually being compared:
   within-root consequence ranking versus action prior for consequence claims;
   camera-aligned persistence plus arrival/vacate metrics for motion claims;
   coherent samples and recursion for stochastic-world claims. Old health or
   census positives are not interchangeable with these gates.
4. If Raw fails the relevant gate at the declared budget, conclude that the
   downstream recipe/budget has not supplied a valid encoder comparison. Do not
   interpret candidate differences as evidence against its predictive information,
   or keep extending toward42k without a new decision.

The6k/12k/18k proposal is a bounded pilot informed by sparse historical snapshots,
not a measured minimum or a promise that fresh Raw passes current gates. Strong
PI pursuit and coherence require its additional operator/persistence machinery;
a D-only positive on consequences does not validate those capabilities.
