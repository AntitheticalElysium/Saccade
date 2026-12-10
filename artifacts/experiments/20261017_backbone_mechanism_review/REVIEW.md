# Backbone mechanism parts A/B — independent status and interpretation

Checked 2026-10-17, Sydney time. This concerns `BACKBONE_MECHANISM_PROTOCOL.md`, separate from the earlier frozen-state stages. No experiment was changed, restarted or launched; only saved artifacts, source and the existing job error log were read.

**Part A completed at 23:13. Part B was launched at 23:14 and failed at 23:17 with CUDA out of memory. No completed Part B result exists.** Its stdout is empty, `grad.json` is absent, and the traceback fails in the patch predictor's forward pass before any per-checkpoint summary. The error reports a failed 46 MiB allocation on the 5.71 GiB GPU. This is a failed measurement, not a negative gradient finding. A read of current systemd service state was unavailable, so this report does not assert whether a separate replacement job is active.

Saved evidence: [Part A results](/home/antithetical/EPITA/PERSO/DynamicHorizons-Mamba-JEPA/artifacts/eda/backbone_mechanism_v1/repr.json), [copied Part B stderr](/home/antithetical/EPITA/PERSO/DynamicHorizons-Mamba-JEPA/artifacts/experiments/20261017_backbone_mechanism_review/part_b_failure.err).

## What Part A measures

Frozen backbone-LN tokens on 1,002 diagnosis roots / 143 episodes, using factual real futures. No learned patch projector is read.

- **Transport ratio:** world-aligned copy error divided by screen-copy error on persistent cells when the camera is inferred to move. Lower is better.
- **Static drift:** token change at unchanged cells with a static camera, normalized by token variance. Lower is better.
- **Position-share proxy:** additional variance explained by screen cell after grouping by tile and zombie/cow bits. This is position-associated variation, not an isolated causal measurement of positional embeddings.

| Encoder at 10k | Transport ratio ↓ | Static drift ↓ | Position-share proxy |
|---|---:|---:|---:|
| Raw | .0705 | .0354 | 2.15% |
| MoP s1 | .0802 | .0234 | 4.50% |
| MoP s2 | .0666 | .0275 | 2.76% |
| Full s1 | .1774 | .0187 | 6.47% |
| Full s2 | .4226 | .0158 | 13.20% |

MoP s1's final transport ratio is 13.8% worse than Raw (paired difference interval [.0049,.0144]); its position-share proxy is about twice Raw's (difference [.0228,.0257]). **MoP s2 has no established transport deficit**: difference interval [−.0125,.0047]. Both Full encoders have much worse transport ratios despite lower static drift. Thus fixed-position stability and transport compatibility are distinct properties.

The key temporal challenge: MoP s1's transport ratio **improves .1317→.0811→.0653 from 1k→2k→4k**, while the previously measured semantic-readout failure worsens. The position-share proxy rises .0312→.0352→.0374. Consequently Part A does not establish a simple progressively worsening translation-consistency explanation for the decline.

Qualifications: camera shift is inferred by tile matching, with ambiguous ties favoring zero; A3 controls only tile/zombie/cow classes and includes the player cell. It can include appearance/context/ecological differences associated with position. A3 uses 200 bootstrap draws rather than the 2,000 used by A1/A2. The protocol's statement that existing static mob probes are fitted separately per cell is incorrect: their weights are shared across flattened map positions. Static decoding nevertheless does not test copying compatibility. These caveats limit the proposed mechanism without erasing the measured differences.

## Part B needs two interpretation corrections before its results could answer the question

1. **Its aggregate “ViT backbone” gradient includes the CLS projector.** [Parameter selection:216](/home/antithetical/EPITA/PERSO/DynamicHorizons-Mamba-JEPA/artifacts/experiments/20261016_spatial_encoder/backbone_mechanism.py:216) takes all `bundle.encoder` parameters. [LeWMEncoder:42](/home/antithetical/EPITA/PERSO/DynamicHorizons-Mamba-JEPA/d4mj/lewm.py:42) includes a separate CLS projector as well as the ViT. This contaminates aggregate shares and the generic embedding/norm group. The block-only groups remain ViT-only. The A1/A3 first-order effects do not inherit this particular contamination because those metrics do not depend on the CLS projector.
2. **Saved second-moment preconditioning is not the historical AdamW update.** [Calculation:253](/home/antithetical/EPITA/PERSO/DynamicHorizons-Mamba-JEPA/artifacts/experiments/20261016_spatial_encoder/backbone_mechanism.py:253) divides current diagnostic gradients by saved variance estimates. It omits first-moment momentum and weight decay. Its valid interpretation is local gradient sensitivity under the saved preconditioner, not the actual update “up to clipping,” as the protocol states. Neither this nor local metric effects reconstructs the training history.

The intended 512-frame metric panel is also capped by at most 280 FIT roots in its implementation; the actual count would be reported if the run completed.

**Conclusion:** Part A leaves a concrete representation-geometry suspicion, strongest for Full, but it neither replicates a transport deficit across both MoP seeds nor explains the timing of degradation. Part B has supplied no attribution evidence. No loss component, including SIGReg, has therefore been shown by this experiment to cause the backbone effect. The earlier matched D comparison remains evidence about the encoder recipe's downstream performance; these checks have not identified its cause or demonstrated coherent imagination or better decisions.
