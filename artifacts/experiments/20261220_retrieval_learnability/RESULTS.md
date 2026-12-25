# Aligned codes are one way past a plateau. Legible evidence is another.

20 Dec 2026. [Plan and amendment](PLAN.md) · [Fits](learn.py) · `legible.json`, `time.json`, `narrow.json`

**Verdict.** In Codex's content-cued Mamba probe, independently initialised request and event codes can learn content-addressed recall from scratch once the stored value makes the answer legible. With the full transition value they never start, even at 5x the budget. Aligned initialisation is therefore not necessary for this address to be learned. It removes a plateau whose length depends on how legible the evidence is under the attention the read has at the time.

## Fits

Codex's [associate.py](../20261220_retrieval/associate.py) task, data, pairs, seeds, optimizer and reader code, on the CPU in fp32. All rows use independent codes at 32 per head unless marked. Accuracy is on 6,688 held-out DEV questions, in pairs with opposite answers on identical prefixes (chance 50%). "Escape" is the first evaluation above 60%.

| Value in the read | Probe readout | 9123 | 9124 | 9125 |
|---|---|---:|---:|---:|
| Full transition (as built) | Zero last layer (as built), 60 epochs | 50.0% | 50.0% | 50.0% |
| Full transition | Live last layer, 12 epochs | 50.0% | 50.0% | 50.0% |
| Fixation field only | Zero last layer, 12 epochs | 50.0% | 50.0% | **96.5%** (escape at 12) |
| Fixation field only | Live last layer, 12 epochs | 52.9%, both-right 16.7%, leaving chance | **98.4%** (escape at 3) | 50.0% |
| *Aligned codes, full transition* | *Zero (as built), 12 epochs* | *97.7%* | | |

- **Reproduction.** The aligned 32-per-head fit reproduced Codex's 97.4% (97.7%, peak target weight 0.887 vs 0.912). Codex's 12-epoch independent fits at 50.0% are the first 12 epochs of the 60-epoch rows.
- **Dependence on the stored entry.** Every fit above 90% falls to 43.8-44.2% when earlier values are rotated, and to 50.0% when the read is denied.
- **Flat means flat.** In the full-value fits the best head's weight on the target stays constant to three or four digits for 60 epochs (0.1232 to 0.1227 for seed 9123). The address receives no consistent gradient.
- **Escape is abrupt and seed-dependent.** Seed 9125 went from 50.0% at epoch 9 to 96.5% at epoch 12. A live readout shortened the plateau in one seed (escape by epoch 3) but did not make escape reliable.
- **Narrow codes, stopped.** At 8 per head the aligned fit, seed 9123, stayed at 50.0% with 0.41 of the best head's weight already on the target (Codex's fp32/bf16 fit of that seed reached 83.1%). There the address was largely solved and the readout never left zero. The seed fragility Codex attributed to match strength sits at least partly in the readout.

## What it rules out

- That correspondence at initialisation is necessary for content addressing here (legible-evidence escapes in 2 of 6 fits, a third leaving chance).
- That Codex's independent failure is a short-budget artifact (0 of 3 at 60 epochs with the full value).
- That the probe's double-zero readout explains the full-value failure (0 of 3 with a live last layer).

## Mechanism this supports

A read is learned output-first: its diffuse output must already correlate with what the consumer needs before attention can sharpen (Bietti et al. 2023, "the model first finds the right output associations from the current token and from uniform attention patterns, then the attention heads learn to focus"). Codex's pairing of opposite answers on identical prefixes makes a uniform read identical for both questions, so the only first-order signal comes from a random code's accidental preference for the requested command. That signal is readable only when the value is not dominated by two periphery frames. Aligned codes create the signal at initialisation through selection: the selected entry makes even the full value readable (Codex's single supplied entry: 98.1%).

## Limits

Probe-level, with an explicit supplied question and a supervised diagnostic decoder at the read. One task, one data regime, 12-epoch budget except the time rows, three seeds per cell, so escape rates are coarse. The fixation-only value is a diagnostic isolation, not a proposal for the store. CPU fp32 instead of GPU bf16: the robust arm reproduced, but escape timing is noise-sensitive, as the narrow aligned fit shows. Nothing here shows that natural prediction would ask the question.
