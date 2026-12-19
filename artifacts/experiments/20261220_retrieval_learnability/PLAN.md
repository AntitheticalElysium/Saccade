# Is aligned initialisation needed, or is the evidence illegible?

20 Dec 2026, base e5066c27. Diagnostic only, requested by the user to test Codex's retrieval study adversarially (`20261220_retrieval`). No canonical edits. Nothing fitted here enters a predictive model. Runs on the CPU, because Codex's live pilot holds the GPU and its `gpu_check` stops when another process holds it.

## Claim under test

Codex ([CONTENT.md](../20261220_retrieval/CONTENT.md)): content-addressed recall ("where was I looking the last time I executed command A?") fails at 50.0% with independently initialised request and event codes, and reaches 97-99% when the two codes start equal. "The initial correspondence between the request and experience is critical."

## Competing explanation

The fit is a product of three learned factors: address (which entry), evidence (whether the retrieved value makes the answer readable) and readout (decoder last layer and the read's output projection, both initialised at exactly zero). Each factor's gradient is proportional to the other two. In the Mamba probe the answer, the fixation window, is a 49-wide one-hot among 3,877 value inputs dominated by two 1,296-wide periphery observations. Under diffuse attention, the address gradient on an entry is the readout's projection of that entry's whole value, which is mostly periphery, so its sign is inconsistent across examples. Aligned initialisation makes the address right before any learning, which sidesteps the stall instead of being the only way out.

## Tests

Same data, pairs, seeds (9123-25), optimizer (AdamW 0.002, batch 128, clip 1), batch order and arms code as `associate.py`. Fp32 on the CPU instead of bf16 autocast on the GPU.

0. **Harness check.** Paired initialisation, seed 9123, 12 epochs. Expect about 97% (Codex: 97.4%). The first 12 epochs of test 2 reproduce Codex's independent arm (50.0%).
1. **Legible evidence.** Independent initialisation with the value restricted to the fixation window (Codex's `focus` value, address unchanged), 3 seeds, 12 epochs.
2. **Time.** Independent initialisation, full value, 60 epochs (5x), accuracy on DEV every 6 epochs, 3 seeds.

## What each outcome rules out

| Result | Rules out |
|---|---|
| Test 1 well above 50% | That correspondence at initialisation is necessary for this address to be learned. It is necessary only while the evidence is illegible, which ties the address fix to the value fix. |
| Test 1 at 50% | That legibility is enough. The address itself cannot be learned from scratch here, as Codex says. |
| Test 2 escapes after 12 epochs | That independent codes cannot learn. The failure is a plateau, and its length is the measurement. |
| Test 2 flat through 60 epochs | That the failure is a short-budget artifact. |

Accuracy is individual answers on the 6,688 DEV questions. Both-right and peak target mass are reported beside it. No follow-up is queued from these results.
