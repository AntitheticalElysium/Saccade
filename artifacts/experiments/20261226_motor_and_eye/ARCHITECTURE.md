# A decision that can still change

```text
                             AVAILABLE BEFORE ANY CROP
  previous action, prior belief, prior record, current periphery and light
                    │                                 │
       current instruction and motion ──► motor       │
                    │                     │           ▼
                    │                     │     current gaze ranker
                    │                     │              │
                    │         provisional token state    ├── acquires one patch
                    │                     │              ▼
                    │                     │      observed state and detail
                    │                     │              │
     25 Dec pilot   └─────────────────► fresh motor ◄────┘
                                          │
    first state + projection of the second state's first token → action
```

This shows the information allowed at a moment. The *training implementation* obtains the crop tape first, then computes both motor states on the observed tape. The restrictions on what they may see are real. The provisional motor is not automatically available to the online selector at that earlier point. The goal, motion and past are available. The current ground truth action, its label and the sharp pixels of the proposed crop are forbidden.

## Common components

Eight learned initial vectors, one set of transformer blocks, one set of four memory-question modules, one temporal history per stage that needs it, one policy readout. Each memory read has eight tokens with four questions each. The spatial reach, ages, fields, values, likelihood of declining, number of draws and timing of earlier evidence are unchanged. The full two-pass version thus makes 256 questions per frame. Splitting the processing makes 128. Four rounds do not imply 128 independent reasoning steps.

Write `s⁻` and `s⁺` for the two starting token arrays produced by the same weights. Each is the learned starting array plus projections of the currently available situation and belief. The first uses the prediction before taking in the current crop. The second uses the resulting belief. Both see the current task. The next outcome in the record is marked unavailable. Earlier glimpses remain in the causal attention history. In the first pass the nine current fine entries are excluded at every layer.

## Matched alternatives

| Variant | Before acquisition | After acquisition | First token sent to normalization and classifier |
|---|---|---|---|
| Parallel, pilot control | A = layers 1–8 on s⁻ | B = layers 1–8 on s⁺ | A + C(B) |
| Carry | A = layers 1–8 on s⁻ | B = layers 1–8 on A + (s⁺ − s⁻) | A + C(B) |
| Carry, direct | same | same | B + C(B) |
| Split, direct | A = layers 1–4 on s⁻ | B = layers 5–8 on A + (s⁺ − s⁻) | B + C(B) |
| Split, skip | same | same | A + C(B) |
| Post only | none | B = layers 1–8 on s⁺ | B + C(B) |
| Pre only | A = layers 1–8 on s⁻ | no calculation on this crop | A + C(A) |

The pre- and post-look packets also enter the memory questions directly. The difference `s⁺ − s⁻` injects only newly available information. The instruction is already in A. Updating it with the whole of s⁺ would double the learned constant and the common inputs. Carry leaves all eight tokens intact between passes. Split additionally uses each block just once, with two recall rounds on each side. It preserves a separate route for the task to inform post-look recall. The input difference is a concrete testable proposal. Alternatives such as gating the update or learning a new corrective encoding are not part of these tests.

C is the pilot's zero-initialized learned correction. In the direct alternatives it is a residual linear layer on the final state so parameter counts and readout initialization match. Only the final command is trained. The proposal need not be an action prediction in its own right. A latent that organizes evidence can help even if its intermediate logits point at the wrong button.

## How a genuinely causal handoff runs

[online.py](online.py) implements a reference interaction. Prior memory and the previous action enter the physical pass. The controller may prepare a plan before the current fine input is computed, with a placeholder on the masked fine slots. Its callback receives the current task, coarse evidence, motion and plan in addition to the already available record and predicted state. It does not receive the image or recorded next action. Once it chooses a location, the crop is acquired, the posterior is formed and the motor finishes. The chosen action then drives the next belief. Each decision writes the observed row once.

A naive implementation would run the whole world again after fixation. [interleave.py](interleave.py) saves the physical features, performs only the nine actual fine-token updates after fixation and inserts their keys, values and correct spatial addresses into the world history. The four sets of stored values each combine the physical activation from the first pass with the actual fine activation at the corresponding layer. This relies on the current physical tokens being independent of the current fine ones. It would be invalid if the later attention mask allowed information to flow in the other direction. [check_interleave.py](check_interleave.py) tests the observed stream and memory writes against explicit recomputation.

These are **execution** checks. They cannot by themselves establish that a given signal is worth passing to the eye. [The signal tests](EYE.md) and [ranker checks](RANK.md) keep utility separate from access.

## Why separating them was a reasonable first step

The original [choice contract](../../../saccade/design/AGENT.md#L68-L79) separates seeing, acting and factual prediction. A first guess with a correction initialized at zero is an easy way to protect a useful initial prediction. A new post-look state can reconsider it independently. Computing the two passes together can be efficient on a GPU. Reusing a state can instead save a reconstruction of the plan, leave room for later questions to depend on it and reduce the number of queries if one stack is split. It can also carry a bad first guess forward. Only a comparison with trained controls can assess which of those effects matters.
