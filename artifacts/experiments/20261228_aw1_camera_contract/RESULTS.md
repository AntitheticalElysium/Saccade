# The AW1 motor needs the map available at decision time

**It is possible to use the canonical 4+4 stack with the camera.** Directly combining the two existing packages would be wrong. The canonical motor reads grid offsets. The earlier maze motor knows how to turn a point into the body's frame, but still has independent sets of tokens. The new location study also changes the *addresses of earlier observations after a block*. That last change creates a route from the future into imitation that neither previous motor had to handle.

This is a CPU interface and sensitivity test only. No training of the motor, no demonstration label, no actor added to AP1, and no claim of a score advantage. [Plan](PLAN.md) · [Bridge](bridge.py) · [Probes](interventions.py)

## Order of events for AW1

1. The world processes the next 64 observations, producing the ordinary before and after states. It can work in a batch because its masks keep later observations out of earlier answers. Let it write the new rows. Save the ledger version the decision is entitled to read **before** applying the end-of-block corrections. On GPU, retain the changed address range or use the snapshot already needed for the denoiser. Do not clone the whole history on every step.
2. For each decision, restrict the now available material to the same world and strictly earlier rows. The new frame's action, subsequent reward, ending and surprise cannot be inputs. For the current position use the physical prior. Form the same relative 3D locations, previous camera positions and facing vectors as the existing maze version. Use the shared frozen key and the motor's trainable readout.
3. The first four layers process a single set of eight motor tokens. They may see the coarse observation, current instruction, prior belief, allowed older tokens and voluntary memory reads. Their attention mask withholds this observation's sharp crop. The eye does its own job.
4. Use the effect the new observation had on the belief to adjust those tokens. Layers five to eight continue them with the visible crop, issuing their own questions to the same sampled memory entries. They produce six command scores. Never pass the reference action or future map into either set of questions.
5. Now the corrections from the completed interval may help later decisions. In this reference, an uncorrected copy of locations from the last 128 rows was sufficient conceptually. The small CPU test deliberately cloned the entire ledger to make the intervention exact. A 256-step motor pass would have to respect **four** different versions. The bridge refuses it. AW1 in the current design runs 64.

## What happened

I ran the same probe on one real 64-frame window after 64 preceding frames for two learned worlds. Their fixations were held to the same observation tape. I changed the input at observation 23 or changed its suffix. The values are maximum absolute movement of **raw, untrained scores**, not rewards, probabilities or changed choices.

| Test | [524k-observation world](pilot.json) | [32k full-controller rehearsal](checks.json) |
|---|---:|---:|
| Different sharp window, effect on the current early state | 0 | 0 |
| Same change, effect on the command scores | .44834 | .10036 |
| Different instruction, effect on the current early state | 1.19175 | .56503 |
| Different future, earlier scores with the correct map | 0 | 0 |
| Different future, earlier scores with the already revised map | .02194 | .00504 |
| Different map addresses alone, with every other input held fixed | .02194 | .00504 |
| Replace withheld position and depth fields, effect on scores | 0 | 0 |
| Batch against sequential actor calls on the same evidence | .00000094 | .00000203 |

Changing only the revised geometry reproduced the full leakage in both probes. The earlier beliefs and layer-one sharp keys were unchanged. An implementation attached after the learner has finished processing the interval can access future information through addresses even if it masks every future row. These tests concern a deliberately unsafe version of the **proposed AW1 handoff**, not the active AP1 world or an observed policy exploit.

The actor was freshly initialized with nonzero output and question projections to avoid a trivial all-zero control. A random linear functional had nonzero derivatives to all eight layers, all four question modules and the actor's view of past moments. Neither the world nor its key acquired gradients, and the stored tensors were unchanged. Both cases had 8,192 samples, 128 entries per step. This CPU reference reduced the number of entries for memory use and performs attention in float32 on rounded keys and values. A GPU training path with the normal 5,120 entries and a live controller needs separate verification. The streamed comparison exercises the policy on precomputed causal inputs. It is not a separate live simulator episode.

The first attempt used the unpaired CPU path. The location hook correctly refused it, as it expects both loss roots of the world. I kept the CPU physics reference and used the actual paired belief pass. Reproduce after generating the two earlier checkpoints with CUDA disabled and a single BLAS thread, using `interventions.py pilot` and `interventions.py checks`. This just exercises computations on the two existing artifacts. No policy is fitted or saved.
