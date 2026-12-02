# The learned eye fine-tuned into P1.5: results

Readings only. Choices about the architecture are for discussion (the user, 12-03).

## The paired GPU preflight (12-03 03:5x, `run/preflight.json`)

**The setup:**
- One real training chunk (16 × 64 new frames) with an episode start, the gaze head opened, and P1.5's weights and draws.
- Each optimisation alone and all together, against the native look pass and a native repeat.

| Arm | Fixations | Reward, beliefs, carry, policy | Gaze gradient | Total gradient | Clip norm |
|---|---|---|---:|---:|---:|
| Native repeat | identical | bit-equal | 1.1e-4 | 1.21% | 0.39% |
| World step stops at the last K/V | identical | bit-equal | 1.5e-4 | 1.18% | 0.52% |
| Only the used crops encoded | identical | bit-equal | 1.4e-4 | 1.68% | 0.95% |
| Fixed-layout Mamba | identical | bit-equal | 1.5e-4 | 1.54% | 1.05% |
| All three | identical | bit-equal | 1.7e-4 | 1.64% | 1.15% |

**Applying the declared rule:**
- The rule: identical fixations, and every quantity within max(1e-3, twice the native repeat).
- Tolerances: total gradient 2.43%, clip norm 0.78%.
- **Passed:** the world step. **Failed:** the crops and Mamba arms, both on the clip norm only.
- The training run uses the world step alone (`run/eye/fast.json`).

**Two facts the rule's outcome rests on:**
- All three optimisations leave every look-pass output bit-equal: fixations, both drive branches, carried belief, policy.
- The differences that failed are in the world's gradient after its own backward. That backward is not deterministic:
  the native repeat alone moved the total gradient by 1.21% and the clip norm by 0.39%.
- A single repeat is a thin estimate of that floor. Re-testing the two with several native repeats is the open follow-up;
  they are excluded until then.

**Whole updates, warmed** (look pass, look backward, world forward and backward):
- Native: 6.15 s.
- With the world step: 5.80 s.
- Peak allocation 3.36 GiB.

## Smoke runs

**The eye arm, warm updates 2–3:** 5.6–5.7 s per update.

| Part | Time |
|---|---:|
| Look pass | 2.45–2.54 s |
| … world step and look | 1.34–1.42 s |
| … belief | 0.87 s |
| … crops | 0.12 s |
| … perception and record | 0.05 s |
| … prefix context | 0.07 s |
| Look backward | 0.84–0.88 s |
| World update | 2.25 s |

- Peak 3.53 GiB.
- **At initialisation:** the policy is uniform (entropy 3.892 = log 49); the drive has mean 0.56 and normalised scale
  1.46; the clip rate is 0–0.2%.
- **The gaze gradient into the shared blocks** starts near 1e-4: the head's last layer starts at zero.

**The chooser arm:** 2.26 s per update (world 2.19 s).

**The readout at the start** (uniform policy): lift 1.00 on every category. The drive at the chosen windows is 0.89 on
creature windows against 0.56 entity-free and 0.63 HUD (64-frame smoke, 2 episodes, daytime only). That ordering is the
one `20261123_look_information` measured.

**The habituation smoke:** at the uniform start the policy's mass on w is identical in both branches, as it must be;
the drive difference is computed (7 probes).

**Eye training started at 04:02.**
