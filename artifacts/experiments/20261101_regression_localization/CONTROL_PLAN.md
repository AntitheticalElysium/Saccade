# Readout repair falsification controls, before reading them

2026-11-01. D2 found a large table-reward recall gain after uniform-input refitting, but not guided-input refitting,
with fixed encoder/belief/generator. Before treating this as a repair, test whether it invents rewards on related
negative cases. No additional fitting, checkpoint selection or budget extension.

First 200 dev episodes, all contexts t>=8; four classes selected from state t-1 / action only:
- Every PLACE_TABLE attempt (1,838 available).
- PLACE_TABLE after the achievement is already unlocked (1,324).
- Sleeping before the first WAKE_UP achievement (2,803).
- That sleeping class with prior energy >=8 (2,094).

Sample 512 contexts of each once, seed 611130, common across worlds, policies and heads. These are input-defined
predictive cohorts, not selected on success. Labels never enter model inputs. Outcomes are net reward >.5 and death.

P1-F / beta checkpoint 10, random and guided native histories, K=4 production futures. Generate each percept set
ONCE and evaluate the native plus both seeds of each saved D2 refit on those exact native real/generated features.
No encoder/generator changes or raw output swaps. Check predicted positive reward against recorded rates,
proper fair-Brier readings and paired episode intervals. Also report the original positive and random/risky controls.

Uniform refitting is not a usable readout repair if its positive recall gain is bought by substantial false rewards
after unlock or worse predictive calibration on the full attempt cohort. A successful head correction still does
not fix missing physical consequences or demonstrate multi-step actor performance. All negative results retained.
