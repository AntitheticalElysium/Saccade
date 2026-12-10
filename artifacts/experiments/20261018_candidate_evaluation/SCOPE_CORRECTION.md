# Scope correction — 2026-10-18

The user clarified that “BC” meant the eventual baseline for an imagination-trained actor, after evaluating the existing world-model candidates. It did not mean using a frozen model's risk score to override BC actions. The previous protocol addressed a different question and is superseded as the active work plan. It remains unchanged as the record of what was declared and run.

## Execution status

- Stopped only this investigation's `fit_readers.py` process, PID 1718008, with SIGTERM; the owning session confirmed exit 143.
- Completed diagnostic heads and their predictions remain preserved separately. An interrupted extraction is not a completed result.
- `enter_evaluation.py` was not launched. No world-model or encoder training, actor training, original checkpoint changes, or sealed-set access occurred in this evaluation.
- The completed BC replacement measurements are exploratory results for that specific chooser. They are not actor results, candidate rejection criteria, or evidence that an actor trained using PI cannot improve on BC.

## Correct objective

Evaluate the current D/IC/PI world-model candidates, reuse trustworthy existing evidence, and fill only decision-relevant capability gaps. Assess action-conditioned motion, coherent stochastic outcomes, camera-aligned persistence, arrivals and disappearance, health/damage and delayed action consequences, and recursive degradation. Separate observation-reader limitations from model failure. Report inference/training cost and actual context use.

Then take a sufficiently capable candidate through a bounded imagination-based actor-training pilot and compare the resulting real-environment policy against BC. An offline probe, a frozen action chooser, or successful scene persistence cannot substitute for that actor/control measurement. Perfect world prediction is not a prerequisite; any proposed prerequisite must identify a material actor-training failure, rather than extend an endless series of proxy gates.

If a candidate needs more training, first inspect its trajectory and exposure, and distinguish insufficient optimization from sampler/objective or recursive-input problems. IC and PI share a trained D ancestor; their adaptation seed sets are not independent scratch-world replications. Longer context, memory addressing and self-fed training address distinct failure modes. None is selected by the stopped BC replacement assay.

The original checkpoint, experiment and data boundaries remain in force. No additional architecture or training intervention is authorized by this correction itself; the user's standing authorization for candidate evaluation remains active.
