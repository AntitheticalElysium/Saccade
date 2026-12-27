# Applying the clock changes

The [unchanged staging runner](../20261227_ap16_mazes/run.py) still uses its earlier operations. Pulling these results or starting that runner alone does not enable this implementation. There is no new training authorization and this experiment does not write one.

For a **new measured-geometry arm** on exactly the parent in the plan, import [installation.py](installation.py) with this directory on the Python path before the run and after the parent has selected its own package. Preserve the package check, device guard, output ownership, lock, disk check, deterministic settings, readiness check, optimizer and schedule. The only changes to the learner entry point are:

```python
from installation import mark, pin, chosen
cfg = mark(configuration(go["mode"]))
# Keep all the existing validation and select the new arm's own output folder.
pin()  # replaces the one call to provenance(), before the first snapshot
with chosen():  # replaces the one call to install(go["mode"])
    TR.p1(cfg, 1, output)
```

Set the new arm's own provenance and output in its reviewed entry point. The shim validates this parent, extends source hashes, and records the additional mode in the configuration. Its independent [resume check](restart.py) demonstrates this exact sequence. The benchmark programs call the continuing idle-device guard at entry to stop only the temporary process if another user claims the device. A controller for a real run should own that lifetime policy. The installation itself checks parent identity only. Do not inject a self-terminating research monitor into a production trainer.

**For the new learned-camera arm**, do not stack this shim on top of its similarly optimized contexts. Follow [the camera harness](../20261228_camera_world/end_check.py) for the actual compute paths and the [recovery experiment](../20261228_camera_world/continuity.py) for state. These are isolated trial programs. Do not replace the AP1 trainer by the timing harness. In particular it borrows a served head to measure costs, fixes the learning rate for timing, and only buys a blank-history visual test in a separate program. The qualification gate still decides service.

Rebuild package and provenance for changed shapes, memory layout, an AW1 motor, a new monitor or other camera. Do not relabel an existing trajectory. The selected attention implementation targets sm_86 on the measured hardware.
