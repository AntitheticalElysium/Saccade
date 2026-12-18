"""Fill the missing train-split metadata from the same 5,000 actions. Use prior labels elsewhere."""

from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "20261218_request_audit"))
import hud  # noqa: E402

for g in [5, 6, 7, 8]:
    file = ROOT / "run" / f"logged{g}.npz"
    if file.exists():
        continue
    data = hud.label_batch(g)
    np.savez_compressed(file, **data)
    print(g, flush=True)
