"""Save a compact, reviewable row-level copy of the main comparisons. Full sidecars stay in the workspace."""

from pathlib import Path
import numpy as np, json

root = Path(__file__).resolve().parent
data = {}
for file in ["refits", "motor", "positions"]:
    a = dict(np.load(root / f"{file}.npz"))
    tab = json.loads((root / f"{file}.json").read_text())
    keep = np.array(
        [
            file == "refits"
            or (file == "motor" and pair.startswith("integrated_"))
            or (file == "positions" and pair.startswith("integrated_") and "_shape_vs_" not in pair)
            for pair in a["pairs"]
        ]
    )
    data[file] = a["pairs"][keep]
    for field in ["visual", "changed", "death", "judge", "expert", "pay", "zombie"]:
        mask = a[field + "_mask"]
        key = file + "_" + field
        data[key] = a[field][mask][:, keep]
        data[key + "_episode"] = a["episode"][mask]
        for k, v in zip(data[file], data[key].T):
            assert abs(v.mean(dtype=float) - tab[k][field]["delta"][0]) < 1.0e-7
np.savez_compressed(root / "pairs.npz", **data)
print("Reviewed", sum(v.size for v in data.values()), "retained fields")
