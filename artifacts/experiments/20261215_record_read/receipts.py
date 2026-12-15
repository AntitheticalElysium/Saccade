"""Archive cluster sufficient statistics for the paired estimates instead of per-token scratch buffers."""

from pathlib import Path
import json
import numpy as np

root = Path(__file__).resolve().parent


def main():
    z = {}
    keys = ("overlap", "entering", "moving_map", "stationary_map", "hud", "all_map")
    for family in ("native", "spatial"):
        for seed in (73034, 94673):
            name = f"{seed}_{family}"
            a, b = [np.load(root / "run" / f"{tag}{name}.npz") for tag in ("", "separate_")]
            for k in ("ep", "starts", "masks"):
                np.testing.assert_array_equal(a[k], b[k])
            np.testing.assert_array_equal(a["errors"][0], b["errors"][0])
            loss = np.concatenate((a["errors"], b["errors"][1:]), 0).reshape(7, 96, 32, 81)
            mask = a["masks"].reshape(96, 32, 81, len(keys))
            if not z:
                z.update(
                    ep=a["ep"],
                    starts=a["starts"],
                    counts=mask.sum((1, 2)),
                    cohorts=keys,
                    columns=(
                        "original",
                        "shift_once",
                        "transport",
                        "zero",
                        "overlap_only",
                        "clear_only",
                        "last_observed",
                    ),
                )
            for k in ("ep", "starts"):
                np.testing.assert_array_equal(z[k], a[k])
            np.testing.assert_array_equal(z["counts"], mask.sum((1, 2)))
            z[name] = np.einsum("aetp,etpc->aec", loss, mask, dtype=np.float64)
    for prefix in ("", "separate_"):
        report = json.loads((root / (prefix + "results.json")).read_text())
        for k, items in report.items():
            err = sum(z[f"{s}_{k}"] for s in (73034, 94673)).sum(axis=1) / (2 * z["counts"].sum(0))
            for arm, row in items.items():
                for j, key in enumerate(keys):
                    np.testing.assert_allclose(err[z["columns"].index(arm), j], row[key]["mean"], atol=1e-10)
                    np.testing.assert_allclose(err[0, j], row[key]["reference"], atol=1e-10)
    np.savez_compressed(root / "episodes.npz", **z)


if __name__ == "__main__":
    main()
