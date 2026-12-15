import json

import numpy as np

from .common import CAM, OUT
from .report import estimate


def main():
    out = {}
    for a, b in [
        ("remap", "global"),
        ("remap", "identity"),
        ("global", "none"),
        ("remap", "none"),
        ("identity", "none"),
        ("innovation", "none"),
        ("innovation", "rigid"),
        ("innovation", "stationary"),
        ("innovation", "remap"),
        ("centered", "none"),
        ("centered", "innovation"),
        ("visual", "none"),
        ("visual", "centered"),
        ("visual", "innovation"),
    ]:
        data = {}
        for seed in (73034, 94673):
            for w in ("ridge", "mub_min"):
                f = [OUT / f"screen_{w}_{seed}_{k}.npz" for k in (a, b)]
                if not all(p.exists() for p in f):
                    continue
                with np.load(f[0]) as x, np.load(f[1]) as y:
                    for key in ("ep", "true", "alternative"):
                        np.testing.assert_array_equal(x[key], y[key])
                    for arm in ("factual", "alternate", "cue_only", "bank_only"):
                        target = x["true" if arm == "factual" else "alternative"]
                        for cat in ("move", "stay"):
                            mask = target.any(1) if cat == "move" else ~target.any(1)
                            v = [
                                ((CAM.DELTA[z[arm + "_tok"]] == target).all(1) & z[arm + "_conf"])[mask]
                                for z in (x, y)
                            ]
                            data.setdefault(arm + "_" + cat, []).append((v[0], v[1], x["ep"][mask]))
                    data.setdefault("factual_mse", []).append((x["factual_mse"], y["factual_mse"], x["ep"]))
        if data:
            out[a + "-vs-" + b] = {}
            for key, rows in data.items():
                x, y, ep = [np.concatenate(v) for v in zip(*rows)]
                out[a + "-vs-" + b][key] = estimate(
                    x.astype(float), y.astype(float), np.ones(len(ep)), ep, key == "factual_mse"
                )
    (OUT / "screen_paired.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
