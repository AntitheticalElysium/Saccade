"""Identify the limit imposed by candidate quality vs prediction objective from saved trials."""

import json
from prior import B, H, read

import numpy as np


def main():
    d = read(B)
    losses = d["loss"][:, :, [0, 4, 8], :].astype(float)
    pos = d["travel"][:, :, [0, 4, 8]]
    assert losses.shape == (24, 12, 3, 64)
    late = losses[..., 32:].mean(-1)
    selectors = dict(stay=np.zeros(pos.shape[:2], dtype=int))
    for t in (1, 4, 32):
        selectors[f"after_{t}"] = losses[..., :t].mean(-1).argmin(-1)
    selectors.update(picture_oracle=late.argmin(-1), path_oracle=pos.argmin(-1))
    rng = np.random.default_rng(312)
    bs = rng.integers(0, len(B), size=(6000, len(B)))
    ans = {}

    def ci(x):
        x = x.mean(1)
        return [x.mean(), *np.quantile(x[bs].mean(1), [0.025, 0.975])]

    for k, label in enumerate(["clean", "xy", "turn", "both", "drift"]):
        ok = (d["kind"][0] == k) if k < 4 else (d["kind"][0] > 0)
        chosen = ans[label] = {}
        for rule, idx in selectors.items():

            def select(x):
                return np.take_along_axis(x, idx[..., None], 2)[..., 0][:, ok]

            path, error = select(pos), select(late)
            minimum = pos.min(-1)[:, ok]
            chosen[rule] = dict(
                path=ci(path),
                loss=ci(error),
                stay=ci(idx[:, ok] == 0),
                path_saved=ci(pos[:, ok, 0] - path),
                loss_saved=ci(late[:, ok, 0] - error),
                excess_path=ci(path - minimum),
                excess_25cm=ci(path - minimum > 0.25),
            )
        print(label, "path, late loss, share more than 25 cm off best alignment")
        for n, z in chosen.items():
            print(n, round(z["path"][0], 4), round(z["loss"][0], 6), round(z["excess_25cm"][0], 4))
        assert np.isclose(chosen["path_oracle"]["excess_path"][0], 0.0)
        assert chosen["picture_oracle"]["loss"][0] <= chosen["after_32"]["loss"][0] + 1.0e-10
    (H / "verify.json").write_text(json.dumps(ans, indent=1, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
