"""Pair conditional costs on the same 144 recorded worlds after exchanging only gaze locations."""

import sys
import numpy as np
from forecast import R
from outcomes import groupset, gather, save
from forecast_metrics import receiver
from paired import estimate


def calc(dev, k, n):
    ids = np.linspace(0, 143, n, dtype=int)
    space = R / f"vision_{dev}_{k}_{n}"
    labels = ("reward", "continuation")
    out = dict(device=dev, age=k, n=n, exposure={}, checks={})
    scores = {}
    for role in ("new", "old"):
        matrix = []
        errors = []
        versions = set()
        count = np.zeros(49, int)
        shares = set()
        for i in ids:
            with np.load(space / f"score_{role}_{i}.npz") as f:
                matrix.append(f["score"])
                errors.append(f["both"])
            with np.load(space / f"{role}_{i}.npz") as f:
                versions.add(int(f["served"]))
                shares.add(float(f["share"]))
                count += np.bincount(f["fix"], minlength=49)
                assert int(f["uid"]) == i
        assert len(versions) == len(shares) == 1
        out["exposure"][role] = dict(
            version=versions.pop(),
            share=shares.pop(),
            n=int(count.sum()),
            frequency=count.reshape(7, 7) / count.sum(),
            body=count[35:].sum() / count.sum(),
        )
        v = scores[role] = np.stack(matrix)
        assert v.shape == (n, 3, 2520, 4)
        checks = out["checks"][role] = dict(
            sequence_mean=np.mean(errors, axis=0)[0], sequence_max=np.max(errors, axis=0)[1]
        )
        try:
            ix, cpu, _ = gather(role, k)
            assert np.array_equal(ix, np.arange(144))
            err = v[:, 0, :, :2] - cpu[ids, 0]
            checks.update(
                bias=err.mean((0, 1)),
                absolute=np.abs(err).mean((0, 1)),
                corr=[np.corrcoef(v[:, 0, :, j].flatten(), cpu[ids, 0, :, j].flatten())[0, 1] for j in (0, 1)],
            )
        except FileNotFoundError:
            checks["cpu"] = False
        print("checks", role, checks)
    worlds = receiver[ids]
    for j, m in enumerate(labels):
        nu, nn, no = scores["new"][..., j].transpose(1, 0, 2)
        ou, oo, on = scores["old"][..., j].transpose(1, 0, 2)
        # Scores above are log probabilities, so gains are positive.
        bymodel = (nn - on + no - oo) * 0.5
        bylook = (nn - no + on - oo) * 0.5
        np.testing.assert_allclose(bymodel + bylook, nn - oo, atol=1.0e-10)
        stats = dict(
            new=-nn,
            old=-oo,
            new_uniform=-nu,
            old_uniform=-ou,
            operational_gain=nn - oo,
            matched_uniform=nu - ou,
            matched_new=nn - on,
            matched_old=no - oo,
            predictor=bymodel,
            fixations=bylook,
            new_gain_over_uniform=nn - nu,
            old_gain_over_uniform=oo - ou,
            new_gain_over_foreign=nn - no,
            old_gain_over_foreign=oo - on,
        )
        table = out[m] = {}
        for label, mask in groupset.items():
            valid = mask[ids]
            u = worlds[valid]
            if len(np.unique(u)) < 4:
                continue
            v = estimate([y[valid] for y in stats.values()], u)
            table[label] = dict(n=int(len(u)), maps=int(len(np.unique(u))), **dict(zip(stats, v)))
            if label in ("all", "late", "late_hit", "late_awake"):
                print(
                    m,
                    label,
                    "gain, model, eye",
                    *[np.round(table[label][key], 6) for key in ("operational_gain", "predictor", "fixations")],
                )
    save(f"vision_{dev}_{k}_{n}", out)


if __name__ == "__main__":
    calc(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
