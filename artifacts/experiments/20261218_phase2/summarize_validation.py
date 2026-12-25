"""Sensitivity results on validation only. Bootstrap once per world, fixed split and RNG."""

import json
import sys
import numpy as np
from analyze import ROOT, RUN


def read(raw):
    if raw:
        pieces = [dict(np.load(RUN / f"sens_{w}.npz")) for w in range(96, 120)]
        z = {name: np.concatenate([d[name] for d in pieces]) for name in pieces[0]}
        np.savez_compressed(ROOT / "sensitivity.npz", **z)
    else:
        z = dict(np.load(ROOT / "sensitivity.npz"))
    return z["loss"], z["score"]


def meanby(w, y, n):
    ix = w.astype(int) - 96
    count = np.bincount(ix, weights=n, minlength=24)
    val = np.bincount(ix, weights=y, minlength=24)
    draw = np.random.default_rng(181212).multinomial(24, np.full(24, 1 / 24), size=10000)
    ratio = (draw @ val) / (draw @ count)
    return dict(mean=float(val.sum() / count.sum()), ci=np.quantile(ratio, [0.025, 0.975]).tolist())


def calculate(L, S):
    assert np.isfinite(L).all() and np.isfinite(S).all()
    assert L[:, 3].sum() == 2 * 24 * 96
    assert len(np.unique(S[:, 0])) == 24
    out = {"loss": {}, "decisions": {}}
    for group, keep in [
        ("current", L[:, 2] == 0),
        ("cold", L[:, 2] == 1),
        ("recall", L[:, 2] == 2),
        ("combined", L[:, 2] >= 0),
    ]:
        part = L[keep]
        sub = {}
        for col, tag in enumerate(["derivative", "0", "1", "2", "4", "16"], start=4):
            sub[tag] = meanby(part[:, 0], part[:, col], part[:, 3])
            sub[tag]["fit_means"] = [
                float(part[part[:, 1] == j, col].sum() / part[part[:, 1] == j, 3].sum()) for j in [0, 1]
            ]
            if col > 4:
                sub[tag]["diff"] = meanby(part[:, 0], part[:, col] - part[:, 6], part[:, 3])
        out["loss"][group] = sub
    for kind in [0, 1]:
        tab = S[S[:, 2] == kind]
        out["decisions"]["recall" if kind else "change"] = result = {}
        for gain, centre in [(1, 0), (4, 0), (16, 0), (4, 1), (16, 1)]:
            m = tab[(tab[:, 3] == gain) & (tab[:, 4] == centre)]
            if gain == 1:
                base = m
            assert np.array_equal(m[:, [0, 1, 5, 6, 7, 8]], base[:, [0, 1, 5, 6, 7, 8]])
            correct = m[:, 8] == m[:, 9]
            correct0 = base[:, 8] == base[:, 9]
            hit = correct
            hit0 = correct0
            world = m[:, 0]
            if kind:
                assert np.array_equal(m[::2, [0, 1]], m[1::2, [0, 1]])
                assert (m[::2, 5] % 2 == 0).all()
                hit = correct[::2] & correct[1::2]
                hit0 = correct0[::2] & correct0[1::2]
                world = world[::2]
            name = str(gain) + ("_center" if centre else "")
            result[name] = dict(
                accuracy=meanby(world, hit, None),
                change_from_native=meanby(world, hit.astype(float) - hit0, None),
                event_mass=float(m[:, 11].mean()),
                null=float(m[:, 12].mean()),
                top=float(m[:, 13].mean()),
                exact_cue_first=float(m[:, 10].mean()) if kind else None,
                n=int(len(world) // 2),
                fits=[float(hit[m[:: 2 if kind else 1, 1] == s].mean()) for s in [0, 1]],
            )
    return out


if __name__ == "__main__":
    r = calculate(*read("--raw" in sys.argv))
    (ROOT / "sensitivity.json").write_text(json.dumps(r, indent=1, allow_nan=False) + "\n")
    for k, v in r["loss"].items():
        print(k, {name: round(t["mean"], 6) for name, t in v.items()})
    for k, v in r["decisions"].items():
        print(k, {name: [round(t["accuracy"]["mean"], 4), round(t["event_mass"], 4)] for name, t in v.items()})
