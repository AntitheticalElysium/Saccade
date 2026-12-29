"""Reduce the paired forcing test by maze. Predeclared in LOCAL.md."""

import numpy as np, json
from pathlib import Path

G = Path(__file__).resolve().parent


def run():
    subjects = [json.loads((G / f"run/force-{j}.json").read_text()) for j in range(16)]
    assert len({(v["program"], v["spatial"]) for v in subjects}) == 1
    assert all(d["walk"] == [20, i] and len(d["cases"]) == 6 for i, d in enumerate(subjects))
    a = [
        [[[j for j in b["scores"] if j["border"] == border] for b in s["cases"]] for s in subjects]
        for border in (0.0, 0.2)
    ]
    extract = lambda k: np.array(
        [[[[q[k] for q in scores] for scores in visits] for visits in group] for group in a]
    )
    levels = np.asarray([0.0, 0.5, 0.875])
    weights = np.asarray([0.1, 0.55, 0.8875])
    point = extract("step")
    assert (point == np.array([0.0, 0.06, -0.06, 0.25, -0.25, 1.0, -1.0])).all()
    loss = extract("loss")
    slope, trust = extract("derivative").transpose(5, 0, 1, 2, 3, 4)
    rng = np.random.default_rng(71823)
    bag = rng.integers(0, 16, size=(4000, 16))

    def avg(z):
        v = z.reshape(len(z), -1).mean(1)
        return [v.mean(), *np.quantile(v[bag].mean(1), [0.025, 0.975])]

    result = {}
    for i, kind in enumerate(("hard", "smooth")):
        answers = result[kind] = {}
        for level in (0, 1, 2, 3):

            def get(x):
                return (x[i] * weights).mean(-1) if level == 3 else x[i, ..., level]

            e, grad, confidence = map(get, (loss, slope, trust))
            sub = answers["flow" if level == 3 else str(levels[level])] = {
                "exact": avg(e[:, :, 0]),
                "trust_clean": avg(confidence[:, :, 0]),
            }
            for r, s in enumerate((0.06, 0.25, 1.0)):
                up = 2 * r + 1
                a, b = grad[:, :, up], grad[:, :, up + 1]
                peak = (e[:, :, up] + e[:, :, up + 1]) / 2
                doubt = (confidence[:, :, up] + confidence[:, :, up + 1]) / 2
                sub[str(s)] = dict(
                    outward=avg((a - b) * 0.5),
                    joint_correct=avg(a > b),
                    single_correct=avg(np.stack([a > 0, b < 0], -1)),
                    penalty=avg(peak - e[:, :, 0]),
                    prefer_original=avg(peak > e[:, :, 0]),
                    trust=avg(doubt),
                    reliability_delta=avg(doubt - confidence[:, :, 0]),
                    prefer_less=avg(doubt > 0),
                )
            if level in (0, 3):
                for k, v in list(sub.items())[2:]:
                    print(
                        kind,
                        level,
                        k,
                        "force %.6f (%.6f %.6f)" % tuple(v["outward"]),
                        "hit",
                        round(v["joint_correct"][0], 3),
                        "loss",
                        round(v["penalty"][0], 6),
                        "Dtrust",
                        round(v["reliability_delta"][0], 6),
                    )
    (G / "direction.json").write_text(
        json.dumps(
            dict(
                people=[s["walk"] for s in subjects],
                source=subjects[0]["program"],
                spatial=subjects[0]["spatial"],
                results=result,
            ),
            indent=1,
        )
        + "\n"
    )


if __name__ == "__main__":
    run()
