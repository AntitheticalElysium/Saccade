"""What the proposed product of gates does by itself on actual archived sightings. No fitting."""

from chronology import np, layout, R, P, json


def run():
    rng = np.random.default_rng(9523)
    ps = [1.0, np.exp(-0.01 / 5000), 0.999, 0.99, 0.9, 0.5]
    cases = []
    d = np.load(P / "20261218_request_context/predictions.npz")
    for w in range(216, 312):
        z = layout.lane(*divmod(w, 24))
        sc, actual = layout.inventory(z)
        for tag, t, c in zip(*[d[f"{w}/p_{k}"] for k in ["tag", "t", "c"]]):
            if tag not in ("occluded", "change"):
                continue
            start = sc["a"][t, c]
            length = sc["amount"][t, c]
            tt, ss = divmod(sc["src"][start : start + length], 81)
            tile = z["packed"][tt, ss]
            truth = z["packed"][t, c]
            assert truth < 32
            chosen = tile == truth
            assert chosen.any()
            if tag == "occluded":
                assert tile[-1] >= 32
            if tag == "change":
                assert actual["witness"][t, c]
            age = t - tt
            # With no null, the last part of the lifetime cancels. Check also for a variable gate per step.
            logf = np.log(rng.uniform(0.96, 1.0, size=t + 1))
            score = rng.normal(size=len(tt))
            raw = score + logf.cumsum()[-1] - logf.cumsum()[tt]
            relative = score - logf.cumsum()[tt]
            normalize = lambda q: np.exp(q - q.max()) / np.exp(q - q.max()).sum()
            assert np.max(abs(normalize(relative) - normalize(raw))) < 1.0e-12
            mass = np.stack([normalize(np.log(p) * age) for p in ps])
            cases.append(
                (
                    w,
                    tag,
                    np.sum(mass * chosen[None], axis=1),
                    np.sum(mass * (tile >= 32)[None], axis=1),
                    float(np.mean(chosen)),
                )
            )
    out = {}
    for name in ["change", "occluded", "rare"]:
        sub = [c for c in cases if (c[1] == name if name != "rare" else c[1] == "change" and c[-1] < 0.05)]
        out[name] = dict(
            n=len(sub),
            clear_current_mass=np.mean([v[2] for v in sub], axis=0).tolist(),
            obstruction_mass=np.mean([v[3] for v in sub], axis=0).tolist(),
        )
    out["retention"] = ps
    print(out, flush=True)
    (R / "age.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    run()
