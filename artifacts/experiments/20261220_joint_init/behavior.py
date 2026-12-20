"""Secondary exposure and gaze checks from live policies. Simulator labels are consulted only for scoring."""

from report import load, totals, roll, ci, summary, ROOT, RUN, W, A, np, json


def sites():
    cell = np.arange(63)
    loc = np.array([(r, c) for r in range(1, 8) for c in range(1, 8)])
    hit = (abs(loc[:, 0, None] - cell // 9) <= 1) & (abs(loc[:, 1, None] - cell % 9) <= 1)
    data = []
    for g in range(24, 28):
        z = np.load(RUN / f"meta{g}.npz")
        occupied = z["packed"][:, :512] >= 32
        assert z["valid"][:, :512].all()
        data.append((occupied.astype("f") @ hit.T.astype("f") > 0, z["light"][:, :512]))
    return np.concatenate([a[0] for a in data]), np.concatenate([a[1] for a in data])


def main():
    hit, light = sites()
    out = {}
    pack = {}
    own = None
    for name in A:
        x = load(name)
        prob = x["prob"]
        mask = ~x["first"]
        target = hit.any(2) & mask
        expected = (prob * hit).sum(2)
        choice = x["choice"]
        obs = hit[np.arange(W)[:, None], np.arange(512), choice]
        current = dict(
            expected=totals(expected, target),
            observed=totals(obs, target),
            uniform=totals(hit.mean(2), target),
            expected_dark=totals(expected, target & (light < 0.5)),
            uniform_dark=totals(hit.mean(2), target & (light < 0.5)),
            pmax=totals(prob.max(2), mask),
            entropy=totals(-(prob * np.log(prob.clip(min=1e-30))).sum(2), mask),
            repeat=totals(choice[:, 1:] == choice[:, :-1], mask[:, 1:]),
            camera_coverage=totals((prob * hit).sum(2), mask),
        )
        out[name] = summary(current)
        if name == "copy":
            own = current
        else:
            out[name]["copy_beyond"] = {k: ci(roll(own[k]) - roll(v)) for k, v in current.items()}
        pack.update({name + "_" + k: r for k, r in current.items()})
        for who in ["belief", "eye"]:
            att = x[who + "_att"].sum(1)
            valid = x[who + "_valid"].sum(1)
            out[name][who + "_by_head"] = {}
            for j, tag in enumerate(["on", "drop", "rotate"]):
                entries = att[:, j].sum(0) / valid.sum()
                out[name][who + "_by_head"][tag] = {
                    k: v.tolist()
                    for k, v in zip(["nonempty", "matched", "old", "pastlife", "available_matched"], entries.T)
                }
        print(name, out[name]["expected"]["est"], out[name]["pmax"]["est"])
    np.savez_compressed(ROOT / "behavior.npz", **pack)
    (ROOT / "behavior.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
