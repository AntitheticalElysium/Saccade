"""Review saved small-motor predictions, chronology, role tests and trajectory-level scores."""

from paired import D, np, json, estimate, dump, ci_diff
from experience import CA, F


def pct(mask, ids):
    return np.array(ci_diff(mask.astype(float), ids)) * 100


def skills():
    arms = ["present-0", "experience-0", "mine-0", "parts-0", "every-0"]
    preds = {n: np.load(F / f"{n}-judge.npz")["rows"].T for n in arms}
    a = preds["parts-0"]
    n, t, goal, seen, best, thing, wall, other, seen_other = a[:9].astype(int)
    for k, v in preds.items():
        np.testing.assert_array_equal(v[:9], a[:9])
    ok = best < 6
    recall = ok & (seen == 1) & (best != thing) & (thing < 6)
    route = ok & (seen == 1) & (best != wall) & (wall < 6)
    switch = recall & (seen_other == 1) & (other < 6) & (other != best)
    out = {}
    tests = dict(
        all=ok,
        thing=recall,
        layout=route,
        only_layout=route & ~recall,
        both=route & recall,
        switch=switch,
        explore=ok & (seen == 0),
    )
    for name, m in tests.items():
        tag = out[name] = {"n": int(m.sum())}
        key = other if name == "switch" else best
        scores = {k: (v[10] if name == "switch" else v[9]) == key for k, v in preds.items()}
        for k, v in preds.items():
            tag[k] = dict(accuracy=pct(scores[k][m], n[m]))
            if name != "switch":
                tag[k]["NLL"] = ci_diff(-v[-1, m], n[m])
                tag[k]["lost64"] = pct(scores[k][m].astype(int) - (v[11, m] == key[m]), n[m])
                tag[k]["cut"] = pct(v[11, m] == key[m], n[m])
            else:
                tag[k]["both_correct"] = pct((v[9, m] == best[m]) & (v[10, m] == other[m]), n[m])
                tag[k]["stays"] = pct(v[9, m] == v[10, m], n[m])
        for new, old in (("parts-0", "mine-0"), ("every-0", "parts-0"), ("parts-0", "experience-0")):
            tag[new + " minus " + old] = pct((scores[new].astype(int) - scores[old])[m], n[m])
        print(
            name, tag["n"], np.round(tag["parts-0"]["accuracy"], 2), np.round(tag["parts-0"].get("lost64", [0]), 2)
        )
    for name in ("parts-0", "every-0", "experience-0"):
        f = np.load(F / f"{name}-judge.npz")
        x, y = f["asked"].astype(float).mean(0), f["swapped"].astype(float).mean(0)
        # Weight received by cue patches among all, and conditional on a response.
        answer = x[..., 0].flatten()
        yes = x[..., 1].flatten()
        best = int(yes.argmax())
        share = yes / np.maximum(answer, 1e-12)
        out["answers_" + name] = dict(
            n=len(f["asked"]),
            conditional=(share > 0.5).sum(),
            absolute=(yes > 0.5).sum(),
            active=(answer > 0.5).sum(),
            strongest=np.unravel_index(best, x.shape[:-1]),
            original=yes[best],
            after_switch=y[..., 1].flatten()[best],
            asked_instead=y[..., 2].flatten()[best],
            offered=f["even"][:, 1].mean(),
        )
    return out


def pilots():
    p = CA / "20261224_maze_motor"
    pilot = json.load(open(p / "first/ckpt.pt-play.json"))
    out = {}
    for k, group in pilot.items():
        if k not in ("9", "15"):
            continue
        z = np.array([v["score"] for v in group])
        h = np.stack([v["quarters"] for v in group])
        l = np.array([v["like_teacher"] for v in group])
        assert len(group) == 24
        np.testing.assert_array_equal(h.sum(1), z)
        teacher = np.array(
            [
                row[0]
                for f in sorted((CA / "20261224_maze_teacher").glob("score" + k + "-*.json"))
                for row in json.load(open(f))
            ]
        )
        helper = {}
        for f in sorted((CA / "20261224_maze_score").glob(k + "-*.json")):
            for name, a in json.load(open(f)).items():
                helper.setdefault(name, []).extend(r[0] for r in a)
        ix = np.arange(len(z))
        out[k] = dict(
            score=ci_diff(z, ix),
            teacher=ci_diff(teacher, ix),
            mean_accuracy=ci_diff(l, ix),
            matched_teacher=ci_diff(z - teacher, ix),
            n_low=(z <= 5).sum(),
            median=np.median(z),
            quarters=h.mean(0),
            plateau=(h[:, 2:].sum(1) == 0).sum(),
            wide=np.ptp(z),
            raw=z,
            conditional_agreement=float(np.corrcoef(z, l)[0, 1]),
        )
        # For 9x9 the baseline contains twice as many worlds. Check numbering before pairing.
        for l0 in ("all", "64", "0"):
            if l0 in helper and len(helper[l0]) == len(z):
                out[k]["vs_" + l0] = ci_diff(z - np.array(helper[l0]), ix)
        print(k, out[k]["score"], out[k]["quarters"], out[k]["plateau"])
    for k in ("first", "own_view"):
        logs = list(map(json.loads, open(p / k / "log.jsonl")))
        out[k] = {str(v["update"]): v["monitor"] for v in logs if "monitor" in v}
    return out


def path_demand():
    z = np.concatenate([np.load(CA / f"20261225_way_of_asking/way-{g}.npy") for g in range(132, 142)])
    selected = z[:, 1] == 0
    w = z[selected]
    m = w[:, 0].astype(int)
    out = dict(
        total=len(z),
        need=selected.sum(),
        rate=pct(selected, z[:, 0].astype(int)),
        body3=pct(w[:, 6], m),
        corridor3=pct(w[:, 10], m),
        four=pct(w[:, 3] <= 4, m),
        corridor_vs_four=pct(w[:, 10] - (w[:, 3] <= 4), m),
    )
    print("controller", out)
    return out


if __name__ == "__main__":
    dump("early", dict(motors=skills(), pilot=pilots(), demand=path_demand()))
