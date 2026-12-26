"""Independent aggregation of the frozen panels, using the stored scores rather than any GPU networks."""

from paired import np, estimate, ci_diff, dump, bootstrap, ci
from saved import read, BASE
import gc
from pathlib import Path


def ratio(x):
    a = x.astype(float)
    w = bootstrap(len(a))
    v = w @ a
    return ci(v[:, 0] / np.maximum(v[:, 1], 1e-9))


def auc(label, y, world):
    rows = []
    for w in np.unique(world):
        on = (world == w) & np.isfinite(label) & np.isfinite(y)
        a = y[on & (label == 1)]
        b = y[on & (label == 0)]
        if len(a) * len(b):
            rows.append([np.sum(a[:, None] > b) + 0.5 * np.sum(a[:, None] == b), len(a) * len(b)])
    if rows:
        return ratio(np.array(rows))


def panel(world, net):
    f = read(BASE / f"20261225_recall_panel/panel-{world}-{net}-judge-displaced-rare.pt")
    ids = f["world"]
    seen = f["cover"] >= 0.5
    out = dict(eligible=seen.sum(), total=len(ids), worlds=len(np.unique(ids)), cues={}, forecasts={})
    for name in (
        "sight",
        "belief",
        "inner",
        "felt",
        "rough",
        "place",
        "sight*",
        "sight*+rough",
        "sight+rough",
        "small sight",
        "address",
        "random",
        "newest",
        "sight*+rough x1",
        "sight*+rough x4",
        "true sight",
        "read sight",
        "mix: things",
        "mix: all",
    ):
        if name not in f:
            continue
        out["cues"][name] = ci_diff(f[name][seen, 6], ids[seen])
    for event in [0, 1]:
        actual = f["follows"][:, event]
        if not np.isfinite(actual).any():
            continue
        use = {}
        for typ in ("sight", "belief", "inner", "felt", "belief x4", "address"):
            for suffix in ("", "|elsewhere"):
                key = typ + suffix
                if key not in f:
                    continue
                use[key] = auc(actual, f[key][:, 8 + event], ids)
        if event == 0 and "belief says" in f:
            use["direct"] = auc(actual, f["belief says"], ids)
        out["forecasts"][str(event)] = use
    for name in ("sight", "sight*", "belief"):
        if name not in f:
            continue
        if name + "|index" in f:
            delta = f["t"] - f[name + "|index"]
            assert not np.any(delta < 64)
    print(
        world,
        net,
        len(ids),
        seen.sum(),
        {k: round(v[0], 2) for k, v in out["cues"].items() if k in ("sight", "belief", "sight*", "sight*+rough")},
        flush=True,
    )
    return out


def one(world):
    raw = read(BASE / f"20261225_one_recall/askers-{world}-judge.pt")
    got, choices = raw["got"], raw["best"]

    def match(k, out):
        return ratio(got[k][out])

    out = {}
    for k in (
        "what",
        "revised",
        "look",
        "good",
        "bad",
        "wait",
        "use",
        "found",
        "found, met before",
        "nearest",
        "nearest, met before",
        "right",
        "surprise",
        "wait, heard",
    ):
        if not got.get(k):
            continue
        v = out[k] = {"published_arms": {}, "scores": {}}
        key = "what" if k == "revised" else k.split(", met")[0]
        for s in ("both", "outside", "inside", "asked again", "with the belief"):
            if (key, s) not in choices:
                continue
            tup = choices[key, s]
            z = k if s != "with the belief" else k + ", with the belief"
            if tup in got.get(z, {}):
                v["published_arms"][s] = match(z, tup)
        for j, x in got[k].items():
            if isinstance(j, str) or k == "wait, heard":
                v["scores"][str(j)] = match(k, j)
    if world == "maze":
        k = choices["found", "both"]
        met = got["found, met before"][k]
        all_ = got["found"][k]
        for signal in ("outside", "inside", "both"):
            c = choices["found", signal]
            d = got["found"][c] - got["found, met before"][c]
            out.setdefault("unpaid", {})[signal] = ratio(d)
        out["support"] = dict(n=float(all_[:, 1].sum()), prior=float(met[:, 1].sum()))
        large = got["large"].astype(bool)
        out["by_size"] = {
            str(size): {s: ratio(got["found"][choices["found", s]][subset]) for s in ("outside", "inside", "both")}
            for size, subset in [(9, ~large), (15, large)]
        }
    print(world, "found", out["found"]["published_arms"], "unpaid", out.get("unpaid"))
    return out


def field(world):
    base = BASE / "20261225_grown_together"
    out = {}
    for task in ("world", "moment", "motor"):
        t = {}
        for f in (0, 1):
            t.update(read(base / f"fields-{world}-{task}-{f}.pt"))
        for name in {k[0] for k in t}:
            out[name] = {
                s: ratio(np.concatenate([t[name, s, f][1] for f in (0, 1)])) for s in ("picked", "fields", "views")
            }
    return out


def eye(world):
    z = read(BASE / f"20261225_grown_together/eye-{world}.pt")
    ids = np.array([s[0] for s in z["sites"]])
    a = z["scores"].astype(float)

    def center(v):
        return v - v.mean(1, keepdims=True)

    mem = z["signals"].astype(float)
    eye = z["said"].astype(float)
    signals = {
        "eye": eye,
        "memory": mem,
        "both": np.concatenate([eye, mem], -1),
        "interaction": np.concatenate([eye, mem, mem**2, eye[..., :1] * mem, eye[..., 1:] * mem], -1),
    }
    result = {}
    for nm, y in (("outcome", center(a[:, 0, :, 0])), ("visual", center(a[:, :, :, 1].mean(1)))):
        q = result[nm] = {
            "n": len(y),
            "worlds": len(np.unique(ids)),
            "corr": [np.corrcoef(center(mem)[:, :, i].ravel(), y.ravel())[0, 1] if center(mem)[:, :, i].std()>0 else None for i in range(8)],
        }
        for scale in ("original", "fit_only"):
            last = {}
            for k, x in signals.items():
                x = center(x)
                pred = np.empty_like(y)
                for n in [0, 1]:
                    train = ids % 2 == n
                    z = x / x[train if scale == "fit_only" else ...].std((0, 1)).clip(min=1.0e-9)
                    f = z[train].reshape(-1, x.shape[-1])
                    b = y[train].flatten()
                    v = np.linalg.solve(f.T @ f + 0.01 * len(f) * np.eye(x.shape[-1]), f.T @ b)
                    pred[~train] = z[~train] @ v
                take = y[np.arange(len(y)), pred.argmax(-1)]
                last[k] = take
                q[scale + "_" + k] = dict(
                    raw=ci_diff(take, ids),
                    relative_to_eye=ci_diff(take - last["eye"], ids),
                    r2=1 - np.sum((pred - y) ** 2) / np.sum(y**2),
                )
    return result


def first_games():
    x = read(BASE / "20261224_maze_motor/first/official-9.pt")
    rows = []
    for a in x:
        y = a["fields"]["rewards"]
        fact = a["facts"]
        goal = fact["goal"][:-1].astype(int)
        known = fact["noticed"][np.arange(len(y)), goal]
        shown = fact["shown"][np.arange(len(y)), goal]
        last = np.where(y > 0)[0]
        tail = slice(last[-1] + 1 if len(last) else 0, None)
        taken = a["fields"]["actions_taken"]
        teacher = fact["teach"][np.arange(len(y)), goal]
        assert np.array_equal(taken, a["logits"].argmax(1))
        left = np.isin(taken, [2, 4])
        right = np.isin(taken, [3, 5])
        backwards = (left[1:] & right[:-1]) | (right[1:] & left[:-1])

        def mean(x):
            return float(x[tail].mean()) if len(x[tail]) else None

        rows.append(
            dict(
                score=int(y.sum()),
                last=int(last[-1]) if len(last) else -1,
                known=mean(known),
                shown=mean(shown),
                agreement=mean(taken == teacher),
                alternating=mean(backwards),
                turns=mean(np.isin(taken, [2, 3])),
            )
        )
    return rows


if __name__ == "__main__":
    summary = {"games": first_games()}
    for w in ("craftax", "maze"):
        summary[w] = dict(eye=eye(w), fields=field(w), operation=one(w), panels={})
        for name in ("trained", "untrained", "untrained-1"):
            gc.collect()
            summary[w]["panels"][name] = panel(w, name)
            dump("frozen", summary)
