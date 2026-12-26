"""Average the two directions of each command/cue switch, selecting questions only on other mazes."""

from paired import D, estimate, dump, np, load
from cue_design import PICK

R = D / "run"


def extract(k, detail=False):
    data = []
    for j, i in enumerate(PICK):
        files = sorted(R.glob(f"probe{k}_{i}_*.npz"))
        if len(files) != 2:
            continue
        for f in files:
            with np.load(f) as v:
                if detail and "look_value" not in v:
                    continue
                if not detail:
                    keys = [n for n in v.files if not n.endswith(("_key", "_both", "_value"))]
                else:
                    keys = v.files
                data.append({s: v[s][8:] for s in keys})
    if not data:
        return None
    return {s: np.concatenate([v[s] for v in data]) for s in data[0]}


def fwd(x):
    v = x - x.max(-1, keepdims=True)
    return v - np.log(np.exp(v).sum(-1, keepdims=True))


def read(k):
    z = extract(k)
    if z is None:
        return
    i = z["i"]
    ids = np.unique(i)
    if len(ids) < len(PICK):
        print(k, "still filling", len(ids))
        return
    t = z["t"]
    full, other = z["goalcmd"], z["altcmd"]
    q = full < 6
    test = z["choice"]
    eligible = z["eligible"]
    yes = z["strict"]
    a, b = z["attention"], z["swap_attention"]
    labels = z["eligible_count"][:, 1:3]
    present = (labels > 0).all(1)
    out = dict(coverage={}, heads={}, choices={}, field={})
    out["n"] = len(i)
    out["n_worlds"] = len(ids)
    gpu = load("maze", k, "motor")
    if gpu is not None:
        rows = gpu["rows"]
        actual = rows[:, 4 + len(gpu["names"]) :]
        row = {(int(x[0]), int(x[1])): j for j, x in enumerate(rows)}
        matched = [row[m] for m in zip(i, t)]
        same = np.array(
            [actual[matched, j] == z[tag].argmax(-1) for j, tag in [(0, "own"), (2, "empty"), (3, "recent")]]
        )
        acc = actual[matched][:, [0, 2, 3]] == full[:, None]
        out["agreement"] = dict(cpu_gpu=estimate(same, i), gpu_accuracy=estimate(acc[q].T, i[q]))

    def report(x, m):
        return {n: c for n, c in zip(x, estimate([v[m] for v in x.values()], i[m]))}

    for name, m in {
        "all": q,
        "known_hidden": yes,
        "two": eligible,
        "strict": test,
        "unpaid": test & (z["paid"] == 0),
        "paid": test & (z["paid"] > 0),
        "offered": test & present,
    }.items():
        if m.sum() < 5:
            continue
        actions = z["own"].argmax(-1)
        alt = z["swapped"].argmax(-1)
        vals = dict(
            both_offered=present,
            own_offered=labels[:, 0] > 0,
            coverage=z["offered"][:, 1],
            alt_coverage=z["offered"][:, 2],
        )
        out["coverage"][name] = dict(n=m.sum(), worlds=len(np.unique(i[m])), **report(vals, m))
        if name not in ("all", "known_hidden"):
            assert (full[m] != other[m]).all()
        d = lambda v: v[np.arange(len(i)), full.clip(max=5)] - v[np.arange(len(i)), other.clip(max=5)]
        vals = dict(
            correct=actions == full,
            other_correct=alt == other,
            change=actions != alt,
            both=(actions == full) & (alt == other),
            recent=z["recent"].argmax(-1) == full,
            empty=z["empty"].argmax(-1) == full,
            own_loss=-fwd(z["own"])[np.arange(len(i)), full.clip(max=5)],
            gain_vs_recent=(actions == full) * 1.0 - (z["recent"].argmax(-1) == full),
            gain_vs_empty=(actions == full) * 1.0 - (z["empty"].argmax(-1) == full),
            net_gain=0.5 * ((actions == full) * 1.0 - (alt == full) + (alt == other) - (actions == other)),
            log_gain=0.5 * (d(z["own"]) - d(z["swapped"])),
            before_log_gain=0.5 * (d(z["before"]) - d(z["before_swap"])),
            answer_changes=np.mean(np.abs(fwd(z["own"]) - fwd(z["swapped"])), axis=1),
        )
        out["choices"][name] = report(vals, m)
    for src, c1, c2 in (("pixels", 1, 2), ("geometry", 3, 4), ("old_pixels", 6, 7)):
        af, bf = a[..., c1].reshape(len(i), -1), b[..., c1].reshape(len(i), -1)
        ac, bc = a[..., c2].reshape(len(i), -1), b[..., c2].reshape(len(i), -1)
        diff = 0.5 * ((af - bf) + (bc - ac))
        best = np.zeros(len(i), int)
        selected = []
        fold = np.searchsorted(ids, i) % 2
        for f in range(2):
            fit = test & (fold != f)
            query = int(diff[fit].mean(0).argmax())
            best[fold == f] = query
            r, h = divmod(query, 64)
            which, h = divmod(h, 32)
            j, head = divmod(h, 4)
            selected.append([r, int(which), j, head])
        fixed = lambda v: v[np.arange(len(i)), best]
        vals = dict(
            advantage=fixed(diff),
            factual_target=fixed(af),
            swapped_to_same=fixed(bf),
            alternate_target=fixed(bc),
            other_factual=fixed(ac),
            offered=z["offered"][:, [c1, c2]].mean(-1),
            any_answer=fixed(a[..., 0].reshape(len(i), -1)),
            above_half=fixed(af) > 0.5,
            strongest_any=af.max(1),
            strongest_advantage=diff.max(1),
            mean_advantage=diff.mean(1),
        )
        fmass = fixed(a[..., 0].reshape(len(i), -1)).clip(min=1e-8)
        coords = np.column_stack([fixed(a[..., j].reshape(len(i), -1)) / fmass for j in (10, 11)])
        err = np.linalg.norm(coords - z["xy"], axis=1)
        vals.update(within1=(err < 1) & (fmass > 0.1), within2=(err < 2) & (fmass > 0.1))
        out["heads"][src] = dict(
            selected=selected,
            strict=report(vals, test),
            available=report(vals, test & present),
            median_location=float(np.median(err[test])),
            per_layer=estimate(diff[test].reshape(-1, 4, 64).mean(-1).T, i[test]),
        )
    h = extract(k, True)
    m = h["goalcmd"] < 6
    idx = np.arange(len(m))
    y = h["goalcmd"].clip(max=5)
    base = h["own"]
    for arm in ["look", "told", "command", "consequence", "broken"]:
        for how in ("key", "value", "both"):
            tag = arm + "_" + how
            if tag not in h:
                continue
            other = h[tag]
            v = (base.argmax(-1) == y) * 1.0 - (other.argmax(-1) == y)
            nll = fwd(base)[idx, y] - fwd(other)[idx, y]
            flips = base.argmax(-1) != other.argmax(-1)
            out["field"][tag] = dict(n=m.sum(), scores=estimate([v[m], nll[m], flips[m]], h["i"][m]))
    dump(f"cue_{k}", out)
    print(k, out["coverage"]["strict"], out["choices"]["strict"])
    print(out["heads"]["pixels"])


if __name__ == "__main__":
    for epoch in (1, 2):
        read(epoch)
