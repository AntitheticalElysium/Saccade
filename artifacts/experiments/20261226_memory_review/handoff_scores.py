"""How much do fixed requests / forced answers move the motor toward the command for that target?"""

from paired import D, R, dump, np, estimate, json
from cue_results import fwd


def main():
    groups = {}
    for role in ("own", "alt"):
        files = sorted(R.glob(f"handoff_{role}_*.npz"), key=lambda p: p.name.partition(role)[-1])
        if not files:
            return
        records = [dict(np.load(p)) for p in files]
        names = records[0]["names"].tolist()
        assert all(v["names"].tolist() == names for v in records)
        z = {k: np.concatenate([v[k] for v in records]) for k in records[0] if k != "names"}
        groups[role] = z
    x, y = groups["own"], groups["alt"]
    if len(x["i"]) != 386 or len(y["i"]) != 386:
        return
    for k in ("i", "t"):
        np.testing.assert_array_equal(x[k], y[k])
    np.testing.assert_array_equal(x["other"], y["cmd"])
    np.testing.assert_array_equal(x["cmd"], y["other"])
    np.testing.assert_array_equal(x["support"], y["support"][:, ::-1])
    z = {k: np.concatenate([x[k], y[k]], axis=0) for k in x}
    out = dict(
        n=int(len(x["i"])),
        games=int(len(np.unique(x["i"]))),
        max_error=float(z["difference"].max()),
        matched=int(z["agreement"].sum()),
        both_present=int((x["support"] > 0).all(1).sum()),
    )
    s = z["score"]
    idx = np.arange(len(s))
    choices = s.argmax(-1)
    right = choices == z["cmd"][:, None]
    opposite = choices == z["other"][:, None]
    lp = fwd(s.reshape(-1, s.shape[-1])).reshape(s.shape)
    logp = lp[idx, :, z["cmd"]]
    odds = logp - lp[idx, :, z["other"]]
    rows = {}
    for j, n in enumerate(names):
        mass = z["mass"][:, j]
        q = z["question"][:, j]
        v = dict(
            accuracy=right[:, j],
            other=opposite[:, j],
            gain=right[:, j] * 1.0 - right[:, 0],
            changed=choices[:, j] != choices[:, 0],
            assigned=0.5 * (right[:, j] * 1.0 - opposite[:, j]),
            logp=logp[:, j],
            lp_gain=logp[:, j] - logp[:, 0],
            odds=odds[:, j],
            odds_gain=odds[:, j] - odds[:, 0],
            selection=mass[:, 0, 0],
            rival=mass[:, 0, 1],
            other_heads_true=mass[:, 0, 2],
            other_heads_alt=mass[:, 0, 3],
            last_true=mass[:, -1, 2],
            last_rival=mass[:, -1, 3],
            last_relative_change=q[:, -1],
            second_relative_change=q[:, 1],
        )
        if n.endswith("0"):
            assert names[j + 1] == n[:-1] + "1"
            v["gain_over_other"] = right[:, j] * 1.0 - right[:, j + 1]
            v["log_over_other"] = logp[:, j] - logp[:, j + 1]
            v["odds_over_other"] = odds[:, j] - odds[:, j + 1]
        n_pairs = len(x["i"])
        w = rows[n] = dict(zip(v, estimate(list(v.values()), z["i"])))
        both = right[:n_pairs, j] & right[n_pairs:, j]
        both0 = right[:n_pairs, 0] & right[n_pairs:, 0]
        w["both"], w["both_delta"] = estimate([both, both * 1.0 - both0], x["i"])
        w["n_both"] = int(both.sum())
        print(
            n,
            "both",
            w["n_both"],
            *[
                u + " %.4f [%.4f,%.4f]" % tuple(w[u])
                for u in ("accuracy", "selection", "odds_gain", "odds_over_other", "last_relative_change")
                if u in w
            ],
        )
    out["rows"] = rows
    dump("handoff", out)
    print({k: v for k, v in out.items() if k != "rows"})


if __name__ == "__main__":
    main()
