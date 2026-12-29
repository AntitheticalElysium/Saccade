"""Paired summaries with resampling by independent game. CPU reference, never edits prior scores."""

from records import D, B, save, np, load, sys, metadata, actions
from paired import estimate


def belief():
    raw = load("craftax", 2, "how-mamba")
    ids = np.unique(raw["rows"][:, 0].astype(int))
    grouped = [dict(np.load(D / "run" / f"bel_{i}.npz")) for i in ids]
    v, idx, stats = (np.stack([d[k] for d in grouped]) for k in ("data", "idx", "stats"))
    labels = grouped[0]["names"]
    assert len(grouped) == 72
    m = {k: v[ids] for k, v in np.load(B / "craftax_metadata.npz").items() if v.ndim >= 2}
    z = {k: v[ids] for k, v in np.load(B / "waking.npz").items()}
    rawr = raw["rows"].reshape(len(ids), 2520, -1)
    assert np.array_equal(idx + 1, rawr[:, :, 1])
    assert np.array_equal(m["clock"], idx)
    worlds = np.broadcast_to(ids[:, None], idx.shape)
    late = idx + 1 >= 1265
    ann = z["had"] & z["available"] & z["woke"]
    prior = z["prior"]
    viz = idx >= 64
    panels = dict(
        late=late,
        lateawake=late & ~m["sleep"],
        awake=viz & ~m["sleep"],
        sleep=viz & m["sleep"],
        initial=z["first"] & viz,
        repeat=ann,
        earlier500=ann & (idx - prior >= 500),
        spare=viz & m["sleep"] & ~z["woke"],
        first_sleep=viz & m["sleep"] & ~z["had"],
    )
    out = {}
    for g, b in panels.items():
        s = v[b]
        ww = worlds[b]
        drop = s[:, :1, 0] - s[:, :, 0]
        score = estimate(drop.T, ww)
        ending = estimate((s[:, :1, 1] - s[:, :, 1]).T, ww)
        act = stats[b]
        details = dict(
            effective=np.exp(act[:, :, 0].mean(0)),
            peak=act[:, :, 1].mean(0),
            heated=act[:, :, 2].mean(0),
            below90=(act[:, :, 2] < 0.90).mean(0),
            nonempty=(act[:, :, 3] > 0).mean(0),
            matched_event=(act[:, :, 3] == prior[b, None]).mean(0),
            above10=(act[:, :, 1] > 0.10).mean(0),
            top64=act[:, :, 5].mean(0),
        )
        nx = np.array(
            [
                [len(np.unique(win[(win > 0) & (hi > cut)])) for cut in (0.0, 0.10, 0.25)]
                for win, hi in zip(act[:, :, 3], act[:, :, 1])
            ]
        )
        d = out[g] = dict(
            n=len(ww),
            worlds=len(np.unique(ww)),
            base=float(-s[:, 0, 0].mean()),
            delta=dict(zip(labels, score)),
            termination=dict(zip(labels, ending)),
            heads=details,
            winners=estimate(nx.T, ww),
        )
        raw_delta = rawr[b, 3] - rawr[b, 3 + list(raw["names"]).index("best only")]
        cmp = drop[:, list(labels).index("heat50")]
        d["native"] = dict(
            agreement=np.corrcoef(rawr[b, 3], s[:, 0, 0])[0, 1],
            heat_gpu=estimate([raw_delta], ww)[0],
            minus_cpu=estimate([raw_delta - cmp], ww)[0],
        )
        print(g, len(ww), np.round(np.array(score)[:, 0] * 1000, 3), np.round(details["effective"], 1))
    save("belief", out)


def motor():
    tape = load("maze", 2, "how-motor")
    ids = np.unique(tape["rows"][:, 0].astype(int))
    grouped = [dict(np.load(D / "run" / f"focus_{i}.npz")) for i in ids]
    tape, scores, stats, votes, unique = (
        np.concatenate([d[k] for d in grouped]) for k in ("tape", "scores", "stats", "votes", "unique")
    )
    arms = grouped[0]["arms"]
    fields = grouped[0]["names"]
    panels = metadata("maze", tape)
    ids = tape[:, 0]
    best = tape[:, 3].astype(int).clip(0, 5)
    logp = scores - np.logaddexp.reduce(scores, -1, keepdims=True)
    chosen = logp.argmax(2)
    wanted = logp[np.arange(len(best)), :, best]
    x = np.concatenate([tape[:, :4], wanted, chosen], 1)
    out = actions(x, arms, panels)
    for name, u in (panels | dict(all=np.ones(len(ids), bool))).items():
        if u.sum() == 0:
            continue
        d = out.setdefault(name, {})
        d["native"] = dict(agreement=estimate([chosen[u, 0] == tape[u, 15], wanted[u, 0] - tape[u, 4]], ids[u]), n=int(u.sum()))
        d["votes"] = estimate(votes[u].T, ids[u])
        d["unique"] = estimate([unique[u]], ids[u])[0]
        d["stats"] = {
            n: (np.exp(stats[u, :, j].mean(0)) if n.endswith("_log") else stats[u, :, j].mean(0)) for j, n in enumerate(fields)
        }
        if name in ("old", "all", "recent", "paid"):
            print(name, d["native"], np.round(np.array(d["votes"])[:, 0], 1))
            if "conds" in d:
                for k, v in d["conds"].items():
                    print(k, np.round(v["loss_pts"], 4), np.round(v["extra_nats"], 4), round(v["changed"][0], 4))
    save("policy", out)


if __name__ == "__main__":
    for which in sys.argv[1:]:
        dict(motor=motor, belief=belief)[which]()
