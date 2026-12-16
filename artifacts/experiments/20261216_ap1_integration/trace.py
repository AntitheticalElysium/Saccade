"""Count actual looks, guard arithmetic and compare candidate heads on a common, pre-look panel."""

from .common import (
    C,
    Data,
    GR,
    W,
    ckpt,
    combine,
    dump,
    eye,
    features,
    json,
    make,
    np,
    probability,
    save,
    time,
    torch,
)
from saccade.predictive_eye import TRACE, GUARDS


def summary(p):
    occ = np.abs(C.CENTRES.numpy()[:, None, :] - np.indices((9, 9)).reshape(2, -1).T[None]).max(-1) <= 1
    q = p @ occ
    return dict(
        p=p,
        coverage=q,
        hud=float(p[35:].sum()),
        player=q[31],
        health=q[63],
        wood=q[68],
        iron_axe=q[75],
        entropy=-np.sum(p * np.log(p.clip(1e-25))),
        peak=float(p.max()),
        top=int(p.argmax()),
    )


def real():
    tape = np.memmap(W / "predictive_gaze.bin", mode="r", dtype=TRACE)
    assert len(tape) == 25600000
    logs = [json.loads(line) for line in (W / "predictive_gaze.jsonl").read_text().splitlines()]
    runs = []
    start = 0
    chunks = []
    published = 0
    last = None
    anchor = None
    for r in logs:
        if "passed" not in r:
            chunks.append(r)
            continue
        stop = r["release_frames"]
        assert sum(x["chunk_frames"] for x in chunks) == stop - start
        assert all(x["served_version"] == published for x in chunks)
        assert all(abs(x["learned_fraction"] - (0.8 if published else 0)) < 1e-6 for x in chunks)
        z = tape[start:stop]
        counts = np.bincount(z["window"], minlength=49)
        ck = ckpt(len(runs) + 1)
        c = ck["fixation_controller"]
        settings = c["settings"]["release"]
        assert (
            c["version"] == r["version"]
            and c["served_version"] == r["served_version"]
            and c["trace_rows"] == stop
        )
        fail = [
            k
            for k in GUARDS
            if r["readings"][k] is None
            or r["readings"][k]["lower"] < -(settings["visual_margin" if k == "visual" else "outcome_margin"])
        ]
        assert r["passed"] == (not fail)
        assert r["served_version"] == (r["version"] if not fail else published)
        if r["passed"]:
            assert all(torch.equal(c["candidate"][k], w) for k, w in c["published"].items())
        elif last is not None:
            assert all(torch.equal(last[k], w) for k, w in c["published"].items())
        last = {k: v.clone() for k, v in c["published"].items()}
        if anchor is None:
            anchor = [v.clone() for v in (*c["anchor"], c["mean"], c["std"], c["scale"])]
        assert all(torch.equal(v, w) for v, w in zip(anchor, (*c["anchor"], c["mean"], c["std"], c["scale"])))
        losses = np.array([x["loss"] for x in chunks if x["loss"] is not None])
        xx, yy = c["anchor"]
        pol = GR.LookHead(512)
        pol.load_state_dict(c["candidate"])
        pol.eval()
        f = pol((xx.float() - c["mean"]) / c["std"])
        y = (yy - yy.mean(1, keepdim=True)) / c["scale"]
        mse = ((f - f.mean(1, keepdim=True) - y) ** 2).mean((0, 1))
        coverage = summary(counts / counts.sum())
        runs.append(
            dict(
                i=len(runs) + 1,
                training_version=published,
                counts=counts,
                candidate=r["version"],
                published=r["served_version"],
                failed=fail,
                release=r["readings"],
                labelled=c["labelled"],
                updates=c["updates"],
                training_looks=coverage,
                loss_percentiles=np.quantile(losses, [0.1, 0.5, 0.9]),
                loss_mean=losses.mean(),
                anchor_mse=mse.numpy(),
                effective_windows=np.exp(-np.log(z["probability"].astype(float)).mean()),
                scale=c["scale"].numpy(),
                packets=len(losses),
            )
        )
        print(
            "ck",
            len(runs),
            published,
            r["version"],
            fail,
            np.round([coverage[k] for k in ["hud", "player", "wood", "iron_axe"]], 3),
        )
        published = r["served_version"]
        start = stop
        chunks = []
    assert len(runs) == 10 and not chunks
    dump("trace", runs)


def panel():
    Dv = Data()
    rng = np.random.default_rng(1612351)
    # Last frame of a common history. Use the same observations and noise at all checkpoints.
    ids = rng.choice(np.flatnonzero(Dv.lengths > 40), 256, False)
    times = np.array([rng.integers(32, Dv.lengths[i]) for i in ids])
    heads = []
    for i in range(1, 11):
        c = ckpt(i)["fixation_controller"]
        h = GR.LookHead(512)
        h.load_state_dict(c["candidate"])
        heads.append(h.eval())
    params = []
    for i in range(1, 11):
        m, cfg, c = make(i)
        E = eye(m, c)
        u = eye(m, c, "published")
        rows = []
        for j in range(0, len(ids), 8):
            data = Dv.gather(list(zip(ids[j : j + 8], times[j : j + 8] - 31)), 32, 10391)
            obs = m.perception(data["frames"], data["fixation"])
            before, after = m.record.scan(obs.p, data["first"], m.record.zero(8, "cpu"))
            y, _ = m.belief(
                m.belief.tokens(
                    m.belief.percept_embed(obs, after), data["reward"], data["terminated"], data["action"]
                ),
                m.belief.initial(8, "cpu"),
            )
            which = torch.arange(16, 32, 4)

            def take(a):
                return a[:, which].flatten(0, 1)[:, None]

            x = features(
                m,
                E,
                take(obs.p),
                take(obs.v),
                y[:, 2 * which - 1].flatten(0, 1)[:, None],
                take(before),
                take(data["prev_action"]),
                take(data["position"]),
                14211 + j,
            )
            norm = (x.half().float() - E.mean) / E.std
            scores = torch.stack([h(norm) for h in heads], 1)
            probs = (scores.sum(-1) / E.temperature).softmax(-1)
            assert torch.allclose(probs[:, i - 1], probability(E, x))
            release = probability(u, x) if c["served_version"] else torch.full_like(probs[:, 0], 1 / 49)
            rows.append(
                dict(
                    p=probs.numpy(),
                    served=release.numpy(),
                    s=scores[:, i - 1].numpy(),
                    xnorm=norm.square().mean((1, 2)).sqrt().numpy(),
                )
            )
        params.append(combine(rows))
        print("head check", i, time.monotonic(), flush=True)
        del m, E, u
    save(
        "head_panel",
        **{k: np.stack([r[k] for r in params]) for k in rows[0]},
        ep=np.repeat(ids, 4),
        t=(times[:, None] - 31 + which.numpy()[None]).ravel(),
    )


if __name__ == "__main__":
    torch.set_grad_enabled(False)
    real()
    panel()
