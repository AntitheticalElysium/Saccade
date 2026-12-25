"""Undo the bootstrap teacher's site sorting and its per-row random permutation of the 49 windows."""

from .base import C, parts, write, save, np, torch
from saccade.predictive_eye import TRACE


def rms(z):
    return z.square().mean((0, 1)).sqrt()


def center(z):
    return z - z.mean(1, keepdim=True)


def main():
    snap = C.ckpt(6)
    ctrl = snap["fixation_controller"]
    x0, y0 = [z.float() for z in ctrl["anchor"]]
    assert len(x0) == 608
    eps = C.D.load_split(snap["cfg"])["train"]
    streams = C.D.Streams(eps, 16, 8, 1)
    with np.load(C.S.LABELS / "s0_train_labels.npz") as a:
        ids = {(int(k), int(n)): i for i, (k, n) in enumerate(zip(a["ep_shard"], a["ep_slot"]))}
    idmap = np.array([ids[(e.shard, e.slot)] for e in eps])
    z = parts("labels6_", 38)
    assert (z["ix"] == np.arange(608)).all()
    records = np.memmap(C.W / "predictive_gaze.bin", dtype=TRACE, mode="r")
    sites = np.load(C.OUT / "sites.npz")["table"][:608]
    indices = []
    orders = []
    for u in range(int(sites[-1, 0]) + 1):
        tape = records[u * 1024 : (u + 1) * 1024].reshape(16, 64)
        rows = np.empty((16, 64), int)
        for i in range(16):
            j = 0
            while j < 64:
                (e, _uid), t = streams.cur[i], streams.t[i]
                n = min(64 - j, eps[e].T + 1 - t)
                C.D.fixation_prior(streams.rng, (n,))
                rows[i, j : j + n] = idmap[e]
                j += n
                streams.t[i] += n
                if t + n > eps[e].T:
                    streams.cur[i], streams.t[i] = streams._pull(), 0
        selected = sites[sites[:, 0] == u]
        if not len(selected):
            continue
        keys = []
        for _, r, t, _, _, _, _, fix in selected:
            ((lane, col),) = np.argwhere((tape["time"] == int(t)) & (rows == int(r)))
            assert tape["window"][lane, col] == int(fix)
            keys.append(16 * col + lane)
        assert len(set(keys)) == 16
        order = np.argsort(np.argsort(keys))
        indices.extend((len(indices) + order).tolist())
        gen = np.random.default_rng(1_000_003 + 17 * u + 2 + 436)
        loc = np.stack([gen.permutation(49) for _ in range(16)])
        orders.extend(np.argsort(loc, axis=1)[order])
    q = np.asarray(indices)
    col = np.take_along_axis(np.asarray(orders), z["loc"], 1)
    old_x, old_y = x0[q[:, None], col], y0[q[:, None], col]
    new_x, new_y = torch.from_numpy(z["x"]).float(), torch.from_numpy(z["y"])
    assert len(set(indices)) == 608
    torch.testing.assert_close(rms(center(y0)), ctrl["scale"], atol=1e-6, rtol=1e-5)

    def pair(x, y):
        a, b = center(x), center(y)
        cosine = (a * b).sum(1) / (a.norm(dim=1) * b.norm(dim=1)).clamp_min(1e-10)
        share = b.square().mean(1)
        return dict(
            rms_early=rms(a),
            rms_current=rms(b),
            ratio=rms(b) / rms(a),
            cosine=cosine.mean(0),
            median_cosine=cosine.median(0).values,
            top_agreement=(a.argmax(1) == b.argmax(1)).float().mean(0),
            old_energy=rms(a) ** 2,
            current_energy=rms(b) ** 2,
            top1pct_energy=share.topk(6, dim=0).values.sum(0) / share.sum(0),
        )

    def cosine(x, y):
        return torch.nn.functional.cosine_similarity(center(x), center(y), dim=-1).mean()

    stats = pair(old_y, new_y)
    stats["early_scale_full"] = ctrl["scale"]
    stats["features_cosine"] = cosine(old_x, new_x)
    stats["shuffled_location"] = cosine(old_x, new_x.roll(1, 1))
    stats["unrelated_same_window"] = cosine(
        x0[q[:, None], col],
        x0[np.roll(q, 1)[:, None], np.take_along_axis(np.roll(np.array(orders), 1, axis=0), z["loc"], 1)],
    )
    stats["unchanged_col"] = pair(old_y, new_y.roll(1, 1))["cosine"]
    # Pair exact current labels with old features and vice versa to isolate stale inputs from stale targets.
    save("anchor", x=old_x.half().numpy(), y=old_y.numpy(), ix=q, col=col, loc=z["loc"])
    print(stats)
    write("anchor", stats)


if __name__ == "__main__":
    main()
