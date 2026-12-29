"""Earlier rows released in blocks of 64, 128 or 256. Exact absolute time and evolving writes."""

from records import B, D, np, save, estimate
from cpu_mamba import torch, M, TRAIN, encode, load, note
from unittest.mock import patch
from dataclasses import replace
import inspect, sys
from cpu_mamba import cpu

env = dict(cpu.__globals__)
code = inspect.getsource(cpu)
a = "(b + h)[:, :, None, :] - torch.diag_embed(h)"
assert code.count(a) == 1
exec(code.replace(a, "b[:, :, None, :] + (h[:, :, None, :] - torch.diag_embed(h))"), env)
M.FunctionalMamba3.forward = env["cpu"]

ARMS = [(64, 0), (128, 0), (256, 0), (256, 64), (256, 128), (256, 192), (0, 0)]


def release(t, block, phase):
    return np.maximum(((t - phase) // block) * block + phase, 0) if block else t * 0


def one(m, cfg, i):
    event = encode(m, cfg, i)
    c = event["c"]
    mind = m.belief.recollection
    old = mind.past
    all_ = []
    for size, phase in ARMS:

        def mask(store, *args, **kw):
            p = old(store, *args, **kw)
            due = store.t - 8
            assert due % 64 == 0 and int(p.now) == store.t
            visible = release(due, size, phase)
            born = torch.where(p.born >= visible + 8, -1, p.born)
            assert int((born >= 0).sum()) == visible
            if size == 64:
                assert torch.equal(born, p.born)
            return replace(p, born=born)

        with patch.object(mind, "past", mask):
            before, _, _ = TRAIN.live(m, cfg, c, event["pe"], event["e"], None, gen=None)
        ep = c["reward"][0]
        h = m.outcome.features(before[0], None)
        z, o = [m.outcome.reward_logp(h, r) for r in [torch.zeros_like(ep), torch.ones_like(ep)]]
        score = m.outcome.reward_logp(h, ep)
        all_.append(torch.stack([score, o - z], -1)[~c["first"][0]].float().numpy())
    return np.stack(all_, 1)


@torch.no_grad()
def run():
    m, cfg = load()
    for i in np.random.default_rng(7226).permutation(144):
        dest = D / "run" / f"granule_{i}.npz"
        if dest.exists():
            continue
        a = one(m, cfg, int(i))
        assert a.shape == (2520, len(ARMS), 2) and np.isfinite(a).all()
        np.savez_compressed(dest, results=a)
        note("done", i)
    assert not torch.cuda.is_initialized()


def analyze():
    z = np.load(B / "waking.npz")
    m = np.load(B / "craftax_metadata.npz")
    scores = np.stack([np.load(D / "run" / f"granule_{i}.npz")["results"] for i in range(144)])
    t = m["clock"].astype(int)
    idx = np.broadcast_to(np.arange(144)[:, None], t.shape)
    check = np.load(B / "forecast_new_2.npz")
    ref = check["values"][:, 0]
    print("full reference", ref.shape, scores.shape)
    assert np.mean(abs(scores[:, :, 0, 0] - ref[:, :, 0])) < 0.0001
    delta = scores - scores[:, :, :1]
    deltas = np.concatenate((delta, delta[:, :, 2:6].mean(2, keepdims=True)), 2)
    names = ["baseline", "128", "256", "offset64", "offset128", "offset192", "empty", "256mean"]
    late = t + 1 >= 1265
    repeat = z["woke"] & z["had"]
    available = repeat & z["available"]
    kept = available & (z["prior"] <= release(t, 256, 0))
    panels = dict(
        late=late,
        awake_late=late & ~m["sleep"],
        asleep_late=late & m["sleep"],
        first=z["first"],
        repeat=repeat,
        available=available,
        kept=kept,
        lost=available & ~kept,
        absent=repeat & ~available,
        early_first=(t < 256) & z["first"],
        late_first=(t >= 256) & z["first"],
    )
    out = {"released": {str((s, p)): int((repeat & (z["prior"] <= release(t, s, p))).sum()) for s, p in ARMS}, "cases": {}}
    for name, use in panels.items():
        w = idx[use]
        x = deltas[use]
        obj = dict(
            n=use.sum(),
            worlds=len(np.unique(w)),
            baseline=estimate([-scores[use, 0, 0]], w)[0],
            loss=dict(zip(names, estimate(-x[:, :, 0].T, w))),
            odds=dict(zip(names, estimate(x[:, :, 1].T, w))),
        )
        print(name, use.sum(), len(np.unique(w)), np.round(obj["loss"]["256"], 6), np.round(obj["loss"]["256mean"], 6))
        out["cases"][name] = obj
    save("granularity", out)


if __name__ == "__main__":
    if "run" in sys.argv:
        run()
    analyze()
