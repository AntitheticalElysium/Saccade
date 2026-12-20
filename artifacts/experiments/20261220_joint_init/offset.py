"""Held-out diagnostic decomposition of the learned multiplicative gaze response."""

from access import Agent, Bank, S, DEV, ROOT, RUN, torch, np, gen, json, gpu_check
from behavior import sites
from pilot import prepare, clock
from live import acquire, teach
import math


def monitor():
    keys = {}
    for name in ("copy", "independent", "absent"):
        v = dict(np.load(ROOT / f"look_{name}.npz"))
        x = v["answer"][v["valid"]].astype(float)
        keys[name] = dict(
            energy_mean=float(np.mean(x.mean(0) ** 2) / np.mean(x**2)),
            sign_flip=float((x < -1).mean()),
            rms=float(np.mean(x**2) ** 0.5),
        )
    (ROOT / "responses.json").write_text(json.dumps(keys, indent=1) + "\n")


@torch.no_grad()
def main():
    prepare()
    monitor()
    hit, _ = sites()
    name = "copy"
    old = np.load(ROOT / f"look_{name}.npz")
    a = Agent(name)
    a.restore(torch.load(RUN / f"fit_{name}.pt", weights_only=False, mmap=True, map_location="cpu"), False)
    a.m.eval()
    a.eye.eval()
    e = a.eye.ev
    a.h.eval()
    rows = []
    toc = clock()
    for j in (0, 3, 6, 9):
        gpu_check()
        orig = np.load(RUN / f"{name}_test{j}.npz")
        ws = orig["worlds"]
        used = old["valid"] & ~np.isin(old["world"], ws)
        assert len(np.unique(old["world"][used])) == 24
        baseline = torch.tensor(old["answer"][used].mean(0), device=DEV)
        b = Bank(a, list(map(int, ws)))
        for i in range(16):
            seed = 81449 + j * 50000 + i * 500
            t = i * S + S - 2
            ix = np.flatnonzero((old["time"] == t) & np.isin(old["world"], ws))
            assert np.array_equal(old["world"][ix], ws)
            l = acquire(b, i * S, seed, training=False)
            actual = torch.tensor(old["answer"][ix], device=DEV)
            x = l.shot.feat
            h = e.head.stem((x.half().float() - e.mean) / e.std)
            scene = (h * (h @ e.head.query / math.sqrt(48.0)).softmax(-1)[..., None]).sum(-2)

            def score(mod):
                raw = e.head.head(torch.cat([h * (1 + mod[:, None].float()), scene[:, None].expand_as(h)], -1))
                return (raw.sum(-1) / e.temperature).softmax(-1)

            v = baseline[None].expand_as(actual)
            ok = b.life[:, t - 8] == b.life[:, t + 1]
            use = b.rows[ok]
            torch.testing.assert_close(score(actual)[ok], l.prob[ok, -2], rtol=0, atol=0)
            prob = torch.stack([l.prob[:, -2], score(v), score(actual - v), score(0 * v)], 1)
            u = torch.rand((b.b, S), device=DEV, generator=gen(seed + 1), dtype=torch.float64)[
                :, -2, None, None
            ]
            alt = (prob.double().cumsum(-1) < u).sum(2).clamp_max(48)
            assert np.array_equal(alt[:, [0, 3]].cpu().numpy(), old["choice"][ix][:, [0, 2]])
            values = torch.full((b.b, 4, 2), torch.nan, device=DEV)
            for r in use.split(4):
                if len(r):
                    _, result = teach(b, l, r, seed + 3000, 4, test_windows=alt[r])
                    values[r] = result
            np.testing.assert_allclose(
                values[:, [0, 3]].cpu().numpy(), old["score"][ix][:, [0, 2]], atol=1e-5, rtol=1e-5
            )
            tile = hit[ws - 576, t]
            rows.append(
                dict(
                    world=ws,
                    time=np.full(8, t),
                    valid=ok.cpu().numpy(),
                    occupied=tile.any(1),
                    coverage=(prob.cpu().numpy() * tile[:, None]).sum(-1),
                    score=values.cpu().numpy(),
                    prob=prob.cpu().numpy(),
                    batch=np.full(8, j),
                )
            )
        print(j, round(clock() - toc, 1), flush=True)
    z = {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}
    np.savez_compressed(ROOT / "offset.npz", **z)
    valid = z["valid"]
    occ = z["occupied"] & valid
    s = z["score"]
    p = z["prob"]
    out = dict(arms=["full", "mean", "deviation", "zero"], n=int(valid.sum()), occupied=int(occ.sum()))
    for name, mask, value in [
        ("coverage", occ, z["coverage"]),
        ("tv_full", valid, np.abs(p - p[:, :1]).sum(-1) / 2),
        ("tv_base", valid, np.abs(p - p[:, 3:]).sum(-1) / 2),
        ("visual", valid, s[:, :, 1]),
        ("outcome", valid, s[:, :, 0]),
    ]:
        out[name] = dict(
            all=value[mask].mean(0).tolist(),
            by_batch=[value[mask & (z["batch"] == j)].mean(0).tolist() for j in (0, 3, 6, 9)],
        )
    (ROOT / "offset.json").write_text(json.dumps(out, indent=1) + "\n")
    print(out["coverage"]["all"], out["tv_full"]["all"], flush=True)


if __name__ == "__main__":
    main()
