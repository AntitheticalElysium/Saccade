"""Probe an identical live history with the right, foreign, empty and uniform gaze responses."""

from access import Agent, Bank, S, ROOT, RUN, DEV, torch, np, json, gen, gpu_check
from pilot import prepare, clock
from live import acquire, teach
from evaluate_live import GR_plain, eye_test
from behavior import sites
import math, sys, gc


@torch.no_grad()
def run(name):
    prepare()
    hit, light = sites()
    a = Agent(name)
    snap = torch.load(RUN / f"fit_{name}.pt", weights_only=False, map_location="cpu", mmap=True)
    a.restore(snap, False)
    a.m.eval()
    a.eye.eval()
    a.h.eval()
    t0 = clock()
    rows = []
    e = a.eye.ev
    for j in range(12):
        target = RUN / f"{name}_paired{j}.npz"
        if target.exists():
            continue
        rows = []
        exact = []
        labels = []
        ctrl_probe = j in (0, 3, 6, 9)
        gpu_check()
        orig = np.load(RUN / f"{name}_test{j}.npz")
        ws = orig["worlds"]
        b = Bank(a, list(map(int, ws)))
        p0 = orig["prob"]
        l0 = orig["choice"]
        for i in range(16):
            seed = 81449 + j * 50000 + i * 500
            t = i * S + S - 2
            answer = []
            online = []

            def collect(module, args, y):
                online.append(args[1])

            probe_hook = a.eye.register_forward_hook(collect)

            def log_read(module, args, y):
                answer.append(y)

            hook = a.eye.read.out.register_forward_hook(log_read)
            try:
                l = acquire(b, i * S, seed, training=False)
            finally:
                hook.remove()
                probe_hook.remove()
            assert len(answer) == S
            torch.testing.assert_close(
                l.prob, torch.as_tensor(p0[:, i * S : (i + 1) * S], device=DEV), rtol=0, atol=0
            )
            probe = i % 4 == 3
            tests = eye_test(b, l, seed, probe, online[-2])
            assert tests["eye_error"].max() == 0
            if probe:
                labels.append((tests.pop("credit"), tests.pop("choices")))
            exact.append(tests)
            if not ctrl_probe:
                continue
            x = l.shot.feat
            with torch.autocast("cuda", enabled=False):
                h = e.head.stem((x.half().float() - e.mean) / e.std)
                scene = (h * (h @ e.head.query / math.sqrt(48.0)).softmax(-1)[..., None]).sum(-2)

                def score(mod):
                    raw = e.head.head(
                        torch.cat([h * (1 + mod[:, None].float()), scene[:, None].expand_as(h)], -1)
                    )
                    return (raw.sum(-1) / e.temperature).softmax(-1)

                y = answer[-2][:, 0].to(scene.dtype)
                plain = GR_plain(e, x)
                torch.testing.assert_close(plain, score(torch.zeros_like(y)), atol=1e-5, rtol=1e-4)
                ctrl = score(y.roll(1, 0))
                good = score(y)
            ok = b.life[:, t - 8] == b.life[:, t + 1]
            use = b.rows[ok]
            torch.testing.assert_close(good[ok], l.prob[ok, -2], atol=1e-5, rtol=1e-4)
            prob = torch.stack([l.prob[:, -2], ctrl, plain, torch.full_like(plain, 1 / 49)], 1)
            u = torch.rand((b.b, S), device=DEV, generator=gen(seed + 1), dtype=torch.float64)[
                :, -2, None, None
            ]
            alt = (prob.double().cumsum(-1) < u).sum(2).clamp_max(48)
            assert torch.equal(alt[:, 0], l.look[:, -2])
            values = torch.full((b.b, 4, 2), torch.nan, device=DEV)
            for r in use.split(4):
                if len(r):
                    _, result = teach(b, l, r, seed + 3000, 4, test_windows=alt[r])
                    values[r] = result
            tile = hit[ws - 576, t]
            cov = (prob.cpu().numpy() * tile[:, None]).sum(2)
            rows.append(
                dict(
                    world=ws,
                    time=np.full(b.b, t),
                    occupied=tile.any(1),
                    choice=alt.cpu().numpy(),
                    valid=ok.cpu().numpy(),
                    score=values.cpu().numpy(),
                    cover=cov,
                    prob=prob.cpu().numpy(),
                    answer=y.float().cpu().numpy(),
                    matched=(l0[:, i * S : (i + 1) * S] == l.look.cpu().numpy()).mean(1),
                    drift=np.abs(l.prob.cpu().numpy() - p0[:, i * S : (i + 1) * S]).max((1, 2)),
                )
            )
        tests = {k: torch.stack([tt[k] for tt in exact], 1).cpu().numpy() for k in exact[0]}
        tests.update(
            credit=torch.stack([v[0] for v in labels], 1).cpu().numpy(),
            options=torch.stack([v[1] for v in labels], 1).cpu().numpy(),
        )
        assert np.array_equal(tests["options"][:, :, [0, 3]], orig["options"][:, :, [0, 3]])
        np.testing.assert_allclose(
            tests["credit"][:, :, [0, 3]], orig["credit"][:, :, [0, 3]], atol=1e-5, rtol=1e-5
        )
        if name == "absent":
            assert (tests["options"][:, :, :3] == tests["options"][:, :, :1]).all()
        if rows:
            merged = {k: np.concatenate([v[k] for v in rows]) for k in rows[0]}
            np.savez_compressed(RUN / f"analysis_{name}_{j}.npz", **merged)
        temp = target.with_suffix(".part.npz")
        np.savez_compressed(temp, **tests)
        temp.replace(target)
        print(name, j, round(clock() - t0, 2), float(tests["eye_error"].max()), flush=True)
        del b
    rows = [dict(np.load(RUN / f"analysis_{name}_{j}.npz")) for j in [0, 3, 6, 9]]
    merged = {k: np.concatenate([v[k] for v in rows]) for k in rows[0]}
    assert merged["matched"].mean() > 0.999
    np.savez_compressed(ROOT / f"look_{name}.npz", **merged)
    report(merged, name)


def report(data, name):
    groups = np.unique(data["world"])
    keep = data["valid"]
    occ = keep & data["occupied"]
    q = data["prob"]
    tv = 0.5 * np.abs(q - q[:, :1]).sum(2)
    rng = np.random.default_rng(40213)
    w = rng.multinomial(len(groups), np.full(len(groups), 1 / len(groups)), 10000)
    out = {
        "replayed": float(np.mean(data["matched"])),
        "worlds": len(groups),
        "eligible": int(keep.sum()),
        "occupied": int(occ.sum()),
        "peak_diff": float(data["drift"].max()),
        "arms": ["on", "foreign", "plain", "uniform"],
    }
    for key, v, valid in [
        ("tv", tv, keep),
        ("coverage", data["cover"], occ),
        ("pmax", q.max(2), keep),
        ("outcome", data["score"][..., 0], keep),
        ("visual", data["score"][..., 1], keep),
    ]:
        rows = data["world"][valid]
        y = v[valid]
        assert np.isfinite(y).all()
        vals = np.stack([y[rows == g].sum(0) for g in groups])
        c = np.stack([(rows == g).sum() for g in groups])
        sim = w @ (vals[:, 0] - vals[:, 2]) / (w @ c)
        out[key] = dict(
            all=y.mean(0).tolist(),
            correct_minus_plain=[float((y[:, 0] - y[:, 2]).mean()), *np.quantile(sim, [0.025, 0.975]).tolist()],
            correct_minus_foreign_by_batch=[
                float((vals[i : i + 8, 0] - vals[i : i + 8, 1]).sum() / c[i : i + 8].sum())
                for i in range(0, 32, 8)
            ],
        )
    (ROOT / f"look_{name}.json").write_text(json.dumps(out, indent=1) + "\n")
    print(name, out["coverage"]["all"], out["tv"]["all"], flush=True)


if __name__ == "__main__":
    for name in sys.argv[1:]:
        run(name)
        gc.collect()
        torch.cuda.empty_cache()
