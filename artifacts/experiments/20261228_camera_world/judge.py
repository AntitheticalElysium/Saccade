"""Frozen world replay, with hindsight used strictly for scoring.
No online prediction ever sees geometry recovered from a later time."""

import json
from pathlib import Path
import contextlib
import time
import sys
import numpy as np
import torch
from unittest.mock import patch

import exercise_time as A
import runtime as R
import session as S
from combined import INDEX, eligible, records, drift, panel
import addresses
from score_combined import rebase, ratios
from grade import ci

HOME = Path(__file__).resolve().parent
TESTS = ["count", "intact", "wrong", "clean_count", "clean"]
ROOT = HOME / "run"
BATCH = 4
N = 24


def motions():
    x = records()["pose"].numpy()
    u = drift.between(x[:, :-1], x[:, 1:])
    bad = np.stack(
        [drift.sensed(q, drift.ROBOTS["poor"], np.random.default_rng([7, i + 101])) for i, q in enumerate(x)]
    )
    return tuple(np.pad(y, ((0, 0), (1, 0), (0, 0))).astype(np.float32) for y in (u, bad))


def episodes(cfg):
    dev = R.D.load_split(cfg)["dev"]
    registry = {(e.shard, e.slot): e for e in dev}
    out = [registry[tuple(map(int, panel[i]))] for i in INDEX]
    assert len(out) == 24 and all(e.T == 1000 for e in out)
    return out


def package(eps, ids):
    f = R.D.fixation_prior
    tapes = [f(np.random.default_rng([720, int(i)]), (1001,)) for i in ids]

    def walk(at):
        def life(i, fix):
            return [
                (int(i), int(i) + 302, step, *map(int, fix[step])) if 0 <= step <= 1000 else None
                for step in range(at - 8, at + 64)
            ]

        return R.D.gather(eps, [life(i, fix) for i, fix in zip(ids, tapes)], None)

    return walk


def actual(data, near, truth, ids, at):
    c = {k: v.copy() for k, v in data.items()}
    t = c["ts"].clip(0, 1000)
    u = truth[ids[:, None], t]
    gap = float(abs(c["felt"][..., :3] - u)[c["valid"]].max())
    assert gap < 0.0001, (at, gap)
    c["felt"][..., :3] = near[ids[:, None], t] * c["valid"][..., None]
    c["position"].fill(0.0)
    c["frames"][..., 3] = 0
    return c


def unpair(prepare):
    # Change only the old appearance for the *location* question, not
    # the location of evidence or the denoiser's access to it.
    import copy

    def changed(m, c, camera, store, *a, **kw):
        proxy = copy.copy(store)
        proxy.look = store.look.roll(1, dims=2)
        return prepare(m, c, camera, proxy, *a, **kw)

    return changed


def blank(net, b):
    dev = torch.device("cuda")
    store = net.denoiser.place.store(b, 1265, dev, blank=8)
    store.first_observation = 8
    store.camera_var = torch.full((b, 1265), 0.0004, device=dev)
    return dict(
        h=S.initial(b, dev),
        store=store,
        carry=net.belief.initial(b, dev),
        cache=torch.zeros(b, 9, 256, device=dev),
        record=net.record.zero(b, dev),
    )


@contextlib.contextmanager
def get_info(net):
    outputs = {}
    native = R.M.shortcut_loss

    def view(den, x, *args, **kw):
        outputs["target"] = x[0][:, 8:].detach().float()
        y = native(den, x, *args, **kw)
        outputs["g1"] = y[:, 8:].detach().float()
        outputs["ramp"] = kw["hidden"][1][:, 8:].detach().float()
        return y

    def see(den, args, out):
        ctx = net.current_segment
        outputs["prior"] = ctx.before
        outputs["post"] = ctx.post
        outputs["spread"] = ctx.p
        outputs["prior_cov"] = ctx.sigma
        outputs["depth"] = ctx.blocks[0].d
        outputs["weight"] = ctx.blocks[0].gate
        if hasattr(ctx.blocks[0], "factor"):
            outputs["factor"] = ctx.blocks[0].factor
        outputs["picture"] = out[0][:, 8:].float()

    h = net.denoiser.register_forward_hook(see)
    try:
        with patch.object(R.M, "shortcut_loss", view):
            yield outputs
    finally:
        h.remove()


@torch.no_grad()
def run(label, options):
    R.check()
    R.TR.pin_kernels()
    torch.cuda.set_per_process_memory_fraction(0.865)
    ck = torch.load(ROOT / (label + ".pt"), mmap=True, weights_only=False, map_location="cpu")
    cfg = ck["cfg"]
    m = R.M.M0(cfg)
    m.sensor = S.Camera()
    m.load_state_dict(ck["model"])
    m.eval().cuda().requires_grad_(False)
    m.denoiser.place.fields.watching = False
    eps = episodes(cfg)
    u, poor = motions()
    rows, ix, maze, t, s, cell, asked = eligible()
    times = range(0, 1001, 64)
    tic = time.monotonic()
    with A.context("cuda"):
        for tag in options:
            dst = ROOT / (label + "-" + tag + ".npz")
            if dst.exists():
                continue
            moved = u if tag.startswith("clean") else poor
            muted = tag.endswith("count")
            cells = np.full(len(rows), np.nan)
            wcell = np.full(len(rows), np.nan)
            source = np.full((len(ix), 3), np.nan)
            scans = []
            for a in range(0, N, BATCH):
                ids = np.arange(a, a + BATCH)
                book = blank(m, len(ids))
                data = package(eps, ids)
                pieces = []
                for i in times:
                    # Read old addresses at the instant they were available for the forecast.
                    here = (t >= i) & (t < i + 64) & (maze >= a) & (maze < a + BATCH)
                    current = here[ix]
                    if current.any():
                        assert s[current].max() < i
                        mm = maze[ix[current]] - a
                        source[current] = (
                            book["store"].point[mm, s[current] + 8, cell[current], :3].cpu().numpy()
                        )
                    c = actual(data(i), moved, u, ids, i)
                    with contextlib.ExitStack() as stack:
                        if tag.endswith("wrong"):
                            stack.enter_context(patch.object(S, "prepare", unpair(S.prepare)))
                        q = stack.enter_context(get_info(m))
                        A.step(
                            m,
                            cfg,
                            None,
                            book,
                            c,
                            1000 + a * 100 + i,
                            update=False,
                            noise=0.0,
                            exclude=muted,
                            chronology=True,
                        )
                    d = (q.pop("picture") - q.pop("target")).square().mean(-1)
                    levels = q.pop("ramp")
                    cells[here] = d[maze[here] - a, t[here] - i, asked[here]].cpu().numpy()
                    wcell[here] = cells[here] * levels[maze[here] - a, t[here] - i].cpu().numpy()
                    q["coarse"] = d.mean(-1)
                    pieces.append({k: z.cpu().numpy() for k, z in q.items()})
                scans.append({k: np.concatenate([p[k] for p in pieces], 1)[:, :1001] for k in pieces[0]})
                print(tag, a, round(time.monotonic() - tic, 1), flush=True)
                del pieces, book
            output = {k: np.concatenate([p[k] for p in scans]) for k in scans[0]}
            assert np.isfinite(source).all() and np.isfinite(cells).all()
            assert all(np.isfinite(q).all() for q in output.values())
            with dst.with_suffix(".partial").open("wb") as f:
                np.savez_compressed(f, **output, sources=source, cell=cells, weighted=wcell)
            dst.with_suffix(".partial").replace(dst)


def bootratio(a, b):
    m = len(a)
    z = np.random.default_rng(267).integers(m, size=(5000, m))
    rate = a[z].sum(1) / b[z].sum(1).clip(min=1.0e-9)
    return [a.sum() / b.sum(), *np.quantile(rate, [0.025, 0.975])]


def report(label):
    rows, ix, maze, t, s, cell, asked = eligible()
    n = np.bincount(ix, minlength=len(t))
    good = n > 0
    target = np.full(len(t), -1)
    rank = np.lexsort((cell, s, ix))
    target[ix[rank]] = rank
    raw = records()
    original = raw["pose"].numpy()
    true = rebase(original, original[:, :1])
    # Depth is distance in the *forward* camera direction. Use the
    # independent camera-relative coordinates, not world height.
    real = np.stack([drift.maze(j)[1] for j in INDEX])
    truth = real[..., 0] * S.O.C - real[..., 2] * S.O.S
    valid = (truth > 0) & (truth < 25)
    perfect = real[maze[ix], s, cell]
    mem = true[maze[ix], s]
    xyz = np.c_[mem[:, :2] + drift.turn(perfect[:, :2], mem[:, 2]), perfect[:, 2]]
    ideal = addresses.project(xyz, true[maze[ix], t[ix]], asked[ix])
    assert ideal[target[good]].mean() > 0.995
    u, poor = motions()

    def pooled(items, idx=maze, accept=None):
        if accept is None:
            accept = np.ones(len(items))
        return np.bincount(idx, items * accept, minlength=N)

    native = {}
    table = {}
    den = pooled(good)
    for key in TESTS:
        with np.load(ROOT / (label + "-" + key + ".npz")) as f:
            d = dict(f)
        hit = addresses.project(d["sources"], d["prior"][maze[ix], t[ix]], asked[ix])
        selections = np.bincount(ix, hit.astype(int), minlength=len(n))
        all_hit = (selections > 0) & good
        right = hit[target] & good
        wrongview = addresses.project(d["sources"], d["post"][maze[ix], t[ix]], asked[ix])[target] & good
        diff = np.linalg.norm(d["post"][..., :2] - true[..., :2], axis=-1)
        omega = np.abs((d["post"][..., 2] - true[..., 2] + np.pi) % (np.pi * 2) - np.pi)
        spread = np.sqrt(0.5 * (d["spread"][..., 0, 0] + d["spread"][..., 1, 1]))
        est = d["depth"]
        ratio = np.maximum(est / truth, truth / est)
        if key.endswith("count"):
            path = u if key.startswith("clean") else poor
            v = S.O.integrate(torch.tensor(path).double()).numpy()
            gate = np.max(np.abs(v - d["post"]))
            assert gate < 0.002, (key, gate)
        else:
            gate = None
        values = dict(
            latest=pooled(right),
            any_hit=pooled(all_hit),
            after=pooled(wrongview),
            raw=pooled(d["cell"], accept=good),
            scored=pooled(d["weighted"], accept=good),
        )
        aggregate = {a: ratios(v, den) for a, v in values.items()}
        phases = dict(
            metric=diff[:, 200:].mean(1),
            angle=omega[:, 200:].mean(1) * 180 / np.pi,
            coverage95=(diff[:, 200:] < 2.45 * spread[:, 200:]).mean(1),
            g1=d["g1"][:, 1:].mean(1),
            coarse=d["coarse"][:, 1:].mean(1),
            trust=d["weight"][:, 1:].mean((1, 2)),
            accurate=np.sum((ratio < 1.25) & valid, (1, 2)) / valid.sum((1, 2)),
            near=np.sum((np.abs(truth - est) < 0.25) & valid, (1, 2)) / valid.sum((1, 2)),
        )
        flag = {}
        for part, idx in [("small", np.arange(12)), ("large", np.arange(12, 24))]:
            flag[part] = {k: ratios(v[idx], den[idx]) for k, v in values.items()}
        native[key] = dict(**values, **phases)
        table[key] = dict(
            measures=aggregate, summary={k: ci(v) for k, v in phases.items()}, split=flag, count_error=gate
        )
        print(
            key,
            "pct",
            round(aggregate["latest"][0] * 100, 2),
            *[k + " " + str(round(v.mean(), 5)) for k, v in phases.items()],
            flush=True,
        )
    comparisons = {}
    for one, two in [
        ("intact", "count"),
        ("intact", "wrong"),
        ("clean", "clean_count"),
        ("intact", "clean_count"),
        ("count", "clean_count"),
    ]:
        a, b = native[one], native[two]
        x = comparisons[one + " vs " + two] = {}
        for k in ("latest", "any_hit", "after"):
            x[k] = ratios(a[k] - b[k], den)
        for k in ("raw", "scored", "g1", "coarse"):
            x[k] = [v - 1 for v in bootratio(a[k], b[k])]
        for k in ("metric", "angle", "trust", "coverage95"):
            x[k] = ci(a[k] - b[k])
        print(one, two, {k: np.round(x[k], 4).tolist() for k in ("latest", "scored", "g1", "metric")})
    payload = dict(
        samples=len(t),
        eligible=int(good.sum()),
        ideal=ideal[target[good]].mean(),
        panel=INDEX.tolist(),
        approaches=table,
        comparison=comparisons,
    )
    (HOME / (label + "_scores.json")).write_text(
        json.dumps(payload, indent=1, allow_nan=False, default=lambda x: x.item()) + "\n"
    )


if __name__ == "__main__":
    if sys.argv[1] == "report":
        report(sys.argv[2])
    else:
        run(sys.argv[1], sys.argv[2:] or TESTS)
