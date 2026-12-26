"""Reproduce the held-out maze inference from the old monitor and inspect session-wise normalization.
No new agent trained. Uses only archived probe episodes with the recorded eye tape.
"""

import os
import sys
import gc
import time
from pathlib import Path
import resource
import math
import numpy as np
import torch
import torch.nn.functional as F

D = Path(__file__).resolve().parent
ROOT = D.parents[2]
E = D.parent
sys.path[:0] = [
    str(E / "20261222_maze_3d"),
    str(E / "20261225_one_recall"),
    str(E / "20261225_recall_panel"),
    str(E / "20261223_writer_review"),
]
assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
from saccade import model as M, data as DATA
from cpu import cpu
import askers as A
import panel as P
import gather as G
from paired import dump, bootstrap, ci

M.FunctionalMamba3.forward = cpu
A.DEV = P.DEV = G.DEV = "cpu"
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
t0 = time.monotonic()


def note(*s):
    print(
        round(time.monotonic() - t0, 1),
        round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024),
        *s,
        flush=True,
    )


def scores(p, tools, name, best):
    """The original held-out pair labels with grouping preserved. Return variables before judge-dependent scaling."""
    a = A.moments(p, A.EVERY["maze"] // 3)
    a = a[p.x["command"][a] >= 0]
    ok = p.t <= a[:, None] - A.LAG
    y = p.wait if name == "wait" else p.good
    if name == "wait":
        ok &= p.told <= a[:, None]
    ok &= ~y.isnan()
    keep = (ok.sum(1) >= A.LAG) & ~y[a].isnan()
    ok = ok[keep]
    a = a[keep]
    place, scene, need, belief, time_, strength = best[name, "with the belief"]
    assert scene == 0
    w = (
        place * A.near(p.here[a], p.here) * A.facing(p.heading[a], p.heading)
        + need * (p.need[a] @ p.need.T)
        + belief * (p.belief[a] @ p.belief.T)
        - time_ * (a[:, None] - p.t).clamp_min(1).float().log()
    )
    got = (w.masked_fill(~ok, -torch.inf).softmax(1) @ y.nan_to_num()[:, None])[:, 0]
    alone = p.raw[a] @ tools.says[name] / tools.spread[name]
    return torch.stack([alone, y[a], got, y[~y.isnan()].std().expand_as(got)]).numpy()


def hear(p, tools, best):
    t = A.moments(p, 24)
    seen = A.named(p)
    label = p.x["state"][:, :6].argmax(1)
    show = torch.stack([(seen == i).any(1) for i in range(6)], 1)
    past = p.t < t[:, None] - 4
    known = (past[..., None] & show).any(1) & ~((p.t <= t[:, None]) & ~past)[..., None].logical_and(show).any(1)
    q, k = torch.where(known)
    now = t[q]
    selected = (label[now] == k) & ~p.wait[now].isnan()
    if not len(k):
        return np.empty((5, 0)), np.array([0, 0, 0, 0])
    assert best["found", "both"] == (0.0, 100.0, 30.0, 0.0, 0.0, 0.0)
    total = []
    target = A.things(p.x["name"])
    for si in range(0, len(q), 20):
        sl = slice(si, si + 20)
        valid = past[q[sl]][..., None] & p.real
        met = p.met[:, k[sl]].T
        grade = (
            100 * (tools.pictures["thing"][k[sl]] @ p.thing.flatten(0, 1).T).view(len(valid), p.T, p.N)
            + 30 * met[..., None]
        )
        dist = torch.cdist(target[k[sl]], p.spot[..., :2].flatten(0, 1))
        w = A.first(grade.masked_fill(~valid, -torch.inf).flatten(1).softmax(1))
        pos = w @ p.spot[..., :2].flatten(0, 1)
        far = (p.here[now[sl]] - pos).norm(dim=1)
        arrived = (dist <= 2.0).float()
        success = (arrived * w).sum(1)
        previous = (met * past[q[sl]]).any(1)
        total.append(torch.stack([far, success, previous.float()], 1))
    far, success, prior = torch.cat(total).T
    says = p.raw[now] @ tools.says["wait"] / tools.spread["wait"]
    return torch.stack([says, p.wait[now], far, success, prior])[:, selected].numpy(), np.array(
        [len(q), float(success.sum()), float(prior.sum()), float((success * prior).sum())]
    )


def extract(p, tools, best):
    t, c = hear(p, tools, best)
    mark = p.met.sum(-1) > 0
    assert torch.all(p.met[mark].argmax(-1) == p.x["state"][mark, :6].argmax(-1))
    return dict(
        heard=t,
        c=c,
        good=scores(p, tools, "good", best),
        wait=scores(p, tools, "wait", best),
        marked=np.sum(mark.numpy()),
    )


def pair(x, y):
    ii, jj = np.triu_indices(len(x), 1)
    ix = y[ii] != y[jj]
    ii, jj = ii[ix], jj[ix]
    return np.array([float(np.sum(1 + np.sign(x[ii] - x[jj]) * np.sign(y[ii] - y[jj])) * 0.5), len(ii)])


def report(measures, reference):
    source = torch.load(A.OUT / "askers-maze-judge.pt", map_location="cpu", weights_only=False)
    out = {}
    for key in ["heard", "wait", "good"]:
        base = [z[key] for z in reference]
        # Supply scale from fitting worlds instead of the test world's outcome distribution.
        if key == "heard":
            fixed = float(np.concatenate([z[2] for z in base]).std(ddof=1))
            beta = 1.0
        else:
            fixed = float(np.sqrt(np.mean([z[3][0] ** 2 for z in base if z.shape[1]])))
            beta = source["best"][key, "with the belief"][-1]
        vals = []
        for z in measures:
            a, y, h = z[key][:3]
            if len(a) < 2:
                vals.append(np.zeros((4, 2)))
                continue
            scale = h.std(ddof=1) if key == "heard" else z[key][3, 0]
            vals.append(
                [pair(x, y) for x in (a, h, a + beta * (h - h.mean()) / max(scale, 1.0e-4), a + beta * h / fixed)]
            )
        v = np.array(vals)
        weights = bootstrap(len(v))

        def stats(num, den):
            return (weights @ num) / (weights @ den).clip(min=1)

        by = [stats(x, y) for x, y in v.transpose(1, 2, 0)]
        k = "wait, heard" if key == "heard" else key
        prev = source["got"][k]["the belief itself"].numpy()
        prior_mix = (
            source["got"][k][f"{source['best']['found', 'both']} + 1.0 with the belief"]
            if key == "heard"
            else source["got"][key + ", with the belief"][source["best"][key, "with the belief"]]
        )
        prior_mix = prior_mix.numpy()
        if len(v) == len(prev):
            np.testing.assert_array_equal(prev[:, 1], v[:, 0, 1])
        out[key] = dict(
            n=int(v[:, 0, 1].sum()),
            fixed_scale=fixed,
            own=ci(by[0]),
            extra=ci(by[1]),
            session=ci(by[2]),
            monitor=ci(by[3]),
            session_gain=ci(by[2] - by[0]),
            monitor_gain=ci(by[3] - by[0]),
            scale_effect=ci(by[3] - by[2]),
            source_own=prev[:, 0].sum() / prev[:, 1].sum(),
            source_mix=prior_mix[:, 0].sum() / prior_mix[:, 1].sum(),
        )
        note(key, out[key])
    out["found"] = np.sum([z["c"] for z in measures], 0)
    out["paid_moments"] = int(sum(z["marked"] for z in measures))
    if len(measures) == 240:
        dump("normalization", out)
    note("found", out["found"])


def xform(m, cfg, epi, i, eyes):
    f = DATA.episode_fields(epi)
    assert f["episode_id"] == epi.key and f["split"] == "probe"
    c, p, belief, _, _ = G.live(m, cfg, [epi], [[0]], 0, [eyes])[0]
    state = F.one_hot(torch.as_tensor(WA[epi.key]["goal"][:1001]).long(), 6).float()
    xy = G.SP.eye(f["geometry"])[:, :2]
    view = G.SP.view(f["geometry"])
    pc = G.SP.point(f["geometry"])
    v = view[:, 2, :3].double()
    heading = torch.atan2(v[:, 1], v[:, 0]).float()
    assert torch.allclose(c["felt"][:, -3:], WA[epi.key]["colours"][state.argmax(1)])
    y = torch.zeros(len(c["reward"]), 4)
    y[:-8, 0] = c["reward"][1:].unfold(0, 8, 1).sum(-1)
    y[-8:] = torch.nan
    return dict(
        sight=p.half(),
        felt=c["felt"].half(),
        belief=belief.half(),
        glow=c["glow"].half(),
        state=state,
        xy=xy,
        heading=heading,
        after=y,
        view=view,
        point=pc,
        command=torch.cat([f["actions_taken"].long(), torch.tensor([-1])]),
        end=torch.full((1001,), 1000),
        gain=c["reward"].float(),
        kind=torch.zeros(1001, 81, dtype=torch.int8),
        name=f"{f['size']}:{epi.key}",
    )


@torch.no_grad()
def main():
    global WA
    torch.manual_seed(1)
    raw = torch.load(G.OUT / "maze-trained-monitor.pt", weights_only=False, map_location="cpu", mmap=True)
    for a in raw:
        a["inner"] = a["inner"][
            :, :16
        ]  # Unused recurrent projection is irrelevant to sight and saves computing its discriminant.
    A.FACTS.update(torch.load(BASE / "20261224_maze_motor/facts.pt", weights_only=False, map_location="cpu"))
    WA = A.FACTS
    note("monitor", len(raw))
    tools = A.Tools("maze", raw)
    best = torch.load(A.OUT / "weights-maze.pt", weights_only=False, map_location="cpu")["best"]
    ref = [extract(A.Past(x, tools, "maze"), tools, best) for x in raw]
    note("reference ready")
    del raw
    gc.collect()
    z = torch.load(
        ROOT / "artifacts/saccade_ap1_maze/p1_world1/ckpt_10.pt", weights_only=False, map_location="cpu", mmap=True
    )
    m = M.M0(z["cfg"]).requires_grad_(False).eval()
    m.load_state_dict(z["model"])
    eyes = torch.load(G.OUT / "looks-maze-judge.pt", weights_only=False, map_location="cpu")
    assert len(eyes) == 240
    n = 2 if "smoke" in sys.argv else 240
    ev = []
    for i in range(n):
        path = D / "run" / f"value_{i}.npz"
        g = 132 + i // 24
        j = i % 24
        if not path.exists():
            ep = DATA.Episode("artifacts/maze_v2", g, j, 1000, f"maze-v2:{g}:{j}")
            x = xform(m, z["cfg"], ep, i, eyes[i])
            arr = extract(A.Past(x, tools, "maze"), tools, best)
            with path.with_suffix(".part").open("wb") as fl:
                np.savez_compressed(fl, **arr)
            path.with_suffix(".part").replace(path)
            if j == 23:
                DATA.shard.cache_clear()
        ev.append(dict(np.load(path)))
        if i % 10 == 0:
            note(g, i)
    report(ev, ref)
    assert not torch.cuda.is_initialized()


BASE = Path.home() / ".cache/saccade_runs"
if __name__ == "__main__":
    main()
