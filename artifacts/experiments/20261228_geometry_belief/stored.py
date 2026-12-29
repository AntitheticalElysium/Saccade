"""An intentionally supervised availability test on actual stored sensory codes.
No class labels, center or visibility is used for choosing a DEV location. A positive control only.
"""

import time, sys, json
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from native import OUT, PICK, M, network, GROUPS, ROOT
from survey import turn
import decode as P

HOME = Path(__file__).parent.resolve()


@torch.inference_mode()
def prepare(groups):
    model, cfg, details = network(2)
    start = time.monotonic()
    for g in groups:
        dst = OUT / f"periphery{g}.npz"
        if dst.exists():
            continue
        batch = torch.load(
            ROOT / f"artifacts/maze_v2/shard-{g:06}.pt", weights_only=False, map_location="cpu", mmap=True
        )["episodes"]
        z = np.load(OUT / f"survey{g}.npz")
        xyz, pt, px = z["xyz"], z["present"][:, 0], z["all_counts"]
        out = []
        for j, r in enumerate(batch):
            seq = r["geometry"]
            points = seq[:, 12:336].reshape(-1, 81, 4)[..., :3].numpy()
            p, e = zip(*[model.perception.periphery(x) for x in r["observations"].split(96)])
            # Labels for positive control only. Ray touches upper surface of a presented sphere.
            dist = np.linalg.norm(points[:, :, None] - xyz[j, pt[j]][None, None], axis=-1)
            hit = (
                (dist > 0.55)
                & (dist < 0.65)
                & (points[:, :, 2:3] > 0.06)
                & (px[j, :, None, : pt[j].sum()] > 0)
            )
            assert hit.sum(-1).max() <= 1
            label = (hit.any(-1) * (hit.argmax(-1) + 1)).astype("uint8")
            out.append(dict(code=torch.cat(p).half().numpy(), light=torch.cat(e).half().numpy(), y=label))
        with dst.with_suffix(".tmp").open("wb") as stream:
            np.savez(stream, **{k: np.stack([v[k] for v in out]) for k in out[0]})
        dst.with_suffix(".tmp").replace(dst)
        print(g, round(time.monotonic() - start, 2), int(sum((v["y"] > 0).sum() for v in out)), flush=True)


def cells(g):
    z = np.load(OUT / f"periphery{g}.npz")
    return [torch.tensor(z[f].astype("float32" if f != "y" else "int64")) for f in ("code", "light", "y")]


def examples(groups):
    order = np.random.default_rng(1204)
    rows = []
    for g in groups:
        code, light, y = cells(g)
        pos = torch.where(y.flatten() > 0)[0].numpy()
        neg = np.flatnonzero(y.flatten().numpy() == 0)
        ids = torch.tensor(np.r_[pos, order.choice(neg, min(len(pos) * 12, len(neg)), replace=False)])
        x = torch.cat([code.flatten(0, 2)[ids], light.flatten(0, 1)[ids // 81]], -1)
        rows.append((x, y.flatten()[ids]))
    return [torch.cat(t) for t in zip(*rows)]


def fit(seed, train, stop):
    torch.manual_seed(seed)
    x, y = train
    m = nn.Sequential(
        nn.Linear(x.size(-1), 64), nn.LayerNorm(64), nn.GELU(), nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 7)
    )
    opt = torch.optim.AdamW(m.parameters(), lr=0.002)
    best = 300
    for epoch in range(12):
        for i in torch.randperm(len(x)).split(2048):
            err = F.cross_entropy(m(x[i]), y[i])
            opt.zero_grad(set_to_none=True)
            err.backward()
            opt.step()
        with torch.no_grad():
            val = F.cross_entropy(m(stop[0]), stop[1]).item()
            if val < best:
                best = val
                which = epoch + 1
                state = {k: v.clone() for k, v in m.state_dict().items()}
        if epoch == 7:
            opt.param_groups[0]["lr"] = 0.0005
    m.load_state_dict(state)
    print("fitted", seed, len(y), which, best, flush=True)
    return m, (which, best)


@torch.inference_mode()
def locate(g, sens):
    """Compare only the cell's code and light, then the pose under which its ray was filed.
    Use a prefix-max per colour and compose relative steps. No information from later frames.
    """
    from retina import optics

    z = np.load(OUT / f"rays{g}.npz")
    body = torch.from_numpy(z["pose"])
    d = torch.from_numpy(z["correct"])
    ray = optics.rays(9, "cpu").reshape(3, -1).T
    center = optics.rot(d[..., None] * ray[:, :2], body[:, :, None, 2]) + body[:, :, None, :2]
    code, l, y = cells(g)
    hits, logits = [], []
    for lane in range(len(code)):
        x = torch.cat([code[lane], l[lane, :, None, :].expand(-1, 81, -1)], -1)
        score = sens(x)
        prob = score.log_softmax(-1)[..., 1:]
        values, idx = prob.max(1)
        best, which = values.cummax(0)
        obj = torch.arange(6)[None, :]
        prev = which[PICK]
        cell = idx[prev, obj]
        assert (prev <= torch.tensor(PICK)[:, None]).all()
        chosen = center[lane, prev, cell]
        xy = optics.rot(chosen - body[lane, PICK, None, :2], -body[lane, PICK, None, 2])
        coord = torch.cat([F.normalize(xy, dim=-1), xy.norm(dim=-1, keepdim=True).log1p() / 3], -1)
        out = torch.zeros(len(PICK), 82)
        out[:, 48:66] = coord.flatten(1)
        hits.append((y[lane, prev, cell] == obj + 1).numpy())
        logits.append(out.numpy())
    return np.stack(logits), np.stack(hits)


def run():
    train = examples(GROUPS["train"])
    early = examples(GROUPS["early"])
    pred = []
    details = []
    for seed in P.SEEDS:
        m, stats = fit(seed, train, early)
        scored, hit = zip(*[locate(g, m) for g in GROUPS["dev"]])
        pred.append(np.concatenate(scored))
        details.append(dict(seed=seed, stopped=stats, correct_which_ray=np.concatenate(hit).astype(int)))
    np.savez(
        OUT / "read2-stored.npz",
        pred=np.stack(pred),
        ray=np.stack([v.pop("correct_which_ray") for v in details]),
        summary=json.dumps(details),
    )


if __name__ == "__main__":
    if sys.argv[1] == "cache":
        prepare(P.GROUPS)
    else:
        run()
