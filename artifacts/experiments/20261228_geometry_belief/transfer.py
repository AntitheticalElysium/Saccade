"""Check frozen fits outside their design panel. Extra public probe and turn-heavy recordings only."""

import sys, time, json
from pathlib import Path
import numpy as np
import torch
import native as N
from native import OUT, TR, M, D
import retina, walk_data as W
from walk_data import B, E, RUN, DECK, RAY, addresses
from scipy.spatial import cKDTree
import confidence_eval as CE
import walk

FRESH = OUT / "fresh"
GROUPS = (140, 141, 130, 131)
HOME = Path(__file__).parent.resolve()


def bench(g):
    if g not in GROUPS:
        raise ValueError(g)
    f = "artifacts/maze_v2"
    split = "turns" if g in (130, 131) else "probe"
    data = D.shard(f, g)
    assert D.manifest(f)["shards"][g]["split"] == split
    assert len(data) == 24 and all(r["split"] == split and len(r["actions_taken"]) == 1000 for r in data)
    return [D.Episode(f, g, j, 1000, r["episode_id"]) for j, r in enumerate(data)]


def observation(ep):
    fix = D.fixation_prior(np.random.default_rng([831, ep.shard, ep.slot]), (1001,))
    rows = [(0, 1, t, int(x), int(y)) for t, (x, y) in enumerate(fix)]
    return TR.tensors(D.gather([ep], [rows], None), "cpu")


@torch.no_grad()
def encode(net, ep):
    c = observation(ep)
    vis, emb, *_ = N.project(net, c)
    inputs = []

    def hook(n, seq):
        inputs.append(seq[0].clone())

    h = net.belief.norms[-1].register_forward_pre_hook(hook)
    try:
        result, _ = N.recall(net, net_cfg, c, vis, emb)
    finally:
        h.remove()
    return emb[0].half(), torch.cat(inputs, 1)[0].half()


@torch.no_grad()
def live(g, net):
    path = DECK / f"x_{g}.npy"
    if path.exists() and (FRESH / f"context{g}.npy").exists():
        return
    data = bench(g)
    z, p = zip(*(encode(net, ep) for ep in data))
    np.save(FRESH / f"context{g}.npy", torch.stack(z).numpy())
    np.save(path, torch.stack(p).numpy())
    D.shard.cache_clear()


def codes(g):
    a = torch.load(DECK / "cues.pt", weights_only=True, map_location="cpu")
    z = torch.from_numpy(np.load(FRESH / f"context{g}.npy"))
    return torch.nn.functional.normalize((z.double() - a["mu"]) @ a["basis"], dim=-1).float()


@torch.no_grad()
def images(g, model):
    dst = OUT / f"rays{g}.npz"
    if dst.exists():
        return
    output = []
    for ep in bench(g):
        fields = D.episode_fields(ep)
        photo = retina.data_view.retina(fields["observations"][..., :3].contiguous()).byte()
        seq = fields["geometry"]
        step = seq[:, -3:]
        correct = seq[:, 12:336].view(-1, 81, 4)[..., 3]
        estimated = torch.cat(
            [model.distance(x.float() / 255.0)[:, 1::3, 1::3].flatten(1) for x in photo.split(80)]
        )
        pose = retina.optics.integrate(step.double()).float()
        rgb = (
            photo.unfold(2, 3, 3)
            .unfold(3, 3, 3)
            .float()
            .mean((-2, -1))
            .round()
            .byte()
            .reshape(len(photo), 3, 81)
            .transpose(1, 2)
        )
        output.append(dict(correct=correct, estimated=estimated, pose=pose, rgb=rgb, motion=step))
    with dst.with_suffix(".part").open("wb") as f:
        np.savez(f, **{k: torch.stack([v[k] for v in output]).numpy() for k in output[0]})
    dst.with_suffix(".part").replace(dst)
    D.shard.cache_clear()


def make():
    global net_cfg
    tic = time.monotonic()
    FRESH.mkdir(exist_ok=True)
    net, net_cfg, meta = N.network(2)
    model = retina.grade.fetch("noisy_2401_2400").eval()
    methods = [W.variant(a) for a in W.ARMS]
    reach = W.reach()
    for g in GROUPS:
        start = time.monotonic()
        images(g, model)
        live(g, net)
        path = RUN / f"population{g}.npz"
        if not path.exists():
            p, s = W.project(net, g, methods)
            with path.with_suffix(".tmp").open("wb") as f:
                np.savez(f, projected=p.numpy(), factor=s.numpy())
            path.with_suffix(".tmp").replace(path)
        with W_keys(g):
            W.build(g, reach, True)
        print("prepared", g, round(time.monotonic() - start, 2), round(time.monotonic() - tic, 2), flush=True)


def W_keys(g):
    from unittest.mock import patch

    assert g in GROUPS
    return patch.object(W, "keys", codes)


def panel(groups):
    cases = []
    totals = []
    for g in groups:
        keep = []
        f = np.load(FRESH / f"cells-{g:05d}.npz")
        _, depth, pts, ab = addresses.grade.judge_data(g)
        for j in range(24):
            use = (f["slot"] == j) & (f["label"] == 4)
            t, c = f["t"][use].astype(int), f["cell"][use].astype(int)
            if not len(t):
                continue
            x = pts[j].numpy().copy()
            x[..., 2] -= x[0, 0, 2] - RAY[0, 2] * depth[j, 0, 0].item()
            cloud = x.reshape(-1, 3)
            ids = cKDTree(cloud).query_ball_point(x[t, c], r=0.25)
            which = np.repeat(np.arange(len(ids)), list(map(len, ids)))
            src = np.concatenate(ids).astype(int)
            ok = (
                (t[which] - src // 81 >= 65)
                & (depth[j].numpy().ravel()[src] < 25)
                & addresses.project(cloud[src], ab[j].numpy()[t[which]], c[which])
            )
            # In each eligible case the judge uses a single latest source, largest cell for a tie.
            pick = np.full(len(ids), -1, dtype=int)
            np.maximum.at(pick, which[ok], src[ok])
            h = pick >= 0
            assert addresses.project(cloud[pick[h]], ab[j].numpy()[t[h]], c[h]).all()
            for s, target, frame in zip(pick[h], c[h], t[h]):
                keep.append([g, j, s // 81, s % 81, frame, target])
        totals.append(dict(g=int(g), eligible=len(keep), returns=int((f["label"] == 4).sum())))
        cases.extend(keep)
    return np.array(cases), totals


def assess(groups, name):
    from unittest.mock import patch

    index, tally = panel(groups)
    print(name, tally, flush=True)
    assert index.shape[1] == 6
    np.save(FRESH / f"held_{name}.npy", index)
    # No calls to fit, tuning or the older panel. Only the list of worlds and the output directory differ.
    with (
        patch.object(E, "DEV", groups),
        patch.object(W, "old_queries", lambda: index),
        patch.object(CE, "ROOT", FRESH),
    ):
        CE.evaluate()
    result = json.loads((FRESH / "confidence.json").read_text())
    result.update(queries=tally, splits=list(groups))
    (HOME / f"test_{name}.json").write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        make()
    else:
        for name in sys.argv[1:]:
            g = {"turns": (130, 131), "probe": (140, 141)}[name]
            assess(g, name)
