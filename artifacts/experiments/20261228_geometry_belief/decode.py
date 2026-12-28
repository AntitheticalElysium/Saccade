"""Frozen state readout. No model gradient, no simulator interaction, held-out walks."""

from pathlib import Path
import sys, json, time
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from survey import PICK, THETA, turn

HOME = Path(__file__).resolve().parent
OUT = HOME / "run"
GROUPS = [*range(10, 20), 20, 2, 3, 4, 5]
N = 24
L = len(PICK)
STEPS = (1, 8, 64, 256)
SEEDS = (171, 317)
FEATURES = ("one", "recent", "input", "lower", "without", "belief", "pred")


def load(db, given):
    x = []
    for g in given:
        with np.load(OUT / f"survey{g}.npz") as a:
            x.append(a[db])
    return np.concatenate(x)


def targets(given):
    data = {
        k: load(k, given)
        for k in [
            "wall",
            "ok",
            "witness",
            "escape",
            "where",
            "pixels",
            "when",
            "noticed",
            "goal",
            "present",
            "colours",
            "pose",
            "size",
            "step",
        ]
    }
    pos = data["pose"]
    r = data["where"].astype(np.float64)
    distance = np.linalg.norm(r, axis=-1)
    unit = r / np.maximum(distance[..., None], 1.0e-6)
    data.update(distance=distance, direction=unit)
    n = len(pos)
    origin = pos[:, PICK]
    last = pos[:, (PICK[:, None] - STEPS).clip(min=0)]
    move = turn(-origin[:, :, None, 2], last[..., :2] - origin[:, :, None, :2])
    delta = last[..., 2] - origin[:, :, None, 2]
    scale = np.array([0.5, 2.0, 6.0, 10.0])
    path = np.concatenate(
        [move / scale[None, None, :, None], np.stack([np.cos(delta), np.sin(delta)], -1)], -1
    )
    seen = data["noticed"] < 1500
    target = np.concatenate([unit, np.log1p(distance)[..., None] / 3], -1)
    where = seen & data["present"] & (distance > 0.05)
    wall = data["wall"]
    valid = data["ok"]
    win = np.broadcast_to((PICK[:, None] >= STEPS)[None], (n, L, len(STEPS)))
    # Diagnostic, not a change to agent learning. Give a visible item a useful
    # weight even though out-of-view questions are much more numerous.
    w = where * np.where(data["pixels"] >= 25, 4.0, 1.0)
    array = np.concatenate([wall, target.reshape(n, L, -1), path.reshape(n, L, -1)], -1).astype(np.float32)
    mask = np.concatenate(
        [
            valid / valid.mean() / 48,
            np.repeat(w, 3, -1) / max(w.mean(), 0.01) / 18,
            np.repeat(win, 4, -1) / win.mean() / 16,
        ],
        -1,
    ).astype(np.float32)
    assert array.shape == (n, L, 82) and mask.shape == array.shape
    data.update(path=path, angle=delta, motion=move, win=win, known=where, scale=scale)
    return data, torch.tensor(array.reshape(n * L, -1)), torch.tensor(mask.reshape(n * L, -1))


def inputs(arm, k, groups, extra=None):
    q = []
    for g in groups:
        for j in range(N):
            with np.load(OUT / f"native{k}/{g}-{j}.npz") as z:
                if arm == "history":
                    # Movement and action over the preceding eight steps. No old image.
                    moment = PICK[:, None] - np.arange(7, -1, -1)
                    a = z["action"][np.maximum(0, moment - 1)]
                    stream = np.concatenate(
                        [
                            z["felt"][moment],
                            np.eye(6)[a] * (moment > 0)[..., None],
                            z["reward"][moment, None],
                        ],
                        -1,
                    )
                    v = stream.reshape(len(PICK), -1)
                elif arm == "constant":
                    v = np.ones((L, 1), np.float32)
                elif extra is not None:
                    v = extra(arm, g, j, z)
                else:
                    v = z[arm]
                assert len(v) == L and np.isfinite(v).all()
                size = np.full((L, 1), float((g + j) % 2))
                q.append(np.concatenate([v, size], -1).astype(np.float32))
    return torch.from_numpy(np.concatenate(q))


def main_loss(pred, y, w):
    d = F.binary_cross_entropy_with_logits(pred[:, :48], y[:, :48], reduction="none")
    e = (pred[:, 48:] - y[:, 48:]).square()
    parts = torch.cat([d, e], 1) * w
    return torch.stack([parts[:, a:b].sum(1).mean() for a, b in [(0, 48), (48, 66), (66, 82)]])


def build(inputs, outputs=82):
    return nn.Sequential(
        nn.Linear(inputs, 256),
        nn.LayerNorm(256),
        nn.ELU(),
        nn.Linear(256, 256),
        nn.LayerNorm(256),
        nn.ELU(),
        nn.Linear(256, 192),
        nn.LayerNorm(192),
        nn.ELU(),
        nn.Linear(192, outputs),
    )


def fit(x, y, w, n, m, seed, steps=27, linear=False):
    torch.manual_seed(seed)
    mean = x[:n].mean(0)
    scale = x[:n].std(0).clamp_min(0.0001)
    x = ((x - mean) / scale).clip(-8, 8)
    net = nn.Linear(x.size(1), 82) if linear else build(x.size(1))
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.04)
    best = torch.full((3,), float("inf"))
    keeper = [None] * 3
    epoch = [0] * 3
    order = torch.Generator().manual_seed(seed + 41)
    hist = []
    for e in range(steps):
        net.train()
        for idx in torch.randperm(n, generator=order).split(512):
            score = main_loss(net(x[idx]), y[idx], w[idx]).sum()
            opt.zero_grad(set_to_none=True)
            score.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
            opt.step()
        net.eval()
        with torch.no_grad():
            val = main_loss(net(x[n:m]), y[n:m], w[n:m])
            hist.append(val.tolist())
            for j in range(3):
                if val[j] < best[j]:
                    epoch[j] = e + 1
                    best[j] = val[j]
                    keeper[j] = {key: a.clone() for key, a in net.state_dict().items()}
        opt.param_groups[0]["lr"] = 0.0002 + 0.0009 * (1 + np.cos(np.pi * e / steps))
    pred = []
    with torch.no_grad():
        for j, span in enumerate([slice(0, 48), slice(48, 66), slice(66, 82)]):
            net.load_state_dict(keeper[j])
            pred.append(torch.cat([net(t)[:, span] for t in x[m:].split(1024)]))
    result = torch.cat(pred, 1)
    assert result.isfinite().all()
    return result.numpy(), dict(epochs=epoch, val=best.tolist(), curve=hist)


def run(k, arms, smoke=False, extra=None):
    torch.set_num_threads(1)
    groups = [10, 11, 12] if smoke else GROUPS
    n, m = (N * L, 2 * N * L) if smoke else (10 * N * L, 11 * N * L)
    data, y, w = targets(groups)
    tic = time.monotonic()
    for arm in arms:
        print("start", arm, flush=True)
        dst = OUT / f"read{k}-{arm}.npz"
        if dst.exists() and not smoke:
            continue
        x = inputs(arm, k, groups, extra=extra)
        results = []
        for seed in SEEDS[:1] if smoke else SEEDS:
            pred, details = fit(x, y, w, n, m, seed, steps=4 if smoke else 27)
            print(arm, seed, details["epochs"], details["val"], round(time.monotonic() - tic, 1), flush=True)
            results.append((pred, details))
        if not smoke:
            with dst.with_suffix(".tmp").open("wb") as h:
                np.savez(
                    h,
                    pred=np.stack([q.reshape(-1, L, 82) for q, _ in results]),
                    history=json.dumps([q for _, q in results]),
                )
            dst.with_suffix(".tmp").replace(dst)
    return data


def test():
    given = [10, 11, 12]
    for g in given:
        with np.load(OUT / f"survey{g}.npz") as data:
            for j in range(24):
                with np.load(OUT / f"native2/{g}-{j}.npz") as q:
                    assert np.max(abs(q["motion"] - data["step"][j])) < 0.00001
                    assert np.array_equal(q["action"][:-1], data["commands"][j])
                    assert np.array_equal(q["felt"][:, 3:], data["colours"][j, data["requested"][j]])
    run(2, ["belief", "one"], True)


if __name__ == "__main__":
    if sys.argv[1] == "test":
        test()
    else:
        run(int(sys.argv[1]), sys.argv[2:] or ["history", *FEATURES])
