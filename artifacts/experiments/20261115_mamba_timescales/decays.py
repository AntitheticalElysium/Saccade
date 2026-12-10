from pathlib import Path
import json
import argparse
import numpy as np
import lightgbm as lgb
from scipy.signal import lfilter
import torch

from . import cache as C

REG = Path("/tmp/saccade_temporal_teaching")

A = C.A
TAUS = (8, 32)
FITDIR = REG / "minimal"
IGNORE_TIME = False
BASIS = np.linalg.qr(np.random.default_rng(711).normal(size=(9, 2)))[0][:, :1].astype(
    np.float32
)
H = 8


def decoarse(x):
    # Nine contrast-normalized luminance samples. Smooth normalisation, no matching or event resets.
    w = x[..., :9].astype(np.float32)
    w = w - w.mean(-1, keepdims=True)
    span = np.sqrt(np.mean(w * w, axis=-1, keepdims=True) + 4**2)
    u = w / span
    return u if BASIS is None else u @ BASIS


def measures(x, action, steps, history):
    p = decoarse(x)
    t = len(p)
    vol = [x.astype(np.float32) / 255]
    g = (
        x[..., :9]
        .reshape(t, 3, 3, 3, 3, 9)
        .mean((2, 4, 5))
        .reshape(t, 9)
        .astype(np.float32)
        / 255
    )
    temporal = action[:, None] if IGNORE_TIME else np.stack([steps, action], -1)
    global_feat = np.concatenate([g, temporal.astype(np.float32)], -1)
    vol.append(np.broadcast_to(global_feat[:, None, :], (t, 81, global_feat.shape[-1])))
    old = np.maximum(0, np.arange(t)[:, None] - np.arange(H)[None, :])
    local = np.take(p, old, axis=0).transpose(0, 2, 1, 3)
    # The same measurements inside and outside the recent window.
    for tau in TAUS:
        a = np.float32(np.exp(-1.0 / tau))
        coeff = np.array([1 - a], np.float32)
        if history == "long":
            u = (
                lfilter(coeff, np.array([1.0, -a], np.float32), p - p[:1], axis=0)
                + p[:1]
            )
        else:
            w = (np.float32(1 - a) * a ** np.arange(H)).astype(np.float32)
            w[-1] += a**H
            u = np.einsum("tkhj,h->tkj", local, w)
        vol.append(u - p)
    return np.concatenate(vol, -1).astype(np.float32)


def feat(data, seed=19):
    X = {"short": [], "long": []}
    ys = []
    rng = np.random.default_rng(seed)
    for e in range(len(data["off"]) - 1):
        a, b = data["off"][e : e + 2]
        x = data["x"][a:b]
        action = data["action"][a:b]
        step = np.arange(b - a)
        dy = data["change"][a + 1 : b]
        take = rng.choice(dy.size, min(1200, dy.size), replace=False)
        ys.append(dy.ravel()[take])
        for who in X:
            f = measures(x, action, step, who)[:-1]
            X[who].append(f.reshape(-1, f.shape[-1])[take])
        if e % 120 == 0:
            print("features", e, flush=True)
    return {k: np.concatenate(v) for k, v in X.items()}, np.concatenate(ys)


def fit(data):
    x, y = feat(data)
    p = dict(
        objective="binary",
        learning_rate=0.09,
        num_leaves=63,
        min_data_in_leaf=75,
        num_threads=3,
        verbosity=-1,
        seed=121,
        deterministic=True,
        force_col_wise=True,
    )
    nets = {}
    for arm, z in x.items():
        net = lgb.train(p, lgb.Dataset(z, y), num_boost_round=200)
        net.save_model(FITDIR / f"{arm}.txt")
        nets[arm] = net
        print("fit", len(y), arm, flush=True)
    return nets


def evaluation(data, nets):
    with np.load(C.S.LABELS / "s0_dev_labels.npz") as f:
        L = dict(f)
    lo = np.r_[0, np.cumsum(L["ep_T"] + 1)]
    names = ("food", "drink", "energy", "repeat_sleep", "recovery")
    slots = [64, 65, 66, 66, 63]
    cols = [1, 2, 3, 3, 0]
    sg = np.array([-1, -1, -1, 1, 1])
    detail = []
    misc = []
    rng = np.random.default_rng(22)
    for j, e in enumerate(data["ep"]):
        a, b = data["off"][j : j + 2]
        x, act = data["x"][a:b], data["action"][a:b]
        sz = len(x) - 1
        ix = rng.choice(sz * 81, min(600, sz * 81), replace=False)
        u = []
        for arm in ("short", "long"):
            f = measures(x, act, np.arange(len(x)), arm)[:-1]
            p = (
                nets[arm]
                .predict(f[:, slots].reshape(-1, f.shape[-1]), num_threads=2)
                .reshape(-1, len(slots))
            )
            q = nets[arm].predict(f.reshape(-1, f.shape[-1])[ix], num_threads=2)
            u.append((p, q))
        misc.append(
            np.column_stack([data["change"][a + 1 : b].ravel()[ix], u[0][1], u[1][1]])
        )
        g = lo[e] + np.arange(sz)
        body = L["s_body"][g][:, cols].astype(np.int16)
        later = L["s_body"][g + 1][:, cols].astype(np.int16)
        sl = L["s_sleep"][g].astype(bool)
        paid = L["s_ach"][g, 15].astype(bool)
        avail = ~sl[:, None] & (body > 0)
        avail[:, 3] = sl & paid & (body[:, 3] < 9)
        avail[:, 4] = ~sl & (body[:, 4] < 9)
        hist = np.zeros_like(avail, bool)
        for t in range(H, sz):
            hist[t] = np.all(body[t - H + 1 : t + 1] == body[t], axis=0) & np.all(
                sl[t - H + 1 : t + 1] == sl[t]
            )
        y = (later - body) * sg > 0
        pastsleep = np.maximum.accumulate(sl)
        detail.append((np.full(len(g), e), avail, hist, y, u[0][0], u[1][0], pastsleep))
    ep, avail, hist, y, p, q, pastsleep = [np.concatenate(v, 0) for v in zip(*detail)]
    res = {}
    for j, n in enumerate(names):
        res[n] = {}
        for tag, s in [
            ("natural", avail[:, j]),
            ("steady", avail[:, j] & hist[:, j]),
            ("post_sleep", avail[:, j] & hist[:, j] & pastsleep),
        ]:
            yy = y[s, j]
            aa = p[s, j]
            bb = q[s, j]
            if not len(yy) or not yy.any():
                continue
            dx = np.where(yy, np.log(bb / aa), np.log((1 - bb) / (1 - aa)))
            _, inv = np.unique(ep[s], return_inverse=True)
            count_ep = inv.max() + 1
            bs = np.random.default_rng(19).integers(count_ep, size=(6000, count_ep))
            cnt = np.bincount(inv)[bs].sum(1)
            obs = np.bincount(inv, weights=dx)[bs].sum(1)
            res[n][tag] = dict(
                rows=int(s.sum()),
                drops=int(yy.sum()),
                ap=[A.ap(yy, a) for a in (aa, bb)],
                gain=[
                    float(dx.mean()),
                    *np.quantile(obs / cnt, [0.025, 0.975]).tolist(),
                ],
            )
    a = np.concatenate(misc)
    s = a[:, 0].astype(bool)
    res["screen_sample"] = {
        "rows": len(a),
        "loss": [
            float(np.mean(-np.where(s, np.log(b), np.log1p(-b)))) for b in a[:, 1:].T
        ],
    }
    return res


def pairs(nets):
    src = Path("artifacts/experiments")
    banks = {
        "food": (src / "20261108_full_frame_change/phase_bank.pt", 64),
        "energy": (src / "20261111_p1f5/readings/dissection/energy_bank.pt", 66),
    }
    rows = {}
    for name, (file, slot) in banks.items():
        z = []
        for row in torch.load(file, map_location="cpu", weights_only=False):
            i = row["end"]
            fs = [
                np.concatenate([row["prefix_frames"], r[: i + 1]])
                for r in row["frames"]
            ]
            assert np.array_equal(fs[0][-H:], fs[1][-H:])
            x = [C.features(f)[0] for f in fs]
            a = np.r_[row["prefix_actions"], np.zeros(i + 1)]
            s = np.arange(len(a))
            f = {k: np.stack([measures(v, a, s, k)[-1, slot] for v in x]) for k in nets}
            assert np.array_equal(f["short"][0], f["short"][1])
            pr = {k: nets[k].predict(d, num_threads=2) for k, d in f.items()}
            z.append([*pr["short"], *pr["long"]])
        z = np.array(z)
        d = z[:, -2] - z[:, -1]
        boot = np.random.default_rng(16).integers(len(d), size=(10000, len(d)))
        rows[name] = {
            "pairs": len(z),
            "positive": int((d > 0).sum()),
            "short": z[:, :2].mean(0).tolist(),
            "long": z[:, 2:].mean(0).tolist(),
            "contrast": [
                float(d.mean()),
                *np.quantile(d[boot].mean(1), [0.025, 0.975]).tolist(),
            ],
        }
    return rows


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--use-fitted", action="store_true")
    a.add_argument(
        "--profile",
        choices=("decays", "compact", "minimal", "no_time"),
        default="minimal",
    )
    args = a.parse_args()
    FITDIR = REG / args.profile
    FITDIR.mkdir(parents=True, exist_ok=True)
    IGNORE_TIME = args.profile == "no_time"
    if args.profile in ("compact", "decays"):
        TAUS = (4, 8, 16, 32, 64)
        BASIS = (
            np.linalg.qr(np.random.default_rng(711).normal(size=(9, 2)))[0].astype(
                np.float32
            )
            if args.profile == "compact"
            else None
        )
    torch.set_num_threads(1)
    with np.load(REG / "dev.npz") as f:
        dev = dict(f)
    if args.use_fitted:
        nets = {
            k: lgb.Booster(model_file=str(FITDIR / f"{k}.txt"))
            for k in ("short", "long")
        }
    else:
        with np.load(REG / "train.npz") as f:
            nets = fit(dict(f))
    res = dict(natural=evaluation(dev, nets), pairs=pairs(nets))
    print(json.dumps(res, indent=2), flush=True)
    (FITDIR / "results.json").write_text(json.dumps(res, indent=2))
