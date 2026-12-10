from pathlib import Path
import json
import numpy as np
import torch
from torch import nn
from scipy.signal import lfilter
import lightgbm as lgb
from saccade import chooser as CH, model as M

from . import cache as C, decays as D

REG = Path("/tmp/saccade_temporal_teaching")
OUT = REG / "native/grounded"
OUT.mkdir(parents=True, exist_ok=True)

PROJ = np.linalg.qr(np.random.default_rng(711).normal(size=(9, 2)))[0][:, :1].astype(
    np.float32
)
TAUS = (8, 32)
H = 8


def stack(data, e):
    lo, hi = data["off"][e : e + 2]
    p = data["p"][lo:hi].astype(np.float32)
    v = data["v"][lo:hi]
    return np.concatenate(
        [p, np.broadcast_to(v[:, None, :], (len(p), 81, v.shape[-1]))], -1
    )


def samples(data, raw):
    rng = np.random.default_rng(801)
    ids = {e: i for i, e in enumerate(raw["ep"])}
    out = []
    for i, e in enumerate(data["ep"]):
        x = stack(data, i)
        j = ids[e]
        a, b = raw["off"][j : j + 2]
        y = (D.decoarse(raw["x"][a:b]) @ PROJ)[..., 0]
        assert len(x) == len(y)
        z = rng.choice((len(x) - 1) * 81, min(2400, (len(x) - 1) * 81), replace=False)
        out.append(
            (
                x[1:].reshape(-1, 24)[z],
                x[:-1].reshape(-1, 24)[z],
                y[1:].ravel()[z],
                y[:-1].ravel()[z],
            )
        )
    return tuple(torch.from_numpy(np.concatenate(z)) for z in zip(*out))


def write(x, prev, y, q):
    torch.manual_seed(8)
    net = nn.Sequential(
        nn.Linear(24, 64), nn.GELU(), nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 1)
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.001)
    rng = np.random.default_rng(846)
    for epoch in range(8):
        rnd = rng.permutation(len(x))
        for i in range(0, len(x), 2048):
            b = rnd[i : i + 2048]
            p0, p1 = net(prev[b])[:, 0], net(x[b])[:, 0]
            loss = ((p0 - q[b]).square().mean() + (p1 - y[b]).square().mean()) * 0.5 + (
                p1 - p0 - y[b] + q[b]
            ).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        print("write", epoch + 1, float(loss.detach()), flush=True)
    return net.eval()


def feat(x, key, act, mode):
    t = len(x)
    past = np.maximum(0, np.arange(t)[:, None] - np.array([0, 1, 3, 7])[None, :])
    block = x[past, :, :16].transpose(0, 2, 1, 3).reshape(t, 81, -1)
    out = [block, x[:, :, 16:], np.broadcast_to(act[:, None, None], (t, 81, 1))]
    step = np.arange(t)
    for tau in TAUS:
        a = np.float32(np.exp(-1 / tau))
        if mode == "long":
            y = (
                lfilter(
                    np.array([1 - a], np.float32),
                    np.array([1, -a], np.float32),
                    key - key[:1],
                    axis=0,
                )
                + key[:1]
            )
        else:
            w = ((1 - a) * a ** np.arange(H)).astype(np.float32)
            w[-1] += a**H
            y = np.einsum(
                "h,thk->tk",
                w,
                key[np.maximum(0, step[:, None] - np.arange(H)[None, :])],
            )
        out.append((y - key)[..., None])
    return np.concatenate(out, -1)


@torch.no_grad()
def compute(net, x):
    return net(torch.from_numpy(x)).numpy()[..., 0]


def main():
    torch.set_num_threads(2)
    with np.load(REG / "native/train.npz") as f:
        train = dict(f)
    with np.load(REG / "train.npz") as f:
        data = {k: f[k] for k in ("x", "ep", "off")}
    net = write(*samples(train, data))
    both = {"short": [], "long": []}
    ys = []
    rng = np.random.default_rng(91)
    for j, e in enumerate(train["ep"]):
        a, b = train["off"][j : j + 2]
        x = stack(train, j)
        key = compute(net, x)
        q = train["change"][a + 1 : b]
        pick = rng.choice(q.size, min(1700, q.size), replace=False)
        ys.append(q.ravel()[pick])
        for mode in both:
            f = feat(x, key, train["action"][a:b], mode)[:-1]
            both[mode].append(f.reshape(-1, f.shape[-1])[pick])
    yy = np.concatenate(ys)
    cfg = dict(
        objective="binary",
        num_threads=3,
        learning_rate=0.085,
        verbosity=-1,
        num_leaves=63,
        min_data_in_leaf=70,
        deterministic=True,
        force_col_wise=True,
        seed=121,
    )
    heads = {
        k: lgb.train(cfg, lgb.Dataset(np.concatenate(z), yy), num_boost_round=210)
        for k, z in both.items()
    }
    with np.load(C.S.LABELS / "s0_dev_labels.npz") as f:
        L = dict(f)
    off = np.r_[0, np.cumsum(L["ep_T"] + 1)]
    slots = [64, 65, 66]
    rows = []
    with np.load(REG / "native/dev.npz") as f:
        dev = dict(f)
    for j, e in enumerate(dev["ep"]):
        a, b = dev["off"][j : j + 2]
        x = stack(dev, j)
        key = compute(net, x)
        g = np.arange(off[e], off[e + 1] - 1)
        body = L["s_body"][g][:, 1:4].astype(int)
        fut = L["s_body"][g + 1][:, 1:4].astype(int)
        sl = L["s_sleep"][g].astype(bool)
        view = np.maximum.accumulate(sl)
        idem = np.zeros(body.shape, bool)
        for i in range(8, len(g)):
            idem[i] = np.all(body[i - 7 : i + 1] == body[i], axis=0) & np.all(
                ~sl[i - 7 : i + 1]
            )
        keep = idem & (body > 0) & view[:, None]
        z = []
        for name, head in heads.items():
            v = feat(x, key, dev["action"][a:b], name)[:-1, slots]
            z.append(
                head.predict(v.reshape(-1, v.shape[-1]), num_threads=2).reshape(-1, 3)
            )
        rows.append((keep, fut < body, z[0], z[1], np.full(len(g), e)))
    keep, y, p, q, epi = (np.concatenate(z) for z in zip(*rows))
    res = {}
    for i, name in enumerate(("food", "drink", "energy")):
        j = keep[:, i]
        f = y[j, i]
        a, b = p[j, i], q[j, i]
        d = np.where(f, np.log(b / a), np.log((1 - b) / (1 - a)))
        _, key = np.unique(epi[j], return_inverse=True)
        e = len(np.unique(key))
        ix = np.random.default_rng(16).integers(e, size=(6000, e))
        m = np.bincount(key)[ix].sum(1)
        n = np.bincount(key, weights=d)[ix].sum(1)
        res[name] = dict(
            rows=int(j.sum()),
            positives=int(f.sum()),
            ap=[D.A.ap(f, x) for x in (a, b)],
            delta=[float(d.mean()), *np.quantile(n / m, [0.025, 0.975]).tolist()],
        )
    ck = torch.load(
        "artifacts/experiments/20261113_p1f6/run/ckpt_10.pt",
        map_location="cpu",
        weights_only=False,
        mmap=True,
    )
    model = M.M0(ck["cfg"])
    model.load_state_dict(ck["model"])
    model.eval()
    root = Path("artifacts/experiments")
    pairs = {}
    with torch.no_grad():
        for k, fn, slot in [
            ("food", root / "20261108_full_frame_change/phase_bank.pt", 64),
            ("energy", root / "20261111_p1f5/readings/dissection/energy_bank.pt", 66),
        ]:
            d = []
            for row in torch.load(fn, map_location="cpu", weights_only=False):
                n = row["end"]
                a = np.r_[row["prefix_actions"], np.zeros(n + 1, np.int64)]
                raw = np.stack(
                    [
                        np.concatenate([row["prefix_frames"], b[: n + 1]])
                        for b in row["frames"]
                    ]
                )
                assert np.array_equal(raw[0, -8:], raw[1, -8:])
                p, v = CH.coarse(model.perception, torch.from_numpy(raw))
                xx = [
                    np.concatenate(
                        [
                            q.numpy().astype(np.float16).astype(np.float32),
                            np.broadcast_to(w.numpy()[:, None, :], (len(a), 81, 8)),
                        ],
                        -1,
                    )
                    for q, w in zip(p, v)
                ]
                yy = []
                for name, head in heads.items():
                    r = np.stack(
                        [feat(u, compute(net, u), a, name)[-1, slot] for u in xx]
                    )
                    if name == "short":
                        assert np.allclose(r[0], r[1], rtol=1e-6, atol=1e-7)
                    yy.extend(head.predict(r, num_threads=2))
                d.append(yy)
            d = np.stack(d)
            gap = d[:, 2] - d[:, 3]
            ii = np.random.default_rng(50).integers(len(d), size=(10000, len(d)))
            pairs[k] = dict(
                n=len(d),
                sign=int((gap > 0).sum()),
                short=d[:, :2].mean(0).tolist(),
                long=d[:, 2:].mean(0).tolist(),
                gap=[
                    float(gap.mean()),
                    *np.quantile(gap[ii].mean(1), [0.025, 0.975]).tolist(),
                ],
            )
    out = dict(clocks=res, pairs=pairs)
    print(json.dumps(out, indent=2), flush=True)
    (OUT / "results.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
