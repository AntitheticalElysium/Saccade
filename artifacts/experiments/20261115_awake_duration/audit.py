"""CPU test of duration-conditioned, label-free patch transition prediction."""

import argparse
from pathlib import Path
import json
import numpy as np
import lightgbm as lgb
import torch
from saccade import data as D
from saccade.eval import s1 as S

OUT = Path("/tmp/saccade_patch_duration")
NORMALIZED = False
H = 8
SLOTS = (64, 65, 66, 63)


def pool(frames):
    t = len(frames)
    a = frames.reshape(t, 9, 7, 9, 7, 3).transpose(0, 1, 3, 5, 2, 4).astype(np.float32)
    out = np.empty((t, 9, 9, 3, 3, 3), dtype=np.uint8)
    spans = ((0, 3), (2, 5), (4, 7))
    for i, (b, e) in enumerate(spans):
        for j, (left, right) in enumerate(spans):
            out[:, :, :, :, i, j] = np.rint(
                a[..., b:e, left:right].mean((-2, -1))
            ).astype(np.uint8)
    return out.reshape(t, 81, 27)


def signature(p):
    v = p.reshape(len(p), 81, 3, 9).astype(np.float32)
    lo = v.min(-1, keepdims=True)
    span = v.max(-1, keepdims=True) - lo
    return (
        np.rint(8 * (v - lo) / np.maximum(span, 1))
        .astype(np.uint8)
        .reshape(len(p), 81, 27)
    )


def bundle(raw, action):
    p = pool(raw)
    t = len(p)
    elapsed = np.arange(t)
    cur = np.diff(p.astype(np.int16), axis=0)
    changed = (cur != 0).any(-1)
    key = signature(p) if NORMALIZED else p
    reset = np.r_[np.ones((1, 81), bool), (key[1:] != key[:-1]).any(-1)]
    start = np.maximum.accumulate(np.where(reset, elapsed[:, None], 0), axis=0)
    age = elapsed[:, None] - start
    hist = age >= H - 1
    # The same statistic at two horizons. Global summaries are shared by both arms.
    v = (
        p.reshape(t, 3, 3, 3, 3, 3, 3, 3).mean(axis=(2, 4, 5, 6, 7)).reshape(t, 9)
        / 255.0
    )
    tb = np.stack([elapsed, action], -1)
    g = np.concatenate([v, tb], 1)
    lag = (
        np.abs(
            np.diff(
                p[np.maximum(0, elapsed[:, None] - np.arange(H)[None, :])].astype(
                    np.float32
                ),
                axis=1,
            )
        )
        .mean(-1)
        .transpose(0, 2, 1)
    )
    # The last feature is the only one clipped in the short-history arm.
    X = np.concatenate(
        [
            p.astype(np.float32) / 255.0,
            np.broadcast_to(g[:, None, :], (t, 81, g.shape[1])),
            lag / 255.0,
            age[..., None],
        ],
        -1,
    ).astype(np.float32)
    return X[:-1], changed, hist[:-1]


def get_data():
    rng = np.random.default_rng(617)
    with np.load(S.LABELS / "s0_train_labels.npz") as f:
        L = {k: f[k] for k in ("ep_shard", "ep_slot", "ep_T")}
    eps = S.episodes(L)
    ii = np.sort(rng.choice(len(eps), 480, replace=False))
    xs, ys = [], []
    for j, e in enumerate(ii):
        ep = eps[e]
        f = D.RP.episode_fields(ep.shard, ep.slot)
        a = np.r_[f["actions_taken"].numpy(), 0]
        X, y, _ = bundle(f["observations"].numpy(), a)
        # Sample ordinary transitions and cells, uniformly, before inspecting target.
        ind = rng.choice(y.size, min(2400, y.size), replace=False)
        xs.append(X.reshape(-1, X.shape[-1])[ind])
        ys.append(y.reshape(-1)[ind])
        if j % 90 == 0:
            print("build train", j, flush=True)
    x = np.concatenate(xs)
    y = np.concatenate(ys)
    np.savez(OUT / "train.npz", x=x, y=y)
    return x, y


def fit(x, y, policy):
    xx = x.copy()
    if policy == "short":
        xx[:, -1] = np.minimum(xx[:, -1], H - 1)
    p = dict(
        objective="binary",
        learning_rate=0.09,
        num_leaves=63,
        min_data_in_leaf=70,
        feature_fraction=1.0,
        num_threads=3,
        verbosity=-1,
        seed=619,
        deterministic=True,
        force_col_wise=True,
    )
    return lgb.train(p, lgb.Dataset(xx, y), num_boost_round=190)


def assemble():
    # Labels are read only for this held-out analysis.
    with np.load(S.LABELS / "s0_dev_labels.npz") as f:
        L = dict(f)
    with np.load(
        "artifacts/experiments/20261107_f4_followups/readings/counters_dev.npz"
    ) as f:
        phase = {k: f[k] for k in ("hunger", "thirst", "fatigue", "recover")}
    eps = S.episodes(L)
    # Held-out episodes only. For each, keep all origins and its four analysis cells.
    ix = np.arange(4, len(eps), 5)
    off = np.r_[0, np.cumsum(L["ep_T"] + 1)]
    xs, ys, hh, meta = [], [], [], []
    for j, e in enumerate(ix):
        ep = eps[e]
        f = D.RP.episode_fields(ep.shard, ep.slot)
        a = np.r_[f["actions_taken"].numpy(), 0]
        X, y, h = bundle(f["observations"].numpy(), a)
        g = np.arange(off[e], off[e + 1] - 1)
        xs.append(X[:, SLOTS])
        ys.append(y[:, SLOTS])
        hh.append(h[:, SLOTS])
        m = np.column_stack(
            [
                np.full(len(g), e),
                np.arange(len(g)),
                a[:-1],
                L["s_sleep"][g],
                L["s_sleep"][g + 1],
                L["s_ach"][g, 15],
                L["s_body"][g],
                L["s_body"][g + 1],
                *(phase[k][g] for k in ("hunger", "thirst", "fatigue", "recover")),
                L["s_light"][g],
            ]
        )
        meta.append(m)
        if j % 90 == 0:
            print("build dev", j, flush=True)
    out = (
        np.concatenate(xs),
        np.concatenate(ys),
        np.concatenate(hh),
        np.concatenate(meta),
    )
    np.savez(OUT / "dev.npz", x=out[0], y=out[1], hist=out[2], meta=out[3])
    return out


def ap(y, p):
    idx = np.argsort(-p, kind="stable")
    s = p[idx]
    y = y[idx]
    ends = np.r_[np.flatnonzero(s[:-1] != s[1:]), len(s) - 1]
    tp = np.cumsum(y)[ends]
    return (
        float((tp / (ends + 1) * np.diff(np.r_[0, tp])).sum() / y.sum())
        if y.sum()
        else None
    )


def paired(short, long):
    P = Path("artifacts/experiments")
    bank = [
        ("food", P / "20261108_full_frame_change/phase_bank.pt", 64),
        ("energy", P / "20261111_p1f5/readings/dissection/energy_bank.pt", 66),
        ("recovery", P / "20261111_p1f5/readings/dissection/recovery_bank.pt", 63),
    ]
    out = {}
    for name, file, cell in bank:
        a = []
        for r in torch.load(file, weights_only=False, map_location="cpu"):
            q = r["end"]
            fr = r["frames"]
            # Start with the known common observed prefix, then the branch's visual history.
            feats = []
            for branch in range(2):
                f = np.concatenate([r["prefix_frames"], fr[branch, : q + 2]])
                act = np.r_[r["prefix_actions"], np.zeros(q + 2)]
                x, _, _ = bundle(f, act)
                feats.append(x[-1, cell])
            f = np.stack(feats)
            sx = f.copy()
            sx[:, -1] = np.minimum(sx[:, -1], H - 1)
            assert np.array_equal(sx[0], sx[1])
            a.append([r["e"], *f[:, -1], *short.predict(sx), *long.predict(f)])
        a = np.asarray(a)
        delta = a[:, -2] - a[:, -1]
        rng = np.random.default_rng(18)
        b = delta[rng.integers(len(delta), size=(10000, len(delta)))].mean(1)
        out[name] = {
            "n": len(a),
            "short": a[:, 3:5].mean(0).tolist(),
            "long": a[:, 5:7].mean(0).tolist(),
            "delta": [float(delta.mean()), *np.quantile(b, [0.025, 0.975]).tolist()],
            "age_means": a[:, 1:3].mean(0).tolist(),
            "positive_pairs": int((delta > 0).sum()),
            "rows": a.tolist(),
        }
    return out


def main():
    if (OUT / "train.npz").exists():
        with np.load(OUT / "train.npz") as cached:
            x, y = cached["x"], cached["y"]
    else:
        x, y = get_data()
    if (OUT / "dev.npz").exists():
        with np.load(OUT / "dev.npz") as cached:
            v, target, stable, meta = (cached[k] for k in ("x", "y", "hist", "meta"))
    else:
        v, target, stable, meta = assemble()
    print("fit", len(y), float(y.mean()), flush=True)
    sh = fit(x, y, "short")
    sh.save_model(OUT / "short.txt")
    lo = fit(x, y, "full")
    lo.save_model(OUT / "full.txt")
    sc = v.copy()
    sc[:, :, -1] = np.minimum(sc[:, :, -1], H - 1)
    p0 = sh.predict(sc.reshape(-1, v.shape[-1])).reshape(target.shape)
    p1 = lo.predict(v.reshape(-1, v.shape[-1])).reshape(target.shape)
    episodes, age, action, sleep, nextsleep, paid = meta.T[:6]
    cur, nxt = meta[:, 6:10], meta[:, 10:14]
    n = cur[:, [1, 2, 3, 0]]
    diff = nxt[:, [1, 2, 3, 0]] - n
    loop = ~sleep.astype(bool)
    post = np.zeros(len(meta), bool)
    for e in np.unique(episodes):
        ix = episodes == e
        post[ix] = np.maximum.accumulate(sleep[ix]).astype(bool)
    outcomes = [
        diff[:, 0] < 0,
        diff[:, 1] < 0,
        diff[:, 2] < 0,
        diff[:, 2] > 0,
        diff[:, 3] > 0,
    ]
    indices = [0, 1, 2, 2, 3]
    masks = [loop & (n[:, i] > 0) for i in range(3)] + [
        sleep.astype(bool) & (n[:, 2] < 9),
        loop & (n[:, 3] < 9),
    ]
    names = ("food", "drink", "energy", "asleep_rise", "recovery")
    res = {}
    for name, col, m, z in zip(names, indices, masks, outcomes):
        res[name] = {}
        for tag, sel in [
            ("natural", m),
            ("steady", m & stable[:, col]),
            ("steady_after_sleep", m & stable[:, col] & post),
            ("steady_after_achievement", m & stable[:, col] & (paid > 0)),
        ]:
            if not (np.any(sel) and z[sel].sum()):
                continue
            t = target[sel, col]
            actual = z[sel]
            aa = p0[sel, col]
            bb = p1[sel, col]

            def cross(y, p):
                return -np.where(y, np.log(p), np.log1p(-p))

            dl = cross(actual, aa) - cross(actual, bb)
            eps, idx = np.unique(episodes[sel], return_inverse=True)
            boots = np.random.default_rng(55).integers(len(eps), size=(5000, len(eps)))
            count = np.bincount(idx)[boots].sum(1)
            agg = np.bincount(idx, weights=dl)[boots].sum(1)
            res[name][tag] = {
                "rows": int(sel.sum()),
                "positives": int(actual.sum()),
                "visual_event_precision": float(actual[t].mean()),
                "visual_event_recall": float(t[actual].mean()),
                "apis": [ap(actual, aa), ap(actual, bb)],
                "nll_gain": [
                    float(dl.mean()),
                    *np.quantile(agg / count, [0.025, 0.975]).tolist(),
                ],
                "event_vs_else": [
                    [float(p[actual].mean()), float(p[~actual].mean())]
                    for p in (aa, bb)
                ],
            }
    out = {
        "training_n": len(y),
        "training_change_rate": float(y.mean()),
        "dev": res,
        "pairs": paired(sh, lo),
    }
    print(json.dumps(out, indent=2), flush=True)
    (OUT / "result.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--normalized",
        action="store_true",
        help="track contrast-normalized patch appearance",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="use a separate cache for each appearance key",
    )
    args = parser.parse_args()
    NORMALIZED = args.normalized
    OUT = args.out
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    main()
