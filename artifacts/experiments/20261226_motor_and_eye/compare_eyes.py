"""Read-only tests of the utility of a pre-crop message. No gradients into Saccade."""

from pathlib import Path
import argparse, json, sys, time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.special import softmax

D = Path(__file__).resolve().parent
sys.path.insert(0, str(D.parent / "20261226_memory_review"))
from paired import estimate

R = D / "run"
SOURCES = ["image", "belief", "task", "forecast", "intention", "mean", "task+intention", "task+belief"]


def load(name):
    samples = []
    raw = Path.home() / ".cache/saccade_runs/20261223_maze_judge/raw"
    files = sorted((R / ("rank_" + name)).glob("*.npz"))
    for path in files:
        q = dict(np.load(path))
        g, j = q.pop("source")
        with np.load(raw / f"raw-{g:05d}.npz") as lab:
            t = q["id"][:, 1].astype(int)
            goal = q["requested"].astype(int)
            if name == "fit":
                with np.load(R / "masks" / f"{g}_{j}.npz") as m:
                    np.testing.assert_array_equal(t, m["t"])
                    pix = m["shown"]
            else:
                pix = lab[f"{j}_shown"][t]
            assert np.allclose(lab[f"{j}_colours"][goal], q["goal"])
        a = pix[:, None] == goal[:, :, None, None] + 1
        z = a.reshape(*a.shape[:2], 9, 7, 9, 7).sum((3, 5))
        loc = np.lib.stride_tricks.sliding_window_view(z, (3, 3), axis=(-2, -1)).sum((-2, -1))
        q["cover"] = loc.reshape(*a.shape[:2], 49) / 441.0
        q["gt_pixels"] = a.sum((-2, -1))
        q["episode"] = np.broadcast_to([g, j], (len(t), 2))
        samples.append(q)
    return {k: np.concatenate([a[k] for a in samples]) for k in samples[0]}


def messages(q):
    n, g = q["score"].shape[:2]
    return dict(
        image=np.ones((n, g, 1)),
        belief=np.broadcast_to(q["belief"][:, None, :], (n, g, q["belief"].shape[-1])),
        task=q["goal"],
        forecast=softmax(q["logits"], axis=-1),
        intention=q["plan"][:, :, 0].astype(float),
        mean=q["plan"].astype(float).mean(2),
    )


def encoded(train, test):
    out = {}
    for j, k in enumerate(train):
        a, b = train[k][:, 0].astype(float), test[k].astype(float)
        mean = a.mean(0)
        std = a.std(0).clip(min=0.001)
        n = a.shape[-1]
        basis = np.linalg.qr(np.random.default_rng(313 + j).standard_normal((256, n)))[0].T if n < 256 else np.eye(256)

        def prep(z):
            u = torch.from_numpy((np.clip((z - mean) / std, -8, 8) @ basis).astype("f"))
            return F.normalize(u, dim=-1) * 16.0

        out[k] = (prep(a), prep(b))
    return out


def code(features, arm, split, other=False):
    cols = arm.split("+")
    limbs = []
    for j, n in enumerate(cols if len(cols) > 1 else cols * 2):
        u = features[n][split]
        if split == 1:
            if other == "swap" or (other == "plan" and n == "intention") or (other == "task" and n == "task"):
                u = u.flip(1)
        limbs.append(u)
    return torch.cat(limbs, -1)


class Rank(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.win = nn.Sequential(nn.Linear(512, 64), nn.GELU())
        self.message = nn.Linear(512, 64, bias=False)
        self.raw = nn.Linear(64, channels, bias=False)
        self.match = nn.Linear(64, channels, bias=False)

    def forward(self, feat, z):
        w = self.win(feat)
        a = self.raw(w)
        return a[:, None] + self.match(w[:, None] * self.message(z)[:, :, None])


def learn(y, features, arm, x, xt, seed, epochs=24):
    torch.manual_seed(seed)
    net = Rank(y.shape[-1])
    opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.01)
    q = code(features, arm, 0)[:, None]
    centered = y - y.mean(1, keepdim=True)
    scale = centered.square().mean((0, 1)).sqrt().clamp_min(0.00001)
    target = centered / scale
    order = torch.Generator().manual_seed(seed + 17)
    for t in range(epochs):
        for p in opt.param_groups:
            p["lr"] = 0.001 * (0.55 + 0.45 * np.cos(np.pi * t / epochs))
        for ix in torch.randperm(len(x), generator=order).split(64):
            pred = net(x[ix], q[ix])[:, 0]
            err = pred - pred.mean(1, keepdim=True) - target[ix]
            loss = err.square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
    net.eval()

    def run(m):
        z = code(features, arm, 1, m)
        with torch.no_grad():
            if arm in ["image", "belief"]:
                assert torch.equal(z[:, 0], z[:, 1])
                # Identical pre-crop packets are one query. Do not let a
                # reduction-order tie break advertise an instruction.
                same = torch.cat([net(w, v[:, :1]) for w, v in zip(xt.split(48), z.split(48))])
                return same.expand(-1, 2, -1, -1).numpy()
            return torch.cat([net(w, v) for w, v in zip(xt.split(48), z.split(48))]).numpy()

    pred = run(False)
    if arm == "image" or arm == "belief":
        assert np.array_equal(pred[:, 0], pred[:, 1])
    out = dict(right=pred, swap=pred[:, ::-1])
    if arm == "task+intention":
        out.update(plan=run("plan"), task=run("task"))
    return out


def bootstrap(a, ids):
    return estimate(a.reshape(len(ids), -1).T, ids)


def controls(fit, test, features):
    from scipy.linalg import solve

    a, b = messages(fit), messages(test)
    out = {}
    yy = fit["goal"][:, 0].astype(float)
    choice = fit["actions"][:, 0].astype(int)
    target = np.column_stack([yy, np.eye(6)[choice]])
    for tag in ("belief", "forecast", "intention", "mean", "task"):
        xx = a[tag][:, 0].astype(float)
        xt = b[tag].astype(float)
        mu, sig = xx.mean(0), xx.std(0).clip(min=1e-4)
        x = (xx - mu) / sig
        z = (xt - mu) / sig
        w = solve(x.T @ x + len(x) * 0.05 * np.eye(x.shape[1]), x.T @ (target - target.mean(0)), assume_a="pos")
        scores = z @ w + target.mean(0)
        d = np.linalg.norm(scores[:, :, :3] - test["goal"], axis=-1)
        alt = np.linalg.norm(scores[:, :, :3] - test["goal"][:, ::-1], axis=-1)
        pred = scores[:, :, 3:].argmax(-1)
        success = pred == test["actions"]
        out[tag] = {}
        for mode in (0, 1, 2):
            match = test["id"][:, 2] == mode
            n = test["id"][match, 0]
            results = np.stack(
                [((alt > d) * 1.0 + 0.5 * (alt == d)).mean(-1), success.mean(-1), success.all(-1), pred[:, 0] != pred[:, 1]], 1
            )
            out[tag][mode] = bootstrap(results[match], n)
    return out


def compute(fit, test, seedset, epochs):
    fmt = lambda x: torch.from_numpy(x.astype("f"))
    x = fmt(fit["features"])
    xt = fmt(test["features"])
    mu = x.mean((0, 1))
    sd = x.std((0, 1)).clamp_min(0.02)
    x, xt = (x - mu) / sd, (xt - mu) / sd
    features = encoded(messages(fit), messages(test))
    check = controls(fit, test, features)
    print("decode", [(k, round(v[0][0][0], 3)) for k, v in check.items()], flush=True)
    result = {}
    for arm in SOURCES:
        tic = time.time()
        estimates = []
        for seed in seedset:
            # Three distinct fits; supervised positive control and motor utility cannot change the two predictive terms.
            obj = learn(fmt(fit["target"][:, 0]), features, arm, x, xt, seed, epochs)
            act = learn(fmt(fit["score"][:, 0, :, None]), features, arm, x, xt, seed + 500, epochs)
            pixel = learn(fmt(fit["cover"][:, 0, :, None]), features, arm, x, xt, seed + 900, epochs)
            estimates.append({tag: np.concatenate([obj[tag], act[tag], pixel[tag]], -1) for tag in obj})
        result[arm] = {tag: np.stack([r[tag] for r in estimates]) for tag in estimates[0]}
        print(arm, round(time.time() - tic, 1), flush=True)
    return result, check


def analyze(tape, fits):
    out = {}
    y = np.concatenate([tape["target"], tape["score"][..., None], tape["cover"][..., None]], -1).astype(float)
    tags = ["outcome", "next_visual", "command", "cover"]
    nms = ["allocation_" + q for q in tags] + ["corr_action", "tv", "switch"]
    select = dict(redraw=tape["id"][:, 2] == 0, visible=tape["id"][:, 2] == 1, hidden=tape["id"][:, 2] == 2)
    available = tape["gt_pixels"] >= 25
    select["visible_correct"] = (tape["id"][:, 2] == 1) & available.any(-1)
    for method in ["predictive", "command", "mixed", "coverage"]:
        result = out[method] = {}

        def policy(a):
            pred = a.astype(float)
            if method == "predictive":
                score = pred[..., :2].sum(-1)
            elif method == "command":
                score = pred[..., 2]
            elif method == "mixed":
                score = (pred[..., :2].sum(-1) + 0.5 * pred[..., 2]) / 1.25
            elif method == "coverage":
                score = pred[..., 3]
            return softmax(score / 0.125, axis=-1)

        data = {}
        for source, f in fits.items():
            correct = policy(f["right"])
            swapped = correct[:, :, ::-1]
            effect = lambda p: np.sum((p - 1 / 49)[..., None] * y[None], axis=3)
            value = effect(correct)
            corp = effect(swapped)
            pred = f["right"][..., 2]
            target = y[None, ..., 2]
            ctr = lambda a: a - a.mean(-1, keepdims=True)
            den = lambda u: np.linalg.norm(u, axis=-1)
            corr = (ctr(pred) * ctr(target)).sum(-1) / (den(ctr(pred)) * den(ctr(target))).clip(min=1e-12)
            spec = np.stack([corr, 0.5 * np.abs(correct - swapped).sum(-1), correct.argmax(-1) != swapped.argmax(-1)], -1)
            data[source] = dict(v=np.concatenate([value, spec], -1), swap=value - corp)
            for tag in ("task", "plan"):
                if tag in f:
                    data[source][tag] = value - effect(policy(f[tag]))
        for panel, sel in select.items():
            ids = tape["id"][sel, 0]
            if not len(ids):
                continue
            res = result[panel] = dict(n=int(sel.sum()), worlds=int(len(np.unique(ids))), arms={})
            for source, raw in data.items():
                rep = res["arms"][source] = {}
                for tag in [*raw, "versus_task", "versus_image"]:
                    z = raw[tag] if tag in raw else raw["v"] - data[tag[7:]]["v"]
                    sub = z[:, sel]
                    values = sub.mean(2)
                    if panel == "visible_correct":
                        weights = available[sel].astype(float)
                        values = (sub * weights[None, :, :, None]).sum(2) / weights.sum(1)[None, :, None]
                    stats = bootstrap(values.mean(0), ids)
                    rep[tag] = dict(zip(nms, stats))
                    rep[tag + "_seeds"] = values.mean(1).tolist()
    return out


if __name__ == "__main__":
    torch.set_num_threads(1)
    a = argparse.ArgumentParser()
    a.add_argument("--fit", type=int, default=512)
    a.add_argument("--smoke", action="store_true")
    args = a.parse_args()
    fit, test = load("fit"), load("test")
    fa, ta = set(map(tuple, fit["episode"])), set(map(tuple, test["episode"]))
    assert not fa & ta
    if not args.smoke:
        assert len(fa) == args.fit and len(test["id"]) == 332
    summary = dict(fit_sites=len(fit["id"]), fit_maps=len(fa), held=len(test["id"]), test_maps=len(ta), checks={})
    for tag, data in [("fit", fit), ("test", test)]:
        q = data["checks"]
        summary["checks"][tag] = dict(worst=q.max(0), mean=q.mean(0), q99=np.quantile(q, 0.99, axis=0))
        assert np.isfinite(q).all() and q[:, 3].mean() > 0.96
        print(tag, summary["checks"][tag])
    fits, check = compute(fit, test, [7136] if args.smoke else [7136, 7137, 7138], 2 if args.smoke else 24)
    summary.update(scores=analyze(test, fits), decoding=check)
    tag = "rank_smoke" if args.smoke else "ranking"
    (D / (tag + ".json")).write_text(json.dumps(summary, indent=1, default=lambda x: x.tolist(), allow_nan=False) + "\n")
    np.savez_compressed(R / (tag + ".npz"), **{a + "_" + k: v for a, r in fits.items() for k, v in r.items()})
