"""Episode-paired summaries and held-out counter readers for probe.py."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_softmax


def fit_probabilities(train, y, test, classes):
    train = np.column_stack((train, np.ones(len(train))))
    test = np.column_stack((test, np.ones(len(test))))
    index = np.searchsorted(classes, y)
    target = np.eye(len(classes))[index]
    n, width = train.shape
    penalty = 1 / (0.03 * n)

    def loss(vec):
        w = vec.reshape(width, len(classes))
        logprob = log_softmax(train @ w, axis=-1)
        nll = -logprob[np.arange(n), index].mean()
        g = train.T @ (np.exp(logprob) - target) / n
        g[:-1] += penalty * w[:-1]
        return nll + 0.5 * penalty * np.square(w[:-1]).sum(), g.ravel()

    fit = minimize(loss, np.zeros(width * len(classes)), jac=True, method="L-BFGS-B",
                   options={"maxiter": 400})
    if not fit.success:
        raise RuntimeError(fit.message)
    return np.exp(log_softmax(test @ fit.x.reshape(width, len(classes)), axis=-1))


def counter_scores(z, masks):
    """Use the same reader for the fine and blurred branches in each fold."""
    e = z["ep"]
    y = np.clip(z["labels_t"], 0, 9).astype(int)
    rng = np.random.default_rng(120316)
    all_episodes = np.unique(e[masks])
    folds = np.array_split(rng.permutation(all_episodes), min(4, len(all_episodes)))
    result = {}
    for key, (f, b) in {"corrected": ("corrected_f", "corrected_b"), "prelook": ("bf", "bb")}.items():
        x = np.stack([z[f], z[b]], axis=1).astype(np.float64)
        nll = np.full((len(e), 2, 3), np.nan)
        acc = nll.copy()
        majority = np.full(len(e), np.nan)
        for fold in folds:
            test = masks & np.isin(e, fold)
            train = masks & ~test
            tx = x[train].reshape(-1, x.shape[-1])
            norm = tx.std(0).clip(min=1e-5)
            mu = tx.mean(0)
            vx = (x[test].reshape(-1, x.shape[-1]) - mu) / norm
            truth = np.repeat(y[test], 2, axis=0)
            scores = np.empty((*truth.shape, 2))
            base = []
            for cell in range(3):
                response = np.repeat(y[train, cell], 2)
                cls, count = np.unique(response, return_counts=True)
                base.append(y[test, cell] == cls[count.argmax()])
                if len(cls) > 1:
                    model_prob = fit_probabilities((tx - mu) / norm, response, vx, cls)
                else:
                    model_prob = np.ones((len(vx), 1))
                prob = np.full((len(vx), 10), 1e-8)
                prob[:, cls] = model_prob.clip(min=1e-8)
                scores[:, cell, 0] = -np.log(prob[np.arange(len(vx)), truth[:, cell]])
                scores[:, cell, 1] = prob.argmax(1) == truth[:, cell]
            nll[test] = scores[:, :, 0].reshape(-1, 2, 3)
            acc[test] = scores[:, :, 1].reshape(-1, 2, 3)
            majority[test] = np.mean(base, axis=0)
        result[key] = dict(nll=nll, acc=acc, majority=majority)
    return result


class Panel:
    def __init__(self, episodes):
        ids, self.index = np.unique(episodes, return_inverse=True)
        self.draws = np.random.default_rng(120318).integers(len(ids), size=(5000, len(ids)))
        self.n = len(ids)

    def ratio(self, a, b, mask):
        a, b = (np.bincount(self.index[mask], v[mask], self.n) for v in (a, b))
        sums_a, sums_b = a[self.draws].sum(1), b[self.draws].sum(1)
        draws = sums_a[sums_b > 0] / sums_b[sums_b > 0]
        if not len(draws) or b.sum() <= 0:
            return None
        return [float(a.sum() / b.sum()), *np.quantile(draws, [.025, .975]).tolist()]

    def mean(self, a, mask):
        return self.ratio(a, np.ones(len(a)), mask)

    def paired(self, a, b, mask):
        mask = mask & np.isfinite(a) & np.isfinite(b)
        if not mask.any():
            return None
        return dict(n=int(mask.sum()), fine=float(a[mask].mean()), blur=float(b[mask].mean()),
                    b_minus_f=self.mean(b-a, mask), relative_b_minus_f=self.ratio(b-a, b, mask))


def summarise(path):
    with np.load(path) as a:
        z = dict(a)
    panel = Panel(z["ep"])
    hud = z["window"] == 42
    stable = z["still"] & z["six_unchanged"]
    groups = dict(hud=hud, hud_stable=hud & stable,
                  hud_exact_repeat=hud & z["exact_repeat"],
                  hud_changed_into_t=hud & z["hud_new"],
                  hud_unchanged_into_t=hud & ~z["hud_new"],
                  hud_changed_next=hud & z["hud_changes_next"],
                  hud_stable_day=hud & stable & ~z["night"], hud_stable_night=hud & stable & z["night"],
                  creature=~hud, creature_stable=~hud & z["creatures_stable"] & z["still"])
    read = counter_scores(z, hud)
    result = {}
    for label, mask in groups.items():
        if not mask.any():
            continue
        out = dict(n=int(mask.sum()), episodes=int(len(np.unique(z["ep"][mask]))),
                   corrected=panel.mean(z["corrected"], mask), retained=panel.mean(z["retained"], mask),
                   retention_fraction=panel.ratio(z["retained"], z["corrected"], mask),
                   after_next_blur=panel.mean(z["after_next_blur"], mask),
                   repeat_drive=panel.paired(z["drive_fine"], z["drive_blur"], mask))
        for key in ("forecast_target", "forecast_map", "forecast_s0"):
            out[key] = panel.paired(*z[key].T, mask)
        if label.startswith("hud"):
            for stage, scores in read.items():
                out[f"read_{stage}"] = {metric: panel.paired(*scores[metric].mean(-1).T, mask)
                                        for metric in ("nll", "acc")}
                out[f"read_{stage}"]["nll_by_counter"] = {
                    name: panel.paired(*scores["nll"][:, :, j].T, mask)
                    for j, name in enumerate(("health", "food", "drink"))}
                out[f"read_{stage}"]["majority_accuracy"] = panel.mean(scores["majority"], mask)
        result[label] = out
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    data = {path.stem: summarise(path) for path in args.paths}
    args.out.write_text(json.dumps(data, indent=2) + "\n")
