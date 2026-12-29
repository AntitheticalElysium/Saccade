"""Estimate dispersion of the measured *same* path target, using the same causal local inputs."""

import sys, json, time
from pathlib import Path
from unittest.mock import patch
import torch, numpy as np
import importlib.util

_x = importlib.util.spec_from_file_location("geometry_exposure", Path(__file__).with_name("exposure.py"))
X = importlib.util.module_from_spec(_x)
_x.loader.exec_module(X)
import interval_fit as I, interval_eval as J

assert Path(X.__file__).resolve().parent == Path(__file__).resolve().parent
from walk_data import E, ROOT
from variants import replacement
from scipy.stats import rankdata

FOLDER = I.HERE / "density"
FOLDER.mkdir(exist_ok=True)


def proof(n):
    return dict(
        sensor="mixed" if n else "stationary", score="Student t 2D df4, scale squared summed over transitions"
    )


class Density(I.Precision):
    def confidence(self, logh, trace, b, t, s):
        length = t - s - 1
        assert length.min() > 0
        if self.typ == "interval":
            var = (trace[b, t - 1] - trace[b, s]).float()
        else:
            var = (trace[b, t - 1] * length).float()
        self.last_variance = 0.001 * var + 0.0001
        return super().confidence(logh, trace, b, t, s)


def objective(r, scale):
    return (torch.log(scale) + 3.0 * torch.log1p(r.square().sum(-1) / (4.0 * scale))).mean()


def methods(mixed):
    original = 'loss = ((a[..., None] * delta - data["y"][ids]).square().sum(-1) + 1.0e-10).sqrt().mean()'
    fn = replacement(
        I.fit_one,
        [(original, 'loss = objective(a[...,None]*delta-data["y"][ids],m.last_variance)')],
        objective=objective,
        Precision=Density,
    )
    return fn, (X.combo if mixed else I.data)


def file(mixed, m, t, s):
    return FOLDER / f"{mixed}-{m}-{t}-{s}.pt"


def folder(mixed):
    return "change" if mixed else "stationary"


def train(mixed):
    fn, provider = methods(mixed)
    results = {}
    for seed in E.SEEDS:
        train = provider(E.FIT, seed)
        stop = provider(E.EARLY, seed)
        stats = I.cap(train)
        out = results[str(seed)] = {}
        for t in I.TYPES:
            for m in I.NAMES:
                f = file(mixed, m, t, seed)
                if f.exists():
                    ck = torch.load(f, map_location="cpu", weights_only=True)
                else:
                    ck = fn(train, stop, m, t, seed, stats)
                    torch.save(ck, f.with_suffix(".part"))
                    f.with_suffix(".part").replace(f)
                out[m + "-" + t] = {k: v for k, v in ck.items() if k not in ("logs", "state")}
        del train, stop
    options = {}
    for key in results[str(E.SEEDS[0])]:
        q = [v[key] for v in results.values()]
        if min(r["retention"] for r in q) >= 0.9:
            options[key] = float(np.mean([v["risk"] for v in q]))
    # Do not silently drop a failure of all six retention checks.
    pick = min(options, key=options.get) if options else "joint-interval"
    print("early", mixed, pick, options, flush=True)
    (ROOT / f"density_{folder(mixed)}_fit.json").write_text(
        json.dumps(
            dict(info=proof(mixed), winner=pick, clears=bool(options), validation=options, fits=results),
            indent=1,
        )
        + "\n"
    )


def grade(mixed, name):
    a = folder(mixed)
    f = replacement(
        J.grade,
        [
            ("interval_fit.json", f"density_{a}_fit.json"),
            ('f"interval_{name}.json"', f'f"density_{a}_{{name}}.json"'),
        ],
    )
    with patch.object(I, "dest", lambda m, t, seed: file(mixed, m, t, seed)):
        f(name)


def auc(x, y):
    n, m = len(x), len(y)
    return float((rankdata(np.r_[x, y])[:n].sum() - n * (n + 1) / 2) / (n * m))


@torch.no_grad()
def discriminates(groups, title):
    family = {}
    for plan in ("stationary", "mixed", "density_static", "density_mixed"):
        for key in I.NAMES:
            models = []
            with patch.object(
                I,
                "dest",
                {"stationary": I.dest, "mixed": X.dest}.get(
                    plan, lambda m, t, s: file(plan == "density_mixed", m, t, s)
                ),
            ):
                for seed in E.SEEDS:
                    models.append(I.saved(key, "interval", seed)[0])
            avg = {}
            for level in ("clean", "good", "poor"):
                samples = []
                for g in groups:
                    raw = I.S.ready(g, level)
                    vals = torch.stack(
                        [m.evidence(raw.flatten(0, 1)).reshape(*raw.shape[:3]) for m in models]
                    )
                    samples.append(
                        torch.stack(
                            [(vals[..., q] - vals[..., q - 64]) / 64 for q in range(129, 994, 64)], -1
                        ).numpy()
                    )
                avg[level] = np.concatenate(samples, axis=1)
            for j, src in enumerate(("correct", "estimated")):
                r = {k: v[:, :, j].mean(0) for k, v in avg.items()}
                rec = {}
                for left, right in [("poor", "clean"), ("good", "clean"), ("poor", "good")]:
                    x, y = r[left], r[right]
                    rec[left + "_" + right] = dict(
                        auc=auc(x.flatten(), y.flatten()),
                        matched=float(np.mean((x > y) + 0.5 * (x == y))),
                        high=float(x.mean()),
                        low=float(y.mean()),
                    )
                family[plan + "-" + key + "-" + src] = rec
    (ROOT / f"precision_{title}.json").write_text(json.dumps(family, indent=1) + "\n")


if __name__ == "__main__":
    for task in sys.argv[1:]:
        if task == "train":
            train(False)
            train(True)
        elif task == "auc":
            discriminates(I.E.DEV, "dev")
        else:
            for mix in (False, True):
                grade(mix, task)
