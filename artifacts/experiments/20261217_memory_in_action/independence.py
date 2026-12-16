"""Can changes to the future affect policy scores through fp16 pack rounding?"""

from .core import restore, np, write, torch, OLD, sys, log, guard
from . import motor, sweep, capture
from .dataset import OLD_CTRL


def audit():
    guard()
    m, cfg, split = OLD.make()
    table = OLD.data("valid_panel")["rows"]
    src = capture.source("valid", split)
    ids = sorted(np.unique(table[:, 0]), key=lambda i: src[0][i].T)[-4:]
    capture.extract(m, cfg, src, ids, table, restore("camera"), 127991, True, True)


@torch.no_grad()
def inspect():
    d = restore("prefix")
    a = d["store"].astype(float)
    diff = a - d["alternate"].astype(float)
    change = np.any(diff != 0, axis=(1, 2))
    idx = np.where(diff != 0)
    dest = dict(
        sites=int(len(a)),
        affected=int(change.sum()),
        frac=float(np.mean(diff != 0)),
        worst=float(abs(diff).max()),
        relative_rms=float(np.sqrt((diff**2).sum() / (a * a).sum())),
        worst_pair=[a.flatten()[abs(diff).argmax()], d["alternate"].flatten()[abs(diff).argmax()]],
        max_abs_changed_small=float(abs(diff[np.abs(a) < 1]).max()),
        n_pairs=len(idx[0]),
        actions={},
    )
    x = {k: torch.tensor(v) for k, v in d.items()}
    plans = torch.tensor(OLD_CTRL, dtype=torch.long)[None].repeat(len(a), 1, 1)
    i = torch.arange(len(a))
    cut = np.array([d["timestamps"][list(d["game_ids"]).index(e)] for e in d["ep"]]) == d["t"]
    assert cut.sum() == 4
    for role in ["route", "actor", "open"]:
        b = []
        for seed in sweep.SEEDS:
            if role == "actor":
                model = motor.rebuild("store:aux", seed, "cpu")

                def response(r):
                    return model(r, i)[0][:, 0].softmax(1)
            else:
                model = sweep.rebuild("store:forecast_detach", seed, "old" if role == "route" else "p", "cpu")

                def response(r):
                    return model(r, i, plans)[0]

            y = response(x)
            y1 = response(dict(x, store=x["alternate"]))
            b.append(torch.stack([y, y1]))
        u, v = torch.stack(b).numpy().transpose(1, 0, 2, 3)
        dest["actions"][role] = dict(
            n=int(v.size / v.shape[2]),
            switch=int(np.sum(u.argmax(2) != v.argmax(2))),
            max=float(abs(u - v).max()),
            threshold=float(abs(u[:, cut] - v[:, cut]).max()),
            rms=float(np.sqrt(np.mean((u - v) ** 2))),
        )
    write("independence", dest)
    log(dest)


if __name__ == "__main__":
    if "--read" not in sys.argv:
        audit()
    inspect()
