"""Separate localized selection from the content used to make a motion prediction."""

from .common import C, np, torch, measure, save, dump, log, guard, OUT, archive
from .models import Query, Readout
from . import fit
from .dataset import read
from .evaluate import cls, rawcode, collect
import sys


class Retina(Readout):
    def __init__(self, name, classes, motor):
        assert name == "retina" and not motor
        super().__init__("world", classes, motor)
        self.read = Query(24, 128, n=81)
        self.mode = name

    def inputs(self, d, ix, sub=None):
        p = d["p"][ix].float()
        v = d["v"][ix].float()
        return {"second": torch.cat([p, v[:, None].expand(-1, 81, -1)], -1)}


def run():
    # Scope the replacement to this diagnostic process and restore on exit.
    train = read("train")
    val = read("val")
    code = fit.vocabulary(train)
    for z in (train, val):
        fit.prepare(z, code)
    original = fit.Readout
    try:
        fit.Readout = Retina
        for seed in fit.SEEDS[:2]:
            guard()
            path = fit.location("motion", "retina", seed)
            if not path.exists():
                fit.train("motion", "retina", seed, train, val, code, 24, False)
    finally:
        fit.Readout = original


def net(seed):
    state = torch.load(fit.location("motion", "retina", seed), map_location="cpu", weights_only=True)
    m = Retina("retina", len(state["code"]), False)
    m.load_state_dict(state["state"])
    return m.eval()


@torch.no_grad()
def predict(d, cmd):
    t = {
        k: torch.as_tensor(z).reshape(len(cmd.flatten()), 81, 16)
        if k == "p"
        else torch.as_tensor(z).reshape(-1, 8)
        for k, z in d.items()
        if k in ("p", "v")
    }
    out = []
    for seed in fit.SEEDS[:2]:
        m = net(seed)
        actions = torch.as_tensor(cmd).flatten().long()
        pred = torch.cat([m(m.inputs(t, i), actions[i]) for i in torch.arange(len(actions)).split(256)])
        out.append(pred.reshape(*cmd.shape, -1).double().softmax(-1).numpy())
    return np.stack(out)


def scores(ep, p, label, mask, other):
    def acc(q):
        return (q.argmax(-1) == label[None]).mean(0)

    def sample(q):
        return np.take_along_axis(q, label[None, ..., None], -1)[..., 0]

    def nll(q):
        return -np.log(sample(q).clip(1e-20)).mean(0)

    return dict(
        mode=measure(ep, acc(p), mask, acc(other)),
        mass=measure(ep, sample(p).mean(0), mask, sample(other).mean(0)),
        nll=measure(ep, nll(p), mask, nll(other)),
        per_seed=sample(p)[:, mask].mean(1),
    )


def report():
    d = read("dev")
    code = rawcode()
    z = archive("natural_motion")
    a = z["target"]
    mask = (a > 0) & (a <= 4)
    p = predict(d, a)
    res = dict(real=scores(z["e"], p, cls(z["movement"], code), mask, z["world"].reshape(*p.shape)))
    fork = collect("state", 32)
    ix = fork["ix"].argsort()
    actions = np.tile(np.arange(1, 5), (256, 1))
    s = {k: np.repeat(fork[k][ix], 4, axis=0) for k in ("p", "v")}
    v = predict(s, actions)
    w = archive("fork_motion")["world"][:, :, 1:5]
    g = np.load(C.OUT / "engine.npz")
    res["engine"] = scores(
        g["choices"][:, 0], v, cls(g["delta"][:, 1:5], code), np.ones_like(actions, dtype=bool), w
    )
    save("retina", natural=p, engine=v)
    log(res)
    dump("retina", res)


def dream():
    from .dream_stats import survive, same

    g = np.load(C.OLD / "stochastic.npz")
    z = collect("dream", 192)
    code = rawcode()
    a = z["action"]
    real = z["truth"]
    ref = g["step"][:, 1:]
    support = survive(~same(ref, real[:, None])) & survive(g["end"][:, 1:])
    count = support.sum(1)
    freq = ((cls(ref, code)[..., None] == np.arange(5)) & support[..., None]).sum(1) / count.clip(1)[
        ..., None
    ]
    arms = C.read(OUT.parent / "selection.json")["arms"]
    out = {}
    curves = {}
    for name in arms:
        m = name + "_"
        prev = {
            "p": np.concatenate([z["before"][:, None], z[m + "p"][:, :-1]], 1),
            "v": np.concatenate([z["light"][:, None], z[m + "v"][:, :-1]], 1),
        }
        v = predict(prev, a)
        curves[name] = v
        w = np.exp(z[m + "logs"][:, :, arms.index("world")].astype(float))[None]
        cond = (
            (a > 0) & (a <= 4) & (count >= 32) & survive(~same(z[m + "step"], real)) & survive(z[m + "death"])
        )
        stats = scores(z["ep"], v, cls(real, code), cond, w)
        for k, fn in (
            ("engine_brier", lambda x: ((x - freq) ** 2).sum(-1)),
            ("nll_engine", lambda x: -(np.log(x.clip(1e-12)) * freq).sum(-1)),
        ):
            stats[k] = measure(z["ep"], fn(v).mean(0), cond, fn(w).mean(0))
        log(name, stats["engine_brier"])
        out[name] = stats
    dump("retina_dream", out)
    save("retina_dream", **curves)


if __name__ == "__main__":
    if "--report" in sys.argv:
        report()
    elif "--dream" in sys.argv:
        dream()
    else:
        run()
