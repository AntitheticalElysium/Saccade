"""Hold trajectory identity and number of fine-tuning examples fixed across early/late exposure."""

from .common import C, np, torch, OUT, guard, gather, data, log, save, archive, dump, measure
from .extract import compute
from .dataset import read
from .evaluate import cls, rawcode, states
from .fit import SEEDS, rebuild
from .sensory import net
import torch.nn.functional as F
import sys


@torch.no_grad()
def collect():
    guard()
    m, cfg, _ = C.make()
    d = data(cfg, False)
    reserved = torch.cat([read(k)["episode"].unique() for k in ("train", "val")]).numpy()
    valid = np.setdiff1d(np.where([e.T >= 256 for e in d[0]])[0], reserved)
    ids = np.random.default_rng(193812).permutation(valid)[:24]
    assert len(ids) == 24
    for j, e in enumerate(ids):
        name = "later%02d" % j
        if (OUT / (name + ".npz")).exists():
            continue
        guard()
        b = gather(d, [e], 256)
        x = compute(m, b, 291511 + j, [])
        save(name, episode=[e], **{k: x[k][0] for k in ("world", "p", "v", "target", "movement")})
        log(j, e)


def predict(h, d, a):
    with torch.no_grad():
        h.eval()
        p = torch.cat([h(h.inputs(d, i), a[i]) for i in torch.arange(len(a)).split(192)])
        return p.double().softmax(-1).numpy()


def run():
    guard()
    panel = states()
    v = {k: x.repeat_interleave(4, dim=0) for k, x in panel.items() if k in ("p", "v", "world")}
    act = torch.arange(1, 5).repeat(256)
    sim = np.load(C.OUT / "engine.npz")
    e, t = sim["choices"][:, :2].astype(int).T
    with np.load(C.S.LABELS / "s0_dev_labels.npz") as f:
        start = np.r_[0, (f["ep_T"].astype(int) + 1).cumsum()[:-1]]
        light = f["s_light"][start[e] + t]
    assert (light < 0.5).sum() == 113
    truth = cls(sim["delta"][:, 1:5], rawcode())
    z = C.combine([archive("later%02d" % j) for j in range(24)])
    assert len(set(z["episode"])) == 24
    d = {k: torch.tensor(z[k]) for k in ("world", "p", "v", "target")}
    y = torch.tensor(cls(z["movement"], rawcode()))
    j = torch.arange(len(y))
    ids = [
        ("original", None),
        ("early", j[j % 256 < 128]),
        ("late", j[j % 256 >= 128]),
        ("half", j[j % 2 == 0]),
    ]
    values = {}
    for family in ("world", "retina"):
        metrics = {}
        for seed in SEEDS[:2]:
            for role, k in ids:
                model = net(seed) if family == "retina" else rebuild("motion", "world", seed)
                if k is not None:
                    assert len(k) == 3072
                    gen = torch.Generator().manual_seed(seed + 42)
                    model.train().requires_grad_(True)
                    opt = torch.optim.AdamW(model.parameters(), lr=0.0003, weight_decay=0.001)
                    for epoch in range(4):
                        for sl in k[torch.randperm(len(k), generator=gen)].split(128):
                            opt.zero_grad(set_to_none=True)
                            cost = F.cross_entropy(model(model.inputs(d, sl), d["target"][sl]), y[sl])
                            cost.backward()
                            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                            opt.step()
                if role == "half":
                    torch.save(model.state_dict(), OUT / f"mixed_{family}_{seed}.pt")
                out = predict(model, v, act).reshape(256, 4, -1)
                metrics.setdefault(role, []).append(out)
        for name, x in metrics.items():
            values[family + "_" + name] = np.stack(x)
    res = {}

    def score(x):
        p = np.take_along_axis(x, truth[None, ..., None], -1)[..., 0]
        return dict(
            nll=-np.log(p.clip(1e-20)).mean(0), mode=(x.argmax(-1) == truth[None]).mean(0), mass=p.mean(0)
        )

    for family in ("world", "retina"):
        rs = {}
        for tag, k in ids:
            s = score(values[family + "_" + tag])
            base = score(values[family + "_early"])
            rs[tag] = {
                g: {j: measure(e, p, m, base[j]) for j, p in s.items()}
                for g, m in [
                    ("all", np.ones_like(truth, bool)),
                    ("dim", (light < 0.5)[:, None]),
                    ("lit", (light >= 0.5)[:, None]),
                ]
            }
            log(family, tag, [round(rs[tag][k]["mass"]["mean"], 4) for k in ("all", "lit", "dim")])
        res[family] = rs
    save("exposure", train=z["episode"], light=light, ep=e, y=truth, **values)
    dump("exposure", res)


if __name__ == "__main__":
    if "--report" in sys.argv:
        run()
    else:
        collect()
