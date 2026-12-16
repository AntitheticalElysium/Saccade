"""Exploratory mixed coverage replay for the imitation heads on the 24 additional TRAIN histories."""

from .common import C, torch, np, measure, archive, save, dump, log, guard, gather, data
from .evaluate import states, marks
from .fit import objective, get, SEEDS, rebuild
from torch.nn import functional as F


@torch.no_grad()
def training():
    m, cfg, _ = C.make()
    d = data(cfg, False)
    vals = []
    for j in range(24):
        z = archive("later%02d" % j)
        r = gather(d, z["episode"], 256)
        b = m.belief
        ob = m.perception(r["frames"][:, :256], r["fixation"][:, :256])
        torch.testing.assert_close(torch.tensor(z["p"]), ob.p[0].half(), rtol=0, atol=0)
        ri, rs = m.record.scan(ob.p, r["first"][:, :256], m.record.zero(1, C.CPU))
        y, _ = b(
            b.tokens(b.percept_embed(ob, rs), *(r[k][:, :256] for k in ("reward", "terminated", "action"))),
            b.initial(1, C.CPU),
        )
        pred = torch.cat([torch.zeros_like(y[:, :1]), y[:, 1::2][:, :-1]], 1)
        embedded = m.denoiser.embed(ob.parts(), (b.memory(pred), ri), ob.fix)[0]
        a = r["action"][0, :256]
        assert (a == torch.tensor(z["target"])).all()
        vals.append(
            dict(
                b=y[0, 0::2],
                raw=embedded[0].half(),
                world=torch.from_numpy(z["world"]),
                actions=F.pad(a, (0, 7)).unfold(0, 8, 1),
                mask=F.pad(r["expert"][0], (0, 7)).unfold(0, 8, 1),
            )
        )
    return {k: torch.cat([v[k] for v in vals]) for k in vals[0]}


def run():
    guard()
    d = training()
    panel = states()
    case = dict(np.load(C.OUT / "engine.npz"))
    e, t, a = case["choices"][:, :3].astype(int).T
    usable = ~marks(e, t)["random"]
    dim = archive("exposure")["light"] < 0.5
    truth = case["reward"][:, 1:].mean(1)
    inform = truth.ptp(axis=1) > 1.0e-6 if hasattr(truth, "ptp") else np.ptp(truth, axis=1) > 1.0e-6
    j = torch.arange(len(d["mask"]))[::2]
    log("examples", int(d["mask"][j, 0].sum()), int(d["mask"][j].sum()))
    out = {}
    for name in ("raw", "world"):
        for seed in SEEDS:
            torch.manual_seed(seed + 304)
            gen = torch.Generator().manual_seed(seed + 42)
            model = rebuild("motor", name, seed)
            model.train().requires_grad_(True)
            opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.001)
            for _ in range(4):
                for sl in j[torch.randperm(len(j), generator=gen)].split(128):
                    if not d["mask"][sl].any():
                        continue
                    opt.zero_grad(set_to_none=True)
                    loss = objective(model, get(model, d, sl), d, sl)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
            model.eval().requires_grad_(False)
            for key in [None] if name == "raw" else [None, "empty", "foreign"]:
                s = name + ("_" + key if key else "")
                pred = get(model, panel, torch.arange(len(e)), key)[:, 0]
                out.setdefault(s, []).append(pred.double().softmax(-1).numpy())
            log(name, seed)
    stats = {}
    out = {k: np.stack(v) for k, v in out.items()}
    align = {}
    for k, v in out.items():
        p = v[:, np.arange(len(a)), a]
        stats[k] = dict(
            nll=-np.log(p.clip(1e-20)).mean(0),
            mode=(v.argmax(2) == a).mean(0),
            expected=(v * truth).sum(2).mean(0),
            tv=0.5 * abs(v - out["world"]).sum(2).mean(0),
        )
    for k, s in stats.items():
        align[k] = {
            j: measure(e, v, inform if j == "expected" else usable, stats["world"][j]) for j, v in s.items()
        }
        align[k]["dim"] = measure(e, s["nll"], usable & dim, stats["world"]["nll"])
        align[k]["seeds"] = (-np.log(out[k][:, np.arange(len(a)), a].clip(1e-20)))[:, usable].mean(1)
        log(k, align[k]["nll"], align[k]["dim"]["mean"])
    save("later_motor", episode=e, expert=usable, dim=dim, chosen=a, **out)
    dump("later_motor", align)


if __name__ == "__main__":
    run()
