"""A supplied partial sensory cue and a decision without one. No training on the fixtures."""

from .core import np, torch, LAST, RUN, mod, save, load, cat, se, log, write, sys, SEEDS
from .forks import CUTS, DIR
from .associate import geo, get

sweep = mod(LAST + "sweep")


def read(prefix=""):
    games = load(prefix + "games")
    v = cat([dict(np.load(p)) for p in sorted(RUN.glob(prefix + "stim_????.npz"))])
    n = len(games["ep"])
    index = np.arange(n * 3)
    j = index // 3
    t = index % 3
    np.testing.assert_array_equal(v["t"], np.array(CUTS)[t])
    flip = (j ^ 1) * 3 + t
    uid = games["ep"][j]
    same = games["equal"][j, t]
    # Exclude no paired case after observing the policy outputs.
    for key in ["past", "p", "g", "v", "fix", "pos", "old_time", "new_time"]:
        np.testing.assert_array_equal(v[key][same], v[key][flip][same])
    plan = games["plans"][j].astype(int)
    xy = DIR[plan[:, :, 0]] * 5
    end = (geo["delta"] == xy[:, :, None]).all(3)
    assert end.sum(-1).min() == 1
    endpoint = end.argmax(2)
    time = v["old_time"][index[:, None], endpoint]
    assert (time[same] >= 0).all() and ((v["t"][:, None] - time)[same] > 8).all()
    typ = games["targets"][j]
    y = games["y"][j, t]
    return {k: torch.tensor(u) for k, u in v.items()}, dict(
        ep=uid,
        key=j,
        cut=t,
        paired=flip,
        same=same,
        action=plan,
        addr=endpoint,
        age=v["t"][:, None] - time,
        cue=typ,
        previous=games["mode"][j],
        y=y,
    )


def summary(x, choices):
    scores = {}
    ep, q, same, pay = x["ep"], x["paired"], x["same"], x["y"]
    J = np.arange(len(ep))
    response = pay.argmax(1)
    distinct = np.ptp(pay, axis=1) > 0.2
    clean = same & distinct & distinct[q] & (response != response[q])
    # Exact y is the intervention mean on common exogenous tapes. Deterministic separately fitted policies choose before averaging their payoffs.
    for name, a in choices.items():
        r = pay[J, a].mean(0)
        both = ((a == response) & (a[:, q] == response[q])).mean(0)
        success = (response == a).mean(0)
        tests = {}
        for h, t in enumerate(CUTS):
            u = (x["cut"] == h) & same
            hit = (x["cut"] == h) & clean
            tests[t] = dict(
                gain=se(ep, r, u, pay.mean(1)),
                flip_rate=se(ep, (a != a[:, q]).mean(0), u),
                both=se(ep, both, hit & (J < q)),
                accuracy=se(ep, success, hit),
                ceiling=se(ep, pay.max(1), u),
                inverted=se(ep, pay[J, a[:, q]].mean(0), u),
            )
        scores[name] = tests
        log(name, [(k, round(v["gain"]["mean"], 4), round(v["both"]["mean"], 3)) for k, v in tests.items()])
    return scores


@torch.no_grad()
def grade(prefix=""):
    d, x = read(prefix)
    ep = x["ep"]
    a = np.arange(len(ep))
    flip = x["paired"]
    ix = a[:, None]
    end = x["addr"]
    proposals = dict(index=torch.arange(len(ep)), plans=torch.tensor(x["action"]))
    variants = {}
    values = {}
    for task in ["old", "p", "natural"]:
        for source in ("sight", "store"):
            name = source + ":forecast_detach"
            options = ["full"] if source == "sight" else ["full", "empty", "swap", "only", "noend"]
            for cond in options:
                label = task + "_" + source + "_" + cond
                f = d
                if cond in ("swap", "only", "noend"):
                    w = d["store"].clone()
                    if cond == "swap":
                        w[ix, end] = d["store"][flip[:, None], end]
                    if cond == "noend":
                        w[ix, end] = 0
                    if cond == "only":
                        w = d["store"][flip].clone()
                        w[ix, end] = d["store"][ix, end]
                    f = {**d, "store": w}
                ys = []
                for seed in sweep.SEEDS:
                    net = sweep.rebuild(name, seed, task, "cpu")
                    ys.append(
                        sweep.predict(net, f, proposals, "empty" if cond == "empty" else "full")[0].numpy()
                    )
                vals = np.stack(ys)
                variants[label] = vals.argmax(2)
                values[label] = vals
        log("predicted", task)
    save(prefix + "route_votes", **x, **values)
    stats = summary(x, variants)
    paired = {}

    def rew(k):
        return x["y"][a, variants[k]].mean(0)

    for task in ("old", "p", "natural"):
        primary = task + "_store_full"
        paired[task] = {}
        for name in [task + "_sight_full"] + [
            task + "_store_" + k for k in ["swap", "only", "noend", "empty"]
        ]:
            paired[task][name] = {
                t: se(ep, rew(primary), x["same"] & (x["cut"] == i), rew(name)) for i, t in enumerate(CUTS)
            }
    write(prefix + "nocue", dict(results=stats, comparisons=paired))


@torch.no_grad()
def prompt():
    d, x = read()
    ep = x["ep"]
    J = np.arange(len(ep))
    q = x["paired"]
    end = x["addr"]
    cues = torch.tensor(load("cues")["values"][[5, 3]]).float()
    task = (x["cue"][:, 0] == 3).astype(int)
    # Column 0 is tree cue, column 1 water. For each, use the same exemplar in both layouts.
    truth = np.stack([task, 1 - task], 1)
    labels = {}
    for name in ["old", "store", "cosine"]:
        f = d["old" if name == "cosine" else name][J[:, None], end].float()
        if name == "cosine":
            p = torch.einsum(
                "gcd,njd->ngcj",
                torch.nn.functional.normalize(cues, dim=-1),
                torch.nn.functional.normalize(f, dim=-1),
            )
        else:
            models = [get(name, s) for s in SEEDS]
            p = torch.stack(
                [
                    torch.einsum(
                        "gcd,njd->ngcj",
                        torch.nn.functional.normalize(m.q(cues), dim=-1),
                        torch.nn.functional.normalize(m.k(f), dim=-1),
                    )
                    * m.beta.exp()
                    for m in models
                ]
            ).mean(0)
        pred = p.argmax(-1).numpy()
        correct = pred == truth[:, :, None]
        answers = (correct & correct[q]).mean((1, 2))
        result = {}
        for i, t in enumerate(CUTS):
            use = x["same"] & (x["cut"] == i)
            result[t] = dict(
                hit=se(ep, correct.mean((1, 2)), use),
                tree=se(ep, correct[:, 0].mean(1), use),
                water=se(ep, correct[:, 1].mean(1), use),
                both_layouts=se(ep, answers, use & (J < q)),
                both_cues=se(ep, correct.all(1).mean(1), use),
                reversed=se(ep, (pred != pred[q]).mean((1, 2)), use),
                wrong=se(ep, correct[q].mean((1, 2)), use),
            )
        labels[name] = result
        save("prompt_" + name, scores=p.numpy(), truth=truth, eligible=x["same"], ep=ep, cut=x["cut"])
        log(name, [round(v["hit"]["mean"], 3) for v in result.values()])
    write("prompt", labels)


if __name__ == "__main__":
    if "--prompt" in sys.argv:
        prompt()
    else:
        grade()
