"""Extra per-game contrasts for content matching, dense alignment and crossed starts."""

from .core import C, SEEDS, np, torch, load
from .associate import CELLS
from . import match, episodes


def row(add, path, x, ys, t, group):
    e = x["e"]
    flip = x["flip"]
    rev = x["opposite"]
    truth = x["y"]
    n = len(e)
    r = np.arange(n)
    actual = truth.argmax(1)
    ok = x["ok"] & (x["t"] == t) & group
    use = ok & (np.ptp(truth, axis=1) > 0.2)
    sure = (
        use
        & use[flip]
        & use[rev]
        & use[flip[rev]]
        & (actual != actual[flip])
        & (actual != actual[rev])
        & (actual == actual[rev[flip]])
    )
    ref = truth[r, ys["self"].argmax(2)].mean(0)
    for k, v in ys.items():
        b = v.argmax(2)
        hit = b == actual
        correct = (hit & hit[:, flip] & hit[:, rev] & hit[:, flip[rev]]).mean(0)
        if k in ["learned", "recall", "self", "random", "switch", "intact", "no_reward"]:
            add(f"{path}/{k}/pay", e, truth[r, b].mean(0), ref, ok)
            add(f"{path}/{k}/allfour", e, correct, keep=sure & (r < flip) & (r < rev))
        add(f"{path}/{k}/correct", e, hit.mean(0), keep=sure)


def run(add, full):
    z = load("dense")
    a = load("orient")
    b = load("distractors")
    w = (C.WIN[:, :, None] == torch.tensor(CELLS)).any(1).numpy()

    def hit(k):
        return (w[z[k]] & a["matching"][None]).any(2).mean(0)

    live = b["current"] == b["kind"][:, None]

    def lure(k):
        v = z["hard_" + k]
        ok = (w[v] & live[None]).any(2)
        return (w[v, b["slot"]] & ~ok).mean(0)

    for k in ["dense_all", "dense_both"]:
        for ref in ["original", "dense_recent"]:
            add(
                f"dense/{k}/{ref}/unique",
                a["ep"],
                hit(k),
                hit(ref),
                (a["ret"] == 1) & (a["matching"].sum(1) == 1),
            )
            add(f"dense/{k}/{ref}/lure", b["ep"], lure(k), lure(ref), live.sum(1) == 1)
    d = load("separate")
    for j in ["p_q", "natural_q", "p_autoregressive", "natural_autoregressive"]:
        for v in ["common", "total", "contrast"]:
            add(f"separate/{j}/self/{v}", d[j + "_e"], d[j + "_recall_" + v], d[j + "_self_" + v])
    x = match.table("education")
    out = {}
    for k in ["self", "recent", "recall"]:
        v = [load(f"adjusted_{k}_{s}") for s in episodes.SEEDS]
        out.update({(k if j == "full" else j): np.stack([q[j] for q in v]) for j in v[0]})
    for name, flag in [("calibration", (x["e"] >= 512) & (x["e"] < 640)), ("transfer", x["e"] >= 640)]:
        for t in [26, 62]:
            row(add, f"variation/{name}/{t}", x, out, t, flag)
    for key, parts in [("education", ["validation", "transfer"]), ("hidden_game", ["replicate"])]:
        x = match.table(key)
        v = [load(f"match_{key}_{s}") for s in SEEDS]
        sel = v[0]["sel"]
        x = {k: u[sel] for k, u in x.items()}
        assert (np.diff(sel) == 1).all()
        for k in ["flip", "opposite"]:
            x[k] -= sel.min()
        scores = {k: np.stack([r[k] for r in v]) for k in v[0] if k != "sel"}
        for name in parts:
            flag = (
                x["e"] < 640 if name == "validation" else x["e"] >= 640 if name == "transfer" else x["e"] >= 0
            )
            for t in np.unique(x["t"]):
                row(add, f"matched_{key}/{name}/{t}", x, scores, t, flag)
    if full:
        from .stress import TYPES

        g = load("generalization")
        out = {k: v for k, v in g.items() if v.ndim == 3 and k != "a"}
        for j, k in enumerate(TYPES):
            row(add, "crossing/conditions/" + k, g, out, 26, g["mode"] == j)
        x = load("unstructured")

        def pay(k):
            return x["y"][np.arange(len(x["ep"])), x[k].argmax(2)].mean(0)

        for k in ["full", "empty"]:
            add("unstructured/" + k + "/pay", x["ep"], pay(k), pay("backbone"))


def other(add):
    v = load("timing")
    for panel, mask in [
        ("all", True),
        ("changed", v["change"] == 1),
        ("stable", v["change"] == 0),
        ("benefited", v["improved"]),
    ]:
        add("timing/" + panel + "/period", v["e"], v["period"], v["rand"], mask)
        add("timing/" + panel + "/actual", v["e"], v["hit"], v["chance"], mask)
    u = load("direct")
    for k in ["payoff", "zombies", "terminal", "skeletons", "blur_on_death"]:
        for key in ["published", "integrated", "act_integrated", "motor_sharp"]:
            p = key + "_" + k
            add(f"direct/conditional/{k}/{key}", u["e"], u[p], u["marginal_" + p], u["use_" + k])
    raw = load("utility_test")

    def pay(tag):
        return raw["y"][np.arange(len(raw["e"])), raw[tag].argmax(2)].mean(0)

    for k in ["empty", "self", "wrong", "frozen"]:
        add(f"utility/{k}/pay", raw["e"], pay("correct"), pay(k))
    from .stress import TYPES

    for tag in ("late", "test"):
        x = load("panel_" + tag)
        y = x["y"]
        truth = y.argmax(1)
        j = x["flip"]
        alt = x["opposite"]
        scores = [load(f"taught_{tag}_{s}") for s in SEEDS]
        choices = {k: np.stack([row[k].argmax(1) for row in scores]) for k in scores[0]}

        def correct(k):
            return (truth == choices[k]).mean(0)

        def value(k):
            return y[np.arange(len(y)), choices[k]].mean(0)

        for a, name in enumerate(TYPES if tag == "test" else ["delayed"]):
            mask = x["ok"] & (x["g"] == a)
            good = mask & (np.ptp(y, axis=1) > 0.2)
            clean = (
                good
                & good[j]
                & good[alt]
                & good[alt[j]]
                & (truth != truth[j])
                & (truth != truth[alt])
                & (truth == truth[alt[j]])
            )
            for k in choices:
                add(f"negative/{name}/{k}/accuracy", x["e"], correct(k), correct("ordinary"), clean)
                add(f"negative/{name}/{k}/pay", x["e"], value(k), value("ordinary"), mask)


def decision(add):
    z = load("adjusted_decision")
    for name, m in [
        ("all", True),
        ("none", z["positive"] == 0),
        ("one", z["positive"] == 1),
        ("several", z["positive"] > 1),
        ("several_interactions", z["interactions"] > 1),
    ]:
        for metric in [
            "correct",
            "same_value",
            "exercise",
            "rewarded",
            "rewarded_interactions",
            "total",
            "correct_contrast",
        ]:
            add(
                f"adjusted_decision/{name}/{metric}",
                z["e"],
                z["exposed_" + metric],
                z["ordinary_" + metric],
                m,
            )
        add(f"adjusted_decision/{name}/vs_self", z["e"], z["exposed_correct"], z["exposed_self"], m)
    u = load("conditioned")

    def pay(tag):
        return u["y"][np.arange(len(u["e"])), u[tag].argmax(2)].mean(0)

    def errors(tag):
        return np.var(u[tag] - u["y"], axis=2).mean(0)

    add("conditioned/tv", u["e"], u["tv"].mean(0))
    for k in ("shared", "common", "earlier", "rotate", "none", "eight", "remove", "frozen"):
        add(f"conditioned/comparisons/{k}/pay", u["e"], pay("full"), pay(k))
        add(f"conditioned/comparisons/{k}/contrast", u["e"], errors("full"), errors(k))


def validation(add):
    a = load("lives")
    b = load("replication")
    assert not np.intersect1d(a["ep"], b["ep"]).size
    assert len(a["ep"]) + len(b["ep"]) == 1009
    for k in ["return256", "discounted", "survival", "steps", "achievements"]:
        lhs = "published_" + k
        rhs = "uniform_" + k
        add("replication/" + k, b["ep"], b[lhs], b[rhs])
        if k != "discounted":
            add(
                "replication/pooled_" + k,
                np.r_[a["ep"], b["ep"]],
                np.r_[a[lhs], b[lhs]],
                np.r_[a[rhs], b[rhs]],
            )
