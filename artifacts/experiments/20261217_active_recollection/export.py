"""Package per-episode sufficient statistics for the main results. Requires the local caches."""

from .core import C, load, np, read, ROOT, sys
from .associate import CELLS

data = {}


def add(path, episode, a, reference=0.0, keep=True):
    ep, idx = np.unique(episode, return_inverse=True)

    def total(v):
        return np.bincount(idx, weights=np.broadcast_to(v, idx.shape))

    count = total(keep)
    data[path] = np.stack([ep, count, total(np.where(keep, a, 0)), total(np.where(keep, reference, 0))], 1)


def known():
    a = load("g1totals")
    for k in ("native", "even", "time", "last"):
        data["independent_g1/all/learned_vs_" + k] = np.stack(
            [np.arange(len(a[k])), np.ones_like(a[k]), a["learned"], a[k]], 1
        )
    w = load("where")
    i = np.arange(len(w["e"]))[:, None]
    for k in ["store", "old", "cosine"]:
        y = (w["truth"][i, w[k]] == w["key"][:, None]).mean(1)
        for tag, mask in [("all", True), ("absent", w["absent"])]:
            add(f"where/{k}/{tag}", w["e"], y, w["chance"], mask)
    m = load("available_dev")
    for k, v in [("vicreg", load("familiar_vicreg_dev")["max"]), ("store", m["store"])]:
        thr = np.quantile(load("confidence_" + k)["sig"], 0.1)
        for j, b in [("tpr", m["present"]), ("false", ~m["present"])]:
            add(f"conditional/{k}/pooled/correspondence/{j}", m["ep"], v >= thr, keep=b)
    z = load("orient")
    win = (C.WIN[:, :, None] == __import__("torch").tensor(CELLS)).any(1).numpy()
    m = load("remove")

    def found(x):
        return (win[x] & z["matching"][None]).any(2).mean(0)

    for key in ["ordinary", "returns", "unique"]:
        add(
            "orient/0.875/" + key + "/recent",
            z["ep"],
            found(m["full"]),
            found(z["recent_0.875_full"]),
            m[key],
        )
        add("remove/" + key + "/remove_long", z["ep"], found(m["full"]), found(m["remove_long"]), m[key])
    add(
        "remove/local/replace_specific",
        z["ep"],
        found(m["replace_other"]),
        found(m["replace_target"]),
        m["local"],
    )
    x = load("distractors")
    good = x["current"] == x["kind"][:, None]
    for j, k in enumerate(["success", "lure"]):

        def measure(v):
            p = x[v + "_0.875"]
            a = (win[p] & good[None]).any(2)
            return (a if j == 0 else ~a & win[p, x["slot"]]).mean(0)

        add("conflict/0.875/one/recent/" + k, x["ep"], measure("all"), measure("recent"), good.sum(1) == 1)
    z = load("witness")
    u = load("updated")
    np.testing.assert_array_equal(z["ep"], u["ep"])
    for name in ("any", "occlusion", "witnessed", "shared", "stable", "unknown"):
        for k in ("content", "constant", "conditional", "gaze"):
            add(f"updated/{k}/{name}/latest", z["ep"], u[k + "_correct"], z["latest_correct"], z[name])
        add(f"updated/content/{name}/last", z["ep"], u["content_alpha"], keep=z[name])
    for prefix, at in [("", 22), ("hidden_", 26)]:
        f = load(prefix + "route_votes")
        e = f["ep"]
        i = np.arange(len(e))
        a = f["y"]
        q = f["paired"]
        same = f["same"] & (f["cut"] == 0)
        clean = np.ptp(a, axis=1) > 0.2
        goal = a.argmax(1)
        mask = same & clean & clean[q] & (goal != goal[q])
        for k in ["p_sight_full", "p_store_full", "p_store_swap", "natural_store_full"]:
            chosen = f[k].argmax(2)
            add(f"{prefix}nocue/results/{k}/{at}/accuracy", e, (chosen == goal).mean(0), keep=mask)

        def take(label):
            return a[i, f[label].argmax(2)].mean(0)

        add(
            f"{prefix}nocue/comparisons/p/p_sight_full/{at}",
            e,
            take("p_store_full"),
            take("p_sight_full"),
            same,
        )
    x = load("localized")
    rv = load("route_votes")
    for k in ["wood", "others", "all"]:

        def pay(k):
            return rv["y"][np.arange(len(rv["ep"])), x[k].argmax(2)].mean(0)

        add(f"localized/{k}/22", rv["ep"], pay("true"), pay(k), x["ok"] & (rv["cut"] == 0))
    for tag in ["q", "autoregressive", "p", "7"]:
        for task in ["natural", "p"]:
            x = load("event_scores_" + task + "_dev_" + tag)

            def earned(k):
                return x["y"][np.arange(len(x["e"])), x[k].argmax(2)].mean(0)

            for ref in ["self", "recent", "eight", "empty", "no_reward", "frozen"]:
                add(f"episodes_{task}_dev_{tag}/all/{ref}", x["e"], earned("recall"), earned(ref))
    q = load("rule_draw")
    for n in [1, 2]:
        val = (q["delta"] == n).mean(2)
        add("law/scores/two/inc" + str(n), q["rows"][:, 0], val[:, 1], val[:, 0])


def rest():
    for k in ["read", "mean", "actionless"]:
        z = load("law_choice_" + k)
        for key in ["intact", "eight", "swap_memory", "scramble", "shuffle_post"]:
            gap = (z[key][:, :, :, 1] - z[key][:, :, :, 0]).mean(1)
            hits = (1 + np.sign(gap) * [-1, 1]) / 2
            add(f"probe_{k}/{key}/hit", z["e"], hits.mean(1))
            add(f"probe_{k}/{key}/both", z["e"], (hits == 1).all(1))
    v = load("observed")
    for k in ["sum", "per", "first"]:
        add(f"observed/{k}/self", v["e"], v[k + "_recall"], v[k + "_self"])
    ret = load("returned")
    e = ret["rows"][:, 0]
    for a, b in [("hit", "miss"), ("hit", "blur"), ("hit_store_only", "miss")]:
        for j in ["hit", "visual", "mse"]:
            add(f"return/all/{a}_{b}_{j}", e, ret[a + "_" + j], ret[b + "_" + j])
    x = load("eye_rows")
    for key in read("eye_contrasts"):
        a, b = key.split("_vs_")
        if a not in [
            "published",
            "temporal",
            "integrated",
            "current",
            "act_integrated",
            "pair_integrated",
            "sparse",
            "delayed",
        ]:
            continue
        for j in [
            "visual",
            "joint",
            "terminal",
            "changed_reward",
            "payoff",
            "motor",
            "judge",
            "followup",
            "visual_return",
        ]:
            add(f"eye_contrasts/{key}/{j}", x["episode"], x[a + "__" + j], x[b + "__" + j], x["mask_" + j])
    if "--preflight" in sys.argv:
        return
    x = load("lives")
    for k in read("live"):
        a, b = k.split("_vs_")
        for v in ("return256", "survival", "achievements", "return64"):
            add(f"live/{k}/{v}", x["ep"], x[a + "_" + v], x[b + "_" + v])


if __name__ == "__main__":
    known()
    if "--extended" in sys.argv:
        from . import confirm

        confirm.run(add, "--partial" not in sys.argv)
    if "--partial" not in sys.argv:
        rest()
        if "--extended" in sys.argv:
            confirm.other(add)
            confirm.decision(add)
            if "--preflight" not in sys.argv:
                confirm.validation(add)
    np.savez_compressed(ROOT / "paired.npz", **data)
    print(len(data))
