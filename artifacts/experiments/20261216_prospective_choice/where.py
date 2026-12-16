"""What kind of trajectory paid? Decompose the aggregate rather than selecting trials by their outcomes."""

from .lab import np, write, measure, data, save
from .engine import load
from .panels import DIR


def decompose():
    p = data("dev_scores")
    g = load("dev")
    ep, t, extra = p["rows"].T
    u = extra == 0
    nominal = p["CTRL"][:, :4]
    completed = (g["steps"][:, :, :, :4] != 0).any(4).all(3)
    travel = g["steps"][:, :, :, :4].sum(3)
    intended = travel + DIR[nominal[:, -1]][None, :, None, :]
    outside = (np.abs(intended) > [3, 4]).any(-1)
    live = (g["dead"].cumsum(-1) - g["dead"]) == 0
    earnings = g["reward"] * live
    ages = p["ages"][:, :, None]
    # Partition by actual movement and how recently the planned contact was in view.
    categories = {
        "travel": (earnings[:, :, :, :4] * (0.997 ** np.arange(4))).sum(-1),
        "visible_or_blocked": earnings[:, :, :, -1] * ~outside * 0.997**4,
        "non_nominal_offscreen": earnings[:, :, :, -1] * (outside & ~completed) * 0.997**4,
        "previously_observed": earnings[:, :, :, -1] * (completed & outside & (ages > 0)) * 0.997**4,
        "unknown": earnings[:, :, :, -1] * (completed & outside & (ages <= 0)) * 0.997**4,
    }
    np.testing.assert_allclose(np.sum(list(categories.values()), axis=0).mean(2), p["total"], atol=1e-6)
    categories["archived"] = earnings[:, :, :, -1] * (completed & outside & (ages > 8)) * 0.997**4
    categories["recent"] = earnings[:, :, :, -1] * (completed & outside & (ages > 0) & (ages <= 8)) * 0.997**4
    categories["arrival"] = completed * live[:, :, :, -1]
    categories["arrival_known"] = completed * live[:, :, :, -1] * (ages > 0)
    categories["arrival_unknown"] = completed * live[:, :, :, -1] * (ages <= 0)
    secondary = data("reprojected")

    def choose(v, score):
        return v.mean(-1)[np.arange(len(v)), score.argmax(2)].mean(0)

    out = {}
    for name, a, b in [
        ("address", p["address"], p["visible"]),
        ("query", p["query"], p["visible"]),
        ("store", secondary["store"], secondary["sight"]),
    ]:
        row = {tag: measure(ep, choose(v, a), u, choose(v, b)) for tag, v in categories.items()}
        out[name] = row
        print(name, [(k, round(s["difference"], 4)) for k, s in row.items()])
    write("payments", out)
    save("components", **{k: v.mean(-1) for k, v in categories.items()})


def repeated():
    out = {}
    for key in ("early", "night"):
        z = data(key)
        ep = z["ep"]
        groups = {}
        detail = {}
        for name in ["address", "store", "sight", "visible"]:
            dead = z[name + "_dead"]
            live = (dead.cumsum(1) - dead) == 0
            r = z[name + "_reward"] * live
            reward = r * (0.997 ** np.arange(25))
            v = reward.reshape(len(ep), 5, 5)
            commands = z[name + "_action"].reshape(len(ep), 5, 5)
            prevsame = (commands[:, 1:] == commands[:, :-1]).all(-1)
            alive = live[:, 5::5]
            unique = []
            for j in range(5):
                a = (z[name + "_delta"] * live[..., None])[:, : 5 * (1 + j)].cumsum(1)
                unique.append(np.asarray([len({(0, 0)} | set(map(tuple, s))) for s in a]))
            metrics = dict(
                total=v.sum((1, 2)),
                first=v[:, 0].sum(1),
                later=v[:, 1:].sum((1, 2)),
                interaction=v[:, :, -1].sum(1),
                earlier=v[:, :, :4].sum((1, 2)),
                visited=np.array(unique)[-1],
                repeat=(prevsame & alive).sum(-1),
                died=dead.any(1).astype(int),
            )
            groups[name] = metrics
            detail[name] = dict(
                blocks=v.sum(2).mean(0), deaths=int(dead.any(1).sum()), uses=float(alive.mean())
            )
        comparison = {}
        for method, reference in [
            ("address", "visible"),
            ("store", "sight"),
            ("address", "sight"),
            ("store", "visible"),
        ]:
            pair = method + "_vs_" + reference
            comp = {k: measure(ep, value, y=groups[reference][k]) for k, value in groups[method].items()}
            comp["only_first"] = int((groups[method]["died"] > groups[reference]["died"]).sum())
            comp["only_ref"] = int((groups[method]["died"] < groups[reference]["died"]).sum())
            comparison[pair] = comp
        out[key] = dict(detail=detail, comparison=comparison)
    write("followthrough", out)


if __name__ == "__main__":
    import sys

    if "--repeat" in sys.argv:
        repeated()
    else:
        decompose()
