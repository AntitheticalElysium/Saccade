"""Three-fit MSE on actual five-command futures, independent of any simulator planning battery."""

from .core import save, torch, np, log, write, guard, se
from . import episodes as E


def run():
    role = "dev"
    d, z = E.split("natural", "real", role)
    task = "natural"
    e, t = z["rows"].numpy().T
    save(
        "offers_natural_dev_real",
        e=e,
        t=t,
        a=z["plans"].numpy(),
        r=z["r"].numpy(),
        y=z["total"].numpy().astype("f"),
    )
    for s in E.SEEDS:
        guard()
        E.compute(task, role, "real", s, d, z, "cpu")
    del d, z
    metrics = {"sum": {}, "per": {}, "first": {}}
    for s in E.SEEDS:
        pair = E.inputs(task, role, "real", s, "cpu")
        data = pair[0]

        def score(k, a, b):
            for name, x in [
                ("sum", (a - data["y"]).square()[:, 0]),
                ("per", (b - data["r"]).square().mean((-1, -2))),
                ("first", (b - data["r"]).square()[:, 0, 0]),
            ]:
                metrics[name].setdefault(k, []).append(x.numpy())

        score("frozen", data["total"], data["raw"])
        for mode in E.MODES:
            m = E.Query(mode)
            m.load_state_dict(
                torch.load(E.dest(task, mode, s), weights_only=True, map_location="cpu")["state"]
            )
            for ctrl in ["full", "eight", "empty", "no_reward"] if mode == "recall" else ["full"]:
                score(mode if ctrl == "full" else ctrl, *E.test(m, pair, ctrl))
        del pair
        log(s, len(e))
    out = {}
    raw = dict(e=e, t=t)
    for key, group in metrics.items():
        v = {k: np.stack(x).mean(0) for k, x in group.items()}
        out[key] = {k: se(e, v["recall"], reference=x) for k, x in v.items()}
        raw.update({key + "_" + k: x for k, x in v.items()})
        log(key, out[key]["self"])
    save("observed", **raw)
    write("observed", out)


if __name__ == "__main__":
    run()
