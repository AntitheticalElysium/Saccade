"""Cross the experience-only scorer with the frozen and shuffled proposal banks. No further fits."""

from .core import np, write, measure, save, log, torch, restore
from .dataset import branch, dataset
from .sweep import predict, SEEDS, rebuild


@torch.no_grad()
def main():
    d = dataset("dev")
    report = {}
    for tag in ("autoregressive", "scramble"):
        z = branch("dev", tag)
        ep = z["rows"][:, 0].numpy()
        k = restore("seq_" + tag)
        y = k["pay"]
        np.testing.assert_allclose(z["total"].numpy(), y)
        out = {}
        stats = {}
        for role in ("sight", "store"):
            for s in SEEDS:
                m = rebuild(role + ":forecast_detach", s, "natural", "cpu")
                for cond in ["full", "screen", "empty"] if role == "store" else ["full"]:
                    score = predict(m, d, z, cond)[0].numpy()
                    out.setdefault(role + "_" + cond, []).append(score)
        picked = {q: y[np.arange(len(ep)), np.stack(v).argmax(2)].mean(0) for q, v in out.items()}
        for key in ("store", "sight"):
            picked["branches_" + key] = y[np.arange(len(ep)), k[key].argmax(2)].mean(0)
        stats = {label: measure(ep, picked["store_full"], y=other) for label, other in picked.items()}
        save("crossed_" + tag, **{k: np.stack(v) for k, v in out.items()})
        report[tag] = stats
        log(tag, stats["sight_full"], stats["branches_sight"])
    write("correlation", report)


if __name__ == "__main__":
    main()
