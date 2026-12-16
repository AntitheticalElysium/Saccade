"""Measure whether forecast scoring still needs the extra sensory evidence after single-history training."""

from .core import np, measure, save, write, restore, torch, log
from .sweep import SEEDS, rebuild, predict
from .dataset import branch, dataset


@torch.no_grad()
def main():
    d = dataset("dev")
    data = {}
    for tag in ("p", "q", "5", "7", "old"):
        z = branch("dev", tag)
        req = z["rows"][:, 2] == 0
        z = {k: v[req] for k, v in z.items()}
        prior = restore("nat_" + tag)
        y = prior["y"]
        e = prior["ep"]
        key = "store:forecast_detach"
        acts = prior[key].argmax(2)
        a = y[np.arange(len(e)), acts].mean(0)
        scores = {}
        for i, seed in enumerate(SEEDS):
            model = rebuild(key, seed, "natural", "cpu")
            for mode in ["full", "screen", "empty", "swap", "blank"]:
                u = predict(model, d, z, mode)[0].numpy()
                if mode == "full":
                    np.testing.assert_allclose(u, prior[key][i], atol=1.0e-5)
                    continue
                scores.setdefault(mode, []).append(u.argmax(1))
        result = {k: measure(e, a, y=y[np.arange(len(e)), np.stack(v)].mean(0)) for k, v in scores.items()}
        save("omitted_" + tag, **{k: np.stack(v) for k, v in scores.items()})
        log(tag, result["screen"], result["empty"])
        data[tag] = result
    write("removal", data)


if __name__ == "__main__":
    main()
